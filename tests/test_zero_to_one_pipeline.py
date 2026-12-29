"""End-to-end CPU tests for the Zero-to-One FlashMimic data preparation pipeline.

Covers all 6 Zero-to-One deliverables without requiring GPUs or external downloads:
  1. Pure-ID bundled blacklists (G1 350-clip + 5 >pi jump drops, T800 478-clip), 517-actor
     85/5/10 zero-leakage split manifest + ``split`` CLI, upstream BONES-SEED ``build``
     auto-discovery, generic ``from-joints`` (G1 29-DoF & T800 25-DoF), and ``--robot``
     validation on ``mmap`` / ``verify``.
  2. Deterministic ``core-index`` builder + corpus-bound order proof -> fail-closed
     ``flashmimic-train --core-index ... --source-core-sha256 ... --validate-only``
     (WITHOUT ``--allow-uniform-fallback``!) for both G1 and T800.
  3. Upstream LAFAN1 G1 converter (``full-40`` & ``windows-862``) -> ``verify`` ->
     ``deploy/export_motion_pack.py`` -> zero-trust ``flashmimic-sim2sim`` smoke.
  4. EngineAI T800 EMR retargeting config & loader mocking BOTH legacy EMR 0.2.7–0.2.9
     (silent drop) AND strict EMR 0.2.10+ (``ValueError`` on non-zero ``local_offset``),
     plus glitch-proof 3D arm orientation and SMPL impulse/spine sanitizer.
  5. Synthetic ``terrain-demo`` <=12-box generator -> ``TerrainPack.load`` ->
     ``compute_height_scan_torch`` -> ``flashmimic-train --config configs/g1_terrain.yaml
     --terrain-pack ... --validate-only``.
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from flashmimic.cli import prepare_data as cli_prepare_data
from flashmimic.cli import train as cli_train
from flashmimic.config import load_config
from flashmimic.data.core_index import build_core_index
from flashmimic.data.retarget_t800_emr import (
    T800_REQUIRED_LOCAL_OFFSET_LINKS,
    bone_arm_rotations_glitch_free,
    default_t800_emr_config_path,
    load_t800_emr_config,
    parse_local_offset,
    patch_locomotion_config_from_dict,
    sanitize_smpl_local_rotations,
)
from flashmimic.engine.motion import PrototypeCriticalSampling, load_clip_blacklist, load_store_tensor
from flashmimic.engine.runner import validate_core_index_file
from flashmimic.robots import G1, T800, RobotSpec
from flashmimic.tasks.analytical_terrain import (
    AnalyticalTerrainTable,
    TerrainPack,
    compute_height_scan_torch,
    make_height_scan_grid,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_trajectory(
    spec: RobotSpec, num_frames: int, *, phase: float = 0.0, fps: float = 50.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(num_frames, dtype=np.float64) / float(fps)
    root_pos = np.zeros((num_frames, 3), dtype=np.float64)
    root_pos[:, 0] = 0.25 * t + 0.05 * math.sin(phase)
    root_pos[:, 1] = 0.03 * np.sin(2.0 * math.pi * 0.5 * t + phase)
    root_pos[:, 2] = spec.nominal_height_m + 0.02 * np.sin(2.0 * math.pi * t + phase)

    yaw = 0.15 * np.sin(0.8 * t + phase)
    root_quat = np.zeros((num_frames, 4), dtype=np.float64)
    root_quat[:, 0] = np.cos(0.5 * yaw)
    root_quat[:, 3] = np.sin(0.5 * yaw)

    joint_pos = np.zeros((num_frames, spec.dof), dtype=np.float64)
    for j in range(spec.dof):
        joint_pos[:, j] = 0.08 * np.sin(1.5 * t + phase + 0.2 * j)
    if spec is T800:
        joint_pos[:, -2:] = 0.0
    return root_pos, root_quat, joint_pos


def _write_csv_trajectory(
    path: Path,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    *,
    quat_order: str = "xyzw",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rq = root_quat_wxyz[:, [1, 2, 3, 0]] if quat_order == "xyzw" else root_quat_wxyz
    mat = np.concatenate([root_pos, rq, joint_pos], axis=1)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        for row in mat:
            writer.writerow([f"{float(v):.6f}" for v in row])
    return path


# ---------------------------------------------------------------------------
# 1. Pure-ID bundled blacklists, 517-actor split & preset SHA sync
# ---------------------------------------------------------------------------


def test_bundled_blacklists_and_actor_split_integrity_and_preset_sha_sync() -> None:
    g1_bl = REPO_ROOT / "configs/data/g1_flat_blacklist.json"
    g1_split = REPO_ROOT / "configs/data/g1_actor_split_85_5_10.json"
    t800_bl = REPO_ROOT / "configs/data/t800_blacklist.json"
    emr_cfg = default_t800_emr_config_path()

    for p in (g1_bl, g1_split, t800_bl, emr_cfg):
        assert p.is_file(), f"Missing bundled manifest: {p}"
        assert p.stat().st_size < 1_000_000

    # G1 350-clip blacklist + 5 >pi jump drops synced across all 8 G1 presets.
    g1_bl_doc = json.loads(g1_bl.read_text(encoding="utf-8"))
    g1_bl_sha = _sha256_file(g1_bl)
    assert g1_bl_doc["excluded_count"] == 350
    assert len(g1_bl_doc["excluded_clips"]) == 350
    assert len(set(g1_bl_doc["excluded_clips"])) == 350
    assert len(g1_bl_doc["source_clip_ids"]) == 350
    assert len(g1_bl_doc["clip_ids"]) == 350
    assert [r["source_clip_id"] for r in g1_bl_doc["dropped_jump_clips"]] == [
        11803,
        36340,
        101545,
        125100,
        125101,
    ]
    loaded_g1 = load_clip_blacklist(g1_bl, expected_sha256=g1_bl_sha)
    assert len(loaded_g1) == 350

    for preset in (
        "g1_default.yaml",
        "g1_robust.yaml",
        "g1_real.yaml",
        "g1_terrain.yaml",
        "g1_l40s_45gb.yaml",
        "g1_rtx4090_24gb.yaml",
        "g1_rtx4090_48gb.yaml",
        "g1_rtx5090_32gb.yaml",
    ):
        cfg = load_config(f"configs/{preset}")
        assert cfg["flashmimic"]["clip_blacklist_sha256"] == g1_bl_sha, preset

    # T800 478-clip blacklist synced with t800_default.yaml.
    t800_bl_doc = json.loads(t800_bl.read_text(encoding="utf-8"))
    t800_bl_sha = _sha256_file(t800_bl)
    assert t800_bl_doc["excluded_count"] == 478
    assert len(t800_bl_doc["excluded_clips"]) == 478
    assert len(set(t800_bl_doc["excluded_clips"])) == 478
    assert len(t800_bl_doc["clip_ids"]) == 478
    loaded_t800 = load_clip_blacklist(t800_bl, expected_sha256=t800_bl_sha)
    assert len(loaded_t800) == 478
    t800_cfg = load_config("configs/t800_default.yaml")
    assert t800_cfg["flashmimic"]["clip_blacklist_sha256"] == t800_bl_sha

    # 517-actor 85/5/10 zero-leakage split manifest.
    split_doc = json.loads(g1_split.read_text(encoding="utf-8"))
    al = split_doc["actor_lists"]
    tr, va, te = set(al["train"]), set(al["val"]), set(al["test"])
    assert (len(tr), len(va), len(te)) == (439, 26, 52)
    assert len(tr | va | te) == 517
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_bones_autodiscover_build_drops_known_jumps_and_actor_split_zero_leakage(
    tmp_path: Path,
) -> None:
    csv_root = tmp_path / "bones_csv"
    # 120 Hz clips (48 frames -> stride 4 -> 12 frames @ 30 Hz -> 19 frames @ 50 Hz)
    clip_specs = [
        ("210101/walk_001__A001.csv", 0.0),         # train actor A001
        ("210101/walk_001__A001_M.csv", 0.3),       # train actor A001 mirror
        ("210102/jump_001__A021.csv", 0.7),         # val actor A021
        ("210103/dance_001__A020.csv", 1.1),        # test actor A020
        ("220721/confusion_003__A036.csv", 1.5),    # known >pi jump drop!
    ]
    for rel, phase in clip_specs:
        rp, rq, jp = _synthetic_trajectory(G1, 48, phase=phase, fps=120.0)
        _write_csv_trajectory(csv_root / rel, rp, rq, jp, quat_order="xyzw")

    store_dir = tmp_path / "bones_store"
    mmap_dir = tmp_path / "bones_mmap"
    assert (
        cli_prepare_data.main(
            [
                "build",
                "--csv-root",
                str(csv_root),
                "--output",
                str(store_dir),
                "--mmap",
                str(mmap_dir),
            ]
        )
        == 0
    )

    manifest = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    ids = [c["id"] for c in manifest["clips"]]
    assert "confusion_003__A036" not in ids
    assert set(ids) == {"walk_001__A001", "walk_001__A001_M", "jump_001__A021", "dance_001__A020"}

    receipt = tmp_path / "verify.json"
    assert (
        cli_prepare_data.main(
            [
                "verify",
                "--manifest",
                str(store_dir / "manifest.json"),
                "--mmap",
                str(mmap_dir),
                "--robot",
                "g1",
                "--receipt",
                str(receipt),
            ]
        )
        == 0
    )
    assert json.loads(receipt.read_text())["mmap_bitwise_equal_to_store"] is True

    # Filter into train & test splits via bundled 517-actor manifest.
    train_split_dir = tmp_path / "split_train"
    test_split_dir = tmp_path / "split_test"
    assert (
        cli_prepare_data.main(
            [
                "split",
                "--manifest",
                str(store_dir / "manifest.json"),
                "--split",
                "train",
                "--output",
                str(train_split_dir),
            ]
        )
        == 0
    )
    assert (
        cli_prepare_data.main(
            [
                "split",
                "--manifest",
                str(store_dir / "manifest.json"),
                "--split",
                "test",
                "--output",
                str(test_split_dir),
            ]
        )
        == 0
    )
    tr_ids = {c["id"] for c in json.loads((train_split_dir / "manifest.json").read_text())["clips"]}
    te_ids = {c["id"] for c in json.loads((test_split_dir / "manifest.json").read_text())["clips"]}
    assert tr_ids == {"walk_001__A001", "walk_001__A001_M"}
    assert te_ids == {"dance_001__A020"}
    assert not (tr_ids & te_ids)


# ---------------------------------------------------------------------------
# 2. from-joints (G1 & T800) -> mmap -> verify -> core-index -> train --validate-only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "robot_arg,spec,preset,wrong_robot",
    [
        ("g1", G1, "configs/g1_default.yaml", "t800"),
        ("t800", T800, "configs/t800_default.yaml", "g1"),
    ],
)
def test_from_joints_mmap_verify_core_index_to_fail_closed_train_validate_only(
    tmp_path: Path,
    robot_arg: str,
    spec: RobotSpec,
    preset: str,
    wrong_robot: str,
) -> None:
    in_dir = tmp_path / f"raw_{robot_arg}"
    in_dir.mkdir()
    for i in range(6):
        rp, rq, jp = _synthetic_trajectory(spec, 40 + 4 * i, phase=0.5 * i, fps=50.0)
        if i % 2 == 0:
            np.savez(
                in_dir / f"clip_{i:02d}.npz",
                fps=np.int32(50),
                root_pos=rp.astype(np.float32),
                root_quat=rq.astype(np.float32),
                joint_pos=jp.astype(np.float32),
            )
        else:
            _write_csv_trajectory(in_dir / f"clip_{i:02d}.csv", rp, rq, jp, quat_order="xyzw")

    store_dir = tmp_path / f"store_{robot_arg}"
    mmap_dir = tmp_path / f"mmap_{robot_arg}"
    assert (
        cli_prepare_data.main(
            [
                "from-joints",
                "--robot",
                robot_arg,
                "--input",
                str(in_dir),
                "--fps",
                "50",
                "--output",
                str(store_dir),
            ]
        )
        == 0
    )
    manifest_path = store_dir / "manifest.json"
    assert (
        cli_prepare_data.main(
            [
                "mmap",
                "--manifest",
                str(manifest_path),
                "--output",
                str(mmap_dir),
                "--robot",
                robot_arg,
            ]
        )
        == 0
    )
    # Wrong --robot must fail closed on verify.
    with pytest.raises(ValueError, match="robot mismatch"):
        cli_prepare_data.main(
            [
                "verify",
                "--manifest",
                str(manifest_path),
                "--mmap",
                str(mmap_dir),
                "--robot",
                wrong_robot,
                "--receipt",
                str(tmp_path / f"bad_receipt_{robot_arg}.json"),
            ]
        )

    receipt_path = tmp_path / f"receipt_{robot_arg}.json"
    assert (
        cli_prepare_data.main(
            [
                "verify",
                "--manifest",
                str(manifest_path),
                "--mmap",
                str(mmap_dir),
                "--robot",
                robot_arg,
                "--receipt",
                str(receipt_path),
            ]
        )
        == 0
    )

    # Build deterministic core_index.json with a 1-clip blacklist exclusion.
    bl_path = tmp_path / f"bl_{robot_arg}.json"
    bl_path.write_text(json.dumps({"excluded_clips": [0], "clip_ids": ["clip_00"]}), encoding="utf-8")

    core_a = tmp_path / f"core_a_{robot_arg}.json"
    core_b = tmp_path / f"core_b_{robot_arg}.json"
    for out_core in (core_a, core_b):
        assert (
            cli_prepare_data.main(
                [
                    "core-index",
                    "--manifest",
                    str(manifest_path),
                    "--mmap",
                    str(mmap_dir),
                    "--blacklist",
                    str(bl_path),
                    "--num-prototypes",
                    "3",
                    "--seed",
                    "42",
                    "--output",
                    str(out_core),
                ]
            )
            == 0
        )
    assert core_a.read_bytes() == core_b.read_bytes()

    core_doc = json.loads(core_a.read_text(encoding="utf-8"))
    core_sha = _sha256_file(core_a)
    assert core_doc["manifest_sha256"] == _sha256_file(manifest_path)
    assert core_doc["eligible"] == list(range(6))
    assert len(core_doc["core"]) == 3
    assert 0 not in core_doc["core"]  # Blacklisted clip excluded from prototypes!

    # Corpus-bound order verification passes fail-closed.
    m_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = validate_core_index_file(
        core_a,
        expected_sha256=core_sha,
        expected_num_clips=6,
        expected_clip_ids=[c["source_clip_id"] for c in m_doc["clips"]],
        expected_clip_names=[c["id"] for c in m_doc["clips"]],
        expected_manifest_sha256=_sha256_file(manifest_path),
        require_order_binding=True,
    )
    assert meta["core_count"] == 3

    # Real PrototypeCriticalSampling works directly on the loaded store tensor!
    ref, ends = load_store_tensor(mmap_dir, manifest_path, spec=spec, device="cpu")
    sampler = PrototypeCriticalSampling(
        ref,
        ends,
        core_a,
        num_envs=8,
        core_sha256=core_sha,
        schedule_mode="hard_tail",
        excluded_clips={0},
        device="cpu",
    )
    sampled_clips, sampled_frames = sampler.sample(16)
    assert sampled_clips.shape == (16,)
    assert sampled_frames.shape == (16,)
    assert (sampled_clips != 0).all()

    # Omitting --clip-blacklist when core_index.json carries blacklist_sha256 MUST fail closed!
    rc_missing_bl = cli_train.main(
        [
            "--config",
            preset,
            "--motion-manifest",
            str(manifest_path),
            "--mmap-sidecar",
            str(mmap_dir),
            "--core-index",
            str(core_a),
            "--source-core-sha256",
            core_sha,
            "--expected-active-clips",
            "0",
            "--output-dir",
            str(tmp_path / f"run_missing_bl_{robot_arg}"),
            "--validate-only",
        ]
    )
    assert rc_missing_bl == 2

    # Fail-closed flashmimic-train --validate-only WITHOUT --allow-uniform-fallback
    # when matching --clip-blacklist + --clip-blacklist-sha256 is bound!
    out_run = tmp_path / f"run_{robot_arg}"
    rc = cli_train.main(
        [
            "--config",
            preset,
            "--motion-manifest",
            str(manifest_path),
            "--mmap-sidecar",
            str(mmap_dir),
            "--core-index",
            str(core_a),
            "--source-core-sha256",
            core_sha,
            "--clip-blacklist",
            str(bl_path),
            "--clip-blacklist-sha256",
            _sha256_file(bl_path),
            "--expected-active-clips",
            "0",
            "--output-dir",
            str(out_run),
            "--validate-only",
        ]
    )
    assert rc == 0
    resolved_manifest = json.loads((out_run / "resolved_manifest.json").read_text(encoding="utf-8"))
    assert resolved_manifest["core_index_status"] == "verified"
    assert resolved_manifest["effective_sampler"] == "PrototypeCriticalSampling"
    assert resolved_manifest["robot"] == spec.name


def test_core_index_without_mmap_matches_with_mmap(tmp_path: Path) -> None:
    in_dir = tmp_path / "raw"
    in_dir.mkdir()
    for i in range(4):
        rp, rq, jp = _synthetic_trajectory(G1, 35 + 3 * i, phase=0.4 * i, fps=50.0)
        np.savez(in_dir / f"m_{i}.npz", fps=np.int32(50), root_pos=rp, root_quat=rq, joint_pos=jp)

    store_dir = tmp_path / "store"
    mmap_dir = tmp_path / "mmap"
    assert (
        cli_prepare_data.main(
            [
                "from-joints",
                "--robot",
                "g1",
                "--input",
                str(in_dir),
                "--output",
                str(store_dir),
                "--mmap",
                str(mmap_dir),
            ]
        )
        == 0
    )
    out_npz = tmp_path / "core_npz.json"
    out_mm = tmp_path / "core_mm.json"
    build_core_index(store_dir / "manifest.json", out_npz, mmap_dir=None, num_prototypes=2, seed=42)
    build_core_index(store_dir / "manifest.json", out_mm, mmap_dir=mmap_dir, num_prototypes=2, seed=42)
    assert out_npz.read_bytes() == out_mm.read_bytes()


# ---------------------------------------------------------------------------
# 3. LAFAN1 upstream converter -> verify -> export_motion_pack -> sim2sim smoke
# ---------------------------------------------------------------------------


def test_lafan1_converter_to_export_motion_pack_and_sim2sim_smoke(tmp_path: Path) -> None:
    csv_dir = tmp_path / "lafan1_csv"
    # 610 frames @ 30 Hz -> ceil((610 - 1) * 5 / 3) = 1015 frames @ 50 Hz -> 2 x 500-frame windows!
    rp, rq, jp = _synthetic_trajectory(G1, 610, phase=0.2, fps=30.0)
    _write_csv_trajectory(csv_dir / "walk1_subject5.csv", rp, rq, jp, quat_order="xyzw")

    lafan_out = tmp_path / "lafan_out"
    assert (
        cli_prepare_data.main(
            [
                "lafan1",
                "--input-dir",
                str(csv_dir),
                "--output",
                str(lafan_out),
                "--mode",
                "both",
                "--mmap",
            ]
        )
        == 0
    )

    full_manifest_p = lafan_out / "full40/manifest.json"
    win_manifest_p = lafan_out / "windows862/manifest.json"
    full_m = json.loads(full_manifest_p.read_text(encoding="utf-8"))
    win_m = json.loads(win_manifest_p.read_text(encoding="utf-8"))
    assert len(full_m["clips"]) == 1
    assert full_m["clips"][0]["id"] == "walk1_subject5"
    assert full_m["clips"][0]["num_frames"] == 1015
    assert [c["id"] for c in win_m["clips"]] == ["walk1_subject5_seg00", "walk1_subject5_seg01"]
    assert all(c["num_frames"] == 500 for c in win_m["clips"])

    # Window fields (including endpoint derivatives!) must match full-clip slices bit-for-bit.
    with (
        np.load(lafan_out / "full40/clips/000000.npz", allow_pickle=False) as full_z,
        np.load(lafan_out / "windows862/clips/000000.npz", allow_pickle=False) as w0_z,
        np.load(lafan_out / "windows862/clips/000001.npz", allow_pickle=False) as w1_z,
    ):
        for key in ("root_pos", "body_lin_vel_w", "body_ang_vel_w", "joint_vel"):
            np.testing.assert_array_equal(w0_z[key], full_z[key][0:500])
            np.testing.assert_array_equal(w1_z[key], full_z[key][500:1000])

    # Verify windows-862 store + mmap bitwise equality.
    assert (
        cli_prepare_data.main(
            [
                "verify",
                "--manifest",
                str(win_manifest_p),
                "--mmap",
                str(lafan_out / "windows862/mmap"),
                "--robot",
                "g1",
                "--receipt",
                str(tmp_path / "lafan_verify.json"),
            ]
        )
        == 0
    )

    # Export 50 Hz FBM1 .bin + .npz via deploy/export_motion_pack.py with canonical 1.0 s offsets!
    pack_dir = tmp_path / "motion_pack"
    res_exp = subprocess.run(
        [
            sys.executable,
            "-B",
            str(DEPLOY_DIR / "export_motion_pack.py"),
            "--source-manifest",
            str(win_manifest_p),
            "--run-config",
            str(REPO_ROOT / "configs/g1_default.yaml"),
            "--clip-ids",
            "walk1_subject5_seg00",
            "--output-dir",
            str(pack_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_exp.returncode == 0, res_exp.stderr
    pack_manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    assert pack_manifest["future_frame_offsets"] == [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]
    assert (pack_dir / "walk1_subject5_seg00.bin").is_file()
    assert (pack_dir / "walk1_subject5_seg00.npz").is_file()

    # Zero-trust native CPU MuJoCo Sim2Sim smoke in a clean subprocess (zero torch imports!).
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    if str(DEPLOY_DIR) not in sys.path:
        sys.path.insert(0, str(DEPLOY_DIR))
    from flashmimic_contract import (
        POLICY_TO_JOINT_ARR,
        SONIC_ACTION_SCALE_POLICY,
        SONIC_DEFAULT_JOINT_POS_SDK,
        SONIC_JOINT_LIMIT_HIGH_SDK,
        SONIC_JOINT_LIMIT_LOW_SDK,
        SONIC_JOINT_ORDER,
        SONIC_KD_SDK,
        SONIC_KP_SDK,
        SONIC_TORQUE_LIMIT_SDK,
    )

    policy_dir = tmp_path / "policy_bundle"
    (policy_dir / "exported").mkdir(parents=True)
    (policy_dir / "params").mkdir(parents=True)

    obs = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 1749])
    act = helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])
    zero_w = helper.make_tensor("zero_w", TensorProto.FLOAT, [1749, 29], [0.0] * (1749 * 29))
    node = helper.make_node("MatMul", ["obs", "zero_w"], ["actions"])
    graph = helper.make_graph([node], "zero_policy", [obs], [act], initializer=[zero_w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    for k, v in (
        ("control_dt", "0.02"),
        ("future_frame_offsets", json.dumps([1, 2, 3, 5, 8, 12, 18, 26, 37, 50])),
    ):
        prop = model.metadata_props.add()
        prop.key = k
        prop.value = v
    onnx.save(model, str(policy_dir / "exported/policy.onnx"))

    deploy_doc = {
        "step_dt": 0.02,
        "joint_ids_map": list(range(29)),
        "default_joint_pos": [float(v) for v in SONIC_DEFAULT_JOINT_POS_SDK],
        "stiffness": [float(v) for v in SONIC_KP_SDK],
        "damping": [float(v) for v in SONIC_KD_SDK],
        "actions": {
            "JointPositionAction": {
                "scale": [float(v) for v in SONIC_ACTION_SCALE_POLICY],
            }
        },
        "flashmimic_decoder": {
            "actor_obs_dim": 1749,
            "normalized_action_mode": "reference_residual",
            "normalized_action_gain": 2.25,
            "normalized_action_gain_max": 4.5,
            "action_clip_value": 20.0,
            "reference_velocity_feedforward": 0.0637,
            "policy_to_joint": [int(v) for v in POLICY_TO_JOINT_ARR],
            "future_frame_offsets": [1, 2, 3, 5, 8, 12, 18, 26, 37, 50],
            "safety": {
                "clamp_joint_pos_limits": True,
                "enable_orientation_guard": False,
                "bad_orientation_limit_rad": 0.0,
            },
        },
    }
    (policy_dir / "params/deploy.yaml").write_text(yaml.safe_dump(deploy_doc), encoding="utf-8")

    # Mesh-free G1 XML with matching actuators so zero-trust sim2sim runs without external STLs.
    body_names = [
        "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
        "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
        "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
        "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
        "waist_yaw_link", "waist_roll_link", "torso_link",
        "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
        "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
        "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
        "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
    ]
    bodies_xml = []
    actuators_xml = []
    for idx, (jname, bname) in enumerate(zip(SONIC_JOINT_ORDER, body_names, strict=True)):
        lo, hi = float(SONIC_JOINT_LIMIT_LOW_SDK[idx]), float(SONIC_JOINT_LIMIT_HIGH_SDK[idx])
        kp, kd, tau = float(SONIC_KP_SDK[idx]), float(SONIC_KD_SDK[idx]), float(SONIC_TORQUE_LIMIT_SDK[idx])
        bodies_xml.append(
            f'      <body name="{bname}" pos="0 0 0">'
            f'<inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>'
            f'<joint name="{jname}" axis="0 1 0" armature="0.025" range="{lo} {hi}" limited="true"/>'
            f'<geom type="sphere" size="0.03" contype="0" conaffinity="0"/>'
            f"</body>"
        )
        actuators_xml.append(
            f'    <position name="{jname}" joint="{jname}" kp="{kp}" kv="{kd}" '
            f'forcerange="{-tau} {tau}" forcelimited="true"/>'
        )
    scene_xml = tmp_path / "g1_smoke_scene.xml"
    scene_xml.write_text(
        f"""<mujoco model="g1_smoke">
  <option timestep="0.005" integrator="implicitfast" gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <body name="pelvis" pos="0 0 0.793">
      <inertial pos="0 0 0" mass="4.34" diaginertia="0.05 0.05 0.05"/>
      <freejoint name="root"/>
      <geom name="head_collision" type="sphere" pos="0 0 0.5" size="0.08" contype="0" conaffinity="0"/>
{chr(10).join(bodies_xml)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(actuators_xml)}
  </actuator>
</mujoco>
""",
        encoding="utf-8",
    )

    sim_script = f"""
import sys
from pathlib import Path
import mujoco
sys.path.insert(0, {str(DEPLOY_DIR)!r})
import sim2sim_mujoco as sm

sm.assert_zero_trust_imports()
dec, def_sdk, kp_sdk, kd_sdk = sm._load_decoder_from_deploy_yaml(Path({str(policy_dir / 'params/deploy.yaml')!r}))
sess = sm._create_ort_session(Path({str(policy_dir / 'exported/policy.onnx')!r}))
model = mujoco.MjModel.from_xml_path({str(scene_xml)!r})
res = sm.run_single_clip_sim2sim(
    model, sess, dec, def_sdk, kp_sdk, kd_sdk,
    bin_path=Path({str(pack_dir / 'walk1_subject5_seg00.bin')!r}),
    npz_path=Path({str(pack_dir / 'walk1_subject5_seg00.npz')!r}),
    telemetry_csv_path=Path({str(tmp_path / 'telem.csv')!r}),
    label="walk1_subject5_seg00",
)
assert res["completed_steps"] > 0, res
assert res["safety_fault"] is False, res
print("SIM2SIM_SMOKE_OK", res["completed_steps"])
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    res_sim = subprocess.run(
        [sys.executable, "-B", "-c", sim_script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res_sim.returncode == 0, res_sim.stderr + res_sim.stdout
    assert "SIM2SIM_SMOKE_OK" in res_sim.stdout


# ---------------------------------------------------------------------------
# 4. EngineAI T800 EMR retargeting (mocking EMR 0.2.7–0.2.9 AND strict EMR 0.2.10+)
# ---------------------------------------------------------------------------

EXPECTED_T800_OFFSETS: dict[str, tuple[float, float, float]] = {
    "LINK_ELBOW_PITCH_L": (0.0, -0.002777, -0.000199),
    "LINK_ELBOW_YAW_L": (0.029436, 0.009493, -0.132437),
    "LINK_ELBOW_PITCH_R": (0.0, 0.002777, -0.000199),
    "LINK_ELBOW_YAW_R": (0.029436, -0.009493, -0.132437),
}


def _make_mock_emr_config_cls(*, strict_v0210: bool) -> type:
    @dataclasses.dataclass(frozen=True)
    class MockFrameSpec:
        robot: str
        human: str
        pos_weight: float
        rot_weight: float
        position: str = "upper"
        rot_offset_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        human_rot: str | None = None
        local_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @dataclasses.dataclass(frozen=True)
    class MockLocomotionConfig:
        name: str
        frames: tuple[MockFrameSpec, ...]
        path: str | None = None

        @classmethod
        def from_dict(cls, data: dict[str, Any], path: str | None = None) -> MockLocomotionConfig:
            if strict_v0210:
                # Mirror Beat-in-our-hearts/EMR v0.2.10+: reject non-zero frames[].local_offset
                # and unknown custom keys inside self_collision.
                sc = data.get("self_collision", {})
                if isinstance(sc, dict) and "pair_margin_overrides" in sc:
                    raise ValueError("Unknown self_collision key: pair_margin_overrides")
                for f in data["frames"]:
                    lo = f.get("local_offset")
                    if lo is not None and any(abs(float(v)) > 0.0 for v in lo):
                        raise ValueError(
                            f"EMR v0.2.10+: non-zero frames[].local_offset unsupported on {f['robot']}"
                        )
            # Both legacy 0.2.7–0.2.9 and strict 0.2.10+ return zero local_offset from upstream.
            frames = tuple(
                MockFrameSpec(
                    f["robot"],
                    f["human"],
                    float(f["pos_weight"]),
                    float(f["rot_weight"]),
                    f.get("position", "upper"),
                    tuple(float(x) for x in f.get("rot_offset_wxyz", (1.0, 0.0, 0.0, 0.0))),
                    f.get("human_rot"),
                )
                for f in data["frames"]
            )
            return cls(data.get("name", "mock"), frames, path)

    return MockLocomotionConfig


@pytest.mark.parametrize("strict_v0210", [False, True], ids=["emr_0.2.7_silent_drop", "emr_0.2.10_strict_raise"])
def test_t800_emr_config_compat_across_legacy_and_v0210_upstream(strict_v0210: bool) -> None:
    cfg_path = default_t800_emr_config_path()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    MockCfg = _make_mock_emr_config_cls(strict_v0210=strict_v0210)

    # Confirm unpatched upstream behavior first.
    if strict_v0210:
        with pytest.raises(ValueError, match="pair_margin_overrides|local_offset"):
            MockCfg.from_dict(raw, path=str(cfg_path))
    else:
        buggy = MockCfg.from_dict(raw, path=str(cfg_path))
        for f in buggy.frames:
            if f.robot in T800_REQUIRED_LOCAL_OFFSET_LINKS:
                assert f.local_offset == (0.0, 0.0, 0.0)

    # Patch twice (idempotent) and load via load_t800_emr_config.
    patch_locomotion_config_from_dict(MockCfg)
    patch_locomotion_config_from_dict(MockCfg)
    cfg, overrides = load_t800_emr_config(cfg_path, config_cls=MockCfg)

    by_robot = {f.robot: f.local_offset for f in cfg.frames}
    for link, expected in EXPECTED_T800_OFFSETS.items():
        assert by_robot[link] == pytest.approx(expected, abs=1e-12)
    for f in cfg.frames:
        if f.robot not in EXPECTED_T800_OFFSETS:
            assert f.local_offset == (0.0, 0.0, 0.0)
    assert overrides["forearm_torso_margin"] == pytest.approx(0.022)
    assert overrides["elbow_torso_margin"] == pytest.approx(0.016)
    assert overrides["forearm_hip_margin"] == pytest.approx(0.018)
    assert overrides["elbow_hip_margin"] == pytest.approx(0.012)
    assert raw["self_collision"]["max_rows"] == 32

    # Malformed local_offset must fail closed even after patching.
    for bad in ([math.nan, 0.0, 0.0], [0.0, math.inf], [True, 0.0, 0.0]):
        mut = copy.deepcopy(raw)
        mut["frames"][9]["local_offset"] = bad
        with pytest.raises(ValueError, match="local_offset"):
            MockCfg.from_dict(mut)


@pytest.mark.parametrize(
    "bad_val",
    [
        [float("nan"), 0.0, 0.0],
        [0.0, float("inf"), 0.0],
        [0.1, 0.2],
        [0.1, 0.2, 0.3, 0.4],
        [True, 0.0, 0.0],
        "0.1,0.2,0.3",
    ],
)
def test_parse_local_offset_rejects_invalid(bad_val: Any) -> None:
    with pytest.raises(ValueError, match="local_offset"):
        parse_local_offset({"robot": "LINK_ELBOW_YAW_L", "local_offset": bad_val})


def test_t800_arm_rotations_glitch_free_and_smpl_sanitizer() -> None:
    # Build 20-frame arm trajectory with a 180-deg axial shoulder glitch at frame 10 (straight arm).
    t_len = 20
    pos = np.zeros((t_len, 22, 3), dtype=np.float64)
    pos[:, 0] = [0.0, 0.0, 0.9]      # pelvis
    pos[:, 9] = [0.0, 0.0, 1.3]      # spine3
    pos[:, 16] = [0.0, 0.2, 1.35]    # left_shoulder
    pos[:, 17] = [0.0, -0.2, 1.35]   # right_shoulder
    pos[:, 18] = [0.0, 0.5, 1.35]    # left_elbow
    for t in range(t_len):
        bend = 0.25 if t < 6 or t > 14 else 0.01  # straight in the middle
        pos[t, 20] = [bend, 0.8, 1.35]  # left_wrist

    rots = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 22, 3, 3)).copy()
    # Inject 180-deg axial spin glitch around Y on left_shoulder at frame 10.
    rots[10, 16] = np.diag([-1.0, 1.0, -1.0])
    ru, rf = bone_arm_rotations_glitch_free(rots, pos, chain=(16, 18, 20))
    assert ru.shape == (t_len, 3, 3) and rf.shape == (t_len, 3, 3)
    # Frame 10 must stay smooth relative to frame 9 (glitch rejected!).
    rel_tr = np.trace(ru[9].T @ ru[10])
    ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (rel_tr - 1.0)))))
    assert ang_deg < 10.0

    # SMPL sanitizer repairs a 1-frame 120-deg elbow spike (Pass 1 impulse despiker)
    # AND a 3-frame sustained 100-deg spine1 glitch (Pass 2 anatomical spine sanitizer).
    local = np.broadcast_to(np.eye(3, dtype=np.float64), (12, 22, 3, 3)).copy()
    ang_spike = math.radians(120.0)
    local[8, 18] = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(ang_spike), -math.sin(ang_spike)], [0.0, math.sin(ang_spike), math.cos(ang_spike)]]
    )
    ang_spine = math.radians(100.0)
    spine_bad = np.array(
        [[math.cos(ang_spine), -math.sin(ang_spine), 0.0], [math.sin(ang_spine), math.cos(ang_spine), 0.0], [0.0, 0.0, 1.0]]
    )
    for t_bad in (2, 3, 4):
        local[t_bad, 3] = spine_bad
    cleaned, repaired_mask, stats = sanitize_smpl_local_rotations(local)
    assert stats["impulse_repairs"] == 1
    assert stats["spine_repairs"] == 3
    # Impulse spikes trigger FK position repair; sustained spine repairs only clean orientation.
    assert bool(repaired_mask[8]) is True
    assert all(not bool(repaired_mask[t_bad]) for t_bad in (2, 3, 4))
    assert np.allclose(cleaned[8, 18], np.eye(3), atol=1e-6)
    for t_bad in (2, 3, 4):
        assert np.allclose(cleaned[t_bad, 3], np.eye(3), atol=1e-6)


def test_retarget_t800_cli_lazy_import_error_when_emr_uninstalled(tmp_path: Path) -> None:
    if "emr" in sys.modules:
        pytest.skip("emr is installed in this environment")
    dummy_m = tmp_path / "manifest.json"
    dummy_m.write_text("{}", encoding="utf-8")
    with pytest.raises(ImportError, match="Beat-in-our-hearts/EMR"):
        cli_prepare_data.main(
            [
                "retarget-t800",
                "--manifest",
                str(dummy_m),
                "--output",
                str(tmp_path / "out_t800"),
            ]
        )


# ---------------------------------------------------------------------------
# 5. Synthetic terrain-demo -> TerrainPack.load -> g1_terrain.yaml --validate-only
# ---------------------------------------------------------------------------


def test_terrain_demo_load_height_scan_and_train_validate_only(tmp_path: Path) -> None:
    pack_a = tmp_path / "demo_a.npz"
    pack_b = tmp_path / "demo_b.npz"
    for p in (pack_a, pack_b):
        assert (
            cli_prepare_data.main(
                [
                    "terrain-demo",
                    "--output",
                    str(p),
                    "--num-scenes",
                    "16",
                    "--seed",
                    "42",
                ]
            )
            == 0
        )

    # Exact deterministic output across runs.
    assert _sha256_file(pack_a) == _sha256_file(pack_b)

    table = AnalyticalTerrainTable.load(pack_a)
    assert table.num_clips == 16
    assert table.num_slots == 12

    tp = TerrainPack.load(pack_a, device="cpu")
    assert tp.table_pos.shape == (16, 12, 3)
    assert tp.table_quat.shape == (16, 12, 4)
    assert tp.table_half.shape == (16, 12, 3)
    assert tp.table_active.shape == (16, 12)
    assert (tp.table_active.sum(dim=1) >= 1.0).all()

    # Run analytical 11x11 height scan on CPU across all 16 scenes.
    grid_xy = torch.as_tensor(make_height_scan_grid(), dtype=torch.float32)
    anchor_pos = torch.tensor([[1.0, 0.0, 0.80]], dtype=torch.float32).expand(16, 3).contiguous()
    anchor_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).expand(16, 4).contiguous()
    hscan = compute_height_scan_torch(
        anchor_pos,
        anchor_quat,
        grid_xy,
        tp.table_pos,
        tp.table_rot,
        tp.table_half,
        tp.table_active,
        use_triton=False,
    )
    assert hscan.shape == (16, 121)
    assert torch.isfinite(hscan).all()

    # Validate configs/g1_terrain.yaml --terrain-pack <path.npz> --validate-only!
    run_out = tmp_path / "terrain_val"
    rc = cli_train.main(
        [
            "--config",
            "configs/g1_terrain.yaml",
            "--terrain-pack",
            str(pack_a),
            "--allow-uniform-fallback",
            "--output-dir",
            str(run_out),
            "--validate-only",
        ]
    )
    assert rc == 0

    # Corrupt terrain pack must fail closed with exit code 2.
    bad_pack = tmp_path / "bad_terrain.npz"
    np.savez(bad_pack, clip_box_pos=np.zeros((2, 12, 3), dtype=np.float32))
    rc_bad = cli_train.main(
        [
            "--config",
            "configs/g1_terrain.yaml",
            "--terrain-pack",
            str(bad_pack),
            "--allow-uniform-fallback",
            "--output-dir",
            str(tmp_path / "terrain_val_bad"),
            "--validate-only",
        ]
    )
    assert rc_bad == 2


# ---------------------------------------------------------------------------
# 6. Regression suite for all P0-1..P0-3, P1-4..P1-7, P2-1..P2-6 invariants
# ---------------------------------------------------------------------------


def test_p0_1_bones_40_keyword_filter_canonical_stem_order_and_duplicate_smpl(tmp_path: Path) -> None:
    from flashmimic.data.motion_store import KNOWN_G1_JUMP_CLIP_IDS, OFFICIAL_BONES_FILTER_KEYWORDS

    assert len(OFFICIAL_BONES_FILTER_KEYWORDS) == 40
    csv_root = tmp_path / "raw_csv"
    # Deliberately place stems in reverse date directories to test case-sensitive stem sorting.
    (csv_root / "220901").mkdir(parents=True)
    (csv_root / "220101").mkdir(parents=True)

    rp, rq, jp = _synthetic_trajectory(G1, 121, phase=0.1, fps=120.0)
    _write_csv_trajectory(csv_root / "220901/Alpha__A001.csv", rp, rq, jp, quat_order="xyzw")
    _write_csv_trajectory(csv_root / "220101/z_walk__A002.csv", rp, rq, jp, quat_order="xyzw")
    _write_csv_trajectory(csv_root / "220101/alpha__A003.csv", rp, rq, jp, quat_order="xyzw")
    _write_csv_trajectory(csv_root / "220101/cartwheel_R_003__A154_M.csv", rp, rq, jp, quat_order="xyzw")
    _write_csv_trajectory(csv_root / "220101/sit_chair_001__A004.csv", rp, rq, jp, quat_order="xyzw")
    for jid in KNOWN_G1_JUMP_CLIP_IDS:
        _write_csv_trajectory(csv_root / "220101" / f"{jid}.csv", rp, rq, jp, quat_order="xyzw")

    out_g1 = tmp_path / "g1_store"
    assert cli_prepare_data.main(["build", "--csv-root", str(csv_root), "--output", str(out_g1)]) == 0
    m = json.loads((out_g1 / "manifest.json").read_text(encoding="utf-8"))
    # Strict ASCII case-sensitive stem order: 'Alpha__A001' < 'alpha__A003' < 'z_walk__A002'.
    assert [c["id"] for c in m["clips"]] == ["Alpha__A001", "alpha__A003", "z_walk__A002"]
    assert m["metadata"]["dropped_filtered"] == 2
    assert m["metadata"]["dropped_excluded_ids"] == 5
    # 121 @ 120 Hz -> stride 4 -> 31 @ 30 Hz -> 50 @ 50 Hz (exact official grid, 0 mod 5!).
    assert all(c["num_frames"] == 50 for c in m["clips"])

    # --for-t800 retains the 5 G1-only jump clips (still applying the 40-keyword filter).
    out_for_t800 = tmp_path / "for_t800_store"
    assert (
        cli_prepare_data.main(
            ["build", "--csv-root", str(csv_root), "--for-t800", "--output", str(out_for_t800)]
        )
        == 0
    )
    m_t800_src = json.loads((out_for_t800 / "manifest.json").read_text(encoding="utf-8"))
    assert len(m_t800_src["clips"]) == 8
    assert set(KNOWN_G1_JUMP_CLIP_IDS).issubset({c["id"] for c in m_t800_src["clips"]})

    # Duplicate SMPL stems must fail closed instead of silently overwriting.
    smpl_dup = tmp_path / "smpl_dup"
    (smpl_dup / "a").mkdir(parents=True)
    (smpl_dup / "b").mkdir(parents=True)
    import pickle

    payload = {
        "fps": 50,
        "pose_aa": np.zeros((50, 72), dtype=np.float32),
        "smpl_joints": np.zeros((50, 24, 3), dtype=np.float32),
        "transl": np.zeros((50, 3), dtype=np.float32),
    }
    for sub in ("a", "b"):
        with (smpl_dup / sub / "Alpha__A001.pkl").open("wb") as fh:
            pickle.dump(payload, fh)
    with pytest.raises(ValueError, match="Duplicate SMPL stem"):
        cli_prepare_data.main(
            [
                "build",
                "--csv-root",
                str(csv_root),
                "--smpl-root",
                str(smpl_dup),
                "--output",
                str(tmp_path / "dup_fail"),
            ]
        )


def test_p0_1_reordered_manifest_blacklist_attack_rejected_across_core_and_sampler(
    tmp_path: Path,
) -> None:
    """Negative test: same clip count + valid blacklist SHA + permuted manifest MUST fail closed."""
    from flashmimic.config import load_config
    from flashmimic.engine.motion import resolve_clip_blacklist
    from flashmimic.engine.runner import AssetSpec, _build_verified_sampler, validate_training_config

    in_dir = tmp_path / "raw"
    in_dir.mkdir()
    names = ["clip_a", "clip_b", "clip_c", "clip_d", "clip_e"]
    for idx, nm in enumerate(names):
        rp, rq, jp = _synthetic_trajectory(G1, 40 + 2 * idx, phase=0.3 * idx, fps=50.0)
        np.savez(in_dir / f"{nm}.npz", fps=np.int32(50), root_pos=rp, root_quat=rq, joint_pos=jp)

    store_dir = tmp_path / "store"
    mmap_dir = tmp_path / "mmap"
    assert (
        cli_prepare_data.main(
            [
                "from-joints",
                "--robot",
                "g1",
                "--input",
                str(in_dir),
                "--output",
                str(store_dir),
                "--mmap",
                str(mmap_dir),
            ]
        )
        == 0
    )
    bl_path = tmp_path / "pinned_bl.json"
    bl_path.write_text(
        json.dumps(
            {
                "total_clips": 5,
                "excluded_clips": [1, 3],
                "clip_ids": ["clip_b", "clip_d"],
            }
        ),
        encoding="utf-8",
    )
    bl_sha = _sha256_file(bl_path)

    # Canonical manifest passes both resolver and core-index.
    m_path = store_dir / "manifest.json"
    m_doc = json.loads(m_path.read_text(encoding="utf-8"))
    excl, got_sha = resolve_clip_blacklist(
        bl_path, expected_sha256=bl_sha, manifest_clip_names=[c["id"] for c in m_doc["clips"]]
    )
    assert excl == {1, 3} and got_sha == bl_sha

    # Permute manifest order while keeping identical clip count (5) and identical blacklist SHA!
    perm_doc = copy.deepcopy(m_doc)
    perm_doc["clips"] = list(reversed(perm_doc["clips"]))
    for i, c in enumerate(perm_doc["clips"]):
        c["source_clip_id"] = i
    perm_manifest = store_dir / "manifest_permuted.json"
    perm_manifest.write_text(json.dumps(perm_doc), encoding="utf-8")

    # 1) Direct resolver MUST fail closed.
    with pytest.raises(ValueError, match="positional/name binding mismatch"):
        resolve_clip_blacklist(
            bl_path,
            expected_sha256=bl_sha,
            manifest_clip_names=[c["id"] for c in perm_doc["clips"]],
        )

    # 2) core-index MUST fail closed on permuted manifest.
    with pytest.raises(ValueError, match="positional/name binding mismatch"):
        build_core_index(perm_manifest, tmp_path / "core_perm.json", blacklist_path=bl_path, num_prototypes=2)

    # 3) Runtime _build_verified_sampler MUST fail closed even with uniform fallback + valid SHA!
    cfg = load_config(
        "configs/g1_default.yaml",
        clip_blacklist=bl_path,
        clip_blacklist_sha256=bl_sha,
    )
    cfg["flashmimic"]["expected_active_clips"] = None
    resolved = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
    ref, ends = load_store_tensor(mmap_dir, m_path, spec=G1, device="cpu")
    assets = AssetSpec(
        motion_ref=ref,
        motion_ends=ends,
        motion_manifest_path=perm_manifest,
    )
    with pytest.raises(ValueError, match="positional/name binding mismatch"):
        _build_verified_sampler(resolved, ref, ends, assets, device="cpu")


def test_p0_2_paired_bones_build_stdlib_pickle_official_grid_and_velocities(tmp_path: Path) -> None:
    import pickle
    from flashmimic.data.kinematics import (
        gaussian_filter1d_nearest,
        official_resampled_frame_count,
    )

    # Exact official grid lengths (0, 2, 4 mod 5; matches Idle_Left_001__A017_M = 3825 @ 2296).
    assert official_resampled_frame_count(31, 30.0, 50.0) == 50
    assert official_resampled_frame_count(2296, 30.0, 50.0) == 3825
    assert official_resampled_frame_count(600, 30.0, 50.0) == 999
    assert official_resampled_frame_count(601, 30.0, 50.0) == 1000
    assert official_resampled_frame_count(301, 30.0, 50.0) == 500

    # Paired build succeeds with stdlib pickle (zero joblib / zero gear_sonic!).
    csv_root = tmp_path / "raw"
    smpl_root = tmp_path / "smpl"
    csv_root.mkdir()
    smpl_root.mkdir()
    rp, rq, jp = _synthetic_trajectory(G1, 121, phase=0.2, fps=120.0)
    _write_csv_trajectory(csv_root / "x__A001.csv", rp, rq, jp, quat_order="xyzw")

    # Also test real upstream BONES-SEED headered CSV format (cm + Euler xyz degrees + *_dof degrees).
    header = [
        "Frame",
        "root_translateX", "root_translateY", "root_translateZ",
        "root_rotateX", "root_rotateY", "root_rotateZ",
        *[f"{j}_dof" for j in G1.joints],
    ]
    with (csv_root / "y_headered__A002.csv").open("w", encoding="utf-8") as fh:
        fh.write(",".join(header) + "\n")
        for t in range(121):
            vals = [float(t), 100.0 * rp[t, 0], 100.0 * rp[t, 1], 100.0 * rp[t, 2], 0.0, 0.0, 15.0 * t / 120.0]
            vals.extend(np.rad2deg(jp[t]).tolist())
            fh.write(",".join(f"{v:.6f}" for v in vals) + "\n")

    smpl_50 = {
        "fps": 50,
        "pose_aa": np.zeros((50, 72), dtype=np.float32),
        "smpl_joints": np.zeros((50, 24, 3), dtype=np.float32),
        "transl": np.zeros((50, 3), dtype=np.float32),
    }
    with (smpl_root / "x__A001.pkl").open("wb") as fh:
        pickle.dump(smpl_50, fh)

    out_paired = tmp_path / "paired"
    assert (
        cli_prepare_data.main(
            [
                "build",
                "--csv-root",
                str(csv_root),
                "--smpl-root",
                str(smpl_root),
                "--output",
                str(out_paired),
            ]
        )
        == 0
    )
    m = json.loads((out_paired / "manifest.json").read_text(encoding="utf-8"))
    assert [c["id"] for c in m["clips"]] == ["x__A001", "y_headered__A002"]
    assert [c["has_smpl"] for c in m["clips"]] == [True, False]
    assert [c["num_frames"] for c in m["clips"]] == [50, 50]
    with np.load(out_paired / "clips/000000.npz", allow_pickle=False) as z:
        assert z["smpl_root_quat_w"].shape == (50, 4)
        np.testing.assert_allclose(np.linalg.norm(z["smpl_root_quat_w"], axis=-1), 1.0, atol=1e-5)
        # Verify official Gaussian sigma=2 velocity smoothing matches body_lin_vel_w.
        expected_lv = gaussian_filter1d_nearest(np.gradient(z["body_pos_w"].astype(np.float64), 0.02, axis=0), sigma=2.0)
        np.testing.assert_allclose(z["body_lin_vel_w"], expected_lv.astype(np.float32), atol=1e-4)

    # Frame-count mismatch (51-frame PKL vs 50-frame official grid) MUST fail closed.
    smpl_51 = {
        "fps": 50,
        "pose_aa": np.zeros((51, 72), dtype=np.float32),
        "smpl_joints": np.zeros((51, 24, 3), dtype=np.float32),
        "transl": np.zeros((51, 3), dtype=np.float32),
    }
    with (smpl_root / "x__A001.pkl").open("wb") as fh:
        pickle.dump(smpl_51, fh)
    with pytest.raises(ValueError, match="pose_aa"):
        cli_prepare_data.main(
            [
                "build",
                "--csv-root",
                str(csv_root),
                "--smpl-root",
                str(smpl_root),
                "--output",
                str(tmp_path / "paired_mismatch"),
            ]
        )


def test_p1_4_unified_exclusions_clean_split_zero_false_drops_core_bl_enforce_and_b2_subset(
    tmp_path: Path,
) -> None:
    from flashmimic.config import load_config
    from flashmimic.data.core_index import _load_blacklist_positions
    from flashmimic.engine.motion import load_clip_blacklist, resolve_clip_blacklist
    from flashmimic.engine.runner import (
        AssetSpec,
        _build_verified_sampler,
        _resolve_assets_motion,
        validate_training_config,
    )

    # 1. Strict packed-position vs source_clip_id agreement across core-index and training!
    fake_clips = [
        {"id": f"c{i}", "source_clip_id": sid}
        for i, sid in enumerate([11, 6, 1, 42])
    ]
    jsonl_p = tmp_path / "ex.jsonl"
    jsonl_p.write_text('{"clip_idx": 1}\n', encoding="utf-8")
    excl_core, _ = _load_blacklist_positions(jsonl_p, fake_clips)
    excl_train = load_clip_blacklist(jsonl_p, manifest_clip_names=[c["id"] for c in fake_clips], manifest_source_ids=[11, 6, 1, 42])
    assert excl_core == excl_train == {1}

    # 2. Clean actor train split (0 blacklisted names present) with full G1 blacklist -> 0 false exclusions!
    g1_bl = REPO_ROOT / "configs/data/g1_flat_blacklist.json"
    clean_subset = [{"id": f"clean_train_clip_{i:04d}__A001", "source_clip_id": i} for i in range(500)]
    excl_clean, _ = _load_blacklist_positions(g1_bl, clean_subset)
    assert excl_clean == set()

    # 3. 9-row store with blacklist_sha256 enforcement in _build_verified_sampler!
    in_dir = tmp_path / "raw9"
    in_dir.mkdir()
    for i in range(9):
        rp, rq, jp = _synthetic_trajectory(G1, 35 + i, phase=0.25 * i, fps=50.0)
        np.savez(in_dir / f"m_{i:02d}.npz", fps=np.int32(50), root_pos=rp, root_quat=rq, joint_pos=jp)
    store9 = tmp_path / "store9"
    mmap9 = tmp_path / "mmap9"
    assert cli_prepare_data.main(["from-joints", "--robot", "g1", "--input", str(in_dir), "--output", str(store9), "--mmap", str(mmap9)]) == 0
    m9_path = store9 / "manifest.json"
    bl9 = tmp_path / "bl9.json"
    bl9.write_text(json.dumps({"total_clips": 9, "excluded_clips": [0], "clip_ids": ["m_00"]}), encoding="utf-8")
    bl9_sha = _sha256_file(bl9)
    core9 = tmp_path / "core9.json"
    build_core_index(m9_path, core9, mmap_dir=mmap9, blacklist_path=bl9, num_prototypes=3, seed=42)
    core9_sha = _sha256_file(core9)

    # Omitting clip_blacklist_path MUST fail closed in _build_verified_sampler!
    cfg_no_bl = load_config("configs/g1_default.yaml", core_index=core9, source_core_sha256=core9_sha)
    cfg_no_bl["flashmimic"]["expected_active_clips"] = None
    with pytest.raises(ValueError, match="blacklist_sha256"):
        validate_training_config(cfg_no_bl, require_runnable=True)

    # Binding matching blacklist -> 8 active clips and 0 excluded draws across 2,000 samples!
    cfg_ok = load_config(
        "configs/g1_default.yaml",
        core_index=core9,
        source_core_sha256=core9_sha,
        clip_blacklist=bl9,
        clip_blacklist_sha256=bl9_sha,
    )
    cfg_ok["flashmimic"]["expected_active_clips"] = 8
    resolved_ok = validate_training_config(cfg_ok, require_runnable=True)
    ref9, ends9 = load_store_tensor(mmap9, m9_path, spec=G1, device="cpu")
    sampler, _ = _build_verified_sampler(
        resolved_ok, ref9, ends9, AssetSpec(motion_ref=ref9, motion_ends=ends9, motion_manifest_path=m9_path), device="cpu"
    )
    assert sampler.num_active_clips == 8
    sampler.set_schedule(1.0)  # Past warmup -> full active pool!
    drawn, _ = sampler.sample(2000)
    assert (drawn != 0).all()

    # 4. Binding full G1 blacklist with custom 9-row core MUST preserve expected_active_clips=129430 and fail!
    rc_9_vs_129k = cli_train.main(
        [
            "--config",
            "configs/g1_default.yaml",
            "--core-index",
            str(core9),
            "--source-core-sha256",
            core9_sha,
            "--clip-blacklist",
            "configs/data/g1_flat_blacklist.json",
            "--output-dir",
            str(tmp_path / "reject_9_vs_129k"),
            "--validate-only",
        ]
    )
    assert rc_9_vs_129k == 2

    # 5. B2 subsetting reconciliation: manifest containing a jump clip in dropped_jump_clips!
    bl_jump = tmp_path / "bl_jump.json"
    bl_jump.write_text(
        json.dumps(
            {
                "total_clips": 8,
                "excluded_clips": [1],
                "clip_ids": ["m_01"],
                "dropped_jump_clips": [{"source_clip_id": 8, "clip_id": "m_08"}],
            }
        ),
        encoding="utf-8",
    )
    bl_jump_sha = _sha256_file(bl_jump)
    core_b2 = tmp_path / "core_b2.json"
    build_core_index(m9_path, core_b2, mmap_dir=mmap9, blacklist_path=bl_jump, num_prototypes=3, seed=42)
    b2_doc = json.loads(core_b2.read_text(encoding="utf-8"))
    assert b2_doc["eligible"] == list(range(8))  # m_08 dropped from eligible!
    assert b2_doc["active_clips"] == 7

    cfg_b2 = load_config(
        "configs/g1_default.yaml",
        core_index=core_b2,
        source_core_sha256=_sha256_file(core_b2),
        clip_blacklist=bl_jump,
        clip_blacklist_sha256=bl_jump_sha,
    )
    cfg_b2["flashmimic"]["expected_active_clips"] = 7
    res_b2 = validate_training_config(cfg_b2, require_runnable=True)
    assets_b2 = AssetSpec(motion_store_dir=mmap9, motion_manifest_path=m9_path)
    ref_b2, ends_b2, cids_b2 = _resolve_assets_motion(res_b2, assets_b2, "cpu")
    assert len(ends_b2) == 8
    sampler_b2, _ = _build_verified_sampler(res_b2, ref_b2, ends_b2, assets_b2, corpus_clip_ids=cids_b2, device="cpu")
    assert sampler_b2.num_active_clips == 7
    # Also ensure resolve_clip_blacklist fails on wrong-SHA!
    with pytest.raises(ValueError, match="sha256 mismatch"):
        resolve_clip_blacklist(bl_jump, expected_sha256="0" * 64)


def test_p1_5_lafan1_40_canonical_lengths_sum_441120_and_862_windows_and_order_file(tmp_path: Path) -> None:
    from flashmimic.data.kinematics import official_resampled_frame_count
    from flashmimic.data.lafan1 import CANONICAL_LAFAN1_G1_CLIPS, convert_lafan1_csvs

    assert len(CANONICAL_LAFAN1_G1_CLIPS) == 40
    total_30 = sum(n30 for _, n30, _ in CANONICAL_LAFAN1_G1_CLIPS)
    total_50 = sum(official_resampled_frame_count(n30, 30.0, 50.0) for _, n30, _ in CANONICAL_LAFAN1_G1_CLIPS)
    assert total_30 == 264705
    assert total_50 == 441120
    win_ids: list[str] = []
    for stem, n30, exp_n50 in CANONICAL_LAFAN1_G1_CLIPS:
        got_n50 = official_resampled_frame_count(n30, 30.0, 50.0)
        assert got_n50 == exp_n50
        for k in range(got_n50 // 500):
            win_ids.append(f"{stem}_seg{k:02d}")
    assert len(win_ids) == 862
    assert win_ids[102] == "dance2_subject3_seg19"
    assert win_ids[240] == "fight1_subject2_seg01"
    assert win_ids[386] == "jumps1_subject2_seg03"
    assert win_ids[638] == "walk1_subject5_seg07"
    assert win_ids[674] == "walk2_subject1_seg17"

    # Boundary probes: 600 -> 999 (1 window), 601 -> 1000 (2 windows), 301 -> 500 (1 window) + order-file SHA check!
    csv_dir = tmp_path / "lf_probe"
    csv_dir.mkdir()
    for nm, n_src in (("b_clip", 601), ("a_clip", 301)):
        rp, rq, jp = _synthetic_trajectory(G1, n_src, phase=0.1, fps=30.0)
        _write_csv_trajectory(csv_dir / f"{nm}.csv", rp, rq, jp, quat_order="xyzw")

    order_f = tmp_path / "order.txt"
    order_f.write_text(
        f"{_sha256_file(csv_dir / 'b_clip.csv')}  b_clip.csv\n"
        f"{_sha256_file(csv_dir / 'a_clip.csv')}  a_clip.csv\n",
        encoding="utf-8",
    )
    res = convert_lafan1_csvs(csv_dir, tmp_path / "lf_out", mode="both", order_file=order_f)
    assert res["order_verified"] is True
    full_m = json.loads((tmp_path / "lf_out/full40/manifest.json").read_text(encoding="utf-8"))
    win_m = json.loads((tmp_path / "lf_out/windows862/manifest.json").read_text(encoding="utf-8"))
    # Preserves explicit order_file ordering (b_clip BEFORE a_clip)!
    assert [(c["id"], c["num_frames"]) for c in full_m["clips"]] == [("b_clip", 1000), ("a_clip", 500)]
    assert [c["id"] for c in win_m["clips"]] == ["b_clip_seg00", "b_clip_seg01", "a_clip_seg00"]

    # Tampered SHA in order_file MUST fail closed.
    bad_order = tmp_path / "bad_order.txt"
    bad_order.write_text(f"{'0' * 64}  b_clip.csv\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        convert_lafan1_csvs(csv_dir, tmp_path / "lf_bad", mode="full-40", order_file=bad_order)


def test_p0_3_p1_6_p1_7_t800_sharded_retarget_ordering_head_residual_source_sha_and_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test T800 (num_frames, id) ordering, isolated shards, source SHA, head residual, and merge-t800-shards."""
    import types
    import flashmimic.data.retarget_t800_emr as em

    # Verify T800 preset pins expected_active_clips=129300.
    t800_yaml = yaml.safe_load((REPO_ROOT / "configs/t800_default.yaml").read_text(encoding="utf-8"))
    assert t800_yaml["flashmimic"]["expected_active_clips"] == 129300

    # Build a 6-clip SMPL-paired source manifest with non-monotonic lengths.
    src_dir = tmp_path / "src_paired"
    (src_dir / "clips").mkdir(parents=True)
    specs_in = [
        ("z_long", 50),
        ("b_short", 30),
        ("a_short", 30),
        ("c_mid", 40),
        ("d_long", 50),
        ("a_mid", 40),
    ]
    from flashmimic.data.kinematics import compute_fk_motion_fields, load_kinematics_model
    from flashmimic.data.robot_motions import ROBOT_FIELD_SHAPES
    from flashmimic.data.motion_store import SMPL_SHAPES

    g1_model = load_kinematics_model(G1)
    src_clips = []
    for i, (cid, n_f) in enumerate(specs_in):
        rp, rq, jp = _synthetic_trajectory(G1, n_f, phase=0.1 * i, fps=50.0)
        smpl = {
            "smpl_pose": np.zeros((n_f, 72), dtype=np.float32),
            "smpl_joints": np.zeros((n_f, 24, 3), dtype=np.float32),
            "smpl_transl": np.zeros((n_f, 3), dtype=np.float32),
            "smpl_root_quat_w": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_f, 1)),
        }
        fields = compute_fk_motion_fields(G1, rp, rq, jp, fps=50.0, model=g1_model, smpl_fields=smpl)
        rel = f"clips/{i:06d}.npz"
        np.savez(src_dir / rel, fps=np.int32(50), **fields)
        src_clips.append(
            {
                "id": cid,
                "source_clip_id": i,
                "path": rel,
                "num_frames": n_f,
                "fps": 50,
                "sha256": _sha256_file(src_dir / rel),
                "has_smpl": True,
            }
        )
    all_fields = ROBOT_FIELD_SHAPES | SMPL_SHAPES
    src_manifest_p = src_dir / "manifest.json"
    src_manifest_p.write_text(
        json.dumps(
            {
                "schema": "unilab.sonic.motion",
                "version": 1,
                "fps": 50,
                "joint_order": list(G1.joints),
                "body_order": list(G1.bodies),
                "fields": [{"name": k, "dtype": "float32", "shape": ["num_frames", *t]} for k, t in all_fields.items()],
                "clips": src_clips,
            }
        ),
        encoding="utf-8",
    )

    # Mock minimal EMR runtime + deterministic solver with REVERSED joint names.
    head_bias = {"val": 0.0}
    reversed_joints = list(reversed(T800.joints))

    class FakeRetargeter:
        def __init__(self, robot, cfg_p, **kw):
            self.model = types.SimpleNamespace(joint_names=reversed_joints)

        def frames(self, hm):
            return {"n": hm.num_frames}

        def retarget_frames(self, frames_list, fps, **kw):
            qs = []
            for fr in frames_list:
                n = fr["n"]
                q = np.zeros((n, 7 + T800.dof), dtype=np.float64)
                q[:, 2] = 1.0
                q[:, 3] = 1.0
                # Put head_bias on the two head joints in reversed_joints order (indices 0 and 1 in reversed!).
                q[:, 7 + reversed_joints.index(T800.joints[-1])] = head_bias["val"]
                qs.append(q)
            return qs, {}

        def sanity(self, q):
            return {"nonfinite": False, "limit_violation_config": 0.0}

        def recover_clip(self, fr, fps):
            return None

    fake_solvers = types.SimpleNamespace(configure_jax_env=lambda: None, set_cpu_device_count=lambda n: None)
    fake_jax_setup = types.SimpleNamespace(trim_heap=lambda: None)
    fake_emr = types.ModuleType("emr")
    fake_emr.solvers = fake_solvers
    monkeypatch.setitem(sys.modules, "emr", fake_emr)
    monkeypatch.setitem(sys.modules, "emr.solvers", fake_solvers)
    monkeypatch.setitem(sys.modules, "emr.solvers.jax_setup", fake_jax_setup)
    monkeypatch.setattr(em, "get_t800_retargeter_class", lambda: FakeRetargeter)
    monkeypatch.setattr(
        em,
        "load_smpl_npz_to_human_motion",
        lambda path, sanitize=True: types.SimpleNamespace(num_frames=int(np.load(path)["root_pos"].shape[0])),
    )

    out_sharded = tmp_path / "t800_sharded"
    # Run shard 0/2 then shard 1/2 -> isolated under shards/shard_000_of_002 and shard_001_of_002!
    r0 = em.retarget_manifest_to_t800(src_manifest_p, out_sharded, shard="0/2", chunk_size=2)
    assert not (out_sharded / "motion-store/manifest.json").exists()
    assert r0["clips"] == 3
    # Attempting merge before shard 1/2 finishes MUST fail closed!
    with pytest.raises(ValueError, match="Incomplete T800 shards"):
        em.merge_t800_shards(out_sharded, source_manifest=src_manifest_p)

    r1 = em.retarget_manifest_to_t800(src_manifest_p, out_sharded, shard="1/2", chunk_size=2)
    assert r1["clips"] == 3

    # Merge via CLI -> publishes canonical (num_frames, id) manifest + mmap!
    assert (
        cli_prepare_data.main(
            [
                "merge-t800-shards",
                "--manifest",
                str(src_manifest_p),
                "--output",
                str(out_sharded),
                "--mmap",
            ]
        )
        == 0
    )
    merged_m = json.loads((out_sharded / "motion-store/manifest.json").read_text(encoding="utf-8"))
    expected_order = sorted(specs_in, key=lambda x: (x[1], x[0]))
    assert [(c["id"], c["num_frames"], c["source_clip_id"]) for c in merged_m["clips"]] == [
        (cid, nf, idx) for idx, (cid, nf) in enumerate(expected_order)
    ]
    assert (
        cli_prepare_data.main(
            [
                "verify",
                "--manifest",
                str(out_sharded / "motion-store/manifest.json"),
                "--mmap",
                str(out_sharded / "mmap"),
                "--robot",
                "t800",
                "--receipt",
                str(tmp_path / "t800_merged_verify.json"),
            ]
        )
        == 0
    )

    # P1-7: head residual > 1e-5 MUST fail closed!
    head_bias["val"] = 0.05
    with pytest.raises(RuntimeError, match="head_residual_rad"):
        em.retarget_manifest_to_t800(src_manifest_p, tmp_path / "t800_bad_head", shard="0/1")
    head_bias["val"] = 0.0

    # P1-7: tampered source clip SHA-256 in source manifest MUST fail closed!
    bad_src = json.loads(src_manifest_p.read_text(encoding="utf-8"))
    bad_src["clips"][0]["sha256"] = "0" * 64
    bad_m_p = src_dir / "bad_manifest.json"
    bad_m_p.write_text(json.dumps(bad_src), encoding="utf-8")
    with pytest.raises(ValueError, match="Source clip SHA-256 mismatch"):
        em.retarget_manifest_to_t800(bad_m_p, tmp_path / "t800_bad_sha", shard="0/1")


def test_p1_7_and_p2_all_six_defects_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover P1-7 (core-index array/NPZ tampering) and P2-1..P2-6 cleanly."""
    from flashmimic.data import retarget_t800_emr as em
    from flashmimic.engine.runner import _extract_manifest_clip_ids

    # Build a small 4-clip store + mmap.
    in_dir = tmp_path / "raw4"
    in_dir.mkdir()
    for i in range(4):
        rp, rq, jp = _synthetic_trajectory(G1, 40 + 2 * i, phase=0.2 * i, fps=50.0)
        np.savez(in_dir / f"c{i}.npz", fps=np.int32(50), root_pos=rp, root_quat=rq, joint_pos=jp)
    store4 = tmp_path / "store4"
    mmap4 = tmp_path / "mmap4"
    assert cli_prepare_data.main(["from-joints", "--robot", "g1", "--input", str(in_dir), "--output", str(store4), "--mmap", str(mmap4)]) == 0
    m4_path = store4 / "manifest.json"

    # P2-2: source_idx alias produces identical IDs in core-index and runner!
    alias_doc = json.loads(m4_path.read_text(encoding="utf-8"))
    for c, sid in zip(alias_doc["clips"], [11, 6, 1, 42], strict=True):
        c.pop("source_clip_id")
        c["source_idx"] = sid
    alias_m = store4 / "alias.json"
    alias_m.write_text(json.dumps(alias_doc), encoding="utf-8")
    alias_core = tmp_path / "alias_core.json"
    build_core_index(alias_m, alias_core, num_prototypes=2, seed=42)
    assert _extract_manifest_clip_ids(alias_m) == json.loads(alias_core.read_text(encoding="utf-8"))["eligible"] == [11, 6, 1, 42]

    # P1-7: tampering with mmap array bytes MUST fail core-index!
    arr = np.load(mmap4 / "arrays/joint_pos.npy", mmap_mode="r+")
    arr[:10] = 9999.0
    arr.flush()
    del arr
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_core_index(m4_path, tmp_path / "tampered_core.json", mmap_dir=mmap4, num_prototypes=2)

    # P1-7: tampering with NPZ clip bytes MUST fail core-index (without mmap)!
    clip0 = store4 / "clips/000000.npz"
    orig_bytes = clip0.read_bytes()
    clip0.write_bytes(orig_bytes + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_core_index(m4_path, tmp_path / "tampered_npz_core.json", mmap_dir=None, num_prototypes=2)
    clip0.write_bytes(orig_bytes)

    # P2-3: deleting clip_source_ids from metadata.json MUST fail verify identically to load_store_tensor!
    mmap4_clean = tmp_path / "mmap4_clean"
    assert cli_prepare_data.main(["mmap", "--manifest", str(m4_path), "--output", str(mmap4_clean)]) == 0
    meta_p = mmap4_clean / "metadata.json"
    md = json.loads(meta_p.read_text(encoding="utf-8"))
    del md["clip_source_ids"]
    meta_p.write_text(json.dumps(md), encoding="utf-8")
    with pytest.raises(ValueError, match="clip_source_ids"):
        cli_prepare_data.main(
            ["verify", "--manifest", str(m4_path), "--mmap", str(mmap4_clean), "--receipt", str(tmp_path / "r.json")]
        )

    # P2-1: cli/train.py resolves configs/data/... from an empty CWD AND rejects missing/bad-SHA blacklist at --validate-only!
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)
    out_empty = tmp_path / "out_empty_cwd"
    rc_ok = cli_train.main(
        [
            "--config",
            "g1_default.yaml",
            "--clip-blacklist",
            "configs/data/g1_flat_blacklist.json",
            "--allow-uniform-fallback",
            "--output-dir",
            str(out_empty),
            "--validate-only",
        ]
    )
    assert rc_ok == 0
    saved_cfg = json.loads((out_empty / "config.json").read_text(encoding="utf-8"))["config"]
    assert Path(saved_cfg["flashmimic"]["clip_blacklist_path"]).is_file()

    assert (
        cli_train.main(
            [
                "--config",
                "g1_default.yaml",
                "--clip-blacklist",
                "missing.json",
                "--allow-uniform-fallback",
                "--output-dir",
                str(tmp_path / "out_missing_bl"),
                "--validate-only",
            ]
        )
        == 2
    )
    wrong_bl = tmp_path / "wrong_bl.json"
    wrong_bl.write_text('{"excluded_clips": [0]}', encoding="utf-8")
    assert (
        cli_train.main(
            [
                "--config",
                "g1_default.yaml",
                "--clip-blacklist",
                str(wrong_bl),
                "--allow-uniform-fallback",
                "--output-dir",
                str(tmp_path / "out_wrong_sha_bl"),
                "--validate-only",
            ]
        )
        == 2
    )

    # P2-4: terrain floor_z rejects NaN everywhere and aligns active boxes to non-zero floor_z=2.0!
    with pytest.raises(ValueError, match="finite"):
        cli_prepare_data.main(["terrain-demo", "--floor-z", "nan", "--output", str(tmp_path / "nan.npz")])

    elev_pack = tmp_path / "floor2.npz"
    assert (
        cli_prepare_data.main(
            ["terrain-demo", "--num-scenes", "16", "--seed", "42", "--floor-z", "2.0", "--output", str(elev_pack)]
        )
        == 0
    )
    tp2 = TerrainPack.load(elev_pack, device="cpu")
    assert tp2.floor_z == pytest.approx(2.0)
    act_mask = tp2.table_active.numpy() > 0.5
    act_bottoms = tp2.table_pos.numpy()[act_mask, 2] - tp2.table_half.numpy()[act_mask, 2]
    act_tops = tp2.table_pos.numpy()[act_mask, 2] + tp2.table_half.numpy()[act_mask, 2]
    np.testing.assert_allclose(act_bottoms, 2.0, atol=1e-5)
    assert float(act_tops.min()) > 2.04

    # Hand-crafted NaN floor_z pack must fail AnalyticalTerrainTable.load, TerrainPack.load, and cli/train!
    nan_pack = tmp_path / "crafted_nan.npz"
    with np.load(elev_pack, allow_pickle=False) as src_z:
        d_nan = {k: src_z[k] for k in src_z.files}
    d_nan["floor_z"] = np.asarray(np.nan, dtype=np.float32)
    np.savez(nan_pack, **d_nan)
    with pytest.raises(ValueError, match="floor_z"):
        AnalyticalTerrainTable.load(nan_pack)
    with pytest.raises(ValueError, match="floor_z"):
        TerrainPack.load(nan_pack, device="cpu")
    assert (
        cli_train.main(
            [
                "--config",
                "g1_terrain.yaml",
                "--terrain-pack",
                str(nan_pack),
                "--allow-uniform-fallback",
                "--output-dir",
                str(tmp_path / "nan_tr"),
                "--validate-only",
            ]
        )
        == 2
    )

    # P2-5: exact 180-deg mixed-axis rotation round-trips cleanly (< 1e-12 error, 0 false clamps).
    r_half = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    err_half = float(np.max(np.abs(em._rotvec_to_matrix(em._matrix_to_rotvec(r_half)) - r_half)))
    assert err_half < 1e-12

    # P2-6: sanitize_config_dict_for_upstream_emr allowlists only standard SelfCollisionSpec keys!
    san, _, _ = em.sanitize_config_dict_for_upstream_emr(
        {"frames": [], "self_collision": {"max_rows": 32, "margin": 0.006, "extra_custom": 1, "pair_margin_overrides": {}}}
    )
    assert san["self_collision"] == {"max_rows": 32, "margin": 0.006}


def test_r2_lean_fixes_names_blacklist_t800_shards_and_type_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concise unit tests covering the 4 lean Round 2 fixes."""
    import shutil
    import types
    import flashmimic.data.retarget_t800_emr as em
    from flashmimic.config import load_config
    from flashmimic.data.kinematics import compute_fk_motion_fields, load_kinematics_model, official_resampled_frame_count
    from flashmimic.data.motion_store import SMPL_SHAPES, validate_manifest
    from flashmimic.data.robot_motions import ROBOT_FIELD_SHAPES
    from flashmimic.data.smpl_motions import convert_official_smpl
    from flashmimic.engine.motion import resolve_clip_blacklist
    from flashmimic.engine.runner import (
        AssetSpec,
        _build_verified_sampler,
        _extract_manifest_clip_names,
        validate_training_config,
    )

    # Fix 1: missing/duplicate clip 'id' must raise instead of silently falling back to raw positions.
    bl_named = tmp_path / "bl_packed.json"
    bl_named.write_text(
        json.dumps({"total_packed_clips": 4, "excluded_clips": [1], "clip_ids": ["b__A020"]}),
        encoding="utf-8",
    )
    bad_mf = tmp_path / "missing_id.json"
    bad_mf.write_text(
        json.dumps(
            {
                "clips": [
                    {"id": "b__A020", "num_frames": 3},
                    {"id": "a__A001", "num_frames": 3},
                    {"num_frames": 3},
                    {"id": "z__A001", "num_frames": 3},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing a valid non-empty string 'id'"):
        _extract_manifest_clip_names(bad_mf)
    cfg = load_config("configs/g1_default.yaml", clip_blacklist=bl_named, clip_blacklist_sha256=_sha256_file(bl_named))
    cfg["flashmimic"]["expected_active_clips"] = None
    res = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
    ref = torch.zeros((12, 9), dtype=torch.float32)
    ends = np.array([3, 6, 9, 12], dtype=np.int64)
    with pytest.raises(ValueError, match="missing a valid non-empty string 'id'"):
        _build_verified_sampler(res, ref, ends, AssetSpec(motion_ref=ref, motion_ends=ends, motion_manifest_path=bad_mf), device="cpu")
    with pytest.raises(ValueError, match="requires manifest_clip_names"):
        resolve_clip_blacklist(bl_named, manifest_clip_names=None, num_clips=4, require_manifest_names=True)

    # Fix 2: suffix-independent single-record JSON/JSONL, {"clips": [1]}, and fail-closed unknown object keys.
    b_jsonl = tmp_path / "b.jsonl"
    b_json = tmp_path / "b.json"
    b_jsonl.write_text('{"clip_idx": 1}\n', encoding="utf-8")
    b_json.write_bytes(b_jsonl.read_bytes())
    assert resolve_clip_blacklist(b_jsonl, num_clips=4)[0] == resolve_clip_blacklist(b_json, num_clips=4)[0] == {1}
    clips_bl = tmp_path / "clips_key.json"
    clips_bl.write_text(json.dumps({"clips": [1]}), encoding="utf-8")
    assert resolve_clip_blacklist(clips_bl, num_clips=4)[0] == {1}
    unknown_bl = tmp_path / "unknown.json"
    unknown_bl.write_text(json.dumps({"unexpected_key": [1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unrecognized blacklist JSON object keys"):
        resolve_clip_blacklist(unknown_bl, num_clips=4)

    # Fix 4a: total_packed_clips cardinality, non-50 Hz SMPL fallback grid, bool rejection, and split alias normalization.
    with pytest.raises(ValueError, match="positional/name binding mismatch"):
        resolve_clip_blacklist(bl_named, manifest_clip_names=["x0", "x1", "x2", "x3"])
    assert resolve_clip_blacklist(bl_named, manifest_clip_names=["clean_0", "clean_1"])[0] == set()
    for n_src, exp_n50 in ((31, 50), (2296, 3825)):
        assert official_resampled_frame_count(n_src, 30.0, 50.0) == exp_n50
        smpl_out, has_smpl = convert_official_smpl({"fps": 30, "pose_aa": np.zeros((n_src, 72))}, exp_n50)
        assert has_smpl and smpl_out["smpl_pose"].shape == (exp_n50, 72)

    in_dir = tmp_path / "raw4"
    in_dir.mkdir()
    for i, nm in enumerate(["a__A001", "b__A020", "c__A021", "z__A001"]):
        rp, rq, jp = _synthetic_trajectory(G1, 32 + 2 * i, phase=0.2 * i, fps=50.0)
        np.savez(in_dir / f"{nm}.npz", fps=np.int32(50), root_pos=rp, root_quat=rq, joint_pos=jp)
    store4 = tmp_path / "store4"
    mmap4 = tmp_path / "mmap4"
    assert cli_prepare_data.main(["from-joints", "--robot", "g1", "--input", str(in_dir), "--output", str(store4), "--mmap", str(mmap4)]) == 0
    m4_path = store4 / "manifest.json"
    m4_doc = json.loads(m4_path.read_text(encoding="utf-8"))
    for c in m4_doc["clips"]:
        c["source_idx"] = c.pop("source_clip_id")
    alt_p = store4 / "alt_idx.json"
    alt_p.write_text(json.dumps(m4_doc), encoding="utf-8")
    assert cli_prepare_data.main(["split", "--manifest", str(alt_p), "--split", "train", "--output", str(tmp_path / "split_out")]) == 0
    sp_doc = json.loads((tmp_path / "split_out/manifest.json").read_text(encoding="utf-8"))
    validate_manifest(sp_doc)
    assert all("source_clip_id" in c and "source_idx" not in c for c in sp_doc["clips"])

    md_p = mmap4 / "metadata.json"
    md = json.loads(md_p.read_text(encoding="utf-8"))
    md["clip_source_ids"][1] = True
    md_p.write_text(json.dumps(md), encoding="utf-8")
    with pytest.raises(ValueError, match="clip_source_ids"):
        cli_prepare_data.main(["verify", "--manifest", str(m4_path), "--mmap", str(mmap4), "--receipt", str(tmp_path / "v.json")])
    with pytest.raises(ValueError, match="clip_source_ids"):
        build_core_index(m4_path, tmp_path / "c.json", mmap_dir=mmap4, num_prototypes=2)

    # Fix 3: T800 shard rerun clears stale outputs & merge rejects cross-mode overlap and extra shard status.
    def _make_paired(dst: Path, x_val: float) -> Path:
        (dst / "clips").mkdir(parents=True)
        gm = load_kinematics_model(G1)
        clips_out = []
        for idx, cid in enumerate(["a__A001", "b__A020", "c__A021", "z__A001"]):
            rp, rq, jp = _synthetic_trajectory(G1, 30, phase=0.1 * idx, fps=50.0)
            tr = np.zeros((30, 3), dtype=np.float32)
            tr[:, 0] = x_val
            smpl = {
                "smpl_pose": np.zeros((30, 72), dtype=np.float32),
                "smpl_joints": np.zeros((30, 24, 3), dtype=np.float32),
                "smpl_transl": tr,
                "smpl_root_quat_w": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (30, 1)),
            }
            rel = f"clips/{idx:06d}.npz"
            np.savez(dst / rel, fps=np.int32(50), **compute_fk_motion_fields(G1, rp, rq, jp, fps=50.0, model=gm, smpl_fields=smpl))
            clips_out.append({"id": cid, "source_clip_id": idx, "path": rel, "num_frames": 30, "fps": 50, "sha256": _sha256_file(dst / rel), "has_smpl": True})
        mp = dst / "manifest.json"
        mp.write_text(
            json.dumps({
                "schema": "unilab.sonic.motion", "version": 1, "fps": 50,
                "joint_order": list(G1.joints), "body_order": list(G1.bodies),
                "fields": [{"name": k, "dtype": "float32", "shape": ["num_frames", *t]} for k, t in (ROBOT_FIELD_SHAPES | SMPL_SHAPES).items()],
                "clips": clips_out,
            }),
            encoding="utf-8",
        )
        return mp

    m1 = _make_paired(tmp_path / "p1", 0.0)
    m2 = _make_paired(tmp_path / "p2", 0.4)

    class Solver:
        def __init__(self, *a, **kw):
            self.model = types.SimpleNamespace(joint_names=list(T800.joints))
        def frames(self, hm):
            return hm
        def retarget_frames(self, frames_list, fps, **kw):
            return [np.column_stack([np.full(h.num_frames, h.x), np.zeros(h.num_frames), np.full(h.num_frames, 0.9), np.ones(h.num_frames), np.zeros((h.num_frames, 3 + T800.dof))]) for h in frames_list], {}
        def sanity(self, q):
            return {"nonfinite": False, "limit_violation_config": 0.0}

    fake_solvers = types.SimpleNamespace(configure_jax_env=lambda: None, set_cpu_device_count=lambda n: None)
    fake_emr = types.ModuleType("emr")
    fake_emr.solvers = fake_solvers
    monkeypatch.setitem(sys.modules, "emr", fake_emr)
    monkeypatch.setitem(sys.modules, "emr.solvers", fake_solvers)
    monkeypatch.setitem(sys.modules, "emr.solvers.jax_setup", types.SimpleNamespace(trim_heap=lambda: None))
    monkeypatch.setattr(em, "get_t800_retargeter_class", lambda: Solver)
    monkeypatch.setattr(em, "load_smpl_npz_to_human_motion", lambda p, sanitize=True: types.SimpleNamespace(num_frames=30, x=float(np.load(p)["smpl_transl"][0, 0])))

    out_s = tmp_path / "t800_rerun"
    for s_i in (0, 1):
        em.retarget_manifest_to_t800(m1, out_s, shard=f"{s_i}/2", build_store=True)
    for s_i in (0, 1):
        em.retarget_manifest_to_t800(m2, out_s, shard=f"{s_i}/2", build_store=False)
    assert not (out_s / "shards/shard_000_of_002/motion-store").exists()
    em.merge_t800_shards(out_s, source_manifest=m2)
    assert float(np.load(out_s / "motion-store/clips/000000.npz")["smpl_transl"][0, 0]) == pytest.approx(0.4, abs=1e-5)

    mix_s = tmp_path / "t800_mix"
    em.retarget_manifest_to_t800(m1, mix_s, shard="0/2", build_store=True)
    em.retarget_manifest_to_t800(m1, mix_s, shard="1/2", build_store=False)
    shutil.copy(mix_s / "shards/shard_000_of_002/chunks_s000/chunk_0000.npz", mix_s / "shards/shard_001_of_002/chunks_s001/chunk_0001.npz")
    with pytest.raises(ValueError, match="Duplicate global clip index"):
        em.merge_t800_shards(mix_s, source_manifest=m1)
    (mix_s / "shards/shard_001_of_002/chunks_s001/chunk_0001.npz").unlink()
    extra_d = mix_s / "shards/shard_002_of_002"
    extra_d.mkdir()
    shutil.copy(mix_s / "shards/shard_000_of_002/shard_status.json", extra_d / "shard_status.json")
    with pytest.raises(ValueError, match="Duplicate or extra T800 shard_status.json"):
        em.merge_t800_shards(mix_s, source_manifest=m1)
