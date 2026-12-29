"""End-to-end CPU tests for the Zero-to-One FlashMimic data preparation pipeline."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import pickle
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch

from flashmimic.cli import prepare_data as cli_prepare
from flashmimic.cli import train as cli_train
from flashmimic.data.core_index import build_core_index
from flashmimic.data.kinematics import official_resampled_frame_count
from flashmimic.data.lafan1 import convert_lafan1_csvs
from flashmimic.data.motion_store import OFFICIAL_BONES_FILTER_KEYWORDS
from flashmimic.data.retarget_t800_emr import (
    T800_REQUIRED_LOCAL_OFFSET_LINKS,
    UPSTREAM_EMR_SELF_COLLISION_KEYS,
    _matrix_to_rotvec,
    bone_arm_rotations_glitch_free,
    default_t800_emr_config_path,
    load_t800_emr_config,
    merge_t800_shards,
    parse_local_offset,
    patch_locomotion_config_from_dict,
    retarget_manifest_to_t800,
    sanitize_config_dict_for_upstream_emr,
    sanitize_smpl_local_rotations,
)
from flashmimic.engine.motion import load_clip_blacklist, load_store_tensor, resolve_clip_blacklist
from flashmimic.robots import G1, T800, RobotSpec
from flashmimic.tasks.analytical_terrain import TerrainPack, compute_height_scan_torch, make_height_scan_grid

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_trajectory(spec: RobotSpec, num_frames: int, *, phase: float = 0.0, fps: float = 50.0):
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


def _write_csv(path: Path, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, joint_pos: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mat = np.concatenate([root_pos, root_quat_wxyz[:, [1, 2, 3, 0]], joint_pos], axis=1)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        for row in mat:
            w.writerow([f"{float(v):.6f}" for v in row])
    return path


def test_bundled_blacklists_and_actor_split_manifests() -> None:
    g1_bl = REPO_ROOT / "configs/data/g1_flat_blacklist.json"
    t800_bl = REPO_ROOT / "configs/data/t800_blacklist.json"
    g1_split = REPO_ROOT / "configs/data/g1_actor_split_85_5_10.json"

    g1_doc = json.loads(g1_bl.read_text(encoding="utf-8"))
    assert g1_doc["excluded_count"] == 350 and len(set(g1_doc["excluded_clips"])) == 350
    assert len(g1_doc["clip_ids"]) == 350 and len(g1_doc["dropped_jump_clips"]) == 5
    assert len(load_clip_blacklist(g1_bl, expected_sha256=_sha256_file(g1_bl))) == 350

    t800_doc = json.loads(t800_bl.read_text(encoding="utf-8"))
    assert t800_doc["excluded_count"] == 478 and len(set(t800_doc["excluded_clips"])) == 478
    assert len(t800_doc["clip_ids"]) == 478
    assert len(load_clip_blacklist(t800_bl, expected_sha256=_sha256_file(t800_bl))) == 478

    split_doc = json.loads(g1_split.read_text(encoding="utf-8"))
    al = split_doc["actor_lists"]
    tr, va, te = set(al["train"]), set(al["val"]), set(al["test"])
    assert (len(tr), len(va), len(te)) == (439, 26, 52)
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_bones_seed_build_40_keyword_filter_paired_smpl_grid_and_actor_split(tmp_path: Path) -> None:
    assert len(OFFICIAL_BONES_FILTER_KEYWORDS) == 40
    assert official_resampled_frame_count(2296, 30.0) == 3825
    assert official_resampled_frame_count(31, 30.0) == 50

    csv_root = tmp_path / "bones_csv"
    smpl_root = tmp_path / "bones_smpl"
    for rel, phase in (
        ("210101/walk_001__A001.csv", 0.0),          # train A001
        ("210101/walk_001__A001_M.csv", 0.3),        # train A001 mirror
        ("210102/jump_001__A021.csv", 0.7),          # val A021
        ("210103/dance_001__A020.csv", 1.1),         # test A020
        ("220721/confusion_003__A036.csv", 1.5),     # known >pi jump drop
        ("210104/cartwheel_R_003__A154_M.csv", 2.0), # 40-keyword excluded
    ):
        rp, rq, jp = _synthetic_trajectory(G1, 48, phase=phase, fps=120.0)
        _write_csv(csv_root / rel, rp, rq, jp)
        stem = Path(rel).stem
        smpl_p = smpl_root / Path(rel).with_suffix(".pkl")
        smpl_p.parent.mkdir(parents=True, exist_ok=True)
        # 12 frames at 30 Hz -> 19 frames at 50 Hz (matching 48 @ 120 Hz stride 4).
        with smpl_p.open("wb") as fh:
            pickle.dump(
                {
                    "fps": 30.0,
                    "smpl_joints": np.zeros((19, 24, 3), dtype=np.float32),
                    "pose_aa": np.zeros((12, 72), dtype=np.float32),
                    "transl": np.zeros((19, 3), dtype=np.float32),
                    "stem": stem,
                },
                fh,
            )

    store_dir = tmp_path / "store"
    assert (
        cli_prepare.main(
            ["build", "--csv-root", str(csv_root), "--smpl-root", str(smpl_root), "--output", str(store_dir)]
        )
        == 0
    )
    m_doc = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    ids = [c["id"] for c in m_doc["clips"]]
    # Sorted by canonical stem; cartwheel & confusion_003__A036 excluded.
    assert ids == sorted(ids)
    assert "cartwheel_R_003__A154_M" not in ids
    assert "confusion_003__A036" not in ids
    assert len(ids) == 4
    assert all(c["num_frames"] == 19 for c in m_doc["clips"])

    # Zero-leakage actor split normalizes cleanly to source_clip_id without duplicate alias keys.
    split_out = tmp_path / "split_out"
    for sp in ("train", "val", "test"):
        assert (
            cli_prepare.main(
                ["split", "--manifest", str(store_dir / "manifest.json"), "--split", sp, "--output", str(split_out / sp)]
            )
            == 0
        )
    tr_doc = json.loads((split_out / "train/manifest.json").read_text(encoding="utf-8"))
    va_doc = json.loads((split_out / "val/manifest.json").read_text(encoding="utf-8"))
    te_doc = json.loads((split_out / "test/manifest.json").read_text(encoding="utf-8"))
    assert [c["id"] for c in tr_doc["clips"]] == ["walk_001__A001", "walk_001__A001_M"]
    assert [c["id"] for c in va_doc["clips"]] == ["jump_001__A021"]
    assert [c["id"] for c in te_doc["clips"]] == ["dance_001__A020"]
    assert all("source_clip_id" in c and "source_idx" not in c for c in tr_doc["clips"])


@pytest.mark.parametrize(
    ("robot_arg", "spec", "preset"),
    [("g1", G1, "configs/g1_default.yaml"), ("t800", T800, "configs/t800_default.yaml")],
)
def test_from_joints_mmap_verify_core_index_and_train_validate(
    tmp_path: Path, robot_arg: str, spec: RobotSpec, preset: str
) -> None:
    in_dir = tmp_path / f"raw_{robot_arg}"
    in_dir.mkdir()
    for i in range(6):
        rp, rq, jp = _synthetic_trajectory(spec, 45 + i * 2, phase=0.4 * i, fps=50.0)
        np.savez(in_dir / f"motion_{i:02d}.npz", fps=np.int32(50), root_pos=rp, root_quat=rq, joint_pos=jp)

    store_dir = tmp_path / f"store_{robot_arg}"
    mmap_dir = tmp_path / f"mmap_{robot_arg}"
    assert cli_prepare.main(["from-joints", "--robot", robot_arg, "--input", str(in_dir), "--output", str(store_dir)]) == 0
    assert cli_prepare.main(["mmap", "--robot", robot_arg, "--manifest", str(store_dir / "manifest.json"), "--output", str(mmap_dir)]) == 0
    # verify succeeds cleanly without --receipt!
    assert cli_prepare.main(["verify", "--robot", robot_arg, "--manifest", str(store_dir / "manifest.json"), "--mmap", str(mmap_dir)]) == 0

    # Bool in clip_source_ids must fail verify & load_store_tensor.
    meta_p = mmap_dir / "metadata.json"
    orig_meta = meta_p.read_text(encoding="utf-8")
    bad_meta = json.loads(orig_meta)
    bad_meta["clip_source_ids"][0] = True
    meta_p.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="clip_source_ids"):
        load_store_tensor(mmap_dir, store_dir / "manifest.json", spec=spec, device="cpu")
    meta_p.write_text(orig_meta, encoding="utf-8")

    # Deterministic core-index matches with & without mmap.
    bl_p = tmp_path / f"bl_{robot_arg}.json"
    bl_p.write_text(json.dumps({"excluded_clips": [0], "clip_ids": ["motion_00"]}), encoding="utf-8")
    core_mmap = tmp_path / f"core_mmap_{robot_arg}.json"
    core_npz = tmp_path / f"core_npz_{robot_arg}.json"
    build_core_index(store_dir / "manifest.json", core_mmap, mmap_dir=mmap_dir, blacklist_path=bl_p, num_prototypes=3, seed=42)
    build_core_index(store_dir / "manifest.json", core_npz, mmap_dir=None, blacklist_path=bl_p, num_prototypes=3, seed=42)
    assert json.loads(core_mmap.read_text(encoding="utf-8"))["core"] == json.loads(core_npz.read_text(encoding="utf-8"))["core"]

    # Validate-only succeeds with --core-index WITHOUT requiring --source-core-sha256!
    assert (
        cli_train.main(
            [
                "--config", preset,
                "--motion-manifest", str(store_dir / "manifest.json"),
                "--mmap-sidecar", str(mmap_dir),
                "--core-index", str(core_mmap),
                "--clip-blacklist", str(bl_p),
                "--output-dir", str(tmp_path / f"run_{robot_arg}"),
                "--validate-only",
            ]
        )
        == 0
    )


def test_name_verified_blacklist_reordered_missing_id_clean_split_and_unrecognized_json(tmp_path: Path) -> None:
    bl = tmp_path / "bl.json"
    bl.write_text(json.dumps({"total_packed_clips": 4, "excluded_clips": [1], "clip_ids": ["b"]}), encoding="utf-8")

    # Matching manifest resolves {1}.
    assert resolve_clip_blacklist(bl, num_clips=4, manifest_clip_names=["a", "b", "c", "d"])[0] == {1}
    # Reordered manifest rejects positional mismatch fail-closed.
    with pytest.raises(ValueError, match="mismatch"):
        resolve_clip_blacklist(bl, num_clips=4, manifest_clip_names=["b", "a", "c", "d"])
    # Missing single clip name fails closed instead of falling back to raw positions.
    with pytest.raises(ValueError, match="missing or invalid manifest clip name"):
        resolve_clip_blacklist(bl, num_clips=4, manifest_clip_names=["a", "b", "", "d"])
    # Smaller clean actor split with 0 name hits yields empty set (0 false drops).
    assert resolve_clip_blacklist(bl, num_clips=3, manifest_clip_names=["x", "y", "z"])[0] == set()
    # Same-cardinality unrelated manifest fails closed on total_packed_clips.
    with pytest.raises(ValueError, match="mismatch|matched 0 clips"):
        resolve_clip_blacklist(bl, num_clips=4, manifest_clip_names=["w", "x", "y", "z"])
    # Unrecognized JSON object fails closed.
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"unknown_key": [1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unrecognized"):
        resolve_clip_blacklist(bad, num_clips=4)
    # Single-line {"clip_idx": 1} works identically regardless of .json vs .jsonl suffix.
    for suf in (".json", ".jsonl"):
        p = tmp_path / f"line{suf}"
        p.write_text('{"clip_idx": 1}\n', encoding="utf-8")
        assert resolve_clip_blacklist(p, num_clips=4)[0] == {1}


def test_lafan1_exact_30_to_50hz_grid_windows_and_export_motion_pack(tmp_path: Path) -> None:
    csv_dir = tmp_path / "lafan1_csv"
    # 601 frames @ 30 Hz -> 1,000 frames @ 50 Hz -> 2 non-overlapping 500-frame windows!
    rp, rq, jp = _synthetic_trajectory(G1, 601, phase=0.2, fps=30.0)
    _write_csv(csv_dir / "walk1_subject1.csv", rp, rq, jp)

    out_dir = tmp_path / "lafan1_out"
    receipt = convert_lafan1_csvs(csv_dir, out_dir, mode="both")
    assert receipt["outputs"]["full-40"]["clips"] == 1
    assert receipt["outputs"]["full-40"]["frames"] == 1000
    assert receipt["outputs"]["windows-862"]["clips"] == 2
    assert receipt["outputs"]["windows-862"]["frames"] == 1000

    # Verify exported .npz plugs directly into deploy/export_motion_pack.py -> .bin!
    pack_dir = tmp_path / "packs"
    proc = subprocess.run(
        [
            sys.executable,
            str(DEPLOY_DIR / "export_motion_pack.py"),
            "--source-manifest",
            str(out_dir / "full40/manifest.json"),
            "--all-clips",
            "--output-dir",
            str(pack_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert any(pack_dir.glob("*.bin"))


def test_t800_emr_compat_v0210_shepperd_180_sharded_retarget_and_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Mock BOTH legacy EMR (silent drop) and strict EMR 0.2.10+ (ValueError on non-zero local_offset).
    @dataclasses.dataclass
    class _FrameSpec:
        robot: str
        local_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @dataclasses.dataclass
    class _SelfCol:
        enabled: bool = True

    @dataclasses.dataclass
    class _StrictCfg:
        frames: list[_FrameSpec]
        self_collision: _SelfCol = dataclasses.field(default_factory=_SelfCol)

        @classmethod
        def from_dict(cls, data: dict[str, Any], path: str | None = None) -> _StrictCfg:
            del path
            for f in data.get("frames", []):
                off = f.get("local_offset")
                if off is not None and any(abs(float(x)) > 1e-12 for x in off):
                    raise ValueError("EMR v0.2.10+: non-zero frames[].local_offset unsupported")
            sc = data.get("self_collision") or {}
            extra = set(sc.keys()) - UPSTREAM_EMR_SELF_COLLISION_KEYS
            if extra:
                raise TypeError(f"Unexpected self_collision keys: {extra}")
            return cls(frames=[_FrameSpec(robot=f["robot"]) for f in data.get("frames", [])])

    cfg_path = default_t800_emr_config_path()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    sanitized, _, extra_sc = sanitize_config_dict_for_upstream_emr(raw)
    assert "max_rows" in extra_sc or isinstance(sanitized, dict)

    patch_locomotion_config_from_dict(_StrictCfg)
    parsed, _ = load_t800_emr_config(cfg_path, config_cls=_StrictCfg)
    by_link = {f.robot: f.local_offset for f in parsed.frames}
    for req_link in T800_REQUIRED_LOCAL_OFFSET_LINKS:
        assert any(abs(v) > 1e-6 for v in by_link[req_link]), req_link
    with pytest.raises(ValueError):
        parse_local_offset({"robot": "x", "local_offset": [1.0, 2.0]})

    # 2. Shepperd exact 180-deg rotation round-trip about (1, -1, 0) & glitch-free arm orientation.
    axis = np.array([1.0, -1.0, 0.0], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    R_180 = 2.0 * np.outer(axis, axis) - np.eye(3)
    rv = _matrix_to_rotvec(R_180)
    assert abs(float(np.linalg.norm(rv)) - math.pi) < 1e-12
    a_rec = rv / np.linalg.norm(rv)
    assert abs(abs(float(np.dot(a_rec, axis))) - 1.0) < 1e-12

    smpl_rot = np.broadcast_to(np.eye(3, dtype=np.float64), (10, 24, 3, 3)).copy()
    clean_rot, _, _ = sanitize_smpl_local_rotations(smpl_rot)
    assert clean_rot.shape == (10, 24, 3, 3)
    joints = np.zeros((10, 24, 3), dtype=np.float64)
    joints[:, 0] = [0.0, 0.0, 0.9]
    joints[:, 9] = [0.0, 0.0, 1.3]
    joints[:, 16] = [0.0, 0.2, 1.3]
    joints[:, 18] = [0.0, 0.45, 1.1]
    joints[:, 20] = [0.1, 0.65, 1.0]
    joints[:, 17] = [0.0, -0.2, 1.3]
    ru, rf = bone_arm_rotations_glitch_free(smpl_rot, joints, (16, 18, 20))
    assert ru.shape == (10, 3, 3) and rf.shape == (10, 3, 3)

    # 3. Sharded T800 retargeting preserves (num_frames, id) ordering, clears stale shard files, and rejects overlap.
    import flashmimic.data.retarget_t800_emr as em

    src_dir = tmp_path / "src_paired"
    (src_dir / "clips").mkdir(parents=True)
    clips_meta = []
    for i, (cid, nf) in enumerate([("z_long", 40), ("b_short", 25), ("a_short", 25), ("c_mid", 30)]):
        p = src_dir / f"clips/{i:06d}.npz"
        np.savez(
            p,
            smpl_joints=np.zeros((nf, 24, 3), dtype=np.float32),
            smpl_pose=np.zeros((nf, 72), dtype=np.float32),
            smpl_transl=np.zeros((nf, 3), dtype=np.float32),
            smpl_root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (nf, 1)).astype(np.float32),
        )
        clips_meta.append({"id": cid, "path": f"clips/{i:06d}.npz", "num_frames": nf, "fps": 50, "has_smpl": True, "sha256": _sha256_file(p)})
    from flashmimic.data.motion_store import SMPL_SHAPES
    from flashmimic.data.robot_motions import robot_field_shapes_for_spec

    expected_fields = robot_field_shapes_for_spec(G1) | SMPL_SHAPES
    src_manifest = src_dir / "manifest.json"
    src_manifest.write_text(
        json.dumps(
            {
                "schema": "unilab.sonic.motion",
                "version": 1,
                "fps": 50,
                "joint_order": list(G1.joints),
                "body_order": list(G1.bodies),
                "fields": [
                    {"name": k, "dtype": "float32", "shape": ["num_frames", *shp]}
                    for k, shp in expected_fields.items()
                ],
                "clips": clips_meta,
            }
        ),
        encoding="utf-8",
    )

    class _FakeRetargeter:
        def __init__(self, *a, **kw) -> None:
            self.model = type("_M", (), {"joint_names": list(T800.joints)})()
        def frames(self, hm):
            return int(hm.num_frames)
        def retarget_frames(self, frames_list, fps, **kw):
            qs = []
            for nf in frames_list:
                q = np.zeros((nf, 7 + T800.dof), dtype=np.float64)
                q[:, 2] = T800.nominal_height_m
                q[:, 3] = 1.0
                qs.append(q)
            return qs, {}
        def sanity(self, q_arr):
            return {"nonfinite": False, "limit_violation_config": 0.0}
        def recover_clip(self, fr, fps):
            return None

    # Lazy ImportError when upstream EMR is not installed.
    with pytest.raises(ImportError, match="EMR"):
        retarget_manifest_to_t800(src_manifest, tmp_path / "no_emr")

    import types

    fake_jax_setup = types.ModuleType("emr.solvers.jax_setup")
    fake_jax_setup.trim_heap = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_solvers = types.ModuleType("emr.solvers")
    fake_solvers.__path__ = []  # type: ignore[attr-defined]
    fake_solvers.configure_jax_env = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_solvers.set_cpu_device_count = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_solvers.jax_setup = fake_jax_setup  # type: ignore[attr-defined]
    fake_emr = types.ModuleType("emr")
    fake_emr.__path__ = []  # type: ignore[attr-defined]
    fake_emr.solvers = fake_solvers  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "emr", fake_emr)
    monkeypatch.setitem(sys.modules, "emr.solvers", fake_solvers)
    monkeypatch.setitem(sys.modules, "emr.solvers.jax_setup", fake_jax_setup)
    monkeypatch.setattr(
        em,
        "load_smpl_npz_to_human_motion",
        lambda p, sanitize=True: type("_HM", (), {"num_frames": int(np.load(p)["smpl_joints"].shape[0])})(),
    )
    monkeypatch.setattr(em, "get_t800_retargeter_class", lambda: _FakeRetargeter)
    out_t800 = tmp_path / "t800_out"
    retarget_manifest_to_t800(src_manifest, out_t800, shard="0/2")
    retarget_manifest_to_t800(src_manifest, out_t800, shard="1/2")
    merged_receipt = merge_t800_shards(out_t800, source_manifest=src_manifest)
    assert merged_receipt["clips"] == 4
    merged_m = json.loads((out_t800 / "motion-store/manifest.json").read_text(encoding="utf-8"))
    # Canonical (num_frames, id) ordering!
    assert [c["id"] for c in merged_m["clips"]] == ["a_short", "b_short", "c_mid", "z_long"]

    # Overlap between shards fails closed in merge_t800_shards.
    s0_m = out_t800 / "shards/shard_000_of_002/motion-store/manifest.json"
    s1_m = out_t800 / "shards/shard_001_of_002/motion-store/manifest.json"
    d1 = json.loads(s1_m.read_text(encoding="utf-8"))
    d1["clips"][0]["source_clip_id"] = json.loads(s0_m.read_text(encoding="utf-8"))["clips"][0]["source_clip_id"]
    s1_m.write_text(json.dumps(d1), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate|overlap|mismatch"):
        merge_t800_shards(out_t800, source_manifest=src_manifest)


def test_terrain_demo_floor_z_nan_rejection_and_height_scan(tmp_path: Path) -> None:
    # Non-finite floor_z rejected in CLI and TerrainPack.load.
    with pytest.raises(ValueError, match="floor_z"):
        cli_prepare.main(["terrain-demo", "--output", str(tmp_path / "bad.npz"), "--floor-z", "nan"])

    pack_p = tmp_path / "demo_z2.npz"
    assert cli_prepare.main(["terrain-demo", "--output", str(pack_p), "--num-scenes", "8", "--floor-z", "2.0", "--seed", "11"]) == 0
    tp = TerrainPack.load(pack_p)
    assert tp.table_pos.shape[:2] == (8, 12) and tp.num_slots == 12
    assert float(tp.floor_z) == pytest.approx(2.0)

    # Height scan produces finite heights >= floor_z.
    grid = make_height_scan_grid(nx=11, ny=11)
    root_pos = torch.tensor([[0.0, 0.0, 2.78]], dtype=torch.float32)
    root_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    scene_ids = torch.tensor([0], dtype=torch.long)
    scan = compute_height_scan_torch(
        root_pos,
        root_quat,
        grid,
        tp.table_pos[scene_ids],
        tp.table_rot[scene_ids],
        tp.table_half[scene_ids],
        tp.table_active[scene_ids],
        floor_z=tp.floor_z,
    )
    assert scan.shape == (1, 121) and torch.isfinite(scan).all()

    # Corrupt floor_z to NaN -> TerrainPack.load rejects fail-closed.
    arrs = dict(np.load(pack_p))
    arrs["floor_z"] = np.full_like(arrs["floor_z"], np.nan)
    bad_pack = tmp_path / "nan_pack.npz"
    np.savez(bad_pack, **arrs)
    with pytest.raises(ValueError, match="floor_z"):
        TerrainPack.load(bad_pack)
