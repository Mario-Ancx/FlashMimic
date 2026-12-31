"""Tests for preset config resolution, ergonomic CLI workflows, terrain auto-enable, and v1 store compat."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pytest
import yaml

from flashmimic.cli import download_weights
from flashmimic.cli import prepare_data as cli_prepare
from flashmimic.cli import train as train_cli
from flashmimic.config import load_config
from flashmimic.engine.motion import load_store_tensor
from flashmimic.engine.runner import (
    AssetSpec,
    _build_verified_sampler,
    _resolve_assets_motion,
    validate_training_config,
)
from flashmimic.robots import G1, T800

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("preset", "expected_total_updates", "expected_robot", "expected_storage", "expected_envs", "expected_utd", "expected_clock", "expected_log_dir"),
    [
        ("g1_default.yaml", 230850, G1.name, "cuda", 6144, 2, "wall_clock", "runs/g1_default"),
        ("g1_robust.yaml", 230850, G1.name, "cuda", 6144, 2, "wall_clock", "runs/g1_robust"),
        ("g1_real.yaml", 461700, G1.name, "cuda", 6144, 2, "wall_clock", "runs/g1_real"),
        ("g1_terrain.yaml", 218700, G1.name, "cuda", 6144, 2, "wall_clock", "runs/g1_terrain"),
        ("g1_rtx5090_32gb.yaml", 226800, G1.name, "cpu_pinned", 3072, 1, "wall_clock", "runs/g1_rtx5090_32gb"),
        ("g1_rtx4090_24gb.yaml", 74250, G1.name, "cpu_pinned", 3072, 1, "wall_clock", "runs/g1_rtx4090_24gb"),
        ("g1_rtx4090_48gb.yaml", 230850, G1.name, "cpu_pinned", 6144, 2, "updates", "runs/g1_rtx4090_48gb"),
        ("g1_l40s_45gb.yaml", 230850, G1.name, "cpu_pinned", 6144, 2, "updates", "runs/g1_l40s_45gb"),
        ("t800_default.yaml", 261000, T800.name, "cuda", 6144, 2, "wall_clock", "runs/t800_default"),
    ],
)
def test_all_nine_presets_resolve_chained_base_and_validate(
    preset: str,
    expected_total_updates: int,
    expected_robot: str,
    expected_storage: str,
    expected_envs: int,
    expected_utd: int,
    expected_clock: str,
    expected_log_dir: str,
) -> None:
    cfg = load_config(preset)
    assert "base_config" not in cfg
    # Presets carry no hardcoded SHA locks blocking custom datasets.
    assert cfg["flashmimic"].get("source_core_sha256") is None
    assert cfg["flashmimic"].get("clip_blacklist_sha256") is None
    assert cfg["flashmimic"].get("expected_active_clips") is None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = validate_training_config(cfg, require_runnable=True)

    assert res.is_runnable is True
    assert res.robot_spec.name == expected_robot
    assert res.motion_table_storage == expected_storage
    assert res.num_envs == expected_envs
    assert res.updates_per_env_step == expected_utd
    assert res.schedule_config.progress_clock == expected_clock
    assert res.schedule_config.total_updates == expected_total_updates
    assert res.output_dir == expected_log_dir
    assert res.effective_sampler == "Sampling"
    assert res.sampler_fallback is True


def test_max_iterations_scaling_freeform_notes_and_research_editability(tmp_path: Path) -> None:
    # --max-iterations overrides schedule cleanly.
    cfg_1 = load_config("configs/g1_rtx4090_24gb.yaml", max_iterations=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_1 = validate_training_config(cfg_1, require_runnable=True)
    assert res_1.schedule_config.progress_clock == "updates"
    assert res_1.schedule_config.total_updates == 1
    assert cfg_1["algo"]["max_iterations"] == 1

    # Editing actor_lr, actor_ema_half_lives, adding notes/metadata, and unknown keys warn without crashing.
    custom = yaml.safe_load((REPO_ROOT / "configs/g1_default.yaml").read_text(encoding="utf-8"))
    custom["notes"] = {"experiment": "lr_sweep", "owner": "researcher"}
    custom["metadata"] = {"tag": "v1"}
    custom["algo"]["actor_lr"] = 1.5e-4
    custom["algo"]["algo_params"]["actor_ema_half_lives"] = [2500]
    custom["training"]["custom_ablation_flag"] = True
    p = tmp_path / "ablation.yaml"
    p.write_text(yaml.safe_dump(custom), encoding="utf-8")

    with pytest.warns(UserWarning, match="custom_ablation_flag"):
        cfg_ab = load_config(p)
    assert cfg_ab["algo"]["actor_lr"] == pytest.approx(1.5e-4)
    assert cfg_ab["algo"]["algo_params"]["actor_ema_half_lives"] == [2500]
    assert train_cli.main(["--config", str(p), "--output-dir", str(tmp_path / "out"), "--validate-only"]) == 0


def test_terrain_pack_cli_automatically_enables_terrain_training(tmp_path: Path) -> None:
    # Default g1_terrain.yaml has terrain off so users without a pack can inspect/validate flat dimensions.
    cfg_off = load_config("configs/g1_terrain.yaml")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_off = validate_training_config(cfg_off, require_runnable=True)
    assert res_off.terrain_enabled is False
    assert res_off.terrain_box_slots == 0

    # Passing --terrain-pack with terrain-demo automatically activates terrain_enabled=True & height scan!
    pack_p = tmp_path / "demo_terrain.npz"
    assert cli_prepare.main(["terrain-demo", "--output", str(pack_p), "--num-scenes", "4", "--seed", "7"]) == 0
    out_dir = tmp_path / "terrain_run"
    rc = train_cli.main(
        [
            "--config",
            "configs/g1_terrain.yaml",
            "--terrain-pack",
            str(pack_p),
            "--output-dir",
            str(out_dir),
            "--validate-only",
        ]
    )
    assert rc == 0

    # Verify resolved dims & sampler programmatically via enable_terrain_config.
    from flashmimic.config import enable_terrain_config

    cfg_on = enable_terrain_config(load_config("configs/g1_terrain.yaml"), slots=12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_on = validate_training_config(cfg_on, require_runnable=True)
    assert res_on.terrain_enabled is True
    assert res_on.terrain_box_slots == 12
    assert res_on.effective_sampler == "FlatTerrainMixedSampling"
    assert res_on.actor_dim == G1.actor_dim + 121


def test_one_command_custom_5clip_direct_npz_training_without_mmap_or_core_index(tmp_path: Path) -> None:
    """Ergonomics gate: 5 custom clips train in ONE command (no --mmap-sidecar, no --core-index, no SHA flags)."""
    raw_dir = tmp_path / "raw5"
    raw_dir.mkdir()
    for i in range(5):
        n_frames = 35 + i * 2
        t = np.linspace(0.0, (n_frames - 1) / 50.0, n_frames, dtype=np.float32)
        root_pos = np.zeros((n_frames, 3), dtype=np.float32)
        root_pos[:, 0] = 0.05 * t
        root_pos[:, 2] = 0.78
        root_quat = np.zeros((n_frames, 4), dtype=np.float32)
        root_quat[:, 0] = 1.0
        joint_pos = np.zeros((n_frames, G1.dof), dtype=np.float32)
        joint_pos[:, 0] = 0.1 * np.sin(2.0 * np.pi * t + i)
        np.savez(raw_dir / f"clip_{i:02d}.npz", fps=np.int32(50), root_pos=root_pos, root_quat=root_quat, joint_pos=joint_pos)

    store_dir = tmp_path / "store5"
    assert cli_prepare.main(["from-joints", "--robot", "g1", "--input", str(raw_dir), "--output", str(store_dir)]) == 0
    manifest_p = store_dir / "manifest.json"

    # 1. Single-command CLI validate-only (NO --mmap-sidecar, NO --core-index, NO --allow-uniform-fallback, NO SHA flags!)
    rc = train_cli.main(
        [
            "--config",
            "configs/g1_default.yaml",
            "--motion-manifest",
            str(manifest_p),
            "--output-dir",
            str(tmp_path / "run5"),
            "--validate-only",
        ]
    )
    assert rc == 0

    # 2. Direct .npz loading via _resolve_assets_motion + _build_verified_sampler (no mmap needed for <= 5,000 clips!).
    cfg = load_config("configs/g1_default.yaml", motion_manifest=manifest_p, output_dir=tmp_path / "run5")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = validate_training_config(cfg, require_runnable=True)
    assets = AssetSpec(backend="native", motion_manifest_path=manifest_p, use_cuda_graph=False)
    ref, ends, clip_ids = _resolve_assets_motion(res, assets, "cpu")
    assert len(ends) == 5
    assert clip_ids == [0, 1, 2, 3, 4]
    assert ref.shape == (int(ends[-1]), len(G1.bodies) * 13 + 2 * G1.dof)
    sampler, meta = _build_verified_sampler(res, ref, ends, assets, corpus_clip_ids=clip_ids, device="cpu")
    assert type(sampler).__name__ == "Sampling"
    assert meta is None


def test_official_v1_mmap_no_clip_count_core_manifest_key_and_b2_subsetting(tmp_path: Path) -> None:
    """Frozen v1 global-mmap (no clip_count) + core-v1 'manifest' key + eligible subset (5->4) + blacklist."""
    store_dir = tmp_path / "v1_mmap"
    arr_dir = store_dir / "arrays"
    arr_dir.mkdir(parents=True)

    clip_lens = [10, 12, 8, 14, 11]
    total = sum(clip_lens)
    manifest_doc = {
        "schema": "unilab.sonic.motion",
        "version": 1,
        "joint_order": list(G1.joints),
        "body_order": list(G1.bodies),
        "clips": [
            {"id": f"clip_{i}", "path": f"clips/{i:06d}.npz", "num_frames": n, "fps": 50}
            for i, n in enumerate(clip_lens)
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_doc), encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    shapes = {
        "body_pos_w": (total, len(G1.bodies), 3),
        "body_quat_w": (total, len(G1.bodies), 4),
        "body_lin_vel_w": (total, len(G1.bodies), 3),
        "body_ang_vel_w": (total, len(G1.bodies), 3),
        "joint_pos": (total, G1.dof),
        "joint_vel": (total, G1.dof),
    }
    pos_arr = np.zeros(shapes["body_pos_w"], dtype=np.float32)
    quat_arr = np.zeros(shapes["body_quat_w"], dtype=np.float32)
    quat_arr[..., 0] = 1.0
    offset = 0
    for ci, clen in enumerate(clip_lens):
        pos_arr[offset : offset + clen, 0, 0] = float(ci)
        pos_arr[offset : offset + clen, :, 2] = 0.8
        offset += clen
    fields_meta = {}
    for k, shp in shapes.items():
        arr = pos_arr if k == "body_pos_w" else (quat_arr if k == "body_quat_w" else np.zeros(shp, dtype=np.float32))
        p = arr_dir / f"{k}.npy"
        np.save(p, arr)
        fields_meta[k] = {"path": f"arrays/{k}.npy", "shape": list(shp), "dtype": "float32", "order": "C"}

    # Official v1 metadata.json omits clip_count.
    meta_doc = {
        "schema": "unilab.sonic.global_mmap_store",
        "version": 1,
        "source_manifest": {"schema": "unilab.sonic.motion", "version": 1, "sha256": manifest_sha},
        "frame_count": total,
        "effective_joint_order": list(G1.joints),
        "effective_body_order": list(G1.bodies),
        "fields": fields_meta,
    }
    (store_dir / "metadata.json").write_text(json.dumps(meta_doc), encoding="utf-8")

    full_ref, full_ends = load_store_tensor(store_dir, manifest_path, spec=G1, device="cpu")
    assert len(full_ends) == 5 and int(full_ends[-1]) == total

    # Core index uses legacy 'manifest' key and drops clip 2 via eligible=[0, 1, 3, 4].
    core_path = tmp_path / "core_v1.json"
    core_path.write_text(json.dumps({"manifest": manifest_sha, "eligible": [0, 1, 3, 4], "core": [0, 4]}), encoding="utf-8")
    core_sha = hashlib.sha256(core_path.read_bytes()).hexdigest()

    # Blacklist excludes packed index 2 (= manifest clip 3) -> 3 active clips.
    bl_path = tmp_path / "bl.json"
    bl_path.write_text(json.dumps({"excluded_clips": [2]}), encoding="utf-8")
    bl_sha = hashlib.sha256(bl_path.read_bytes()).hexdigest()

    cfg = load_config(
        "configs/g1_default.yaml",
        motion_manifest=manifest_path,
        mmap_sidecar=store_dir,
        core_index=core_path,
        source_core_sha256=core_sha,
        clip_blacklist=bl_path,
        clip_blacklist_sha256=bl_sha,
    )
    cfg["flashmimic"]["expected_active_clips"] = 3
    res = validate_training_config(cfg, require_runnable=True)
    assets = AssetSpec(backend="native", motion_store_dir=store_dir, motion_manifest_path=manifest_path, use_cuda_graph=False)
    ref_sub, ends_sub, ids_sub = _resolve_assets_motion(res, assets, "cpu")
    assert len(ends_sub) == 4 and int(ends_sub[-1]) == total - clip_lens[2]
    # Verify clip 2 was dropped and clip 3 sits at packed index 2.
    assert float(ref_sub[int(ends_sub[1]), 0].item()) == pytest.approx(3.0)
    sampler, meta = _build_verified_sampler(res, ref_sub, ends_sub, assets, corpus_clip_ids=ids_sub, device="cpu")
    assert sampler.num_active_clips == 3
    assert meta is not None and meta["core_positions"] == [0, 3]


def test_real_config_conflicts_output_guard_and_download_weights(tmp_path: Path) -> None:
    # 1. Contradictory storage & unsupported n_step still fail closed.
    raw = yaml.safe_load((REPO_ROOT / "configs/g1_default.yaml").read_text(encoding="utf-8"))
    bad_nstep = json.loads(json.dumps(raw))
    bad_nstep["algo"]["algo_params"]["n_step"] = 1
    p_ns = tmp_path / "bad_nstep.yaml"
    p_ns.write_text(yaml.safe_dump(bad_nstep), encoding="utf-8")
    assert train_cli.main(["--config", str(p_ns), "--validate-only"]) == 2

    bad_stor = json.loads(json.dumps(raw))
    bad_stor["flashmimic"]["motion_table_storage"] = "cpu_pinned"
    bad_stor["env_overrides"] = {"env.commands.motion.params.motion_table_storage": "cuda"}
    p_st = tmp_path / "bad_stor.yaml"
    p_st.write_text(yaml.safe_dump(bad_stor), encoding="utf-8")
    assert train_cli.main(["--config", str(p_st), "--validate-only"]) == 2

    # 2. Removing training.log_dir on a base-inheriting preset requires --output-dir.
    no_log = json.loads(json.dumps(raw))
    no_log["training"].pop("log_dir", None)
    p_nl = tmp_path / "no_log.yaml"
    p_nl.write_text(yaml.safe_dump(no_log), encoding="utf-8")
    assert train_cli.main(["--config", str(p_nl), "--validate-only"]) == 2
    assert train_cli.main(["--config", str(p_nl), "--output-dir", str(tmp_path / "out"), "--validate-only"]) == 0

    # 3. download_weights rejects path traversal / absolute / Windows-drive paths, allows safe relative subpaths,
    #    exits 2 for unpublished explicit --model with 0 files written, and verifies mocked published downloads.
    with pytest.raises(ValueError, match="path traversal"):
        download_weights._safe_artifact_dest(tmp_path, "../escape.pt")
    with pytest.raises(ValueError, match="path traversal"):
        download_weights._safe_artifact_dest(tmp_path, "exported/../../escape.pt")
    with pytest.raises(ValueError):
        download_weights._safe_artifact_dest(tmp_path, "/etc/passwd")
    with pytest.raises(ValueError):
        download_weights._safe_artifact_dest(tmp_path, "C:\\temp\\bad.pt")
    with pytest.raises(ValueError):
        download_weights._safe_artifact_dest(tmp_path, "C:bad.pt")
    with pytest.raises(ValueError):
        download_weights._safe_artifact_dest(tmp_path, "exported\\policy.onnx")
    with pytest.raises(ValueError, match="path traversal"):
        download_weights._safe_artifact_dest(tmp_path, "exported/./policy.onnx")
    assert download_weights._safe_artifact_dest(tmp_path, "exported/policy.onnx") == (tmp_path.resolve() / "exported/policy.onnx")

    assert download_weights.main(["--list"]) == 0
    unpub_dir = tmp_path / "dl_unpub"
    assert download_weights.main(["--model", "flashmimic-g1-robust-swa", "--output-dir", str(unpub_dir)]) == 2
    assert not unpub_dir.exists()

    manifest_doc = json.loads((REPO_ROOT / "weights/manifest.json").read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in manifest_doc["models"]}
    pub_entry = by_id["flashmimic-g1-default-ema"]
    assert pub_entry["status"] == "published"
    pub_names = {a["filename"] for a in pub_entry["artifacts"]}
    assert {"actor_ema.pt", "exported/policy.onnx", "params/deploy.yaml", "params/deploy_meta.yaml"} <= pub_names
    for art in pub_entry["artifacts"]:
        assert art["status"] == "published"
        assert art["url"].startswith(f"https://huggingface.co/caozx1110/FlashMimic/resolve/{pub_entry['hf_revision']}/")
        assert art["url"].endswith("/" + art["filename"])
        assert len(art["sha256"]) == 64 and all(c in "0123456789abcdef" for c in art["sha256"])
    assert by_id["flashmimic-g1-robust-swa"]["status"] == "staged_pre_release"
    assert by_id["flashmimic-g1-robust-ema"]["status"] == "staged_pre_release"

    import hashlib
    import urllib.request

    payloads = {art["filename"]: f"payload:{art['filename']}".encode("utf-8") for art in pub_entry["artifacts"]}
    mock_manifest = json.loads(json.dumps(manifest_doc))
    for art in next(m for m in mock_manifest["models"] if m["id"] == "flashmimic-g1-default-ema")["artifacts"]:
        art["sha256"] = hashlib.sha256(payloads[art["filename"]]).hexdigest()
    mock_manifest_p = tmp_path / "mock_manifest.json"
    mock_manifest_p.write_text(json.dumps(mock_manifest), encoding="utf-8")
    dl_dir = tmp_path / "dl_pub"
    orig_retrieve = urllib.request.urlretrieve
    try:
        def _fake_retrieve(url: str, dest: Path):
            rel = url.split(f"/resolve/{pub_entry['hf_revision']}/", 1)[1]
            Path(dest).write_bytes(payloads[rel])
            return (str(dest), None)

        urllib.request.urlretrieve = _fake_retrieve  # type: ignore[assignment]
        assert (
            download_weights.main(
                ["--manifest", str(mock_manifest_p), "--model", "flashmimic-g1-default-ema", "--output-dir", str(dl_dir)]
            )
            == 0
        )
        for rel, data in payloads.items():
            assert (dl_dir / rel).read_bytes() == data
    finally:
        urllib.request.urlretrieve = orig_retrieve


def test_training_runner_launches_with_core_index_without_sha_and_compact_validate_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression: TrainingRunner starts cleanly with --core-index + --clip-blacklist and NO --source-core-sha256,
    --validate-only omits raw core_positions, auto_fallback status is accurate, and mmap prints a 1-line summary.
    """
    import torch
    from flashmimic.data.core_index import build_core_index
    from flashmimic.engine.runner import TrainingRunner

    raw_dir = tmp_path / "raw6"
    raw_dir.mkdir()
    for i in range(6):
        n_frames = 35 + i * 2
        t = np.linspace(0.0, (n_frames - 1) / 50.0, n_frames, dtype=np.float32)
        rp = np.zeros((n_frames, 3), dtype=np.float32)
        rp[:, 2] = 0.78
        rq = np.tile([1.0, 0.0, 0.0, 0.0], (n_frames, 1)).astype(np.float32)
        jp = np.zeros((n_frames, G1.dof), dtype=np.float32)
        jp[:, 0] = 0.1 * np.sin(2.0 * np.pi * t + i)
        np.savez(raw_dir / f"clip_{i:02d}.npz", fps=np.int32(50), root_pos=rp, root_quat=rq, joint_pos=jp)

    store_dir = tmp_path / "store6"
    mmap_dir = tmp_path / "mmap6"
    assert cli_prepare.main(["from-joints", "--robot", "g1", "--input", str(raw_dir), "--output", str(store_dir)]) == 0
    capsys.readouterr()
    assert cli_prepare.main(["mmap", "--robot", "g1", "--manifest", str(store_dir / "manifest.json"), "--output", str(mmap_dir)]) == 0
    mmap_out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert mmap_out["schema"] == "flashmimic.mmap.v1" and mmap_out["clips"] == 6

    core_p = tmp_path / "core.json"
    bl_p = tmp_path / "bl.json"
    bl_p.write_text(json.dumps({"excluded_clips": [0], "clip_ids": ["clip_00"]}), encoding="utf-8")
    build_core_index(store_dir / "manifest.json", core_p, mmap_dir=mmap_dir, blacklist_path=bl_p, num_prototypes=3, seed=42)

    # 1. --validate-only with --core-index + --clip-blacklist and NO --source-core-sha256: compact JSON (no core_positions).
    capsys.readouterr()
    rc_val = train_cli.main(
        [
            "--config", "configs/g1_default.yaml",
            "--motion-manifest", str(store_dir / "manifest.json"),
            "--mmap-sidecar", str(mmap_dir),
            "--core-index", str(core_p),
            "--clip-blacklist", str(bl_p),
            "--output-dir", str(tmp_path / "val_out"),
            "--validate-only",
        ]
    )
    assert rc_val == 0
    val_doc = json.loads(capsys.readouterr().out)
    cm = val_doc["manifest"]["core_index_meta"]
    assert "core_positions" not in cm
    assert cm["core_count"] == 3 and cm["eligible_count"] == 6
    assert cm["excluded_clips"] == 1 and cm["active_clips"] == 5

    # 2. Omitting --core-index without --allow-uniform-fallback reports core_index_status='auto_fallback'.
    capsys.readouterr()
    assert train_cli.main(["--config", "configs/g1_default.yaml", "--output-dir", str(tmp_path / "auto_fb"), "--validate-only"]) == 0
    auto_doc = json.loads(capsys.readouterr().out)
    assert auto_doc["manifest"]["core_index_status"] == "auto_fallback"

    # 3. Actual TrainingRunner + _build_verified_sampler startup WITHOUT source_core_sha256 succeeds
    #    (both with custom blacklist AND with bundled configs/data/g1_flat_blacklist.json)!
    for bound_bl in (bl_p, REPO_ROOT / "configs/data/g1_flat_blacklist.json"):
        cfg = load_config(
            "configs/g1_default.yaml",
            motion_manifest=store_dir / "manifest.json",
            mmap_sidecar=mmap_dir,
            core_index=core_p,
            clip_blacklist=bound_bl,
            max_iterations=4,
            output_dir=tmp_path / "runner_out",
        )
        assert cfg["flashmimic"].get("source_core_sha256") is None
        res = validate_training_config(cfg, require_runnable=True)
        assets = AssetSpec(
            backend="native",
            motion_store_dir=mmap_dir,
            motion_manifest_path=store_dir / "manifest.json",
            use_cuda_graph=False,
        )
        ref, ends, clip_ids = _resolve_assets_motion(res, assets, "cpu")
        sampler, _ = _build_verified_sampler(res, ref, ends, assets, corpus_clip_ids=clip_ids, device="cpu")
        assert type(sampler).__name__ == "PrototypeCriticalSampling"

        class _StubWorld:
            def __init__(self, s) -> None:
                self.sampler = s
                self.acc_weight = torch.zeros(1)
                self._flashmimic_motion_load_s = 0.01
                self._flashmimic_integrity_mode = "header_only"
            def check(self) -> None:
                return None

        class _StubAgent:
            env_steps = 0
            updates = 0
            learning_starts = 0
            learner = None
            def advance(self, world, graph, overlap) -> None:
                self.env_steps += 1
                self.updates += 1

        on_start, on_log = train_cli._make_cli_progress_callbacks(
            tmp_path / "runner_out",
            backend="direct",
            config_arg="configs/g1_default.yaml",
            resolved=res,
            git_commit="testsha",
        )
        capsys.readouterr()
        runner = TrainingRunner(
            res,
            world=_StubWorld(sampler),
            graph=type("_G", (), {"replay": lambda self: None})(),
            agent=_StubAgent(),
            prefill_to_learning_starts=False,
            on_start=on_start,
            on_log=on_log,
        )
        runner.run(max_updates=1, output_dir=tmp_path / "runner_out")
        ready_out = capsys.readouterr().out
        assert "READY" in ready_out and "motion_load=" in ready_out and "integrity_mode=header_only" in ready_out

    # 4. Explicit wrong --source-core-sha256 MUST still fail closed!
    bad_rc = train_cli.main(
        [
            "--config", "configs/g1_default.yaml",
            "--core-index", str(core_p),
            "--source-core-sha256", "0" * 64,
            "--output-dir", str(tmp_path / "bad_sha"),
            "--validate-only",
        ]
    )
    assert bad_rc == 2


def test_g1_flat_blacklist_129785_source_to_129780_eligible_binding_preflight_and_runner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exact 129,785-row source manifest + 129,780-row core.eligible (omitting 5 jump drops)
    paired with real bundled configs/data/g1_flat_blacklist.json (350/350 match -> 129,430 active)
    in BOTH --validate-only AND TrainingRunner/_build_verified_sampler without --source-core-sha256.
    """
    import torch
    from flashmimic.engine.runner import TrainingRunner

    bl_path = REPO_ROOT / "configs/data/g1_flat_blacklist.json"
    bl_doc = json.loads(bl_path.read_text(encoding="utf-8"))
    total_src = int(bl_doc["total_source_clips"])
    dropped_src = {int(d["source_clip_id"]) for d in bl_doc["dropped_jump_clips"]}
    assert total_src == 129785 and dropped_src == {11803, 36340, 101545, 125100, 125101}

    src_name_by_idx = {
        int(sid): str(cid)
        for sid, cid in zip(bl_doc["source_clip_ids"], bl_doc["clip_ids"], strict=True)
    }
    for d in bl_doc["dropped_jump_clips"]:
        src_name_by_idx[int(d["source_clip_id"])] = str(d["clip_id"])

    clips = [
        {"id": src_name_by_idx.get(i, f"clip_{i:06d}"), "num_frames": 3, "fps": 50}
        for i in range(total_src)
    ]
    manifest_p = tmp_path / "manifest_129785.json"
    manifest_p.write_text(json.dumps({"schema": "unilab.sonic.motion", "version": 1, "clips": clips}), encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()

    eligible = [i for i in range(total_src) if i not in dropped_src]
    assert len(eligible) == 129780
    core_p = tmp_path / "core_v1.json"
    core_p.write_text(json.dumps({"manifest": manifest_sha, "eligible": eligible, "core": [0, 100, 12189]}), encoding="utf-8")

    # 1. --validate-only passes with exact 350 exclusions and 129,430 active clips (NO --source-core-sha256).
    capsys.readouterr()
    rc = train_cli.main(
        [
            "--config", "configs/g1_default.yaml",
            "--motion-manifest", str(manifest_p),
            "--core-index", str(core_p),
            "--clip-blacklist", str(bl_path),
            "--output-dir", str(tmp_path / "preflight_129785"),
            "--validate-only",
        ]
    )
    assert rc == 0
    val_doc = json.loads(capsys.readouterr().out)
    cm = val_doc["manifest"]["core_index_meta"]
    assert cm["eligible_count"] == 129780
    assert cm["excluded_clips"] == 350
    assert cm["active_clips"] == 129430

    # 2. TrainingRunner + _build_verified_sampler startup path matches preflight identically (129,430 active).
    cfg = load_config(
        "configs/g1_default.yaml",
        motion_manifest=manifest_p,
        core_index=core_p,
        clip_blacklist=bl_path,
        max_iterations=4,
        output_dir=tmp_path / "run_129785",
    )
    res = validate_training_config(cfg, require_runnable=True)
    ends_packed = np.arange(1, 129781, dtype=np.int64) * 3
    ref_stub = torch.zeros((int(ends_packed[-1]), 3), dtype=torch.float32)
    ref_stub[:, 2] = 0.78
    assets = AssetSpec(backend="native", motion_ref=ref_stub, motion_ends=ends_packed, motion_manifest_path=manifest_p)
    sampler, _ = _build_verified_sampler(res, ref_stub, ends_packed, assets, corpus_clip_ids=eligible, device="cpu")
    assert type(sampler).__name__ == "PrototypeCriticalSampling"
    assert sampler.num_total_clips == 129780
    assert sampler.num_excluded_clips == 350
    assert sampler.num_active_clips == 129430
    # Ensure TrainingRunner.__init__ accepts the resolved config & verified sampler without source_core_sha256.
    TrainingRunner(
        res,
        world=type("_W", (), {"sampler": sampler, "acc_weight": torch.zeros(1), "check": lambda self: None})(),
        graph=type("_G", (), {"replay": lambda self: None})(),
        agent=type("_A", (), {"env_steps": 0, "updates": 0, "learning_starts": 0, "learner": None})(),
        prefill_to_learning_starts=False,
    )

    # 3. Auto-fallback WITHOUT --core-index on the 129,785-row source manifest also resolves 350/350 via source_clip_ids.
    assert (
        train_cli.main(
            [
                "--config", "configs/g1_default.yaml",
                "--motion-manifest", str(manifest_p),
                "--clip-blacklist", str(bl_path),
                "--output-dir", str(tmp_path / "preflight_no_core"),
                "--validate-only",
            ]
        )
        == 0
    )

    # 4. Genuine name mismatch at source row 12189 (packed row 12188) MUST fail closed in BOTH preflight & runtime!
    clips_bad = list(clips)
    clips_bad[12189] = {"id": "wrong_clip_name_at_12189", "num_frames": 3, "fps": 50}
    bad_manifest_p = tmp_path / "manifest_129785_bad.json"
    bad_manifest_p.write_text(json.dumps({"schema": "unilab.sonic.motion", "version": 1, "clips": clips_bad}), encoding="utf-8")
    bad_core_p = tmp_path / "core_v1_bad.json"
    bad_core_p.write_text(
        json.dumps({"manifest": hashlib.sha256(bad_manifest_p.read_bytes()).hexdigest(), "eligible": eligible, "core": [0, 100]}),
        encoding="utf-8",
    )
    assert (
        train_cli.main(
            [
                "--config", "configs/g1_default.yaml",
                "--motion-manifest", str(bad_manifest_p),
                "--core-index", str(bad_core_p),
                "--clip-blacklist", str(bl_path),
                "--output-dir", str(tmp_path / "preflight_bad"),
                "--validate-only",
            ]
        )
        == 2
    )
    cfg_bad = load_config("configs/g1_default.yaml", motion_manifest=bad_manifest_p, core_index=bad_core_p, clip_blacklist=bl_path)
    with pytest.raises(ValueError, match="mismatch"):
        validate_training_config(cfg_bad, require_runnable=True)
    res_bad = validate_training_config(cfg_bad, verify_paths=False)
    assets_bad = AssetSpec(backend="native", motion_ref=ref_stub, motion_ends=ends_packed, motion_manifest_path=bad_manifest_p)
    with pytest.raises(ValueError, match="mismatch"):
        _build_verified_sampler(res_bad, ref_stub, ends_packed, assets_bad, corpus_clip_ids=eligible, device="cpu")
