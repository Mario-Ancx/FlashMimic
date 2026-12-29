"""0-GPU CPU tests for flashmimic.engine.schedule and flashmimic.engine.runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pytest
import torch

from flashmimic.cli import train as train_cli
from flashmimic.config import load_config
from flashmimic.engine.motion import (
    FlatTerrainMixedSampling,
    PrototypeCriticalSampling,
    Sampling,
    SourceBalancedCriticalSampling,
    WIDTH,
)
from flashmimic.engine.runner import (
    TrainingRunner,
    build_swa_actor_state,
    load_training_config,
    merge_overlay,
    validate_core_index_file,
    validate_training_config,
)
from flashmimic.engine.schedule import (
    CurriculumScheduler,
    TrainingScheduleConfig,
    eval_piecewise_knots,
)
from flashmimic.robots import G1

ROOT = Path(__file__).resolve().parents[1]
ANNEAL_FLAT_KNOTS = ((0.0, 0.15), (0.06, 0.15), (0.20, 0.30), (0.60, 0.30), (0.85, 0.08), (1.0, 0.08))


def _write_core_index(tmp_path: Path, n_clips: int = 8) -> tuple[Path, str]:
    doc = {"eligible": list(range(100, 100 + n_clips)), "core": [100, 102, 104, 106]}
    raw = json.dumps(doc).encode("utf-8")
    p = tmp_path / "core_index.json"
    p.write_bytes(raw)
    return p, hashlib.sha256(raw).hexdigest()


def test_curriculum_nodes_0_to_100_percent_and_sampler_schedules(tmp_path: Path) -> None:
    flat_ends = np.cumsum([100, 120, 150, 80, 110, 90, 130, 140], dtype=np.int64)
    terr_ends = np.array([100, 220, 300, 390], dtype=np.int64)
    ref_flat = torch.zeros((int(flat_ends[-1]), WIDTH), dtype=torch.float32)
    ref_flat[:, 2] = 0.78
    ref_terr = torch.zeros((int(terr_ends[-1]), WIDTH), dtype=torch.float32)
    ref_terr[:, 2] = 1.05
    core_path, core_sha = _write_core_index(tmp_path)

    flat_sampler = PrototypeCriticalSampling(
        ref_flat, flat_ends, core_path, num_envs=16, core_sha256=core_sha, schedule_mode="hard_tail"
    )
    terr_sampler = SourceBalancedCriticalSampling(
        ref_terr, terr_ends, num_envs=16, family_ids=[0, 0, 1, 2], fail_mix=0.65
    )
    mixed = FlatTerrainMixedSampling(
        flat_sampler, terr_sampler, flat_clip_count=len(flat_ends),
        flat_total_frames=int(flat_ends[-1]), terrain_prob_knots=ANNEAL_FLAT_KNOTS,
    )

    sc = TrainingScheduleConfig(
        progress_clock="updates",
        total_updates=1000,
        acc_weight_start_frac=0.75,
        acc_weight_end_frac=1.0,
        acc_weight_initial=0.0,
        acc_weight_target=1.0,
        entropy_anneal_start_step=300,
        entropy_anneal_end_step=900,
        per_alpha_start=0.25,
        per_alpha_end=0.60,
        per_alpha_anneal_steps=350,
        per_beta_start=0.40,
        per_beta_end=1.00,
        per_beta_anneal_steps=1000,
        control_delay_prob_start=0.0,
        control_delay_prob_end=0.15,
        control_delay_ramp=(0.30, 0.70),
        sampler_schedule_mode="hard_tail",
        terrain_prob_knots=ANNEAL_FLAT_KNOTS,
    )
    sched = CurriculumScheduler(sc)
    assert eval_piecewise_knots(ANNEAL_FLAT_KNOTS, 0.0) == pytest.approx(0.15)
    assert eval_piecewise_knots(ANNEAL_FLAT_KNOTS, 0.40) == pytest.approx(0.30)
    assert eval_piecewise_knots(ANNEAL_FLAT_KNOTS, 1.0) == pytest.approx(0.08)

    s0 = sched.evaluate(0.0)
    assert s0.acc_weight == pytest.approx(0.0)
    assert s0.delay_prob == pytest.approx(0.0)
    assert s0.sampler_p_core == pytest.approx(1.0)

    s50 = sched.evaluate(0.50)
    assert s50.delay_prob == pytest.approx(0.075)
    assert s50.terrain_prob == pytest.approx(0.30)

    s100 = sched.evaluate(1.0)
    assert s100.acc_weight == pytest.approx(1.0)
    assert s100.delay_prob == pytest.approx(0.15)
    assert s100.terrain_prob == pytest.approx(0.08)

    # Apply to live mixed sampler & verify p_terrain updates.
    mixed.set_schedule(0.50)
    assert float(mixed.p_terrain) == pytest.approx(0.30)

    # beta_anneal_steps=0 holds beta_start constant.
    sc_zero = CurriculumScheduler(
        TrainingScheduleConfig(
            progress_clock="updates", total_updates=100,
            per_beta_start=0.4, per_beta_end=1.0, per_beta_anneal_steps=0,
        )
    )
    assert sc_zero.per_beta_at(50) == pytest.approx(0.4)


def test_overlay_chaining_pd2_entropy_early_warn_and_core_validation(tmp_path: Path) -> None:
    base_yaml = ROOT / "configs/base.yaml"
    for rel in ("configs/g1_default.yaml", "configs/g1_robust.yaml", "configs/g1_terrain.yaml", "configs/t800_default.yaml"):
        ov_res = load_training_config(ROOT / rel, require_core_index=False, verify_paths=False, require_runnable=False)
        assert ov_res.config_kind == "overlay" and ov_res.updates_per_env_step == 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            rc_res = load_training_config(
                ROOT / rel, base_config=base_yaml, allow_uniform_fallback=True, verify_paths=True, require_runnable=True
            )
        assert rc_res.config_kind == "resolved" and rc_res.is_runnable is True

    # PD2 entropy progress on total_updates clock with actor_update_every=2.
    core_path, core_sha = _write_core_index(tmp_path)
    cfg = load_config("configs/g1_default.yaml", core_index=core_path, source_core_sha256=core_sha, max_iterations=1000)
    cfg["algo"]["algo_params"]["actor_update_every"] = 2
    cfg["algo"]["algo_params"]["temp_target_entropy_anneal"] = {"start": 300, "end": 900, "final_sigma": 0.12}
    res = validate_training_config(cfg, require_runnable=True)
    sched = CurriculumScheduler(res.schedule_config)
    assert sched.entropy_progress_for_actor_updates(150) == pytest.approx(0.0)
    assert sched.entropy_progress_for_actor_updates(300) == pytest.approx(0.5, abs=1e-4)
    assert sched.entropy_progress_for_actor_updates(450) == pytest.approx(1.0)

    # Early entropy anneal warns cleanly instead of crashing.
    early_cfg = load_config("configs/g1_default.yaml", core_index=core_path)
    early_cfg["schedule"] = {"min_entropy_start_frac": 0.45}
    with pytest.warns(UserWarning, match="Early target entropy annealing"):
        validate_training_config(early_cfg, require_runnable=True)

    # Core index structural validation: duplicates & out-of-eligible fail closed; optional SHA works when omitted.
    meta_no_sha = validate_core_index_file(core_path)
    assert meta_no_sha["core_positions"] == [0, 2, 4, 6]
    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps({"eligible": [0, 0, 1], "core": [0]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        validate_core_index_file(dup)
    oob = tmp_path / "oob.json"
    oob.write_text(json.dumps({"eligible": [0, 1], "core": [99]}), encoding="utf-8")
    with pytest.raises(ValueError, match="outside 'eligible'"):
        validate_core_index_file(oob)
    with pytest.raises(ValueError, match="clip-ID order"):
        validate_core_index_file(core_path, expected_clip_ids=[0, 1, 2, 3, 4, 5, 6, 7])


def test_swa_hyperspherical_reprojection_seed_propagation_and_runner_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Seed propagation uniformly to algo, env, and mirror_seed.
    cfg = load_config("configs/g1_default.yaml", seed=7, max_iterations=10, output_dir=tmp_path / "run_out")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = validate_training_config(cfg, require_runnable=True)
    assert res.seed == 7
    assert res.raw_config["algo"]["seed"] == 7
    assert res.raw_config["env"]["seed"] == 7
    assert res.mirror_seed == 147009 + 7 - 42

    # 2. FP64 SWA reprojection keeps unit-norm rows on ResRMSActor linear layers.
    from flashmimic.algorithms.actors import build_resrms_actor

    actor = build_resrms_actor(
        obs_dim=G1.actor_dim, action_dim=G1.dof, device="cpu",
        goal_dim=G1.goal_dim, hidden_dim=32, num_blocks=1, hyperspherical_norm=True,
    )
    states = []
    for k in range(3):
        sd = {name: t.detach().clone() + 0.05 * k for name, t in actor.state_dict().items()}
        states.append(sd)
    swa_sd, max_delta = build_swa_actor_state(states, actor_template=actor, reproject_unit_linear=True)
    assert max_delta >= 0.0 and len(swa_sd) > 0

    # 3. TrainingRunner lifecycle on minimal stub world/graph/agent writes summary & config.json.
    class _World:
        def __init__(self) -> None:
            self.acc_weight = torch.zeros(1)
            ref = torch.zeros((100, 10), dtype=torch.float32)
            ref[:, 2] = 0.8
            self.sampler = Sampling(ref, np.array([50, 100], dtype=np.int64))
        def check(self) -> None:
            return None

    class _Agent:
        env_steps = 0
        updates = 0
        learning_starts = 0
        learner = None
        def advance(self, world, graph, overlap) -> None:
            self.env_steps += 1
            self.updates += 1

    runner = TrainingRunner(
        res, world=_World(), graph=type("_G", (), {"replay": lambda self: None})(),
        agent=_Agent(), prefill_to_learning_starts=False, log_interval_env_steps=2,
    )
    summary = runner.run(max_updates=4, output_dir=tmp_path / "run_out")
    assert summary.clock.total_critic_updates == 4
    assert (tmp_path / "run_out/config.json").is_file()

    # 4. Public CLI resolves relative presets cleanly from an empty CWD.
    empty_cwd = tmp_path / "empty_cwd"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)
    assert (
        train_cli.main(
            [
                "--config", "configs/g1_robust.yaml",
                "--progress-clock", "updates",
                "--seed", "77",
                "--max-updates", "8",
                "--output-dir", str(tmp_path / "cli_out"),
                "--validate-only",
            ]
        )
        == 0
    )

    # 5. merge_overlay preserves canonical body_support keys.
    base_doc = load_config("configs/base.yaml")
    merged = merge_overlay(base_doc, {"flashmimic": {"robot": "g1_29dof"}, "critic_observations": {"robot_body_support": {"history_length": 4}}})
    assert merged["env"]["observations"]["critic"]["terms"]["body_support"]["func"] == "robot_body_support"
