"""Core RL, physics, actuation, and runtime invariants for FlashMimic."""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import torch

from flashmimic.algorithms.actors import build_actor_reflection_tables, build_resrms_actor, symmetrize_obs_normalizer_
from flashmimic.algorithms.builder import apply_fixed_reward_denominator
from flashmimic.algorithms.c51_per import gumbel_topk_resample
from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
from flashmimic.algorithms.vector_c51 import (
    apply_vector_c51,
    compute_channel_n_step_discounts,
    parse_vector_c51_config,
)
from flashmimic.config import load_config
from flashmimic.engine.acceleration_gate import (
    compute_ref_acc_gate_torch,
    parse_acceleration_gate_config,
    validate_engine_ctrl_dt,
)
from flashmimic.engine.dynamic_physics import (
    compute_clip_physics_dr_bounds,
    compute_excitation_bin_balance,
    parse_excitation_sampling_config,
    parse_physics_feasible_dr_config,
)
from flashmimic.engine.hardware_dr import (
    apply_xml_overrides,
    extra_model_batch_fields,
    parse_hardware_dr_config,
    substep_delay_cov_for_progress,
)
from flashmimic.algorithms.replay import InProcessDeviceReplayBuffer
from flashmimic.engine.fast_learner import fused_ring_add_step_data
from flashmimic.engine.motion import Sampling
from flashmimic.engine.runner import TrainingRunner, validate_training_config
from flashmimic.robots import G1

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sir_per_alpha_exponent_continuity_and_no_priority_inversion() -> None:
    priorities = torch.logspace(-1.0, 2.5, steps=128, dtype=torch.float32)
    cand = torch.arange(128, dtype=torch.int64)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    u_pre = torch.empty((1, 128), dtype=torch.float32).uniform_(1e-5, 1.0 - 1e-5, generator=gen)

    alpha = 0.6
    beta_t = torch.tensor(1.0, dtype=torch.float32)
    c0, w0, p0 = gumbel_topk_resample(cand, priorities, sample_size=32, alpha=alpha, beta_tensor=beta_t, uniform_mix=0.0, u_precomputed=u_pre)
    ce, we, _ = gumbel_topk_resample(cand, priorities, sample_size=32, alpha=alpha, beta_tensor=beta_t, uniform_mix=1e-9, u_precomputed=u_pre)
    assert torch.equal(c0, ce)
    assert float((we - w0).abs().max().item()) < 1e-5

    eff = (p0.double() ** alpha) * w0.double()
    assert float(((eff.max() - eff.min()) / eff.mean()).item()) < 1e-5

    _, w_a0, _ = gumbel_topk_resample(cand, priorities, sample_size=32, alpha=0.0, beta_tensor=beta_t, uniform_mix=0.0, u_precomputed=u_pre)
    torch.testing.assert_close(w_a0, torch.ones_like(w_a0), atol=1e-6, rtol=0.0)


def test_vector_c51_multi_horizon_gammas_scales_and_bounds() -> None:
    cfg = load_config("configs/g1_default.yaml")
    vc51 = parse_vector_c51_config(cfg["algo"]["algo_params"]["vector_c51"])
    assert vc51 is not None
    assert vc51.channel_gammas == (0.985, 0.96, 0.96, 0.96)
    assert vc51.channel_reward_scales == (0.48, 1.0, 1.0, 1.0)
    assert vc51.channel_v_bounds is not None and vc51.channel_v_bounds[0] == (-5.0, 12.0)

    nstep_active = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    ch_gammas = torch.tensor(vc51.channel_gammas, dtype=torch.float32)
    ch_powers = torch.stack([ch_gammas**k for k in range(4)], dim=0)
    bootstrap_bk, mid_bmk = compute_channel_n_step_discounts(nstep_active, ch_powers)
    torch.testing.assert_close(bootstrap_bk[0], ch_gammas**3, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(bootstrap_bk[1], ch_gammas**2, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(mid_bmk[1, 1], torch.zeros_like(ch_gammas), atol=1e-6, rtol=0.0)

    learner = SonicFlashSACLearner(
        obs_dim=32, action_dim=29, critic_obs_dim=32, device="cpu", use_amp=False, use_compile=False,
        gamma=0.96, n_step=3, actor_hidden_dim=32, critic_hidden_dim=32, actor_num_blocks=1, critic_num_blocks=1,
    )
    apply_vector_c51(learner, cfg["algo"]["algo_params"]["vector_c51"], robot_spec=G1)
    assert learner._vec_c51_discount_powers is not None and learner._vec_c51_discount_powers.shape == (4, 4)
    apply_fixed_reward_denominator(learner, 6.0)
    with pytest.raises(ValueError, match="channel_gammas"):
        learner.configure_gamma_ramp({"start_iteration": 10, "end_iteration": 20, "final_gamma": 0.98})


def test_exact_reflection_equivariance_and_normalizer_symmetry() -> None:
    torch.manual_seed(17)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim, action_dim=G1.dof, device="cpu", goal_dim=G1.goal_dim,
        hidden_dim=64, num_blocks=2, hyperspherical_norm=True, exact_reflection_equivariance=True,
    ).eval()
    obs_p, obs_s, act_p, act_s = build_actor_reflection_tables(obs_dim=G1.actor_dim, action_dim=G1.dof, robot_name=G1.name)
    obs_perm, obs_sign = torch.tensor(obs_p, dtype=torch.long), torch.tensor(obs_s, dtype=torch.float32)
    act_perm, act_sign = torch.tensor(act_p, dtype=torch.long), torch.tensor(act_s, dtype=torch.float32)

    obs = torch.randn(16, G1.actor_dim)
    with torch.inference_mode():
        mu, std = actor.get_mean_and_std(obs, training=False)
        mu_m, std_m = actor.get_mean_and_std(obs.index_select(-1, obs_perm) * obs_sign, training=False)
    torch.testing.assert_close(mu_m, mu.index_select(-1, act_perm) * act_sign, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(std_m, std.index_select(-1, act_perm), atol=1e-5, rtol=0.0)

    class _Norm:
        def __init__(self) -> None:
            self._mean = torch.randn(1, G1.actor_dim)
            self._var = torch.rand(1, G1.actor_dim) + 0.25
            self._std = torch.sqrt(self._var)

    norm = _Norm()
    symmetrize_obs_normalizer_(norm, obs_perm, obs_sign)
    torch.testing.assert_close(norm._mean, norm._mean.index_select(-1, obs_perm) * obs_sign, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(norm._std, norm._std.index_select(-1, obs_perm), atol=1e-6, rtol=0.0)


def test_lr_cosine_power_min_log_temp_acc_gate_dr_and_hardware_dr() -> None:
    learner = SonicFlashSACLearner(
        obs_dim=16, action_dim=6, critic_obs_dim=16, device="cpu", use_amp=False, use_compile=False,
        actor_hidden_dim=32, critic_hidden_dim=32, actor_num_blocks=1, critic_num_blocks=1,
        learning_rate_init=1e-4, learning_rate_peak=4e-4, learning_rate_end=4e-5,
        learning_rate_warmup_steps=10, learning_rate_decay_steps=110, lr_cosine_power=1.25,
        temp_initial_value=1e-4, min_log_temp=-6.35,
    )
    assert float(learner.temperature.log_temp.item()) == pytest.approx(-6.35, abs=1e-6)
    lr_fn = learner.critic_scheduler.lr_lambdas[0]
    expected_mid = 4e-5 + (4e-4 - 4e-5) * ((0.5 * (1.0 + math.cos(math.pi * 0.5))) ** 1.25)
    assert 4e-4 * float(lr_fn(60)) == pytest.approx(expected_mid, rel=1e-6)

    # Acceleration gate + physics-feasible DR + 3D excitation sampling.
    cfg_tight = parse_acceleration_gate_config({"enabled": True, "mode": "tight"})
    assert cfg_tight is not None and cfg_tight.tau == pytest.approx(1.20)
    with pytest.raises(ValueError, match="ctrl_dt"):
        validate_engine_ctrl_dt(0.0)

    width = 14 * 13 + 2 * G1.dof
    ref = torch.zeros((40, width), dtype=torch.float32)
    ref[:, 2] = 0.78
    ref[:, 3] = 1.0
    roles = G1.body_role_indices
    fl_z, fr_z = 13 * int(roles[3]) + 2, 13 * int(roles[4]) + 2
    ref[:20, fl_z] = ref[:20, fr_z] = 0.04
    ref[20:, 2] = 1.15
    ref[20:, fl_z] = ref[20:, fr_z] = 0.35
    ref[25:35, 7] = 6.0
    ref[25:35, 4] = ref[25:35, 3] = 0.707
    ends = torch.tensor([20, 40], dtype=torch.long)

    gates = compute_ref_acc_gate_torch(
        ref, ends, clip=torch.tensor([0, 1]), frame=torch.tensor([10, 28]), dof=G1.dof, cfg=cfg_tight, spec=G1
    )
    assert float(gates[0]) > 0.95 and float(gates[1]) < 0.05

    g1_cfg = load_config("configs/g1_default.yaml")
    dr_cfg = parse_physics_feasible_dr_config(g1_cfg["flashmimic"]["physics_feasible_dr"])
    assert dr_cfg is not None and dr_cfg.enabled is True
    min_mu, disable_wrist, _ = compute_clip_physics_dr_bounds(ref, ends, G1, dr_cfg)
    assert min_mu.shape == (2,) and disable_wrist.shape == (2,)

    exc_cfg = parse_excitation_sampling_config(g1_cfg["flashmimic"]["excitation_sampling"])
    assert exc_cfg is not None and exc_cfg.blend_with_2d == pytest.approx(0.70)
    bal, _ = compute_excitation_bin_balance(Sampling(ref, ends), ref, G1, exc_cfg)
    assert torch.isfinite(bal).all() and float(bal.sum()) > 0.0

    # Hardware DR XML overrides & substep delay schedule.
    real_cfg = load_config("configs/g1_real.yaml")
    hw_cfg = parse_hardware_dr_config(real_cfg["flashmimic"]["hardware_dr"])
    assert hw_cfg is not None and hw_cfg.any_enabled() and hw_cfg.substep_delay_dr is not None
    assert substep_delay_cov_for_progress(hw_cfg.substep_delay_dr, 1.0) == pytest.approx(hw_cfg.substep_delay_dr.target_cov)
    assert {"geom_solref", "actuator_gainprm", "actuator_forcerange"} <= set(extra_model_batch_fields(hw_cfg))

    xml_root = ET.fromstring(
        '<mujoco><default><default class="foot"><geom condim="3" friction="0.6 0.005 0.0001"/></default></default>'
        '<worldbody><geom name="floor" condim="3" friction="1.0 0.005 0.0001"/></worldbody></mujoco>'
    )
    apply_xml_overrides(xml_root, {"foot_condim": 4, "foot_torsional_friction": 0.007})
    assert xml_root.find(".//default[@class='foot']/geom").get("condim") == "4"
    assert xml_root.find(".//geom[@name='floor']").get("friction") == "1.0 0.007 0.0001"


def test_g1_xml_all_sole_geoms_have_priority_1() -> None:
    xml_path = REPO_ROOT / "src/flashmimic/assets/g1/g1_flashmimic.xml"
    root = ET.parse(xml_path).getroot()
    class_priority = {}
    for default_elem in root.iter("default"):
        cls = default_elem.get("class")
        if cls in ("foot", "foot_capsule"):
            geom_def = default_elem.find("geom")
            assert geom_def is not None and geom_def.get("priority") == "1"
            class_priority[cls] = 1
    assert class_priority == {"foot": 1, "foot_capsule": 1}
    sole_geoms = [g for g in root.iter("geom") if g.get("name") and g.get("class") in ("foot", "foot_capsule")]
    assert sum(1 for g in sole_geoms if g.get("name", "").startswith("left_foot")) == 11
    assert sum(1 for g in sole_geoms if g.get("name", "").startswith("right_foot")) == 11


def test_replay_fp16_overflow_latches_nonfinite_guard() -> None:
    ring = InProcessDeviceReplayBuffer(
        capacity=8, num_envs=2, obs_dim=4, action_dim=2, critic_dim=4,
        sample_count=4, batch_size=2, device="cpu", storage_dtype="float16", vec_reward_dim=4,
    )

    class _W:
        def __init__(self, nxt_val: float) -> None:
            self.units = torch.zeros((2, 2), dtype=torch.float32)
            self.rew = torch.zeros((2,), dtype=torch.float32)
            self.channels = torch.zeros((2, 4), dtype=torch.float32)
            self.term = torch.zeros((2,), dtype=torch.float32)
            self.done = torch.zeros((2,), dtype=torch.bool)
            self.timeout = torch.zeros((2,), dtype=torch.bool)
            self.obs = torch.full((2, 4), nxt_val, dtype=torch.float32)
            self.critic = torch.zeros((2, 4), dtype=torch.float32)
            self.terminal_obs = torch.zeros((2, 4), dtype=torch.float32)
            self.terminal_critic = torch.zeros((2, 4), dtype=torch.float32)

    fused_ring_add_step_data(ring, torch.zeros((2, 4)), torch.zeros((2, 4)), _W(70000.0))
    assert "next_obs" in ring.nonfinite_fields()
    with pytest.raises(FloatingPointError, match="next_obs"):
        ring.check_nonfinite(context="fp16_overflow")


def test_actor_skip_watchdog_real_cpu_update_actor_and_runner_stop(tmp_path: Path) -> None:
    torch.manual_seed(7)
    learner = SonicFlashSACLearner(
        obs_dim=16, action_dim=4, critic_obs_dim=16, device="cpu", use_amp=False, use_compile=False,
        actor_hidden_dim=32, critic_hidden_dim=32, actor_num_blocks=1, critic_num_blocks=1,
        num_atoms=11, critic_min_v=-2.0, critic_max_v=2.0,
    )
    batch = {
        "obs": torch.randn(8, 16),
        "next_obs": torch.randn(8, 16),
        "actions": torch.randn(8, 4).clamp(-0.9, 0.9),
        "critic": torch.randn(8, 16),
    }
    p0 = next(learner.actor.parameters())

    learner.update_actor(batch, read_metrics=True)
    assert learner.actor_skip_stats() == (0, 0)
    assert int(learner.actor_optimizer.state[p0]["step"].item()) == 1

    # Non-finite gradient skips optimizer step with 0 parameter delta.
    snap = [p.detach().clone() for p in learner.actor.parameters()]
    hook = p0.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        learner.update_actor(batch, read_metrics=True)
    finally:
        hook.remove()
    assert learner.actor_skip_stats() == (1, 1)
    assert max(float((p.detach() - b).abs().max().item()) for p, b in zip(learner.actor.parameters(), snap)) == 0.0

    # Runner watchdog stops cleanly once consecutive skips reach limit.
    cfg = load_config("configs/g1_rtx5090_32gb.yaml", max_iterations=10)
    res = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)

    class _DummyWorld:
        def __init__(self) -> None:
            self.acc_weight = torch.zeros(1)
            ref_d = torch.zeros((100, 10), dtype=torch.float32)
            ref_d[:, 2] = 0.8
            self.sampler = Sampling(ref_d, np.array([50, 100], dtype=np.int64))
        def check(self) -> None:
            return None

    class _DummyAgent:
        env_steps = 0
        updates = 0
        learning_starts = 0
        learner = type("_FL", (), {"actor_skip_stats": staticmethod(lambda: (5, 5))})()
        def advance(self, world, graph, overlap) -> None:
            self.env_steps += 1
            self.updates += 1

    runner = TrainingRunner(
        res, world=_DummyWorld(), graph=type("_G", (), {"replay": lambda self: None})(),
        agent=_DummyAgent(), prefill_to_learning_starts=False, log_interval_env_steps=1, max_actor_skip_streak=3,
    )
    with pytest.raises(RuntimeError, match="Silent actor-freeze watchdog"):
        runner.run(max_updates=5, output_dir=tmp_path / "wd_out")
