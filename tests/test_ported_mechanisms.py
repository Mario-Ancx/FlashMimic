"""Mathematical & parity unit tests for finalized training mechanisms ported to flashmimic."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from flashmimic.algorithms.actors import (
    build_actor_reflection_tables,
    build_resrms_actor,
    symmetrize_obs_normalizer_,
)
from flashmimic.algorithms.checkpoint import ACTOR_PACK_SCHEMA, load_actor_checkpoint
from flashmimic.algorithms.builder import apply_fixed_reward_denominator
from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
from flashmimic.algorithms.replay import (
    InProcessDeviceReplayBuffer,
    REPLAY_NONFINITE_REWARDS,
    decode_replay_nonfinite_mask,
)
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
from flashmimic.engine.fast_learner import (
    _extract_scalar_reward_tensor,
    _fused_ring_add_step_eager,
)
from flashmimic.engine.hardware_dr import (
    apply_xml_overrides,
    extra_model_batch_fields,
    parse_hardware_dr_config,
    substep_delay_cov_for_progress,
)
from flashmimic.engine.motion import Sampling
from flashmimic.engine.runner import validate_training_config
from flashmimic.robots import G1, T800

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_CONTRACT = REPO_ROOT / ".agents/skills/flashmimic/scripts/check_contract.py"


def test_vector_c51_multi_horizon_gammas_scales_and_bounds() -> None:
    cfg = load_config("configs/g1_default.yaml")
    vc51 = parse_vector_c51_config(cfg["algo"]["algo_params"]["vector_c51"])
    assert vc51 is not None
    assert vc51.channel_gammas == (0.985, 0.96, 0.96, 0.96)
    assert vc51.channel_reward_scales == (0.48, 1.0, 1.0, 1.0)
    assert vc51.channel_v_bounds is not None
    assert vc51.channel_v_bounds[0] == (-5.0, 12.0)

    nstep_active = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    ch_gammas = torch.tensor(vc51.channel_gammas, dtype=torch.float32)
    ch_powers = torch.stack([ch_gammas**k for k in range(4)], dim=0)  # (4, 4)
    bootstrap_bk, mid_bmk = compute_channel_n_step_discounts(nstep_active, ch_powers)
    assert bootstrap_bk.shape == (2, 4)
    assert mid_bmk.shape == (2, 2, 4)
    torch.testing.assert_close(bootstrap_bk[0], ch_gammas**3, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(bootstrap_bk[1], ch_gammas**2, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(mid_bmk[0, 0], ch_gammas, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(mid_bmk[0, 1], ch_gammas**2, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(mid_bmk[1, 1], torch.zeros_like(ch_gammas), atol=1e-6, rtol=0.0)

    # Verify apply_vector_c51 wires 2D per-channel discount/scale into a CPU learner.
    learner = SonicFlashSACLearner(
        obs_dim=32,
        action_dim=29,
        critic_obs_dim=32,
        device="cpu",
        use_amp=False,
        use_compile=False,
        gamma=0.96,
        n_step=3,
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        actor_num_blocks=1,
        critic_num_blocks=1,
    )
    apply_vector_c51(learner, cfg["algo"]["algo_params"]["vector_c51"], robot_spec=G1)
    assert learner._vec_c51_channel_gammas is not None
    torch.testing.assert_close(
        learner._vec_c51_channel_gammas,
        torch.tensor([0.985, 0.96, 0.96, 0.96], dtype=torch.float32),
        atol=1e-6,
        rtol=0.0,
    )
    assert learner._vec_c51_channel_reward_scales is not None
    torch.testing.assert_close(
        learner._vec_c51_channel_reward_scales,
        torch.tensor([[0.48, 1.0, 1.0, 1.0]], dtype=torch.float32),
        atol=1e-6,
        rtol=0.0,
    )
    assert learner._vec_c51_discount_powers is not None
    assert learner._vec_c51_discount_powers.shape == (4, 4)

    # Gamma ramp must reject conflicting multi-horizon channel_gammas.
    apply_fixed_reward_denominator(learner, 6.0)
    with pytest.raises(ValueError, match="channel_gammas"):
        learner.configure_gamma_ramp({"start_iteration": 10, "end_iteration": 20, "final_gamma": 0.98})


def test_exact_reflection_equivariance_symmetry_normalizer_and_onnx_parity(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    sys.path.insert(0, str(REPO_ROOT / "deploy"))
    import export_onnx as exporter

    torch.manual_seed(17)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        device="cpu",
        goal_dim=G1.goal_dim,
        hidden_dim=64,
        num_blocks=2,
        hyperspherical_norm=True,
        exact_reflection_equivariance=True,
    ).eval()

    obs_perm_l, obs_sign_l, act_perm_l, act_sign_l = build_actor_reflection_tables(
        obs_dim=G1.actor_dim, action_dim=G1.dof, robot_name=G1.name
    )
    obs_perm = torch.tensor(obs_perm_l, dtype=torch.long)
    obs_sign = torch.tensor(obs_sign_l, dtype=torch.float32)
    act_perm = torch.tensor(act_perm_l, dtype=torch.long)
    act_sign = torch.tensor(act_sign_l, dtype=torch.float32)
    obs = torch.randn(16, G1.actor_dim, dtype=torch.float32)
    obs_mirrored = obs.index_select(-1, obs_perm) * obs_sign

    with torch.inference_mode():
        mu, std = actor.get_mean_and_std(obs, training=False)
        mu_m, std_m = actor.get_mean_and_std(obs_mirrored, training=False)

    expected_mu_m = mu.index_select(-1, act_perm) * act_sign
    expected_std_m = std.index_select(-1, act_perm)
    torch.testing.assert_close(mu_m, expected_mu_m, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(std_m, expected_std_m, atol=1e-5, rtol=0.0)

    # Symmetrized obs normalizer must satisfy mean(M(o)) == sign * mean(o)[perm] and std(M(o)) == std(o)[perm].
    class _DummyNorm:
        def __init__(self) -> None:
            self._mean = torch.randn(1, G1.actor_dim, dtype=torch.float32)
            self._var = torch.rand(1, G1.actor_dim, dtype=torch.float32) + 0.25
            self._std = torch.sqrt(self._var)

    norm = _DummyNorm()
    symmetrize_obs_normalizer_(norm, obs_perm, obs_sign)
    torch.testing.assert_close(
        norm._mean, norm._mean.index_select(-1, obs_perm) * obs_sign, atol=1e-6, rtol=0.0
    )
    torch.testing.assert_close(
        norm._var, norm._var.index_select(-1, obs_perm), atol=1e-6, rtol=0.0
    )
    torch.testing.assert_close(
        norm._std, norm._std.index_select(-1, obs_perm), atol=1e-6, rtol=0.0
    )

    # Verify ONNX export + ORT parity < 2e-6 on equivariant actor.
    cfg = load_config("configs/g1_default.yaml")
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=2)
    ckpt = tmp_path / "equiv_actor.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "actor": actor.state_dict(),
            "obs_normalizer": {
                "_mean": norm._mean,
                "_std": norm._std,
                "count": torch.tensor(500, dtype=torch.int64),
            },
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {
                    "goal_dim": G1.goal_dim,
                    "hidden_dim": 64,
                    "num_blocks": 2,
                    "hyperspherical_norm": True,
                    "exact_reflection_equivariance": True,
                },
                "obs_dim": G1.actor_dim,
                "action_dim": G1.dof,
            },
            "portable_run_config": {"config": cfg},
        },
        ckpt,
    )
    out_dir = tmp_path / "exported_equiv"
    rc = exporter.main(["--checkpoint", str(ckpt), "--output-dir", str(out_dir), "--verify-samples", "16"])
    assert rc == 0
    rep = json.loads((out_dir / "export_report.json").read_text(encoding="utf-8"))
    assert rep["gate1_policy_random"]["max_abs_err"]["actions"] < 2e-6

    sess = ort.InferenceSession(str(out_dir / "exported/policy.onnx"), providers=["CPUExecutionProvider"])
    restored = load_actor_checkpoint(ckpt, device="cpu")
    probe = torch.randn(1, G1.actor_dim, dtype=torch.float32)
    ort_act = sess.run(["actions"], {"obs": probe.numpy()})[0]
    pt_act = restored.deterministic_action(probe).numpy()
    assert float(np.max(np.abs(ort_act - pt_act))) < 2e-6


def test_lr_cosine_power_and_min_log_temp_clamp() -> None:
    learner = SonicFlashSACLearner(
        obs_dim=16,
        action_dim=6,
        critic_obs_dim=16,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        actor_num_blocks=1,
        critic_num_blocks=1,
        learning_rate_init=1e-4,
        learning_rate_peak=4e-4,
        learning_rate_end=4e-5,
        learning_rate_warmup_steps=10,
        learning_rate_decay_steps=110,
        lr_cosine_power=1.25,
        temp_initial_value=1e-4,  # log(1e-4) = -9.21 < -6.35 -> must clamp at init!
        min_log_temp=-6.35,
    )
    assert float(learner.temperature.log_temp.item()) == pytest.approx(-6.35, abs=1e-6)

    # Verify exact powered-cosine midpoint at step=60 (progress = (60-10)/(110-10) = 0.5).
    lr_fn = learner.critic_scheduler.lr_lambdas[0]
    lr_mid = 4e-4 * float(lr_fn(60))
    expected_mid = 4e-5 + (4e-4 - 4e-5) * ((0.5 * (1.0 + math.cos(math.pi * 0.5))) ** 1.25)
    assert lr_mid == pytest.approx(expected_mid, rel=1e-6)
    assert 4e-4 * float(lr_fn(10)) == pytest.approx(4e-4, rel=1e-6)
    assert 4e-4 * float(lr_fn(110)) == pytest.approx(4e-5, rel=1e-6)


def test_acceleration_gate_tight_physics_dr_and_excitation_sampling() -> None:
    cfg_tight = parse_acceleration_gate_config({"enabled": True, "mode": "tight"})
    assert cfg_tight is not None
    assert cfg_tight.tau == pytest.approx(1.20)
    assert cfg_tight.power == pytest.approx(4.0)
    assert cfg_tight.w_min == pytest.approx(0.0)
    assert cfg_tight.window_back == 4
    assert cfg_tight.window_fwd == 12
    assert cfg_tight.airborne_foot_z == pytest.approx(0.16)
    assert cfg_tight.tilt_r22_max == pytest.approx(0.65)
    assert cfg_tight.gate_upright_swing_foot is True

    with pytest.raises(ValueError, match="ctrl_dt"):
        validate_engine_ctrl_dt(0.0)

    # Synthetic 2-clip packed ref table (14 bodies * 13 + 29*2 = 240 cols):
    # Clip 0 (steady standing): gate stays near 1.0.
    # Clip 1 (high joint & root acceleration + airborne): gate attenuates toward 0.0.
    width = 14 * 13 + 2 * G1.dof
    ref = torch.zeros((40, width), dtype=torch.float32)
    ref[:, 2] = 0.78  # root z
    ref[:, 3] = 1.0  # identity root quat w
    roles = G1.body_role_indices
    fl_z, fr_z = 13 * int(roles[3]) + 2, 13 * int(roles[4]) + 2
    ref[:20, fl_z] = 0.04
    ref[:20, fr_z] = 0.04
    # Clip 1: sudden airborne + large root velocity jump + tilted pelvis
    ref[20:, 2] = 1.15
    ref[20:, fl_z] = 0.35
    ref[20:, fr_z] = 0.35
    ref[25:35, 7] = 6.0  # 6 m/s jump over 1 step -> 300 m/s^2
    ref[25:35, 4] = 0.707  # 90 deg roll -> r22 = 0 < 0.65
    ref[25:35, 3] = 0.707
    ends = torch.tensor([20, 40], dtype=torch.long)

    gates = compute_ref_acc_gate_torch(
        ref,
        ends,
        clip=torch.tensor([0, 1], dtype=torch.long),
        frame=torch.tensor([10, 28], dtype=torch.long),
        dof=G1.dof,
        cfg=cfg_tight,
        spec=G1,
    )
    assert float(gates[0]) > 0.95
    assert float(gates[1]) < 0.05

    # Physics-feasible DR bounds: airborne/high-accel clip raises min_friction above 0.
    dr_cfg = parse_physics_feasible_dr_config(load_config("configs/g1_default.yaml")["flashmimic"]["physics_feasible_dr"])
    assert dr_cfg is not None and dr_cfg.enabled is True
    min_mu, disable_wrist, stats = compute_clip_physics_dr_bounds(ref, ends, G1, dr_cfg)
    assert min_mu.shape == (2,)
    assert disable_wrist.shape == (2,)
    assert float(min_mu[0]) == pytest.approx(0.0)
    assert float(min_mu[1]) >= 0.0
    assert stats["num_clips"] == 2

    # 3D excitation-weighted sampling: exact 70/30 blend (blend_with_2d=0.70) produces normalized finite weights.
    exc_cfg = parse_excitation_sampling_config(load_config("configs/g1_default.yaml")["flashmimic"]["excitation_sampling"])
    assert exc_cfg is not None and exc_cfg.enabled is True
    assert exc_cfg.blend_with_2d == pytest.approx(0.70)
    sampler = Sampling(ref, ends)
    bal, exc_stats = compute_excitation_bin_balance(sampler, ref, G1, exc_cfg)
    assert bal.shape == sampler.sizes.shape
    assert torch.isfinite(bal).all()
    assert float(bal.sum()) > 0.0
    assert isinstance(exc_stats, dict) and len(exc_stats) > 0


def test_hardware_dr_config_xml_overrides_and_substep_delay() -> None:
    real_cfg = load_config("configs/g1_real.yaml")
    hw_cfg = parse_hardware_dr_config(real_cfg["flashmimic"]["hardware_dr"])
    assert hw_cfg is not None and hw_cfg.any_enabled() is True
    assert hw_cfg.substep_delay_dr is not None
    assert substep_delay_cov_for_progress(hw_cfg.substep_delay_dr, 0.0) == pytest.approx(
        hw_cfg.substep_delay_dr.start_cov
    )
    assert substep_delay_cov_for_progress(hw_cfg.substep_delay_dr, 1.0) == pytest.approx(
        hw_cfg.substep_delay_dr.target_cov
    )
    fields = extra_model_batch_fields(hw_cfg)
    assert "geom_solref" in fields
    assert "actuator_gainprm" in fields
    assert "actuator_forcerange" in fields

    # Verify apply_xml_overrides updates foot_condim=4 and foot_torsional_friction=0.005 on MJCF.
    xml_root = ET.fromstring(
        """
        <mujoco>
          <default><default class="foot"><geom condim="3" friction="0.6 0.005 0.0001"/></default></default>
          <worldbody>
            <geom name="floor" condim="3" friction="1.0 0.005 0.0001"/>
            <body name="foot"><geom class="foot" friction="0.8 0.005 0.0001"/></body>
          </worldbody>
        </mujoco>
        """
    )
    apply_xml_overrides(xml_root, {"foot_condim": 4, "foot_torsional_friction": 0.007})
    assert xml_root.find(".//default[@class='foot']/geom").get("condim") == "4"
    assert xml_root.find(".//default[@class='foot']/geom").get("friction") == "0.6 0.007 0.0001"
    assert xml_root.find(".//geom[@name='floor']").get("condim") == "4"
    assert xml_root.find(".//geom[@name='floor']").get("friction") == "1.0 0.007 0.0001"

    # Verify g1_real.yaml action decoder & training params match finalized hardware preset.
    jp = real_cfg["env"]["actions"]["joint_pos"]
    assert jp["normalized_action_gain"] == pytest.approx(2.0)
    assert jp["normalized_action_gain_max"] == pytest.approx(3.2)
    assert jp["reference_velocity_feedforward"] == pytest.approx(0.032)
    assert jp["foot_condim"] == 4
    assert real_cfg["algo"]["algo_params"]["min_log_temp"] == pytest.approx(-6.35)


def test_replay_nonfinite_fail_closed_guard_and_bound_method_rejection() -> None:
    channels = torch.ones((4, 4), dtype=torch.float32)

    class _MethodWorld:
        def rewards(self):
            return torch.ones(4)

    class _TensorWorld:
        def __init__(self, r: torch.Tensor) -> None:
            self.rewards = r

    # Bound method TrainingEngine.rewards must NEVER be treated as a reward tensor.
    assert _extract_scalar_reward_tensor(_MethodWorld(), channels) is None
    t_rew = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    extracted = _extract_scalar_reward_tensor(_TensorWorld(t_rew), channels)
    assert extracted is not None
    torch.testing.assert_close(extracted, t_rew)

    # Default clamp_finite_rewards_in_replay MUST be False (fail-closed, zero NaN washing!).
    ring = InProcessDeviceReplayBuffer(
        capacity=32,
        num_envs=4,
        obs_dim=8,
        action_dim=4,
        critic_dim=8,
        sample_count=4,
        batch_size=4,
        device=torch.device("cpu"),
        vec_reward_dim=4,
    )
    assert ring._clamp_finite_rewards_in_replay is False

    class _NanWorld:
        def __init__(self) -> None:
            self.units = torch.zeros((4, 4), dtype=torch.float32)
            self.channels = torch.ones((4, 4), dtype=torch.float32)
            self.channels[2, 1] = float("nan")
            self.rewards = torch.ones((4,), dtype=torch.float32)
            self.rewards[2] = float("nan")
            self.obs = torch.zeros((4, 8), dtype=torch.float32)
            self.terminal_obs = torch.zeros((4, 8), dtype=torch.float32)
            self.critic = torch.zeros((4, 8), dtype=torch.float32)
            self.terminal_critic = torch.zeros((4, 8), dtype=torch.float32)
            self.done = torch.zeros((4,), dtype=torch.bool)
            self.timeout = torch.zeros((4,), dtype=torch.bool)

    prev_o = torch.zeros((4, 8), dtype=torch.float32)
    prev_c = torch.zeros((4, 8), dtype=torch.float32)
    _fused_ring_add_step_eager(ring, prev_o, prev_c, _NanWorld())

    # NaN must NOT be silently washed to zero, and check_nonfinite MUST raise!
    assert torch.isnan(ring._gpu_vec_rewards[2, 1]).item() is True
    assert "rewards" in decode_replay_nonfinite_mask(int(ring._nonfinite_field_mask.item()))
    assert int(ring._nonfinite_field_mask.item()) & REPLAY_NONFINITE_REWARDS
    with pytest.raises(FloatingPointError, match="non-finite"):
        ring.check_nonfinite(context="unit_test")


def test_p1_2_fp16_storage_overflow_latches_nonfinite_cpu() -> None:
    """P1-2: FP32 values overflowing FP16 (>65504.0, e.g. 65520.0 / 70000.0) latch nonfinite_fields()."""
    from flashmimic.engine.fast_learner import fused_ring_add_step_data

    def _make_world(obs_val: float, prev_obs_val: float = 0.0, act_val: float = 0.0, critic_val: float = 0.0):
        class _W:
            pass

        w = _W()
        w.units = torch.zeros((4, 4), dtype=torch.float32)
        w.units[0, 0] = act_val
        w.channels = torch.zeros((4, 4), dtype=torch.float32)
        w.obs = torch.zeros((4, 8), dtype=torch.float32)
        w.obs[0, 0] = obs_val
        w.terminal_obs = torch.zeros((4, 8), dtype=torch.float32)
        w.critic = torch.zeros((4, 8), dtype=torch.float32)
        w.critic[0, 0] = critic_val
        w.terminal_critic = torch.zeros((4, 8), dtype=torch.float32)
        w.done = torch.zeros((4,), dtype=torch.bool)
        w.timeout = torch.zeros((4,), dtype=torch.bool)
        po = torch.zeros((4, 8), dtype=torch.float32)
        po[0, 0] = prev_obs_val
        pc = torch.zeros((4, 8), dtype=torch.float32)
        return w, po, pc

    def _make_ring(clamp: bool = False) -> InProcessDeviceReplayBuffer:
        return InProcessDeviceReplayBuffer(
            capacity=32,
            num_envs=4,
            obs_dim=8,
            action_dim=4,
            critic_dim=8,
            sample_count=4,
            batch_size=4,
            device=torch.device("cpu"),
            storage_dtype="float16",
            vec_reward_dim=4,
            clamp_finite_rewards_in_replay=clamp,
        )

    # 1. Exact FP16 max 65504.0 is valid -> zero latch.
    r_ok = _make_ring()
    w_ok, po_ok, pc_ok = _make_world(obs_val=65504.0, prev_obs_val=-65504.0)
    fused_ring_add_step_data(r_ok, po_ok, pc_ok, w_ok)
    assert r_ok.nonfinite_fields() == []
    assert not r_ok.has_nonfinite_latch()

    # 2. Boundary overflow 65520.0 and 70000.0 MUST latch ['next_obs'] and raise on check_nonfinite().
    for bad_val in (65520.0, 70000.0, -70000.0):
        r_ov = _make_ring()
        w_ov, po_ov, pc_ov = _make_world(obs_val=bad_val)
        fused_ring_add_step_data(r_ov, po_ov, pc_ov, w_ov)
        assert r_ov.nonfinite_fields() == ["next_obs"], f"failed for {bad_val}: {r_ov.nonfinite_fields()}"
        assert r_ov.has_nonfinite_latch()
        with pytest.raises(FloatingPointError, match="next_obs"):
            r_ov.check_nonfinite(context="fp16_overflow_test")

    # 3. prev_obs overflow latches ['obs']; actions overflow latches ['actions']; critic latches ['next_critic'].
    r_po = _make_ring()
    w_po, po_po, pc_po = _make_world(obs_val=0.0, prev_obs_val=70000.0)
    fused_ring_add_step_data(r_po, po_po, pc_po, w_po)
    assert r_po.nonfinite_fields() == ["obs"]

    r_act = _make_ring()
    w_act, po_act, pc_act = _make_world(obs_val=0.0, act_val=70000.0)
    fused_ring_add_step_data(r_act, po_act, pc_act, w_act)
    assert r_act.nonfinite_fields() == ["actions"]

    r_cr = _make_ring()
    w_cr, po_cr, pc_cr = _make_world(obs_val=0.0, critic_val=70000.0)
    fused_ring_add_step_data(r_cr, po_cr, pc_cr, w_cr)
    assert r_cr.nonfinite_fields() == ["next_critic"]

    # 4. Opt-in clamp_finite_rewards_in_replay=True clamps finite 70000.0 to 60000.0 (valid FP16), zero latch.
    r_clamp = _make_ring(clamp=True)
    w_c, po_c, pc_c = _make_world(obs_val=70000.0)
    fused_ring_add_step_data(r_clamp, po_c, pc_c, w_c)
    assert r_clamp.nonfinite_fields() == []

    # 5. Direct replay.add_step(...) path also rejects FP16 overflow on CPU.
    r_add = _make_ring()
    obs_bad = torch.zeros((4, 8), dtype=torch.float32)
    obs_bad[0, 0] = 70000.0
    with pytest.raises(FloatingPointError, match="FP16 replay storage overflow"):
        r_add.add_step(
            obs=torch.zeros((4, 8), dtype=torch.float32),
            actions=torch.zeros((4, 4), dtype=torch.float32),
            rewards=torch.zeros((4,), dtype=torch.float32),
            next_obs=obs_bad,
            dones=torch.zeros((4,), dtype=torch.float32),
            truncated=torch.zeros((4,), dtype=torch.float32),
            critic=torch.zeros((4, 8), dtype=torch.float32),
            next_critic=torch.zeros((4, 8), dtype=torch.float32),
            vec_rewards=torch.zeros((4, 4), dtype=torch.float32),
        )
    assert r_add.nonfinite_fields() == ["next_obs"]


@pytest.mark.cuda
def test_p1_2_fp16_storage_overflow_latches_nonfinite_cuda_triton() -> None:
    """P1-2 GPU/Triton: on-device _ring_add_step_kernel latches FP16 overflow with zero per-step host syncs."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from flashmimic.engine.fast_learner import fused_ring_add_step_data

    dev = torch.device("cuda:0")

    def _make_ring() -> InProcessDeviceReplayBuffer:
        return InProcessDeviceReplayBuffer(
            capacity=32,
            num_envs=4,
            obs_dim=8,
            action_dim=4,
            critic_dim=8,
            sample_count=4,
            batch_size=4,
            device=dev,
            storage_dtype="float16",
            vec_reward_dim=4,
        )

    def _make_world(obs_val: float, prev_obs_val: float = 0.0):
        class _W:
            pass

        w = _W()
        w.units = torch.zeros((4, 4), dtype=torch.float32, device=dev)
        w.channels = torch.zeros((4, 4), dtype=torch.float32, device=dev)
        w.obs = torch.zeros((4, 8), dtype=torch.float32, device=dev)
        w.obs[0, 0] = obs_val
        w.terminal_obs = torch.zeros((4, 8), dtype=torch.float32, device=dev)
        w.critic = torch.zeros((4, 8), dtype=torch.float32, device=dev)
        w.terminal_critic = torch.zeros((4, 8), dtype=torch.float32, device=dev)
        w.done = torch.zeros((4,), dtype=torch.bool, device=dev)
        w.timeout = torch.zeros((4,), dtype=torch.bool, device=dev)
        po = torch.zeros((4, 8), dtype=torch.float32, device=dev)
        po[0, 0] = prev_obs_val
        pc = torch.zeros((4, 8), dtype=torch.float32, device=dev)
        return w, po, pc

    r_ok = _make_ring()
    w_ok, po_ok, pc_ok = _make_world(65504.0, -65504.0)
    fused_ring_add_step_data(r_ok, po_ok, pc_ok, w_ok)
    assert r_ok.nonfinite_fields() == []

    for bad_val in (65520.0, 70000.0):
        r_ov = _make_ring()
        w_ov, po_ov, pc_ov = _make_world(bad_val)
        fused_ring_add_step_data(r_ov, po_ov, pc_ov, w_ov)
        assert r_ov.nonfinite_fields() == ["next_obs"]
        with pytest.raises(FloatingPointError, match="next_obs"):
            r_ov.check_nonfinite(context="cuda_fp16_overflow")

    r_po = _make_ring()
    w_po, po_po, pc_po = _make_world(0.0, 70000.0)
    fused_ring_add_step_data(r_po, po_po, pc_po, w_po)
    assert r_po.nonfinite_fields() == ["obs"]


@pytest.mark.parametrize(
    "preset",
    [
        "g1_default.yaml",
        "g1_robust.yaml",
        "g1_real.yaml",
        "g1_terrain.yaml",
        "g1_l40s_45gb.yaml",
        "g1_rtx5090_32gb.yaml",
        "g1_rtx4090_24gb.yaml",
        "g1_rtx4090_48gb.yaml",
        "t800_default.yaml",
    ],
)
def test_all_nine_presets_pass_skill_check_contract_runnable(preset: str) -> None:
    cfg = load_config(preset)
    resolved = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
    assert resolved.is_runnable is True
    proc = subprocess.run(
        [
            sys.executable,
            str(CHECK_CONTRACT),
            "config",
            str(REPO_ROOT / "configs" / preset),
            "--base-config",
            str(REPO_ROOT / "configs/base.yaml"),
            "--allow-uniform-fallback",
            "--require-runnable",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"check_contract failed for {preset}:\n{proc.stdout}\n{proc.stderr}"
    if preset == "t800_default.yaml":
        assert resolved.robot_spec.name == T800.name
        assert cfg["flashmimic"]["exact_reflection_equivariance"] is False
    else:
        assert resolved.robot_spec.name == G1.name
        assert cfg["flashmimic"]["exact_reflection_equivariance"] is True
