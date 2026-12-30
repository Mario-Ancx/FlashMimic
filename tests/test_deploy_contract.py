"""Physical, numerical, safety, binary codec, ONNX parity, and Sim2Sim contract tests for G1 deployment."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from analyze_real_g1_log import compute_psd_band_fractions  # noqa: E402
from export_onnx import (  # noqa: E402
    DeterministicPolicyExportModule,
    DeterministicPolicyWithDecoderExportModule,
    FrozenEmpiricalNorm,
    _export_onnx_static,
    _verify_onnx_parity,
)
from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
    FlashMimicActionDecoder,
    FlashMimicObsBuilder,
    G1_HW_TORQUE_LIMIT_SDK,
    JOINT_TO_POLICY_ARR,
    POLICY_TO_JOINT_ARR,
    SLICE_ACTIONS,
    SLICE_BASE_ANG_VEL,
    SLICE_GRAVITY_DIR,
    SLICE_ROOT_ROTATION,
    SONIC_ACTION_SCALE_POLICY,
    SONIC_DEFAULT_JOINT_POS_SDK,
    SONIC_JOINT_IDS_MAP,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_LIMIT_LOW_SDK,
    SONIC_JOINT_ORDER,
    SONIC_JOINT_TO_POLICY,
    SONIC_KD_SDK,
    SONIC_KP_SDK,
    SONIC_POLICY_JOINT_ORDER,
    estimate_pd_torque_sdk,
    quat_mul,
    quat_normalize,
    read_motion_pack_bin,
    write_motion_pack_bin,
)
from flashmimic.algorithms.actors import build_resrms_actor  # noqa: E402
from flashmimic.algorithms.checkpoint import ACTOR_PACK_SCHEMA  # noqa: E402
from flashmimic.cli import export as cli_export  # noqa: E402
from flashmimic.config import load_config  # noqa: E402
from flashmimic.robots import G1  # noqa: E402


def test_joint_permutation_matches_unitree_rl_lab_and_roundtrips() -> None:
    expected = (
        0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
        16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
    )
    assert SONIC_JOINT_IDS_MAP == expected
    assert len(SONIC_JOINT_ORDER) == 29 and len(SONIC_POLICY_JOINT_ORDER) == 29
    x_sdk = np.arange(29, dtype=np.float32)
    np.testing.assert_array_equal(x_sdk[POLICY_TO_JOINT_ARR][JOINT_TO_POLICY_ARR], x_sdk)
    for sdk_id, name in enumerate(SONIC_JOINT_ORDER):
        assert SONIC_POLICY_JOINT_ORDER[SONIC_JOINT_TO_POLICY[sdk_id]] == name


def test_imu_t0_yaw_alignment_invariance_and_history_chronological_order() -> None:
    rng = np.random.default_rng(7)
    q_ref_0 = quat_normalize(np.asarray([0.96, 0.05, -0.08, 0.26], dtype=np.float32))
    q_ref_1 = quat_normalize(np.asarray([0.92, -0.04, 0.06, 0.38], dtype=np.float32))
    q_rob_0 = quat_normalize(np.asarray([0.95, 0.07, -0.06, 0.29], dtype=np.float32))
    q_rob_1 = quat_normalize(np.asarray([0.91, -0.02, 0.09, 0.40], dtype=np.float32))
    ang_vel = np.asarray([0.12, -0.34, 0.56], dtype=np.float32)
    q_sdk = SONIC_DEFAULT_JOINT_POS_SDK + rng.uniform(-0.1, 0.1, size=29).astype(np.float32)
    dq_sdk = rng.uniform(-0.5, 0.5, size=29).astype(np.float32)
    zeros29 = np.zeros(29, dtype=np.float32)
    goal = np.zeros(730, dtype=np.float32)

    base = FlashMimicObsBuilder(enable_yaw_alignment=True)
    obs0_base = base.reset(
        pelvis_quat_wxyz=q_rob_0, pelvis_ang_vel_b=ang_vel, joint_pos_sdk=q_sdk,
        joint_vel_sdk=dq_sdk, ref_root_quat_wxyz=q_ref_0, ref_joint_pos_policy=zeros29, goal_vec=goal,
    )
    obs1_base = base.update(
        pelvis_quat_wxyz=q_rob_1, pelvis_ang_vel_b=ang_vel, joint_pos_sdk=q_sdk,
        joint_vel_sdk=dq_sdk, last_physical_action_policy=zeros29,
        ref_root_quat_wxyz=q_ref_1, ref_joint_pos_policy=zeros29, goal_vec=goal,
    )
    for yaw_deg in (-145.0, 37.5, 179.0):
        half = 0.5 * math.radians(yaw_deg)
        q_z = np.asarray([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float32)
        rot = FlashMimicObsBuilder(enable_yaw_alignment=True)
        o0 = rot.reset(
            pelvis_quat_wxyz=quat_mul(q_z, q_rob_0), pelvis_ang_vel_b=ang_vel, joint_pos_sdk=q_sdk,
            joint_vel_sdk=dq_sdk, ref_root_quat_wxyz=q_ref_0, ref_joint_pos_policy=zeros29, goal_vec=goal,
        )
        o1 = rot.update(
            pelvis_quat_wxyz=quat_mul(q_z, q_rob_1), pelvis_ang_vel_b=ang_vel, joint_pos_sdk=q_sdk,
            joint_vel_sdk=dq_sdk, last_physical_action_policy=zeros29,
            ref_root_quat_wxyz=q_ref_1, ref_joint_pos_policy=zeros29, goal_vec=goal,
        )
        np.testing.assert_allclose(o0[SLICE_GRAVITY_DIR], obs0_base[SLICE_GRAVITY_DIR], atol=1e-5)
        np.testing.assert_allclose(o1[SLICE_ROOT_ROTATION], obs1_base[SLICE_ROOT_ROTATION], atol=1e-5)

    # Chronological history buffer and action clip at +-20.
    hist = FlashMimicObsBuilder(enable_yaw_alignment=False)
    q_id = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    o0 = hist.reset(
        pelvis_quat_wxyz=q_id, pelvis_ang_vel_b=np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
        joint_pos_sdk=SONIC_DEFAULT_JOINT_POS_SDK, joint_vel_sdk=zeros29,
        ref_root_quat_wxyz=q_id, ref_joint_pos_policy=zeros29, goal_vec=goal,
    )
    assert o0.shape == (ACTOR_OBS_DIM,)
    for k in range(10, 20):
        obs = hist.update(
            pelvis_quat_wxyz=q_id, pelvis_ang_vel_b=np.asarray([float(k), 0.0, 0.0], dtype=np.float32),
            joint_pos_sdk=SONIC_DEFAULT_JOINT_POS_SDK, joint_vel_sdk=zeros29,
            last_physical_action_policy=np.full(29, 25.0, dtype=np.float32),
            ref_root_quat_wxyz=q_id, ref_joint_pos_policy=zeros29, goal_vec=goal,
        )
    np.testing.assert_allclose(obs[SLICE_BASE_ANG_VEL].reshape(10, 3)[:, 0], np.arange(10, 20, dtype=np.float32))
    np.testing.assert_allclose(obs[SLICE_ACTIONS].reshape(10, 29)[-1], np.full(29, 20.0, dtype=np.float32))


def test_action_decoder_motion_pack_psd_and_onnx_gate1_parity(tmp_path: Path) -> None:
    dec = FlashMimicActionDecoder(
        ActionDecoderConfig(
            normalized_action_mode="reference_residual",
            normalized_action_gain=2.25,
            normalized_action_gain_max=4.5,
            reference_velocity_feedforward=0.0637,
            action_clip_value=20.0,
        )
    )
    q_ref = np.full(29, 0.25, dtype=np.float32)
    dq_ref = np.full(29, 1.5, dtype=np.float32)
    out = dec.decode(np.full(29, 0.5, dtype=np.float32), ref_joint_pos_policy=q_ref, ref_joint_vel_next_policy=dq_ref)
    expected = q_ref + 0.0637 * dq_ref + SONIC_ACTION_SCALE_POLICY * (2.25 * 0.5 + 2.25 * 0.125)
    np.testing.assert_allclose(out.joint_pos_target_policy, expected, atol=1e-5)

    # Hardware joint-limit + torque guard clamping.
    safe = FlashMimicActionDecoder(
        ActionDecoderConfig(
            enable_joint_limit_clamp=True, joint_limit_margin_rad=0.02,
            enable_torque_guard=True, torque_guard_ratio=0.90, use_hw_88nm_hip_pitch_limit=True,
        )
    )
    q_cur = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    dq_cur = np.zeros(29, dtype=np.float32)
    safe_out = safe.decode(
        np.ones(29, dtype=np.float32), ref_joint_pos_policy=np.full(29, 3.0, dtype=np.float32),
        ref_joint_vel_next_policy=dq_cur, current_joint_pos_sdk=q_cur, current_joint_vel_sdk=dq_cur,
    )
    assert safe_out.safety_clamped is True
    assert bool(np.all(safe_out.joint_pos_target_sdk >= SONIC_JOINT_LIMIT_LOW_SDK + 0.02 - 1e-5))
    assert bool(np.all(safe_out.joint_pos_target_sdk <= SONIC_JOINT_LIMIT_HIGH_SDK - 0.02 + 1e-5))
    tau = estimate_pd_torque_sdk(
        safe_out.joint_pos_target_sdk, q_cur, dq_cur,
        kp_sdk=SONIC_KP_SDK, kd_sdk=SONIC_KD_SDK, torque_limit_sdk=G1_HW_TORQUE_LIMIT_SDK,
    )
    assert bool(np.all(np.abs(tau) <= 0.90 * G1_HW_TORQUE_LIMIT_SDK + 1e-3))

    # Binary motion pack round-trip + analytical two-tone PSD.
    rng = np.random.default_rng(123)
    q = rng.standard_normal((32, 29)).astype(np.float32)
    dq = rng.standard_normal((32, 29)).astype(np.float32)
    quat = quat_normalize(rng.standard_normal((32, 4)).astype(np.float32))
    goal = rng.standard_normal((32, 730)).astype(np.float32)
    bp = tmp_path / "clip.bin"
    write_motion_pack_bin(bp, q_ref_policy=q, dq_ref_policy=dq, root_quat_ref_wxyz=quat, goal_vec=goal, fps=50.0, safe_lead_in_frames=75)
    loaded = read_motion_pack_bin(bp)
    assert loaded.num_frames == 32 and loaded.safe_lead_in_frames == 75
    np.testing.assert_array_equal(loaded.goal_vec, goal)

    t = np.arange(2000, dtype=np.float64) / 50.0
    psd = compute_psd_band_fractions((3.0 * np.sin(2 * math.pi * 2.0 * t) + np.sin(2 * math.pi * 15.0 * t))[:, None], 50.0)
    assert abs(psd["lt_5hz_ratio"] - 0.90) < 0.01 and abs(psd["gt_10hz_ratio"] - 0.10) < 0.01

    # ONNX static export + Gate 1 parity < 1e-5.
    torch.manual_seed(101)
    actor = build_resrms_actor(
        obs_dim=ACTOR_OBS_DIM, action_dim=29, device="cpu", goal_dim=730,
        hidden_dim=64, num_blocks=1, hyperspherical_norm=True,
    ).eval()
    norm = FrozenEmpiricalNorm(torch.randn(1, ACTOR_OBS_DIM) * 0.1, torch.rand(1, ACTOR_OBS_DIM) + 0.5, eps=1e-2).eval()
    dummy = torch.zeros((1, ACTOR_OBS_DIM), dtype=torch.float32)
    pol_mod = DeterministicPolicyExportModule(actor, norm).eval()
    pol_onnx = tmp_path / "policy.onnx"
    _export_onnx_static(pol_mod, dummy, pol_onnx, input_names=["obs"], output_names=["actions"], opset=17)
    assert _verify_onnx_parity(pol_mod, pol_onnx, num_samples=8, multi_output=False)["gate1_random_pass"] is True

    dec_mod = DeterministicPolicyWithDecoderExportModule(actor, norm, ActionDecoderConfig()).eval()
    dec_onnx = tmp_path / "policy_with_decoder.onnx"
    _export_onnx_static(dec_mod, dummy, dec_onnx, input_names=["obs"], output_names=["actions", "q_target_sdk", "physical_action_policy"], opset=17)
    assert _verify_onnx_parity(dec_mod, dec_onnx, num_samples=8, multi_output=True)["gate1_random_pass"] is True


def test_sim2sim_editable_deploy_yaml_lookahead_check_and_zero_trust_imports(tmp_path: Path) -> None:
    """Ergonomics gate: editing deploy.yaml works in Sim2Sim, while lookahead offset mismatch still fails closed."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    # 1. Export a clean policy bundle.
    torch.manual_seed(19)
    cfg = load_config("configs/g1_default.yaml")
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=1)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim, action_dim=G1.dof, device="cpu",
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=1,
        hyperspherical_norm=True, exact_reflection_equivariance=True,
    ).eval()
    ckpt = tmp_path / "actor.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "actor": actor.state_dict(),
            "obs_normalizer": {"_mean": torch.zeros(1, G1.actor_dim), "_std": torch.ones(1, G1.actor_dim), "count": torch.tensor(10)},
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {"goal_dim": G1.goal_dim, "hidden_dim": 64, "num_blocks": 1, "hyperspherical_norm": True, "exact_reflection_equivariance": True},
                "obs_dim": G1.actor_dim, "action_dim": G1.dof,
            },
            "portable_run_config": {"config": cfg},
        },
        ckpt,
    )
    bundle = tmp_path / "bundle"
    assert cli_export.main(["--checkpoint", str(ckpt), "--output-dir", str(bundle), "--verify-samples", "4"]) == 0

    # 2. Verify default export disables clamp/torque guard while keeping orientation guard ON, and opt-in flags work.
    deploy_yaml = bundle / "params/deploy.yaml"
    doc = yaml.safe_load(deploy_yaml.read_text(encoding="utf-8"))
    assert doc["flashmimic_decoder"]["safety"]["enable_joint_limit_clamp"] is False
    assert doc["flashmimic_decoder"]["safety"]["enable_torque_guard"] is False
    assert doc["flashmimic_decoder"]["safety"]["bad_orientation_limit_rad"] == 1.0
    bundle_opt = tmp_path / "bundle_opt"
    assert cli_export.main([
        "--checkpoint", str(ckpt), "--output-dir", str(bundle_opt), "--verify-samples", "2",
        "--enable-joint-limit-clamp", "--enable-torque-guard",
    ]) == 0
    doc_opt = yaml.safe_load((bundle_opt / "params/deploy.yaml").read_text(encoding="utf-8"))
    assert doc_opt["flashmimic_decoder"]["safety"]["enable_joint_limit_clamp"] is True
    assert doc_opt["flashmimic_decoder"]["safety"]["enable_torque_guard"] is True

    # Edit deploy.yaml directly (disable bad_orientation_limit_rad) — MUST NOT crash on export_report.json SHA!
    doc["flashmimic_decoder"]["safety"]["bad_orientation_limit_rad"] = 0.0
    deploy_yaml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    # Write a matching .bin motion clip with canonical multiscale offsets.
    offs = [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]
    bin_ok = tmp_path / "ok.bin"
    write_motion_pack_bin(
        bin_ok,
        q_ref_policy=np.zeros((20, 29), dtype=np.float32),
        dq_ref_policy=np.zeros((20, 29), dtype=np.float32),
        root_quat_ref_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (20, 1)).astype(np.float32),
        goal_vec=np.zeros((20, 730), dtype=np.float32),
        future_frame_offsets=offs,
    )
    bin_bad = tmp_path / "bad_offs.bin"
    write_motion_pack_bin(
        bin_bad,
        q_ref_policy=np.zeros((20, 29), dtype=np.float32),
        dq_ref_policy=np.zeros((20, 29), dtype=np.float32),
        root_quat_ref_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (20, 1)).astype(np.float32),
        goal_vec=np.zeros((20, 730), dtype=np.float32),
        future_frame_offsets=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    )

    # 3. Verify editable deploy.yaml + zero-trust import isolation + lookahead mismatch rejection in a clean subprocess.
    probe = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(DEPLOY_DIR)!r})
import sim2sim_core as sc

sc.assert_zero_trust_imports()
cfg, *_ = sc.load_decoder_from_deploy_yaml(Path({str(deploy_yaml)!r}))
assert cfg.bad_orientation_limit_rad == 0.0

offs = sc.verify_motion_pack_lookahead(
    Path({str(bundle)!r}),
    {{"future_frame_offsets": [1, 2, 3, 5, 8, 12, 18, 26, 37, 50], "clips": [{{"name": "ok", "bin_file": "ok.bin"}}]}},
    motion_dir=Path({str(tmp_path)!r}),
    deploy_yaml=Path({str(deploy_yaml)!r}),
)
assert offs == [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]

try:
    sc.verify_motion_pack_lookahead(
        Path({str(bundle)!r}),
        {{"future_frame_offsets": [1, 2, 3, 5, 8, 12, 18, 26, 37, 50], "clips": [{{"name": "bad", "bin_file": "bad_offs.bin"}}]}},
        motion_dir=Path({str(tmp_path)!r}),
        deploy_yaml=Path({str(deploy_yaml)!r}),
    )
    raise AssertionError("Expected lookahead mismatch to raise ValueError")
except ValueError as exc:
    assert "future_frame_offsets" in str(exc) or "mismatch" in str(exc).lower()
print("SIM2SIM_EDITABLE_OK")
"""
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "SIM2SIM_EDITABLE_OK" in proc.stdout, proc.stdout + proc.stderr


def test_export_onnx_actuator_profile_and_custom_scale(tmp_path: Path) -> None:
    """Exporter honors actuator_profile and explicit per-joint scale, keeping Model-12 defaults when absent."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    import copy
    import json
    from flashmimic.engine.hardware_dr import (
        G1_ACTUATOR_PROFILE_LOW_HIP_STIFFNESS,
        G1_LOW_HIP_KD,
        G1_LOW_HIP_KP,
        G1_LOW_HIP_SCALE,
    )

    torch.manual_seed(23)
    base_cfg = load_config("configs/g1_default.yaml")
    base_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=1)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim, action_dim=G1.dof, device="cpu",
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=1,
        hyperspherical_norm=True, exact_reflection_equivariance=True,
    ).eval()

    def _save_pack(path: Path, cfg: dict) -> None:
        torch.save(
            {
                "schema": ACTOR_PACK_SCHEMA,
                "actor": actor.state_dict(),
                "obs_normalizer": {"_mean": torch.zeros(1, G1.actor_dim), "_std": torch.ones(1, G1.actor_dim), "count": torch.tensor(10)},
                "actor_semantics": {
                    "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                    "kwargs": {"goal_dim": G1.goal_dim, "hidden_dim": 64, "num_blocks": 1, "hyperspherical_norm": True, "exact_reflection_equivariance": True},
                    "obs_dim": G1.actor_dim, "action_dim": G1.dof,
                },
                "portable_run_config": {"config": cfg},
            },
            path,
        )

    # 1. Named actuator_profile (g1_low_hip_stiffness) updates hip_pitch kp/kd/scale (with or without explicit scale).
    low_cfg = copy.deepcopy(base_cfg)
    jp_low = low_cfg.setdefault("env", {}).setdefault("actions", {}).setdefault("joint_pos", {})
    jp_low["actuator_profile"] = G1_ACTUATOR_PROFILE_LOW_HIP_STIFFNESS
    jp_low.pop("scale", None)
    ckpt_low = tmp_path / "actor_low.pt"
    _save_pack(ckpt_low, low_cfg)
    out_low = tmp_path / "bundle_low"
    assert cli_export.main(["--checkpoint", str(ckpt_low), "--output-dir", str(out_low), "--verify-samples", "4"]) == 0
    doc_low = yaml.safe_load((out_low / "params/deploy.yaml").read_text(encoding="utf-8"))
    meta_low = yaml.safe_load((out_low / "params/deploy_meta.yaml").read_text(encoding="utf-8"))
    rep_low = json.loads((out_low / "export_report.json").read_text(encoding="utf-8"))
    assert doc_low["stiffness"][0] == pytest.approx(G1_LOW_HIP_KP, abs=1e-5)
    assert doc_low["stiffness"][6] == pytest.approx(G1_LOW_HIP_KP, abs=1e-5)
    assert doc_low["damping"][0] == pytest.approx(G1_LOW_HIP_KD, abs=1e-5)
    assert doc_low["damping"][6] == pytest.approx(G1_LOW_HIP_KD, abs=1e-5)
    assert doc_low["flashmimic_decoder"]["sonic_action_scale_by_joint"]["left_hip_pitch_joint"] == pytest.approx(G1_LOW_HIP_SCALE, abs=1e-6)
    assert doc_low["actions"]["JointPositionAction"]["scale"][0] == pytest.approx(G1_LOW_HIP_SCALE, abs=1e-6)
    assert meta_low["joint_mapping_29dof"][0]["kp"] == pytest.approx(G1_LOW_HIP_KP, abs=1e-5)
    assert rep_low["decoder_config"]["actuator_profile"] == G1_ACTUATOR_PROFILE_LOW_HIP_STIFFNESS
    assert rep_low["gate1_decoder_random"]["gate1_random_pass"] is True

    # 1b. Named actuator_profile with matching explicit hip_pitch scale also succeeds.
    low_match_cfg = copy.deepcopy(base_cfg)
    jp_low_match = low_match_cfg["env"]["actions"]["joint_pos"]
    jp_low_match["actuator_profile"] = G1_ACTUATOR_PROFILE_LOW_HIP_STIFFNESS
    jp_low_match["scale"]["left_hip_pitch_joint"] = G1_LOW_HIP_SCALE
    jp_low_match["scale"]["right_hip_pitch_joint"] = G1_LOW_HIP_SCALE
    ckpt_low_match = tmp_path / "actor_low_match.pt"
    _save_pack(ckpt_low_match, low_match_cfg)
    out_low_match = tmp_path / "bundle_low_match"
    assert cli_export.main(["--checkpoint", str(ckpt_low_match), "--output-dir", str(out_low_match), "--verify-samples", "2"]) == 0
    doc_low_match = yaml.safe_load((out_low_match / "params/deploy.yaml").read_text(encoding="utf-8"))
    assert doc_low_match["stiffness"][0] == pytest.approx(G1_LOW_HIP_KP, abs=1e-5)
    assert doc_low_match["actions"]["JointPositionAction"]["scale"][0] == pytest.approx(G1_LOW_HIP_SCALE, abs=1e-6)

    # 2. Explicit per-joint scale without actuator_profile keeps Model-12 kp/kd defaults.
    custom_cfg = copy.deepcopy(base_cfg)
    custom_scale = {name: float(s) for name, s in zip(SONIC_JOINT_ORDER, SONIC_ACTION_SCALE_POLICY[JOINT_TO_POLICY_ARR], strict=True)}
    custom_scale["left_knee_joint"] = 0.40
    custom_cfg.setdefault("env", {}).setdefault("actions", {}).setdefault("joint_pos", {})["scale"] = custom_scale
    ckpt_custom = tmp_path / "actor_custom.pt"
    _save_pack(ckpt_custom, custom_cfg)
    out_custom = tmp_path / "bundle_custom"
    assert cli_export.main(["--checkpoint", str(ckpt_custom), "--output-dir", str(out_custom), "--verify-samples", "2"]) == 0
    doc_custom = yaml.safe_load((out_custom / "params/deploy.yaml").read_text(encoding="utf-8"))
    assert doc_custom["stiffness"][0] == pytest.approx(float(SONIC_KP_SDK[0]), abs=1e-5)
    assert doc_custom["damping"][0] == pytest.approx(float(SONIC_KD_SDK[0]), abs=1e-5)
    assert doc_custom["flashmimic_decoder"]["sonic_action_scale_by_joint"]["left_knee_joint"] == pytest.approx(0.40, abs=1e-6)

    # 3. Conflicting explicit scale with actuator_profile fails clearly.
    bad_cfg = copy.deepcopy(low_cfg)
    bad_scale = dict(custom_scale)
    bad_scale["left_hip_pitch_joint"] = 0.99
    bad_cfg["env"]["actions"]["joint_pos"]["scale"] = bad_scale
    ckpt_bad = tmp_path / "actor_bad.pt"
    _save_pack(ckpt_bad, bad_cfg)
    with pytest.raises(ValueError, match="requires scale"):
        cli_export.main(["--checkpoint", str(ckpt_bad), "--output-dir", str(tmp_path / "bundle_bad"), "--verify-samples", "2"])
