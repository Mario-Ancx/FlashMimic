"""Physical, numerical, safety, binary codec, and ONNX parity contract tests for G1 deployment."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy"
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


def test_joint_permutation_matches_unitree_rl_lab_and_roundtrips() -> None:
    expected_unitree_ids = (
        0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
        16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
    )
    assert SONIC_JOINT_IDS_MAP == expected_unitree_ids
    assert len(SONIC_JOINT_ORDER) == 29
    assert len(SONIC_POLICY_JOINT_ORDER) == 29
    x_sdk = np.arange(29, dtype=np.float32)
    x_pol = x_sdk[POLICY_TO_JOINT_ARR]
    x_back = x_pol[JOINT_TO_POLICY_ARR]
    np.testing.assert_array_equal(x_back, x_sdk)
    for sdk_id, name in enumerate(SONIC_JOINT_ORDER):
        assert SONIC_POLICY_JOINT_ORDER[SONIC_JOINT_TO_POLICY[sdk_id]] == name


def test_imu_t0_yaw_alignment_invariance_and_gravity_preservation() -> None:
    """Rotating initial robot + trajectory by arbitrary world yaw must leave obs identical."""
    rng = np.random.default_rng(7)
    q_ref_0 = quat_normalize(np.asarray([0.96, 0.05, -0.08, 0.26], dtype=np.float32))
    q_ref_1 = quat_normalize(np.asarray([0.92, -0.04, 0.06, 0.38], dtype=np.float32))
    q_rob_0 = quat_normalize(np.asarray([0.95, 0.07, -0.06, 0.29], dtype=np.float32))
    q_rob_1 = quat_normalize(np.asarray([0.91, -0.02, 0.09, 0.40], dtype=np.float32))
    ang_vel = np.asarray([0.12, -0.34, 0.56], dtype=np.float32)
    q_sdk = SONIC_DEFAULT_JOINT_POS_SDK + rng.uniform(-0.1, 0.1, size=29).astype(np.float32)
    dq_sdk = rng.uniform(-0.5, 0.5, size=29).astype(np.float32)
    ref_q_pol = np.zeros(29, dtype=np.float32)
    goal = np.zeros(730, dtype=np.float32)

    base_builder = FlashMimicObsBuilder(enable_yaw_alignment=True)
    obs0_base = base_builder.reset(
        pelvis_quat_wxyz=q_rob_0,
        pelvis_ang_vel_b=ang_vel,
        joint_pos_sdk=q_sdk,
        joint_vel_sdk=dq_sdk,
        ref_root_quat_wxyz=q_ref_0,
        ref_joint_pos_policy=ref_q_pol,
        goal_vec=goal,
    )
    obs1_base = base_builder.update(
        pelvis_quat_wxyz=q_rob_1,
        pelvis_ang_vel_b=ang_vel,
        joint_pos_sdk=q_sdk,
        joint_vel_sdk=dq_sdk,
        last_physical_action_policy=np.zeros(29, dtype=np.float32),
        ref_root_quat_wxyz=q_ref_1,
        ref_joint_pos_policy=ref_q_pol,
        goal_vec=goal,
    )

    for yaw_deg in (-145.0, -90.0, 37.5, 73.0, 179.0):
        half = 0.5 * math.radians(yaw_deg)
        q_z = np.asarray([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float32)
        rot_builder = FlashMimicObsBuilder(enable_yaw_alignment=True)
        obs0_rot = rot_builder.reset(
            pelvis_quat_wxyz=quat_mul(q_z, q_rob_0),
            pelvis_ang_vel_b=ang_vel,
            joint_pos_sdk=q_sdk,
            joint_vel_sdk=dq_sdk,
            ref_root_quat_wxyz=q_ref_0,
            ref_joint_pos_policy=ref_q_pol,
            goal_vec=goal,
        )
        obs1_rot = rot_builder.update(
            pelvis_quat_wxyz=quat_mul(q_z, q_rob_1),
            pelvis_ang_vel_b=ang_vel,
            joint_pos_sdk=q_sdk,
            joint_vel_sdk=dq_sdk,
            last_physical_action_policy=np.zeros(29, dtype=np.float32),
            ref_root_quat_wxyz=q_ref_1,
            ref_joint_pos_policy=ref_q_pol,
            goal_vec=goal,
        )
        np.testing.assert_allclose(obs0_rot[SLICE_GRAVITY_DIR], obs0_base[SLICE_GRAVITY_DIR], atol=1e-5)
        np.testing.assert_allclose(obs0_rot[SLICE_ROOT_ROTATION], obs0_base[SLICE_ROOT_ROTATION], atol=1e-5)
        np.testing.assert_allclose(obs1_rot[SLICE_GRAVITY_DIR], obs1_base[SLICE_GRAVITY_DIR], atol=1e-5)
        np.testing.assert_allclose(obs1_rot[SLICE_ROOT_ROTATION], obs1_base[SLICE_ROOT_ROTATION], atol=1e-5)


def test_history_backfill_and_chronological_order() -> None:
    builder = FlashMimicObsBuilder(enable_yaw_alignment=False)
    q_id = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    zeros29 = np.zeros(29, dtype=np.float32)
    goal = np.zeros(730, dtype=np.float32)

    obs0 = builder.reset(
        pelvis_quat_wxyz=q_id,
        pelvis_ang_vel_b=np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
        joint_pos_sdk=SONIC_DEFAULT_JOINT_POS_SDK,
        joint_vel_sdk=zeros29,
        ref_root_quat_wxyz=q_id,
        ref_joint_pos_policy=zeros29,
        goal_vec=goal,
    )
    assert obs0.shape == (ACTOR_OBS_DIM,)
    w_hist0 = obs0[SLICE_BASE_ANG_VEL].reshape(10, 3)
    np.testing.assert_allclose(w_hist0, np.tile([1.0, 2.0, 3.0], (10, 1)), atol=1e-7)
    np.testing.assert_array_equal(obs0[SLICE_ACTIONS], np.zeros(290, dtype=np.float32))

    for k in range(10, 20):
        obs = builder.update(
            pelvis_quat_wxyz=q_id,
            pelvis_ang_vel_b=np.asarray([float(k), 0.0, 0.0], dtype=np.float32),
            joint_pos_sdk=SONIC_DEFAULT_JOINT_POS_SDK,
            joint_vel_sdk=zeros29,
            last_physical_action_policy=np.full(29, float(k), dtype=np.float32),
            ref_root_quat_wxyz=q_id,
            ref_joint_pos_policy=zeros29,
            goal_vec=goal,
        )
    w_hist = obs[SLICE_BASE_ANG_VEL].reshape(10, 3)
    np.testing.assert_allclose(w_hist[:, 0], np.arange(10, 20, dtype=np.float32), atol=1e-7)

    obs_clip = builder.update(
        pelvis_quat_wxyz=q_id,
        pelvis_ang_vel_b=np.zeros(3, dtype=np.float32),
        joint_pos_sdk=SONIC_DEFAULT_JOINT_POS_SDK,
        joint_vel_sdk=zeros29,
        last_physical_action_policy=np.full(29, 25.0, dtype=np.float32),
        ref_root_quat_wxyz=q_id,
        ref_joint_pos_policy=zeros29,
        goal_vec=goal,
    )
    a_hist = obs_clip[SLICE_ACTIONS].reshape(10, 29)
    np.testing.assert_allclose(a_hist[-1], np.full(29, 20.0, dtype=np.float32), atol=1e-7)


def test_action_decoder_soft_knee_vff_and_hardware_safety_guards() -> None:
    cfg = ActionDecoderConfig(
        normalized_action_mode="reference_residual",
        normalized_action_gain=2.25,
        normalized_action_gain_max=4.5,
        reference_velocity_feedforward=0.0637,
        action_clip_value=20.0,
    )
    dec = FlashMimicActionDecoder(cfg)
    q_ref_pol = np.full(29, 0.25, dtype=np.float32)
    dq_ref_next_pol = np.full(29, 1.5, dtype=np.float32)
    a = np.full(29, 0.5, dtype=np.float32)
    out = dec.decode(a, ref_joint_pos_policy=q_ref_pol, ref_joint_vel_next_policy=dq_ref_next_pol)

    expected_q_pol = q_ref_pol + 0.0637 * dq_ref_next_pol + SONIC_ACTION_SCALE_POLICY * (2.25 * 0.5 + 2.25 * 0.125)
    np.testing.assert_allclose(out.joint_pos_target_policy, expected_q_pol, atol=1e-5)

    safe_cfg = ActionDecoderConfig(
        normalized_action_mode="reference_residual",
        normalized_action_gain=2.25,
        normalized_action_gain_max=4.5,
        reference_velocity_feedforward=0.0637,
        action_clip_value=20.0,
        enable_joint_limit_clamp=True,
        joint_limit_margin_rad=0.02,
        enable_torque_guard=True,
        torque_guard_ratio=0.90,
        use_hw_88nm_hip_pitch_limit=True,
    )
    safe_dec = FlashMimicActionDecoder(safe_cfg)
    q_cur = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    dq_cur = np.zeros(29, dtype=np.float32)
    safe_out = safe_dec.decode(
        np.ones(29, dtype=np.float32),
        ref_joint_pos_policy=np.full(29, 3.0, dtype=np.float32),
        ref_joint_vel_next_policy=np.zeros(29, dtype=np.float32),
        current_joint_pos_sdk=q_cur,
        current_joint_vel_sdk=dq_cur,
    )
    assert safe_out.safety_clamped is True
    assert bool(np.all(safe_out.joint_pos_target_sdk >= SONIC_JOINT_LIMIT_LOW_SDK + 0.02 - 1e-5))
    assert bool(np.all(safe_out.joint_pos_target_sdk <= SONIC_JOINT_LIMIT_HIGH_SDK - 0.02 + 1e-5))
    tau = estimate_pd_torque_sdk(
        safe_out.joint_pos_target_sdk,
        q_cur,
        dq_cur,
        kp_sdk=SONIC_KP_SDK,
        kd_sdk=SONIC_KD_SDK,
        torque_limit_sdk=G1_HW_TORQUE_LIMIT_SDK,
    )
    assert bool(np.all(np.abs(tau) <= 0.90 * G1_HW_TORQUE_LIMIT_SDK + 1e-3))


def test_motion_pack_binary_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    t_len = 64
    q = rng.standard_normal((t_len, 29)).astype(np.float32)
    dq = rng.standard_normal((t_len, 29)).astype(np.float32)
    quat = quat_normalize(rng.standard_normal((t_len, 4)).astype(np.float32))
    goal = rng.standard_normal((t_len, 730)).astype(np.float32)

    bin_path = tmp_path / "clip.bin"
    write_motion_pack_bin(
        bin_path,
        q_ref_policy=q,
        dq_ref_policy=dq,
        root_quat_ref_wxyz=quat,
        goal_vec=goal,
        fps=50.0,
        safe_lead_in_frames=75,
    )
    loaded = read_motion_pack_bin(bin_path)
    assert loaded.num_frames == t_len
    assert loaded.fps == 50.0
    assert loaded.safe_lead_in_frames == 75
    np.testing.assert_array_equal(loaded.q_ref_policy, q)
    np.testing.assert_array_equal(loaded.dq_ref_policy, dq)
    np.testing.assert_array_equal(loaded.root_quat_ref_wxyz, quat)
    np.testing.assert_array_equal(loaded.goal_vec, goal)


def test_fft_psd_band_energy_analytical_two_tone() -> None:
    fs = 50.0
    t = np.arange(2000, dtype=np.float64) / fs
    sig = 3.0 * np.sin(2.0 * math.pi * 2.0 * t) + 1.0 * np.sin(2.0 * math.pi * 15.0 * t)
    psd = compute_psd_band_fractions(sig[:, None], fs)
    assert abs(psd["lt_5hz_ratio"] - 0.90) < 0.01, psd
    assert abs(psd["gt_10hz_ratio"] - 0.10) < 0.01, psd
    assert psd["band_5_10hz_ratio"] < 0.005, psd


def test_onnx_static_export_and_gate1_parity(tmp_path: Path) -> None:
    """Export a 1749D->29D SimBaV2 ResRMS actor to ONNX and verify Gate 1 parity < 1e-5."""
    torch.manual_seed(101)
    actor = build_resrms_actor(
        obs_dim=ACTOR_OBS_DIM,
        action_dim=29,
        device="cpu",
        goal_dim=730,
        hidden_dim=128,
        num_blocks=2,
        hyperspherical_norm=True,
    )
    actor.eval()
    obs_norm = FrozenEmpiricalNorm(
        mean=torch.randn(1, ACTOR_OBS_DIM, dtype=torch.float32) * 0.1,
        std=torch.rand(1, ACTOR_OBS_DIM, dtype=torch.float32) + 0.5,
        eps=1e-2,
    ).eval()

    policy_mod = DeterministicPolicyExportModule(actor, obs_norm).eval()
    dummy = torch.zeros((1, ACTOR_OBS_DIM), dtype=torch.float32)
    policy_onnx = tmp_path / "policy.onnx"
    _export_onnx_static(
        policy_mod,
        dummy,
        policy_onnx,
        input_names=["obs"],
        output_names=["actions"],
        opset=17,
    )
    parity = _verify_onnx_parity(policy_mod, policy_onnx, num_samples=16, multi_output=False)
    assert parity["gate1_random_pass"] is True
    assert parity["max_abs_err"]["actions"] < 1e-5

    dec_mod = DeterministicPolicyWithDecoderExportModule(
        actor, obs_norm, ActionDecoderConfig()
    ).eval()
    dec_onnx = tmp_path / "policy_with_decoder.onnx"
    _export_onnx_static(
        dec_mod,
        dummy,
        dec_onnx,
        input_names=["obs"],
        output_names=["actions", "q_target_sdk", "physical_action_policy"],
        opset=17,
    )
    dec_parity = _verify_onnx_parity(dec_mod, dec_onnx, num_samples=16, multi_output=True)
    assert dec_parity["gate1_random_pass"] is True
    assert dec_parity["max_abs_err"]["q_target_sdk"] < 1e-5


def test_sim2sim_truthful_safety_reporting_and_strict_yaml_booleans(tmp_path: Path) -> None:
    """Verify sim2sim rejects quoted YAML booleans & contradictory flags, and reports executed safety passes truthfully."""
    from flashmimic.assets.scene import resolve_g1_mesh_dir
    from flashmimic.cli import export as cli_export
    from flashmimic.config import load_config
    from flashmimic.robots import G1

    # 1. Strict YAML boolean enforcement: quoted "false", integer 0, AND explicit YAML null MUST fail in both loaders.
    template_yaml = DEPLOY_DIR / "unitree_rl_lab/config/deploy_flashmimic_template.yaml"
    template_doc = yaml.safe_load(template_yaml.read_text(encoding="utf-8"))
    bad_yaml_paths: list[Path] = []

    quoted_doc = yaml.safe_load(yaml.safe_dump(template_doc))
    quoted_doc["flashmimic_decoder"]["safety"]["enable_joint_limit_clamp"] = "false"
    quoted_doc["flashmimic_decoder"]["safety"]["enable_torque_guard"] = "false"
    quoted_doc["flashmimic_decoder"]["safety"]["use_hw_88nm_hip_pitch_limit"] = "false"
    quoted_path = tmp_path / "deploy_quoted_false.yaml"
    quoted_path.write_text(yaml.safe_dump(quoted_doc, sort_keys=False), encoding="utf-8")
    bad_yaml_paths.append(quoted_path)

    for flag_key in (
        "enable_joint_limit_clamp",
        "enable_torque_guard",
        "use_hw_88nm_hip_pitch_limit",
    ):
        null_doc = yaml.safe_load(yaml.safe_dump(template_doc))
        null_doc["flashmimic_decoder"]["safety"][flag_key] = None
        null_path = tmp_path / f"deploy_null_{flag_key}.yaml"
        null_path.write_text(yaml.safe_dump(null_doc, sort_keys=False), encoding="utf-8")
        bad_yaml_paths.append(null_path)

    probe_bool = (
        f"import sys; from pathlib import Path; sys.path.insert(0, {str(DEPLOY_DIR)!r}); "
        "import sim2sim_mujoco as s; "
        f"paths = {[str(p) for p in bad_yaml_paths]!r}\n"
        "for raw_p in paths:\n"
        "    p = Path(raw_p)\n"
        "    failed = 0\n"
        "    try:\n"
        "        s._load_decoder_from_deploy_yaml(p)\n"
        "    except ValueError as e:\n"
        "        assert 'strict YAML boolean' in str(e), str(e); failed += 1\n"
        "    try:\n"
        "        s.make_guarded_decoder_config(s.ActionDecoderConfig(), deploy_yaml=p)\n"
        "    except ValueError as e:\n"
        "        assert 'strict YAML boolean' in str(e), str(e); failed += 1\n"
        "    assert failed == 2, f'Expected both loaders to reject {p.name}, got {failed}'\n"
        "print('STRICT_BOOL_OK')\n"
    )
    sub_bool = subprocess.run([sys.executable, "-c", probe_bool], capture_output=True, text=True, check=False)
    assert sub_bool.returncode == 0 and "STRICT_BOOL_OK" in sub_bool.stdout, sub_bool.stderr

    # 2. Export a real diagnostic ONNX policy + deploy.yaml with all three safety booleans False.
    torch.manual_seed(77)
    actor = build_resrms_actor(
        obs_dim=ACTOR_OBS_DIM,
        action_dim=29,
        device="cpu",
        goal_dim=730,
        hidden_dim=64,
        num_blocks=1,
        hyperspherical_norm=True,
        exact_reflection_equivariance=True,
    ).eval()
    cfg = load_config("configs/g1_default.yaml")
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=730, hidden_dim=64, num_blocks=1, hyperspherical_norm=True
    )
    ckpt_path = tmp_path / "diag_actor.pt"
    torch.save(
        {
            "schema": "flashmimic.actor-pack.v1",
            "actor": actor.state_dict(),
            "obs_normalizer": {
                "_mean": torch.zeros(1, ACTOR_OBS_DIM, dtype=torch.float32),
                "_std": torch.ones(1, ACTOR_OBS_DIM, dtype=torch.float32),
                "count": torch.tensor(10, dtype=torch.int64),
            },
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {
                    "goal_dim": 730,
                    "hidden_dim": 64,
                    "num_blocks": 1,
                    "hyperspherical_norm": True,
                    "exact_reflection_equivariance": True,
                },
                "obs_dim": G1.actor_dim,
                "action_dim": G1.dof,
            },
            "portable_run_config": {"config": cfg},
        },
        ckpt_path,
    )
    bundle_dir = tmp_path / "bundle"
    assert cli_export.main(
        ["--checkpoint", str(ckpt_path), "--output-dir", str(bundle_dir), "--verify-samples", "2"]
    ) == 0

    dep_yaml_path = bundle_dir / "params/deploy.yaml"
    dep_doc = yaml.safe_load(dep_yaml_path.read_text(encoding="utf-8"))
    dep_doc["flashmimic_decoder"]["safety"]["enable_joint_limit_clamp"] = False
    dep_doc["flashmimic_decoder"]["safety"]["enable_torque_guard"] = False
    dep_doc["flashmimic_decoder"]["safety"]["hardware_torque_revision"] = "simulation_mode12"
    dep_doc["flashmimic_decoder"]["safety"]["use_sim_mode12_torque_profile"] = True
    dep_doc["flashmimic_decoder"]["safety"]["use_hw_88nm_hip_pitch_limit"] = False
    dep_yaml_path.write_text(yaml.safe_dump(dep_doc, sort_keys=False), encoding="utf-8")
    from flashmimic.utils import sha256_file

    report_path = bundle_dir / "export_report.json"
    report_doc = json.loads(report_path.read_text(encoding="utf-8"))
    report_doc["deploy_yaml"]["sha256"] = sha256_file(dep_yaml_path)
    report_path.write_text(json.dumps(report_doc, indent=2) + "\n", encoding="utf-8")

    # 3. Build a 120-frame stand motion pack matching the policy's lookahead contract.
    motion_dir = tmp_path / "motions"
    motion_dir.mkdir(parents=True)
    t_len = 120
    q_pol = np.repeat(SONIC_DEFAULT_JOINT_POS_SDK[POLICY_TO_JOINT_ARR][None, :], t_len, axis=0).astype(np.float32)
    dq_pol = np.zeros((t_len, 29), dtype=np.float32)
    quat_wxyz = np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), t_len, axis=0)
    goal_vec = np.zeros((t_len, 730), dtype=np.float32)
    write_motion_pack_bin(
        motion_dir / "stand.bin",
        q_ref_policy=q_pol,
        dq_ref_policy=dq_pol,
        root_quat_ref_wxyz=quat_wxyz,
        goal_vec=goal_vec,
        fps=50.0,
        safe_lead_in_frames=50,
    )
    q_sdk = np.repeat(SONIC_DEFAULT_JOINT_POS_SDK[None, :], t_len, axis=0).astype(np.float32)
    np.savez(
        motion_dir / "stand.npz",
        fps=np.array([50.0], dtype=np.float32),
        future_frame_offsets=np.array([1, 2, 3, 5, 8, 12, 18, 26, 37, 50], dtype=np.int32),
        root_pos_ref=np.repeat(np.array([[0.0, 0.0, 0.793]], dtype=np.float32), t_len, axis=0),
        root_quat_ref=quat_wxyz,
        root_lin_vel_ref=np.zeros((t_len, 3), dtype=np.float32),
        root_ang_vel_ref=np.zeros((t_len, 3), dtype=np.float32),
        q_ref_sdk=q_sdk,
        dq_ref_sdk=np.zeros((t_len, 29), dtype=np.float32),
    )
    (motion_dir / "manifest.json").write_text(
        json.dumps(
            {
                "future_frame_offsets": [1, 2, 3, 5, 8, 12, 18, 26, 37, 50],
                "clips": [
                    {
                        "name": "stand",
                        "bin_file": "stand.bin",
                        "npz_file": "stand.npz",
                        "bin_sha256": sha256_file(motion_dir / "stand.bin"),
                        "npz_sha256": sha256_file(motion_dir / "stand.npz"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    try:
        mesh_dir = resolve_g1_mesh_dir()
    except Exception:
        pytest.skip("G1 STL meshes unavailable locally for real CPU MuJoCo Sim2Sim test")

    # 4. Contradictory CLI flags MUST be rejected with non-zero exit code 2.
    for bad_mode in ("configured-only", "raw-only"):
        proc_bad = subprocess.run(
            [
                sys.executable,
                "-m",
                "flashmimic.cli.sim2sim",
                "--policy-dir",
                str(bundle_dir),
                "--motion-dir",
                str(motion_dir),
                "--mesh-dir",
                str(mesh_dir),
                "--output-dir",
                str(tmp_path / f"bad_{bad_mode}"),
                "--safety-guard-mode",
                bad_mode,
                "--force-safety-regression",
                "--latency-iters",
                "5",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_bad.returncode == 2, f"Expected exit 2 for {bad_mode} + --force-safety-regression"

    # 5. Real CPU MuJoCo Sim2Sim across both, configured-only, guarded-only, and raw-only reports truthfully.
    for mode in ("both", "configured-only", "guarded-only", "raw-only"):
        out_dir = tmp_path / f"sim_{mode}"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "flashmimic.cli.sim2sim",
                "--policy-dir",
                str(bundle_dir),
                "--motion-dir",
                str(motion_dir),
                "--mesh-dir",
                str(mesh_dir),
                "--output-dir",
                str(out_dir),
                "--safety-guard-mode",
                mode,
                "--push-clip",
                "stand",
                "--latency-iters",
                "5",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode in (0, 1), f"Unexpected sim2sim error in {mode}: {proc.stderr}"
        results_json = out_dir / "sim2sim_results.json"
        assert results_json.is_file(), f"sim2sim did not write results in {mode}:\n{proc.stdout}\n{proc.stderr}"
        res = json.loads(results_json.read_text(encoding="utf-8"))
        assert res["configured_deploy_yaml_safety"] == {
            "enable_joint_limit_clamp": False,
            "enable_torque_guard": False,
            "use_hw_88nm_hip_pitch_limit": False,
        }
        if mode == "raw-only":
            assert res["gate3_safety_guard_status"] == "unguarded_baseline"
            assert res["gate3_safety_guard_all_pass"] is None
            assert res["verified_safety_pass_profile"] is None
            assert res["safety_guard_clips"] == []
        elif mode == "guarded-only":
            assert res["gate3_safety_guard_status"] == "executed"
            assert isinstance(res["gate3_safety_guard_all_pass"], bool)
            assert res["verified_safety_pass_profile"] == {
                "enable_joint_limit_clamp": True,
                "enable_torque_guard": True,
                "use_hw_88nm_hip_pitch_limit": True,
                "forced_regression_override": True,
                "mode": "guarded-only",
            }
            assert len(res["safety_guard_clips"]) == 1
            assert res["safety_guard_clips"][0]["safety_guards_enabled"] is True
            assert res["safety_guard_clips"][0]["use_hw_88nm_hip_pitch_limit"] is True
        else:
            assert res["gate3_safety_guard_status"] == "failed_missing_guards"
            assert res["gate3_safety_guard_all_pass"] is False
            assert res["verified_safety_pass_profile"] == {
                "enable_joint_limit_clamp": False,
                "enable_torque_guard": False,
                "use_hw_88nm_hip_pitch_limit": False,
                "forced_regression_override": False,
                "mode": mode,
            }
            assert len(res["safety_guard_clips"]) == 1
            assert res["safety_guard_clips"][0]["safety_guards_enabled"] is False
            assert res["safety_guard_clips"][0]["use_hw_88nm_hip_pitch_limit"] is False


def test_g1_rev1_mode5_independent_29axis_reference_and_yaml_override(tmp_path: Path) -> None:
    import subprocess
    import sys
    import analyze_real_g1_log as alog
    import yaml

    independent_mode5_ref = np.asarray(
        [
            88.0, 139.0, 88.0, 139.0, 35.0, 35.0,
            88.0, 139.0, 88.0, 139.0, 35.0, 35.0,
            88.0, 35.0, 35.0,
            25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
            25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(G1_HW_TORQUE_LIMIT_SDK, independent_mode5_ref, atol=0.0, rtol=0.0)
    # 0.90 torque guard on ankle/waist_rp must cap at 31.5 Nm (not 45.0 Nm)
    for idx in (4, 5, 10, 11, 13, 14):
        assert abs(0.90 * float(G1_HW_TORQUE_LIMIT_SDK[idx]) - 31.5) < 1e-6

    # Verify deploy.yaml custom torque array override in a zero-trust subprocess (no torch imported)
    custom_hw = independent_mode5_ref.copy()
    custom_hw[4] = 20.0
    custom_hw[13] = 20.0
    deploy_doc = {
        "stiffness": [float(x) for x in SONIC_KP_SDK],
        "damping": [float(x) for x in SONIC_KD_SDK],
        "default_joint_pos": [float(x) for x in SONIC_DEFAULT_JOINT_POS_SDK[POLICY_TO_JOINT_ARR]],
        "flashmimic_decoder": {
            "normalized_action_mode": "reference_residual",
            "normalized_action_gain": 2.25,
            "normalized_action_gain_max": 4.5,
            "reference_velocity_feedforward": 0.0637,
            "action_clip_value": 20.0,
            "safety": {
                "enable_joint_limit_clamp": True,
                "enable_torque_guard": True,
                "torque_guard_ratio": 0.90,
                "use_hw_88nm_hip_pitch_limit": True,
                "torque_limit_g1_hw_88nm_hip_pitch_sdk": [float(x) for x in custom_hw],
            },
        },
    }
    deploy_yaml = tmp_path / "deploy.yaml"
    deploy_yaml.write_text(yaml.safe_dump(deploy_doc), encoding="utf-8")
    deploy_dir = str((Path(__file__).resolve().parents[1] / "deploy").resolve())
    probe = (
        f"import sys, numpy as np; from pathlib import Path; sys.path.insert(0, {deploy_dir!r}); "
        "import sim2sim_mujoco as s2s; "
        "from flashmimic_contract import FlashMimicActionDecoder, estimate_pd_torque_sdk; "
        f"cfg, def_sdk, kp_sdk, kd_sdk = s2s._load_decoder_from_deploy_yaml(Path({str(deploy_yaml)!r})); "
        "assert cfg.torque_limit_g1_hw_sdk is not None and abs(cfg.torque_limit_g1_hw_sdk[4] - 20.0) < 1e-6; "
        "dec = FlashMimicActionDecoder(cfg, default_joint_pos_sdk=def_sdk, kp_sdk=kp_sdk, kd_sdk=kd_sdk); "
        "out = dec.decode(np.ones(29, dtype=np.float32), ref_joint_pos_policy=np.full(29, 3.0, dtype=np.float32), "
        "ref_joint_vel_next_policy=np.zeros(29, dtype=np.float32), current_joint_pos_sdk=def_sdk, current_joint_vel_sdk=np.zeros(29, dtype=np.float32)); "
        "tau = estimate_pd_torque_sdk(out.joint_pos_target_sdk, def_sdk, np.zeros(29, dtype=np.float32)); "
        "assert abs(float(tau[4])) <= 0.90 * 20.0 + 1e-3 and abs(float(tau[13])) <= 0.90 * 20.0 + 1e-3; "
        "print('YAML_OVERRIDE_OK')"
    )
    sub = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert sub.returncode == 0 and "YAML_OVERRIDE_OK" in sub.stdout, sub.stderr

    # Verify telemetry analyzer reports 35 Nm on ankle pitch as 100.0% (not 70.0%)
    assert abs(100.0 * 35.0 / float(alog.G1_HW_TORQUE_LIMIT_SDK[4]) - 100.0) < 1e-5

    # Mode 12 (139 Nm hip_pitch, 50 Nm ankle/waist) works cleanly without blocking when requested.
    sim12_cfg = ActionDecoderConfig(
        normalized_action_mode="reference_residual",
        normalized_action_gain=2.25,
        normalized_action_gain_max=4.5,
        reference_velocity_feedforward=0.0637,
        action_clip_value=20.0,
        enable_joint_limit_clamp=True,
        enable_torque_guard=True,
        torque_guard_ratio=0.90,
        use_hw_88nm_hip_pitch_limit=False,
        use_sim_mode12_torque_profile=True,
        hardware_torque_revision="simulation_mode12",
    )
    sim12_dec = FlashMimicActionDecoder(sim12_cfg)
    q0 = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    dq0 = np.zeros(29, dtype=np.float32)
    sim12_out = sim12_dec.decode(
        np.ones(29, dtype=np.float32),
        ref_joint_pos_policy=np.full(29, 3.0, dtype=np.float32),
        ref_joint_vel_next_policy=np.zeros(29, dtype=np.float32),
        current_joint_pos_sdk=q0,
        current_joint_vel_sdk=dq0,
    )
    tau_sim12 = estimate_pd_torque_sdk(sim12_out.joint_pos_target_sdk, q0, dq0)
    assert abs(float(tau_sim12[0])) <= 0.90 * 139.0 + 1e-3

    # Non-positive or non-finite torque_guard_ratio MUST still be rejected (essential sanity floor).
    for bad_ratio in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="torque_guard_ratio"):
            FlashMimicActionDecoder(
                ActionDecoderConfig(
                    enable_joint_limit_clamp=True,
                    enable_torque_guard=True,
                    torque_guard_ratio=bad_ratio,
                )
            )


def test_offline_verify_deploy_yaml_warn_not_block_and_sanity_floor(tmp_path: Path) -> None:
    """Verify --verify-deploy-yaml uses standard yaml.safe_load, warns (never blocks) on overrides/disabled guards, and rejects genuinely broken configs."""
    repo_root = Path(__file__).resolve().parents[1]
    contract_py = repo_root / "deploy/flashmimic_contract.py"
    template_yaml = repo_root / "deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml"
    base_text = template_yaml.read_text(encoding="utf-8")

    # 1. Compliant template passes (exit 0, 0 warnings) and prints orientation flip/get-up tip.
    ok_res = subprocess.run(
        [sys.executable, str(contract_py), "--verify-deploy-yaml", str(template_yaml)],
        capture_output=True, text=True, check=False,
    )
    assert ok_res.returncode == 0, ok_res.stderr
    parsed_ok = json.loads(ok_res.stdout)
    assert parsed_ok["ok"] is True
    assert parsed_ok["warnings"] == []
    assert "bad_orientation_limit_rad: 0" in ok_res.stderr

    def _mutate(name: str, fn) -> Path:
        doc = yaml.safe_load(base_text)
        fn(doc)
        p = tmp_path / f"{name}.yaml"
        p.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        return p

    # 2. Warn-not-block cases: ALL MUST exit 0 and emit prominent [WARNING] messages!
    mode12_50nm = [88, 139, 88, 139, 50, 50, 88, 139, 88, 139, 50, 50, 88, 50, 50, 25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5]
    wide_hi = [float(x) for x in SONIC_JOINT_LIMIT_HIGH_SDK]
    wide_hi[0] = 3.5

    warn_cases = [
        ("ori_disabled_zero", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("bad_orientation_limit_rad", 0), "ORIENTATION GUARD DISABLED"),
        ("ori_disabled_null", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("bad_orientation_limit_rad", None), "ORIENTATION GUARD DISABLED"),
        ("ori_relaxed_2_2", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("bad_orientation_limit_rad", 2.2), "relaxed beyond 90 deg"),
        ("torque_disabled", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("enable_torque_guard", False), "TORQUE GUARD DISABLED"),
        ("clamp_disabled", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("enable_joint_limit_clamp", False), "JOINT LIMIT CLAMP DISABLED"),
        ("ratio_over_1", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("torque_guard_ratio", 1.15), "exceeds 1.00"),
        ("mode12_hip_139", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("use_hw_88nm_hip_pitch_limit", False), "Mode 5 defaults"),
        ("parallel_50nm", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("torque_limit_g1_hw_88nm_hip_pitch_sdk", mode12_50nm), "Mode 5 defaults"),
        ("widened_joint_hi", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("joint_limit_high_sdk", wide_hi), "Rev 1.0 URDF defaults"),
        ("missing_safety", lambda d: d["flashmimic_decoder"].pop("safety"), "flashmimic_decoder.safety omitted"),
    ]
    for case_name, mut_fn, expect_substr in warn_cases:
        wp = _mutate(f"warn_{case_name}", mut_fn)
        res = subprocess.run(
            [sys.executable, str(contract_py), "--verify-deploy-yaml", str(wp)],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"Warn-only case {case_name} unexpectedly failed: {res.stderr}"
        assert expect_substr in res.stderr, f"Expected warning {expect_substr!r} for {case_name}, got:\n{res.stderr}"

    # Standard YAML anchors/aliases work cleanly (no parser paranoia).
    anchor_yaml = tmp_path / "anchor_ok.yaml"
    anchor_yaml.write_text("my_dt: &dt 0.02\n" + base_text.replace("step_dt: 0.02", "step_dt: *dt", 1), encoding="utf-8")
    res_anchor = subprocess.run(
        [sys.executable, str(contract_py), "--verify-deploy-yaml", str(anchor_yaml)],
        capture_output=True, text=True, check=False,
    )
    assert res_anchor.returncode == 0, res_anchor.stderr

    # 3. Essential sanity floor: genuinely broken configs MUST exit non-zero!
    broken_cases = [
        ("nan_gain", lambda d: d["flashmimic_decoder"].__setitem__("normalized_action_gain", float("nan"))),
        ("neg_gain", lambda d: d["flashmimic_decoder"].__setitem__("normalized_action_gain", -1.0)),
        ("neg_atanh", lambda d: d["flashmimic_decoder"].__setitem__("normalized_action_atanh_bound", -1.0)),
        ("zero_atanh", lambda d: d["flashmimic_decoder"].__setitem__("normalized_action_atanh_bound", 0.0)),
        ("bad_dt", lambda d: d.__setitem__("step_dt", 0.01)),
        ("zero_dt", lambda d: d.__setitem__("step_dt", 0.0)),
        ("wrong_joint_count", lambda d: d.__setitem__("stiffness", [99.0] * 10)),
        ("neg_ratio", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("torque_guard_ratio", -0.2)),
        ("zero_ratio", lambda d: d["flashmimic_decoder"]["safety"].__setitem__("torque_guard_ratio", 0.0)),
    ]
    for case_name, mut_fn in broken_cases:
        bp = _mutate(f"broken_{case_name}", mut_fn)
        for flag in ([], ["-O"]):
            res = subprocess.run(
                [sys.executable, *flag, str(contract_py), "--verify-deploy-yaml", str(bp)],
                capture_output=True, text=True, check=False,
            )
            assert res.returncode != 0, f"Broken case {case_name} ({flag}) unexpectedly passed: {res.stdout}"
            assert "[FAIL]" in res.stderr

    # Bad YAML syntax rejected.
    bad_syntax = tmp_path / "bad_syntax.yaml"
    bad_syntax.write_text("step_dt: [0.02\n", encoding="utf-8")
    res_syn = subprocess.run(
        [sys.executable, str(contract_py), "--verify-deploy-yaml", str(bad_syntax)],
        capture_output=True, text=True, check=False,
    )
    assert res_syn.returncode != 0

    # 4. 50 Hz FBM1 motion pack check: 50 Hz accepted, 25 Hz rejected on BOTH write and read.
    q0 = np.zeros((4, 29), dtype=np.float32)
    dq0 = np.zeros((4, 29), dtype=np.float32)
    quat0 = np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (4, 1))
    goal0 = np.zeros((4, 730), dtype=np.float32)
    with pytest.raises(ValueError, match="50 Hz"):
        write_motion_pack_bin(
            tmp_path / "bad_25hz_write.bin",
            q_ref_policy=q0, dq_ref_policy=dq0, root_quat_ref_wxyz=quat0, goal_vec=goal0, fps=25.0,
        )
    valid_bin = tmp_path / "valid_50hz.bin"
    write_motion_pack_bin(
        valid_bin,
        q_ref_policy=q0, dq_ref_policy=dq0, root_quat_ref_wxyz=quat0, goal_vec=goal0,
        fps=50.0, future_frame_offsets=[1, 2, 3, 5, 8, 12, 18, 26, 37, 50],
    )
    loaded_ok = read_motion_pack_bin(valid_bin)
    assert loaded_ok.future_frame_offsets == (1, 2, 3, 5, 8, 12, 18, 26, 37, 50)
    raw_bytes = bytearray(valid_bin.read_bytes())
    import struct as _struct
    raw_bytes[24:28] = _struct.pack("<f", 25.0)
    bad_25hz_read = tmp_path / "bad_25hz_read.bin"
    bad_25hz_read.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError, match="50 Hz"):
        read_motion_pack_bin(bad_25hz_read)


def test_sim2sim_custom_yaml_action_scale_and_export_positive_verify_samples(tmp_path: Path) -> None:
    """Verify Sim2Sim carries YAML action scales identically to C++ and export rejects --verify-samples <= 0."""
    template_yaml = DEPLOY_DIR / "unitree_rl_lab/config/deploy_flashmimic_template.yaml"
    doc = yaml.safe_load(template_yaml.read_text(encoding="utf-8"))
    # Double ONLY policy scale 0 (left_hip_pitch_joint, SDK 0) just like Codex P1-5 probe.
    doc["actions"]["JointPositionAction"]["scale"][0] = float(doc["actions"]["JointPositionAction"]["scale"][0]) * 2.0
    custom_scale_yaml = tmp_path / "deploy_custom_scale.yaml"
    custom_scale_yaml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    # Also test fallback to sonic_action_scale_by_joint when actions.JointPositionAction.scale is absent.
    doc_by_joint = yaml.safe_load(template_yaml.read_text(encoding="utf-8"))
    doc_by_joint["actions"]["JointPositionAction"].pop("scale", None)
    doc_by_joint["flashmimic_decoder"]["sonic_action_scale_by_joint"]["left_hip_pitch_joint"] = (
        float(doc_by_joint["flashmimic_decoder"]["sonic_action_scale_by_joint"]["left_hip_pitch_joint"]) * 2.0
    )
    by_joint_yaml = tmp_path / "deploy_by_joint_scale.yaml"
    by_joint_yaml.write_text(yaml.safe_dump(doc_by_joint, sort_keys=False), encoding="utf-8")

    probe = (
        f"import sys, numpy as np\nfrom pathlib import Path\nsys.path.insert(0, {str(DEPLOY_DIR)!r})\n"
        "import sim2sim_core as sc\n"
        "from flashmimic_contract import FlashMimicActionDecoder, POLICY_TO_JOINT_ARR\n"
        f"for p_str in ({str(custom_scale_yaml)!r}, {str(by_joint_yaml)!r}):\n"
        "    cfg, def_sdk, kp_sdk, kd_sdk = sc.load_decoder_from_deploy_yaml(Path(p_str))\n"
        "    dec = FlashMimicActionDecoder(cfg, default_joint_pos_sdk=def_sdk, kp_sdk=kp_sdk, kd_sdk=kd_sdk)\n"
        "    a = np.zeros(29, dtype=np.float32); a[0] = 0.25\n"
        "    out = dec.decode(a, ref_joint_pos_policy=def_sdk[POLICY_TO_JOINT_ARR], "
        "ref_joint_vel_next_policy=np.zeros(29, dtype=np.float32), "
        "current_joint_pos_sdk=def_sdk, current_joint_vel_sdk=np.zeros(29, dtype=np.float32))\n"
        "    expected_u = 2.25 * 0.25 + (4.5 - 2.25) * (0.25 ** 3)\n"
        "    expected_q0 = float(def_sdk[0]) + (2.0 * 0.3506614565849304) * expected_u\n"
        "    assert abs(float(out.joint_pos_target_sdk[0]) - expected_q0) < 1e-5, (p_str, out.joint_pos_target_sdk[0], expected_q0)\n"
        "    assert abs(float(out.joint_pos_target_sdk[0]) - 0.107150) < 1e-4\n"
        "print('CUSTOM_SCALE_PARITY_OK')\n"
    )
    sub = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert sub.returncode == 0 and "CUSTOM_SCALE_PARITY_OK" in sub.stdout, sub.stderr

    # Aligned atanh_bound validation: > action_clip_value fails in FlashMimicActionDecoder too.
    with pytest.raises(ValueError, match="normalized_action_atanh_bound"):
        FlashMimicActionDecoder(
            ActionDecoderConfig(normalized_action_atanh_bound=23.0, action_clip_value=20.0)
        )

    # Codex P2-1: Gate 1 verification rejects --verify-samples <= 0.
    with pytest.raises(ValueError, match="num_samples >= 1"):
        _verify_onnx_parity(torch.nn.Identity(), tmp_path / "unused.onnx", num_samples=0)
    res_zero = subprocess.run(
        [
            sys.executable, str(DEPLOY_DIR / "export_onnx.py"),
            "--checkpoint", str(tmp_path / "dummy.pt"),
            "--output-dir", str(tmp_path / "out"),
            "--verify-samples", "0",
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_zero.returncode == 2
    assert "--verify-samples must be >= 1" in res_zero.stderr

