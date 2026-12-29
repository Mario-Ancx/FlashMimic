"""Training-to-deployment synchronization tests (config, schedules, goal lookahead, ONNX fold, safety guard)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
    FlashMimicActionDecoder,
    G1_HW_TORQUE_LIMIT_SDK,
    SONIC_DEFAULT_JOINT_POS_SDK,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_ORDER,
    SONIC_KD_SDK,
    SONIC_KP_SDK,
    compute_supermimic_goal_sequence,
)
from flashmimic.algorithms.actors import build_resrms_actor  # noqa: E402
from flashmimic.algorithms.builder import apply_fixed_reward_denominator  # noqa: E402
from flashmimic.algorithms.c51_per import parse_c51_per_config  # noqa: E402
from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner  # noqa: E402
from flashmimic.algorithms.vector_c51 import parse_vector_c51_config  # noqa: E402
from flashmimic.config import load_config  # noqa: E402
from flashmimic.engine.motion import PrototypeCriticalSampling  # noqa: E402

MULTISCALE_OFFSETS = [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]


def test_default_and_robust_presets_parse_through_real_learner_validators() -> None:
    default_cfg = load_config("configs/g1_default.yaml")
    robust_cfg = load_config("configs/g1_robust.yaml")

    for label, cfg in (("g1_default", default_cfg), ("g1_robust", robust_cfg)):
        algo_node = cfg["algo"]
        ap = algo_node["algo_params"]
        learner = SonicFlashSACLearner(
            obs_dim=32, action_dim=29, critic_obs_dim=32, device="cpu", use_amp=False, use_compile=False,
            gamma=float(algo_node["gamma"]), n_step=3, actor_hidden_dim=64, critic_hidden_dim=64,
            actor_num_blocks=1, critic_num_blocks=1, actor_update_every=int(ap["actor_update_every"]),
        )
        apply_fixed_reward_denominator(learner, float(ap["reward_denominator_fixed"]))
        learner.configure_gamma_ramp(ap["gamma_ramp"])
        assert learner.gamma_ramp == (115425, 230850, 0.96), label
        learner.configure_target_entropy_anneal(ap["temp_target_entropy_anneal"])
        assert learner.target_entropy_anneal["start"] == 69255
        assert learner.target_entropy_anneal["end"] == 207765
        vc51 = parse_vector_c51_config(ap["vector_c51"])
        assert vc51 is not None and vc51.channel_gammas == (0.985, 0.96, 0.96, 0.96)
        assert vc51.channel_reward_scales == (0.48, 1.0, 1.0, 1.0)
        per_cfg = parse_c51_per_config(ap["c51_per"])
        assert per_cfg.enabled is True and per_cfg.alpha_anneal_steps == 80798
        assert cfg["flashmimic"]["future_frame_offsets"] == MULTISCALE_OFFSETS

    assert default_cfg["flashmimic"]["control_delay_prob"] == 0.0
    assert robust_cfg["flashmimic"]["control_delay_prob"] == pytest.approx(0.15)
    assert robust_cfg["flashmimic"]["control_delay_ramp"] == [0.30, 0.70]


def test_hard_tail_sampling_schedule_and_multiscale_motion_pack(tmp_path: Path) -> None:
    import export_motion_pack as emp

    ref = torch.zeros((40, 240), dtype=torch.float32)
    ends = np.array([20, 40], dtype=np.int64)
    idx_path = tmp_path / "core.json"
    raw = json.dumps({"eligible": [0, 1], "core": [0]}).encode()
    idx_path.write_bytes(raw)
    sampler = PrototypeCriticalSampling(
        ref, ends, idx_path, num_envs=16, core_sha256=hashlib.sha256(raw).hexdigest(), schedule_mode="hard_tail"
    )
    sampler.set_schedule(0.06)
    assert float(sampler.p_core) == pytest.approx(1.0) and float(sampler.p_crit) == pytest.approx(0.0)
    sampler.set_schedule(0.22)
    assert float(sampler.p_core) == pytest.approx(0.0) and float(sampler.p_crit) == pytest.approx(0.40)
    sampler.set_schedule(0.85)
    assert float(sampler.p_core) == pytest.approx(0.0) and float(sampler.p_crit) == pytest.approx(0.18)

    # Multiscale future_frame_offsets propagated into motion pack .npz & goal_vec.
    t_len = 60
    root_pos = np.zeros((t_len, 3), dtype=np.float32)
    root_pos[:, 0] = np.arange(t_len, dtype=np.float32) * 0.01
    root_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t_len, 1))
    zeros3 = np.zeros((t_len, 3), dtype=np.float32)
    zeros29 = np.zeros((t_len, 29), dtype=np.float32)

    goal_ms = compute_supermimic_goal_sequence(root_pos, root_quat, zeros3, zeros3, zeros29, zeros29, future_frame_offsets=MULTISCALE_OFFSETS)
    assert goal_ms[0, 9 * 73] == pytest.approx(0.50, abs=1e-5)

    spec = emp.ClipSpec(name="ms_unit", category="unit", exp_tag="unit", safety_tier="low", description="unit", clip_idx=0)
    emp._export_single_pack(
        spec,
        {
            "clip_idx": [0], "clip_id": "unit", "source_path": ["unit"], "source_sha256": ["0" * 64],
            "fps": 50.0, "q_sdk": zeros29, "dq_sdk": zeros29, "root_pos": root_pos,
            "root_quat": root_quat, "root_lin_vel": zeros3, "root_ang_vel": zeros3,
        },
        tmp_path,
        future_frame_offsets=MULTISCALE_OFFSETS,
    )
    pack = np.load(tmp_path / "ms_unit.npz")
    assert pack["future_frame_offsets"].tolist() == MULTISCALE_OFFSETS
    assert pack["goal_vec"][0, 9 * 73] == pytest.approx(0.50, abs=1e-5)


def test_export_onnx_fold_post_norm_and_empty_intersection_guard(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    import export_onnx as exporter

    torch.manual_seed(591)
    actor_kwargs = {"goal_dim": 730, "hidden_dim": 64, "num_blocks": 1, "hyperspherical_norm": True}
    actor = build_resrms_actor(obs_dim=ACTOR_OBS_DIM, action_dim=29, device="cpu", **actor_kwargs).eval()
    with torch.no_grad():
        actor.post_norm.weight.uniform_(0.25, 2.25)
        actor.normalize_parameters()

    run_cfg = load_config("configs/g1_default.yaml")
    run_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=730, hidden_dim=64, num_blocks=1, hyperspherical_norm=True, exact_reflection_equivariance=False
    )
    cfg_path = tmp_path / "run_config.json"
    cfg_path.write_text(json.dumps({"schema": "flashmimic.run-config", "robot": "g1_29dof", "config": run_cfg}), encoding="utf-8")
    ckpt_path = tmp_path / "actor_pack.pt"
    torch.save(
        {
            "actor": actor.state_dict(),
            "obs_normalizer": {"_mean": torch.zeros(ACTOR_OBS_DIM), "_std": torch.ones(ACTOR_OBS_DIM), "count": torch.tensor(100)},
            "actor_semantics": {"builder": "flashmimic.algorithms.actors:build_resrms_actor", "obs_dim": ACTOR_OBS_DIM, "action_dim": 29, "kwargs": actor_kwargs},
        },
        ckpt_path,
    )
    out_folded = tmp_path / "out_folded"
    assert exporter.main(["--checkpoint", str(ckpt_path), "--run-config", str(cfg_path), "--output-dir", str(out_folded), "--fold-post-norm", "--verify-samples", "8"]) == 0
    meta = ort.InferenceSession(str(out_folded / "exported/policy.onnx"), providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    assert meta["post_norm_folded"] == "true"
    assert json.loads(meta["future_frame_offsets"]) == MULTISCALE_OFFSETS
    deploy_doc = yaml.safe_load((out_folded / "params/deploy.yaml").read_text(encoding="utf-8"))
    assert deploy_doc["observations"]["flashmimic_supermimic_goal"]["params"]["future_frame_offsets"] == MULTISCALE_OFFSETS

    # Empty-intersection torque-vs-position safety guard on wrist yaw joint (index 21).
    assert SONIC_JOINT_ORDER[21] == "left_wrist_yaw_joint"
    dec = FlashMimicActionDecoder(
        ActionDecoderConfig(
            enable_joint_limit_clamp=True, joint_limit_margin_rad=0.02,
            enable_torque_guard=True, torque_guard_ratio=0.90, use_hw_88nm_hip_pitch_limit=True,
        )
    )
    q_imp = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    q_imp[21] = 1.0775
    dq_imp = np.zeros(29, dtype=np.float32)
    dq_imp[21] = 13.9
    raw_imp = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    raw_imp[21] = 1.0322
    pos_hi = float(SONIC_JOINT_LIMIT_HIGH_SDK[21] - np.float32(0.02))
    assert float(q_imp[21] + (SONIC_KD_SDK[21] * dq_imp[21] - 0.90 * float(G1_HW_TORQUE_LIMIT_SDK[21])) / SONIC_KP_SDK[21]) > pos_hi

    for _ in range(5):
        res = dec.clamp_and_verify_target_sdk(raw_imp, current_joint_pos_sdk=q_imp, current_joint_vel_sdk=dq_imp)
        assert res.ok and res.empty_intersection_joints == (21,)
        assert abs(float(res.joint_pos_target_sdk[21]) - pos_hi) < 1e-6
    # 6th consecutive empty-intersection step faults cleanly.
    res6 = dec.clamp_and_verify_target_sdk(raw_imp, current_joint_pos_sdk=q_imp, current_joint_vel_sdk=dq_imp)
    assert not res6.ok
