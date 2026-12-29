"""UniLab 1.7.0 MBA reward terms matching FlashMimic's exact 4-channel Vector-C51 rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from .math_ops import quat_angle_sq, quat_mul, quat_rotate, quat_to_rotmat

if TYPE_CHECKING:
    from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv

# Canonical 4-channel Vector-C51 assignment matching flashmimic.engine.sim.TrainingEngine.rewards():
#   channel 0: root tracking (+ fine root terms)
#   channel 1: body / local / velocity tracking (+ fine body / EE / joint terms)
#   channel 2: foot clearance & swing-gated ankle acceleration
#   channel 3: action rate, second-order residual acceleration, joint limits
REWARD_CHANNEL_INDEX: dict[str, int] = {
    # Channel 0 — Root
    "motion_global_root_pos": 0,
    "motion_global_root_ori": 0,
    "motion_anchor_lin_vel_xy": 0,
    "motion_anchor_displacement_xy": 0,
    "root_pos_fine": 0,
    "root_z_fine": 0,
    "root_ori_fine": 0,
    # Channel 1 — Whole-body & end-effectors
    "motion_body_pos": 1,
    "motion_body_ori": 1,
    "tracking_vr_5point": 1,
    "limb_segment_direction_cosine": 1,
    "motion_body_lin_vel": 1,
    "motion_body_ang_vel": 1,
    "body_pos_wrel_fine": 1,
    "body_pos_loc_fine": 1,
    "body_ori_w_fine": 1,
    "ee_pos_wrel_mid": 1,
    "joint_pos_fine": 1,
    "joint_vel_fine": 1,
    # Channel 2 — Feet
    "upright_swing_foot_clearance_penalty": 2,
    "feet_acc": 2,
    # Channel 3 — Regularizers
    "action_rate_l2": 3,
    "residual_action_acc_l2": 3,
    "joint_limit": 3,
}


def _cmd(env: ManagerBasedRlEnv, command_name: str = "motion") -> Any:
    return env.command_manager.get_term(command_name)


def _act(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> Any:
    return env.action_manager.get_term(action_name)


def _exp_kernel(d: torch.Tensor, std: float) -> torch.Tensor:
    return torch.exp(-d.square().sum(dim=-1) / (float(std) * float(std)))


def _mix_exp(e: torch.Tensor, broad: float, narrow: float) -> torch.Tensor:
    return 0.3 * torch.exp(-e / (broad * broad)) + 0.7 * torch.exp(-e / (narrow * narrow))


def _local_points(cmd: Any, pos: torch.Tensor, rotmat: torch.Tensor) -> torch.Tensor:
    head_idx = cmd.spec.body_role_indices[0]
    head_off = cmd.spec.head_spec[1]
    offset = pos.new_zeros((1, cmd.num_bodies, 3))
    offset[:, head_idx] = pos.new_tensor(head_off)
    shifted = pos - pos[:, :1] + (rotmat @ offset.unsqueeze(-1)).squeeze(-1)
    return shifted @ rotmat[:, 0]


# ---------------------------------------------------------------------------
# Channel 0: Root tracking
# ---------------------------------------------------------------------------


def motion_global_anchor_position_error_exp(
    env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.3
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    return _exp_kernel(cmd.robot_root_pos_w - ref[:, 0:3], std)


def motion_global_anchor_orientation_error_exp(
    env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.4
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    sq = quat_angle_sq(cmd.robot_root_quat_w, ref[:, 3:7])
    return torch.exp(-sq / (float(std) * float(std)))


def motion_anchor_lin_vel_xy(
    env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.25
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    return _exp_kernel(cmd.robot_root_lin_vel_w[:, :2] - ref[:, 7:9], std)


def motion_anchor_displacement_xy(
    env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.2, **_unused: Any
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    return _exp_kernel(cmd.anchor_displacement_error, std)


def root_pos_fine(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    drift_sq = (cmd.robot_root_pos_w - ref[:, 0:3]).square().sum(dim=-1)
    drift_c = torch.sqrt(drift_sq + 1.0e-5) - 3.1622777e-3
    return 0.5 * torch.exp(-drift_c / 0.06) + 0.5 * torch.exp(-drift_sq / 0.0064)


def root_z_fine(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    dz = cmd.robot_root_pos_w[:, 2] - ref[:, 2]
    return torch.exp(-dz.square() / 0.001225)


def root_ori_fine(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    root_sq = quat_angle_sq(cmd.robot_root_quat_w, ref[:, 3:7])
    ang_c = torch.sqrt(root_sq + 2.5e-5) - 5.0e-3
    return 0.5 * torch.exp(-ang_c / 0.045) + 0.5 * torch.exp(-root_sq / 0.0036)


# ---------------------------------------------------------------------------
# Channel 1: Whole-body, local keypoints, velocities & end-effector refinement
# ---------------------------------------------------------------------------


def motion_relative_body_position_error_exp(
    env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.3
) -> torch.Tensor:
    del std
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    heading, anchor = cmd.relative_heading_and_anchor(cmd.prev_frame)
    root_ref = ref[:, 0:3].unsqueeze(1)
    rel_pos = quat_rotate(heading.unsqueeze(1).expand(-1, cmd.num_bodies, -1), target[..., :3] - root_ref)
    err = anchor.unsqueeze(1) + rel_pos - cmd.robot_body_pos_w
    ep = err.square().sum(dim=-1).mean(dim=1)
    return _mix_exp(ep, 0.30, 0.105)


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.4
) -> torch.Tensor:
    del std
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    heading, _ = cmd.relative_heading_and_anchor(cmd.prev_frame)
    target_q = quat_mul(heading.unsqueeze(1).expand(-1, cmd.num_bodies, -1), target[..., 3:7])
    er = quat_angle_sq(target_q, cmd.robot_body_quat_w).mean(dim=1)
    return _mix_exp(er, 0.40, 0.15)


def tracking_wholebody_7point_multiscale_local(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    std: float = 0.1,
    std_wide: float = 0.3,
    wide_fraction: float = 0.3,
    distal_std: float = 0.075,
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    head_idx, kl, kr, fl, fr, _el, _er, wl, wr = cmd.spec.body_role_indices
    points = torch.tensor([head_idx, wl, wr, kl, kr, fl, fr], dtype=torch.long, device=env.device)
    narrow = torch.tensor(
        [std, distal_std, distal_std, std, std, distal_std, distal_std],
        dtype=torch.float32,
        device=env.device,
    ).square()
    a = _local_points(cmd, cmd.robot_body_pos_w, quat_to_rotmat(cmd.robot_body_quat_w))
    b = _local_points(cmd, target[..., :3], quat_to_rotmat(target[..., 3:7]))
    err = (a - b).index_select(1, points).square().sum(dim=-1)
    wf = float(wide_fraction)
    return (wf * torch.exp(-err / (float(std_wide) ** 2)) + (1.0 - wf) * torch.exp(-err / narrow)).mean(dim=1)


def limb_segment_direction_cosine(
    env: ManagerBasedRlEnv, command_name: str = "motion", **_unused: Any
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    _head, kl, kr, fl, fr, el, er, wl, wr = cmd.spec.body_role_indices
    distal = torch.tensor([fl, fr, wl, wr], dtype=torch.long, device=env.device)
    proximal = torch.tensor([kl, kr, el, er], dtype=torch.long, device=env.device)
    a = _local_points(cmd, cmd.robot_body_pos_w, quat_to_rotmat(cmd.robot_body_quat_w))
    b = _local_points(cmd, target[..., :3], quat_to_rotmat(target[..., 3:7]))
    da = a.index_select(1, distal) - a.index_select(1, proximal)
    db = b.index_select(1, distal) - b.index_select(1, proximal)
    return 0.5 + 0.5 * F.cosine_similarity(da, db, dim=-1).mean(dim=1)


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 1.0
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    d = cmd.robot_body_lin_vel_w - target[..., 7:10]
    return torch.exp(-d.square().sum(dim=-1).mean(dim=1) / (float(std) * float(std)))


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 3.14
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    d = cmd.robot_body_ang_vel_w - target[..., 10:13]
    return torch.exp(-d.square().sum(dim=-1).mean(dim=1) / (float(std) * float(std)))


def body_pos_wrel_fine(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    rel_p = cmd.robot_body_pos_w[:, 1:] - cmd.robot_body_pos_w[:, :1]
    rel_t = target[:, 1:, :3] - target[:, :1, :3]
    d_wrel = (rel_p - rel_t).square().sum(dim=-1)
    d_wrel_c = torch.sqrt(d_wrel + 4.0e-6) - 2.0e-3
    return (0.5 * torch.exp(-d_wrel_c / 0.020) + 0.5 * torch.exp(-d_wrel / 0.000625)).mean(dim=1)


def body_pos_loc_fine(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    rel_p = cmd.robot_body_pos_w[:, 1:] - cmd.robot_body_pos_w[:, :1]
    rel_t = target[:, 1:, :3] - target[:, :1, :3]
    mat_p0 = quat_to_rotmat(cmd.robot_body_quat_w[:, 0])
    mat_t0 = quat_to_rotmat(target[:, 0, 3:7])
    d_loc = (rel_p @ mat_p0 - rel_t @ mat_t0).square().sum(dim=-1)
    d_loc_c = torch.sqrt(d_loc + 4.0e-6) - 2.0e-3
    return (0.5 * torch.exp(-d_loc_c / 0.020) + 0.5 * torch.exp(-d_loc / 0.000625)).mean(dim=1)


def body_ori_w_fine(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    mat_p = quat_to_rotmat(cmd.robot_body_quat_w[:, 1:])
    mat_t = quat_to_rotmat(target[:, 1:, 3:7])
    ori_w = (3.0 - (mat_p * mat_t).sum(dim=(-2, -1))).clamp_min(0.0)
    ow_c = torch.sqrt(ori_w + 2.5e-5) - 5.0e-3
    return (0.5 * torch.exp(-ow_c / 0.050) + 0.5 * torch.exp(-ori_w / 0.0049)).mean(dim=1)


def ee_pos_wrel_mid(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    _head, _kl, _kr, fl, fr, _el, _er, wl, wr = cmd.spec.body_role_indices
    ee_idx = torch.tensor([fl - 1, fr - 1, wl - 1, wr - 1], dtype=torch.long, device=env.device)
    rel_p = cmd.robot_body_pos_w[:, 1:] - cmd.robot_body_pos_w[:, :1]
    rel_t = target[:, 1:, :3] - target[:, :1, :3]
    d_ee = (rel_p - rel_t).square().sum(dim=-1).index_select(1, ee_idx)
    d_ee_c = torch.sqrt(d_ee + 4.0e-6) - 2.0e-3
    return (0.5 * torch.exp(-d_ee_c / 0.080) + 0.5 * torch.exp(-d_ee / 0.0025)).mean(dim=1)


def joint_pos_fine(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref_q = cmd.ref_joint_pos_joint_order(cmd.prev_frame)
    dq_err2 = (cmd.robot_joint_pos - ref_q).square()
    dq_c = torch.sqrt(dq_err2 + 2.5e-5) - 5.0e-3
    return (0.35 * torch.exp(-dq_err2 / 0.0225) + 0.65 * torch.exp(-dq_c / 0.035)).mean(dim=1)


def joint_vel_fine(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref_dq = cmd.ref_joint_vel_joint_order(cmd.prev_frame)
    return torch.exp(-(cmd.robot_joint_vel - ref_dq).square() / 2.25).mean(dim=1)


# ---------------------------------------------------------------------------
# Channel 2: Foot clearance & swing-gated ankle acceleration
# ---------------------------------------------------------------------------


def upright_swing_foot_clearance_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    upright_anchor_z: float | None = None,
    upright_temp: float = 0.04,
    swing_z_min: float = 0.12,
    swing_z_span: float = 0.08,
    clearance_margin: float = 0.02,
    smooth_l1_beta: float = 0.10,
    contact_z_threshold: float = 0.15,
    contact_force_scale: float = 25.0,
    contact_weight: float = 1.0,
    z_weight: float = 0.5,
    ext3d_weight: float = 0.5,
    ext3d_margin: float = 0.03,
    **_unused: Any,
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    _head, _kl, _kr, fl, fr, _el, _er, _wl, _wr = cmd.spec.body_role_indices
    feet_idx = torch.tensor([fl, fr], dtype=torch.long, device=env.device)

    beta = float(smooth_l1_beta)

    def _huber(x: torch.Tensor) -> torch.Tensor:
        z = x.relu()
        return torch.where(z < beta, 0.5 * z.square() / beta, z - 0.5 * beta)

    feet_ref = target.index_select(1, feet_idx)
    z_ref = feet_ref[..., 2]
    z_rob = cmd.robot_body_pos_w.index_select(1, feet_idx)[..., 2]
    a = _local_points(cmd, cmd.robot_body_pos_w, quat_to_rotmat(cmd.robot_body_quat_w))
    b = _local_points(cmd, target[..., :3], quat_to_rotmat(target[..., 3:7]))

    clear = _huber(z_ref - z_rob - float(clearance_margin))
    lateral = _huber((a - b).index_select(1, feet_idx).norm(dim=-1) - float(ext3d_margin))
    foot_forces = cmd.support_peak_forces[:, cmd.num_support :]
    touch = (z_ref > float(contact_z_threshold)).float() * torch.log1p(
        foot_forces / float(contact_force_scale)
    )
    swing = ((z_ref - float(swing_z_min)) / float(swing_z_span)).clamp(0.0, 1.0)
    u_z = cmd.spec.upright_anchor_z if upright_anchor_z is None else float(upright_anchor_z)
    weight = torch.sigmoid((ref[:, 2] - u_z) / float(upright_temp))
    return weight * (
        swing * (float(z_weight) * clear + float(ext3d_weight) * lateral + float(contact_weight) * touch)
    ).sum(dim=1)


def sonic_swing_gated_feet_acc_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    vel_std: float = 0.8,
    **_unused: Any,
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    target = ref[:, : 13 * cmd.num_bodies].reshape(env.num_envs, cmd.num_bodies, 13)
    _head, _kl, _kr, fl, fr, _el, _er, _wl, _wr = cmd.spec.body_role_indices
    feet_idx = torch.tensor([fl, fr], dtype=torch.long, device=env.device)
    feet_vel = target.index_select(1, feet_idx)[..., 7:10]
    after = cmd.robot_joint_vel.index_select(1, cmd.ankle_joint_indices)
    acc = ((after - cmd.ankle_vel_before_last_substep) / float(env.physics_dt)).reshape(env.num_envs, 2, 2)
    return (acc.square().sum(dim=2) * _exp_kernel(feet_vel, vel_std)).sum(dim=1)


# ---------------------------------------------------------------------------
# Channel 3: Action smoothness & reference-aware joint limits
# ---------------------------------------------------------------------------


def sonic_residual_action_rate_l2(
    env: ManagerBasedRlEnv, action_name: str = "joint_pos", **_unused: Any
) -> torch.Tensor:
    act = _act(env, action_name)
    d = act.residual - act.prev_residual
    return d.square().sum(dim=-1)


def sonic_residual_action_acc_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    action_name: str = "joint_pos",
    **_unused: Any,
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    act = _act(env, action_name)
    d = act.residual - act.prev_residual
    a = d - act.prev_residual + act.prev2_residual
    raw_acc = a.square().sum(dim=-1)
    # Active once episode_steps >= 3 (exact match to Direct mdp.py stats[3] >= 2.0 before increment).
    active = (cmd.episode_steps >= 3).to(dtype=torch.float32)
    # Dynamic curriculum multiplier [0.0 -> 1.0] updated live by CurriculumScheduler via env.acc_weight.
    acc_scale = getattr(env, "acc_weight", None)
    if acc_scale is not None:
        return active * acc_scale.squeeze() * raw_acc
    return active * raw_acc


def sonic_joint_pos_limits(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    soft_limit_factor: float = 0.9,
    reference_aware: bool = True,
    reference_margin: float = 0.03,
    hard_limit_margin: float = 0.02,
    **_unused: Any,
) -> torch.Tensor:
    cmd = _cmd(env, command_name)
    lo = cmd.joint_limits_lo.unsqueeze(0)
    hi = cmd.joint_limits_hi.unsqueeze(0)
    margin = 0.5 * (1.0 - float(soft_limit_factor)) * (hi - lo)
    soft_lo = lo + margin
    soft_hi = hi - margin
    if reference_aware:
        ref_q = cmd.ref_joint_pos_joint_order(cmd.prev_frame)
        low = torch.minimum(soft_lo, torch.maximum(lo + float(hard_limit_margin), ref_q - float(reference_margin)))
        high = torch.maximum(soft_hi, torch.minimum(hi - float(hard_limit_margin), ref_q + float(reference_margin)))
    else:
        low, high = soft_lo, soft_hi
    q = cmd.robot_joint_pos
    return ((low - q).relu() + (q - high).relu()).sum(dim=-1)
