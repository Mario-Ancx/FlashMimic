"""UniLab 1.7.0 MBA observation terms matching FlashMimic Actor (1749D/1545D) & Critic (2043D/1879D)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from .math_ops import quat_conj, quat_mul, quat_rotate_inv, quat_to_rot6d, quat_to_rotmat

if TYPE_CHECKING:
    from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv


def _cmd(env: ManagerBasedRlEnv, command_name: str = "motion") -> Any:
    return env.command_manager.get_term(command_name)


def sonic_base_ang_vel(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Root body angular velocity expressed in the root body frame ``(N, 3)``."""
    cmd = _cmd(env, command_name)
    return quat_rotate_inv(cmd.robot_root_quat_w, cmd.robot_root_ang_vel_w)


def sonic_base_lin_vel(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Root body linear velocity expressed in the root body frame ``(N, 3)``."""
    cmd = _cmd(env, command_name)
    return quat_rotate_inv(cmd.robot_root_quat_w, cmd.robot_root_lin_vel_w)


def sonic_joint_pos_rel(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Joint positions relative to per-env defaults in policy order ``(N, dof)``."""
    cmd = _cmd(env, command_name)
    return (cmd.robot_joint_pos - cmd.default_joint_pos).index_select(1, cmd.policy_to_joint)


def sonic_joint_vel_rel(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Joint velocities in policy order ``(N, dof)``."""
    cmd = _cmd(env, command_name)
    return cmd.robot_joint_vel.index_select(1, cmd.policy_to_joint)


def sonic_last_action(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Last decoded physical action ``a`` in policy order ``(N, dof)``."""
    term = env.action_manager.get_term(action_name)
    return term.physical_action


def sonic_projected_gravity(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """World unit down vector ``(0, 0, -1)`` rotated into the root body frame ``(N, 3)``."""
    cmd = _cmd(env, command_name)
    down = torch.zeros_like(cmd.robot_root_pos_w)
    down[:, 2] = -1.0
    return quat_rotate_inv(cmd.robot_root_quat_w, down)


def supermimic_root_relative_rotation(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """6D relative rotation ``R(q_robot^{-1} * q_ref)`` ``(N, 6)``."""
    cmd = _cmd(env, command_name)
    ref_q = cmd.ref_rows()[:, 3:7]
    rel = quat_mul(quat_conj(cmd.robot_root_quat_w), ref_q)
    return quat_to_rot6d(rel)


def supermimic_reference_joint_pos(
    env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
    """Current reference joint positions in policy order ``(N, dof)``."""
    cmd = _cmd(env, command_name)
    return cmd.ref_joint_pos_joint_order().index_select(1, cmd.policy_to_joint)


def supermimic_goal(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """10-frame 1.0 s multi-scale lookahead goal ``(N, 10 * (15 + 2 * dof))``."""
    cmd = _cmd(env, command_name)
    return cmd.build_goal_observation()


def motion_anchor_pos_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Reference anchor position in robot root body frame ``(N, 3)``."""
    cmd = _cmd(env, command_name)
    ref_pos = cmd.ref_rows()[:, 0:3]
    root_mat = cmd.root_rotmat()
    return torch.bmm((ref_pos - cmd.robot_root_pos_w).unsqueeze(1), root_mat).squeeze(1)


def motion_anchor_ori_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Reference anchor orientation in robot root body frame ``(N, 6)``."""
    cmd = _cmd(env, command_name)
    ref_q = cmd.ref_rows()[:, 3:7]
    root_mat = cmd.root_rotmat()
    rel = torch.bmm(root_mat.transpose(-1, -2), quat_to_rotmat(ref_q))
    return rel[..., :2].reshape(env.num_envs, 6)


def robot_body_pos_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """14 tracked body positions in robot root body frame ``(N, 42)``."""
    cmd = _cmd(env, command_name)
    root_mat = cmd.root_rotmat()
    rel = (cmd.robot_body_pos_w - cmd.robot_root_pos_w.unsqueeze(1)) @ root_mat
    return rel.reshape(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """14 tracked body 6D orientations in robot root body frame ``(N, 84)``."""
    cmd = _cmd(env, command_name)
    root_mat = cmd.root_rotmat().unsqueeze(1).transpose(-1, -2)
    rel = root_mat @ quat_to_rotmat(cmd.robot_body_quat_w)
    return rel[..., :2].reshape(env.num_envs, -1)


def motion_anchor_displacement_error(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    std: float = 0.1,
    **_unused: Any,
) -> torch.Tensor:
    """Normalized 25-step XY anchor displacement error clamped to ``[-5, 5]`` ``(N, 2)``."""
    cmd = _cmd(env, command_name)
    return (cmd.anchor_displacement_error / float(std)).clamp(-5.0, 5.0)


def robot_body_support(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    threshold: float = 1.0,
    include_log_force: bool = True,
    **_unused: Any,
) -> torch.Tensor:
    """Contact-Shock History (CSH) per-body ground support feature ``(N, (2 or 3) * num_support)``."""
    cmd = _cmd(env, command_name)
    ns = cmd.num_support
    force = cmd.support_peak_forces[:, :ns]
    in_contact = (force > float(threshold)).to(dtype=torch.float32)
    height_z = cmd.support_body_pos_z
    if include_log_force:
        log_force = torch.log1p(0.01 * force)
        return torch.cat((in_contact, height_z, log_force), dim=-1)
    return torch.cat((in_contact, height_z), dim=-1)
