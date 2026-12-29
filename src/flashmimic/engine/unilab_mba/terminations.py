"""UniLab 1.7.0 MBA termination terms matching FlashMimic's unified termination contract."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from .math_ops import quat_rotate

if TYPE_CHECKING:
    from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv


def _cmd(env: ManagerBasedRlEnv, command_name: str = "motion") -> Any:
    return env.command_manager.get_term(command_name)


def motion_clip_end(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """Timeout on reference clip end (matches Direct TrainingEngine training horizon)."""
    cmd = _cmd(env, command_name)
    clip_last = cmd.ends.index_select(0, cmd.clip) - 1
    at_end = cmd.prev_frame >= clip_last
    if cmd.training:
        return at_end
    max_steps = int(env.max_episode_length)
    if max_steps > 0:
        return at_end | (cmd.episode_steps >= max_steps)
    return at_end


def supermimic_root_z(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    threshold: float | None = None,
) -> torch.Tensor:
    """Terminate when pelvis height deviates from reference by more than ``spec.root_z_error``."""
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    limit = float(cmd.spec.root_z_error if threshold is None else threshold)
    return (ref[:, 2] - cmd.robot_root_pos_w[:, 2]).abs() > limit


def supermimic_gravity_z(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    threshold: float = 0.8,
) -> torch.Tensor:
    """Terminate when projected world-down tilt deviates from reference by more than ``threshold``."""
    cmd = _cmd(env, command_name)
    ref = cmd.ref_rows(cmd.prev_frame)
    down = torch.zeros_like(cmd.robot_root_pos_w)
    down[:, 2] = -1.0
    rob_gz = quat_rotate(cmd.robot_root_quat_w, down)[:, 2]
    ref_gz = quat_rotate(ref[:, 3:7], down)[:, 2]
    return (rob_gz - ref_gz).abs() > float(threshold)
