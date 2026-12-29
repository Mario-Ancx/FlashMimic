"""UniLab 1.7.0 ``ActionTerm`` for FlashMimic reference-residual joint-position control."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from unilab.managers.action_manager import ActionTerm, ActionTermCfg

from flashmimic.robots import G1, RobotSpec, from_cfg

if TYPE_CHECKING:
    from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv


@dataclass(kw_only=True)
class ReferenceResidualJointPositionActionCfg(ActionTermCfg):
    """Configuration for :class:`ReferenceResidualJointPositionAction`.

    Implements the exact FlashMimic cubic reference-residual action decoder:
      - ``base_j = (ref_q_j - default_j) / scale_j + vff_j * ref_dq_{t+1,j} / scale_j``
      - ``residual_j = gain * u_j + (gain_max - gain) * u_j^3``
      - ``physical_j = clamp(base_j + residual_j, -clip, +clip)``
      - ``ctrl_c = default_c + scale_c * physical_j`` (with optional yaw clamp)
      - Optional 1-step control delay DR driven by curriculum ``delay_prob_t``
    """

    entity_name: str = "robot"
    robot: str = G1.name
    command_name: str = "motion"
    actuator_names: Sequence[str] | None = None
    scale: Mapping[str, float] | Sequence[float] | float = 1.0
    use_default_offset: bool = True
    simulate_action_latency: bool = False
    normalized_action_mode: str = "reference_residual"
    normalized_action_gain: float = 2.25
    normalized_action_gain_max: float = 4.5
    action_clip_value: float = 20.0
    reference_velocity_feedforward: float | Sequence[float] = 0.0637
    control_delay_prob: float = 0.0
    control_delay_prob_start: float | None = None

    def build(self, env: ManagerBasedRlEnv) -> "ReferenceResidualJointPositionAction":
        return ReferenceResidualJointPositionAction(self, env)


class ReferenceResidualJointPositionAction(ActionTerm):
    """FlashMimic cubic reference-residual + per-joint VFF joint-position action term."""

    cfg: ReferenceResidualJointPositionActionCfg
    supports_reset_selection: ClassVar[bool] = False

    def __init__(self, cfg: ReferenceResidualJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.spec: RobotSpec = from_cfg(cfg.robot)
        if (
            cfg.normalized_action_mode != "reference_residual"
            or float(cfg.normalized_action_gain) != 2.25
            or float(cfg.normalized_action_gain_max) != 4.5
            or float(cfg.action_clip_value) != 20.0
        ):
            raise ValueError(
                "ReferenceResidualJointPositionAction requires canonical FlashMimic decoder contract "
                "(mode='reference_residual', gain=2.25, gain_max=4.5, clip=20.0)"
            )

        self.dof = self.spec.dof
        self._device = env.device
        self._command_name = str(cfg.command_name)
        self._policy_to_joint = torch.tensor(
            self.spec.policy_to_joint, dtype=torch.long, device=self._device
        )
        self._joint_to_policy = torch.tensor(
            self.spec.joint_to_policy, dtype=torch.long, device=self._device
        )

        # Resolve and strictly validate positive finite per-joint scales in canonical joint order.
        def _checked_scale(val: Any, label: str) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{label} must be a positive finite float, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(f"{label} must be finite and > 0, got {val!r}")
            return fval

        if isinstance(cfg.scale, Mapping):
            expected_keys = set(self.spec.joints)
            actual_keys = set(cfg.scale.keys())
            if expected_keys != actual_keys:
                missing = sorted(expected_keys - actual_keys)
                unknown = sorted(actual_keys - expected_keys)
                raise ValueError(
                    f"Action scale keys mismatch for {self.spec.name!r} "
                    f"(missing={missing[:5]}, unknown={unknown[:5]})"
                )
            scales_joint = [
                _checked_scale(cfg.scale[j], f"scale[{j!r}]") for j in self.spec.joints
            ]
        elif isinstance(cfg.scale, Sequence) and not isinstance(cfg.scale, (str, bytes)):
            if len(cfg.scale) != self.dof:
                raise ValueError(f"Action scale length {len(cfg.scale)} != dof {self.dof}")
            scales_joint = [
                _checked_scale(v, f"scale[{idx}]") for idx, v in enumerate(cfg.scale)
            ]
        else:
            scalar = _checked_scale(cfg.scale, "scale")
            scales_joint = [scalar] * self.dof
        self.scale_joint = torch.tensor(scales_joint, dtype=torch.float32, device=self._device)
        self.scale_policy = self.scale_joint.index_select(0, self._policy_to_joint)

        # Resolve per-joint VFF in canonical joint order and policy order.
        vff_joint = self.spec.resolve_vff(cfg.reference_velocity_feedforward)
        self.vff_joint = torch.tensor(vff_joint, dtype=torch.float32, device=self._device)
        self.vff_policy = self.vff_joint.index_select(0, self._policy_to_joint)

        self._gain = float(cfg.normalized_action_gain)
        self._cubic_gain = float(cfg.normalized_action_gain_max) - self._gain
        self._clip = float(cfg.action_clip_value)

        n = self.num_envs
        self._raw_actions = torch.zeros((n, self.dof), dtype=torch.float32, device=self._device)
        self._physical_actions = torch.zeros((n, self.dof), dtype=torch.float32, device=self._device)
        self._processed_actions = torch.zeros((n, self.dof), dtype=torch.float32, device=self._device)
        self._residual = torch.zeros((n, self.dof), dtype=torch.float32, device=self._device)
        self._prev_residual = torch.zeros((n, self.dof), dtype=torch.float32, device=self._device)
        self._prev2_residual = torch.zeros((n, self.dof), dtype=torch.float32, device=self._device)

        # Optional 1-step control delay DR (allocates delay_prob_t when delay_prob > 0).
        self.delay_prob = float(cfg.control_delay_prob)
        if not (0.0 <= self.delay_prob <= 1.0):
            raise ValueError(f"control_delay_prob must be in [0, 1], got {self.delay_prob!r}")
        start_p = self.delay_prob if cfg.control_delay_prob_start is None else float(cfg.control_delay_prob_start)
        if not (0.0 <= start_p <= 1.0):
            raise ValueError(f"control_delay_prob_start must be in [0, 1], got {start_p!r}")
        self.delay_prob_t: torch.Tensor | None = (
            torch.tensor(start_p, dtype=torch.float32, device=self._device)
            if self.delay_prob > 0.0
            else None
        )
        self._delay_mask: torch.Tensor | None = (
            torch.zeros((n, 1), dtype=torch.bool, device=self._device)
            if self.delay_prob > 0.0
            else None
        )
        self._prev_ctrl: torch.Tensor | None = (
            torch.zeros((n, self.dof), dtype=torch.float32, device=self._device)
            if self.delay_prob > 0.0
            else None
        )

    @property
    def action_dim(self) -> int:
        return self.dof

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def physical_action(self) -> torch.Tensor:
        """Decoded physical action ``a`` in policy order (clamped to ``[-20, 20]``)."""
        return self._physical_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Joint-order position targets applied to actuators."""
        return self._processed_actions

    @property
    def residual(self) -> torch.Tensor:
        return self._residual

    @property
    def prev_residual(self) -> torch.Tensor:
        return self._prev_residual

    @property
    def prev2_residual(self) -> torch.Tensor:
        return self._prev2_residual

    def set_delay_prob(self, p: float) -> None:
        if self.delay_prob_t is not None:
            self.delay_prob_t.fill_(min(1.0, max(0.0, float(p))))

    def _command(self) -> Any:
        return self._env.command_manager.get_term(self._command_name)

    def process_actions(self, actions: torch.Tensor) -> None:
        if not isinstance(actions, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor actions, got {type(actions).__name__}")
        self._action_finite_valid.copy_(torch.isfinite(actions).all())
        self.publish_validation_verdict()

        cmd = self._command()
        cmd.snapshot_pre_step()

        self._raw_actions.copy_(actions)
        self._prev2_residual.copy_(self._prev_residual)
        self._prev_residual.copy_(self._residual)

        u = self._raw_actions
        residual_pol = self._gain * u + self._cubic_gain * (u * u * u)
        self._residual.copy_(residual_pol)

        ref_q_pol = cmd.ref_joint_pos_joint_order().index_select(1, self._policy_to_joint)
        vff_dq_pol = cmd.next_ref_joint_vel_joint_order().index_select(1, self._policy_to_joint)
        def_pol = cmd.default_joint_pos.index_select(1, self._policy_to_joint)

        base_pol = (ref_q_pol - def_pol) / self.scale_policy + self.vff_policy * vff_dq_pol / self.scale_policy
        phys_pol = torch.clamp(base_pol + residual_pol, -self._clip, self._clip)
        self._physical_actions.copy_(phys_pol)

        target_pol = def_pol + self.scale_policy * phys_pol
        target_joint = target_pol.index_select(1, self._joint_to_policy)
        if self.spec.yaw_limit is not None:
            yaw_idx, yaw_lo, yaw_hi = self.spec.yaw_limit
            target_joint[:, yaw_idx] = torch.clamp(target_joint[:, yaw_idx], float(yaw_lo), float(yaw_hi))

        if self.delay_prob_t is not None and self._delay_mask is not None and self._prev_ctrl is not None:
            applied = torch.where(self._delay_mask, self._prev_ctrl, target_joint)
            self._prev_ctrl.copy_(target_joint)
            self._processed_actions.copy_(applied)
        else:
            self._processed_actions.copy_(target_joint)

    def apply_actions(self) -> None:
        self._entity.set_full_width_joint_position_target(self._processed_actions)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        cmd = self._command()
        if env_ids is None:
            self._raw_actions.zero_()
            self._physical_actions.zero_()
            self._residual.zero_()
            self._prev_residual.zero_()
            self._prev2_residual.zero_()
            self._processed_actions.copy_(cmd.default_joint_pos)
            if self.delay_prob_t is not None and self._delay_mask is not None and self._prev_ctrl is not None:
                sample = (
                    self._env.rng.uniform(0.0, 1.0, (self.num_envs, 1), dtype=torch.float32)
                    < self.delay_prob_t
                )
                self._delay_mask.copy_(sample)
                self._prev_ctrl.copy_(cmd.default_joint_pos)
            return

        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._device).reshape(-1)
        if ids.numel() == 0:
            return
        self._raw_actions[ids] = 0.0
        self._physical_actions[ids] = 0.0
        self._residual[ids] = 0.0
        self._prev_residual[ids] = 0.0
        self._prev2_residual[ids] = 0.0
        self._processed_actions[ids] = cmd.default_joint_pos[ids]
        if self.delay_prob_t is not None and self._delay_mask is not None and self._prev_ctrl is not None:
            sample = (
                self._env.rng.uniform(0.0, 1.0, (int(ids.numel()), 1), dtype=torch.float32)
                < self.delay_prob_t
            )
            self._delay_mask[ids] = sample
            self._prev_ctrl[ids] = cmd.default_joint_pos[ids]
