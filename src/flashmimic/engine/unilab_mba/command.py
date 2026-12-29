"""UniLab 1.7.0 ``CommandTerm`` for FlashMimic whole-body motion tracking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from unilab.managers.command_manager import CommandTerm, CommandTermCfg

from flashmimic.assets.mjcf import MULTISCALE_1S_FUTURE_OFFSETS, resolve_future_offsets
from flashmimic.engine.motion import Sampling
from flashmimic.robots import G1, RobotSpec, from_cfg

from .math_ops import (
    quat_conj,
    quat_from_euler_xyz,
    quat_mul,
    quat_rotate,
    quat_rotate_inv,
    quat_to_rot6d,
    quat_to_rotmat,
    yaw_quat,
)

if TYPE_CHECKING:
    from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv

DEFAULT_POSE_RANGE: dict[str, tuple[float, float]] = {
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "z": (-0.01, 0.01),
    "roll": (-0.1, 0.1),
    "pitch": (-0.1, 0.1),
    "yaw": (-0.2, 0.2),
}
DEFAULT_VELOCITY_RANGE: dict[str, tuple[float, float]] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}


def ground_contact_sensor_name(body_name: str) -> str:
    """Canonical MuJoCo ``<contact>`` sensor name for floor-vs-body net force."""
    return f"fm_ground_{body_name}"


def all_contact_sensor_name(body_name: str) -> str:
    """Canonical MuJoCo ``<contact>`` sensor name for all-contact foot net force."""
    return f"fm_all_{body_name}"


@dataclass(kw_only=True)
class FlashMimicMotionCommandCfg(CommandTermCfg):
    """Configuration for :class:`FlashMimicMotionCommand`."""

    entity_name: str = "robot"
    robot: str = G1.name
    motion_ref: torch.Tensor | None = None
    motion_ends: np.ndarray | Sequence[int] | None = None
    sampler: Any = None
    future_frame_offsets: tuple[int, ...] = MULTISCALE_1S_FUTURE_OFFSETS
    support_body_names: tuple[str, ...] = ()
    training: bool = True
    reset_perturbation: bool = True
    pose_range: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_POSE_RANGE)
    )
    velocity_range: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_VELOCITY_RANGE)
    )
    joint_position_range: tuple[float, float] = (-0.1, 0.1)
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    params: Mapping[str, Any] | None = None

    def build(self, env: ManagerBasedRlEnv) -> "FlashMimicMotionCommand":
        return FlashMimicMotionCommand(self, env)


class FlashMimicMotionCommand(CommandTerm):
    """UniLab 1.7.0 ``CommandTerm`` serving packed FlashMimic reference motions & state views.

    Mirrors the exact two-phase tracking semantics of ``flashmimic.engine.sim.TrainingEngine``:
      - Pre-step: snapshots ``prev_frame`` and ``command_root`` (pelvis pose prior to physics)
        and zeroes 4-substep peak contact force accumulators.
      - Substeps 0..3 (driven by ``FlashMimicMBAEnv.advance_physics``): accumulates 4-substep
        peak net contact forces and captures pre-last-substep ankle joint velocities.
      - Post-step: refreshes tracked body/joint state views, evaluates terminations & rewards
        against ``prev_frame`` (the command being tracked during that step), updates the
        25-step anchor displacement ring buffer, feeds failure statistics back into the
        motion sampler, and advances ``frame = min(frame + 1, clip_last)`` before computing
        the next observations.
    """

    cfg: FlashMimicMotionCommandCfg
    supports_reset_selection: ClassVar[bool] = False

    def __init__(self, cfg: FlashMimicMotionCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.spec: RobotSpec = from_cfg(cfg.robot)
        if cfg.motion_ref is None or cfg.motion_ends is None:
            raise ValueError(
                "FlashMimicMotionCommandCfg requires both motion_ref and motion_ends"
            )
        ref = torch.as_tensor(cfg.motion_ref, dtype=torch.float32, device=self._device).contiguous()
        ends_np = np.asarray(cfg.motion_ends, dtype=np.int64)
        if ends_np.ndim != 1 or len(ends_np) == 0:
            raise ValueError(f"motion_ends must be a non-empty 1D array, got shape {ends_np.shape}")
        if ref.ndim != 2 or tuple(ref.shape) != (int(ends_np[-1]), self.spec.ref_width):
            raise ValueError(
                f"motion_ref shape {tuple(ref.shape)} does not match "
                f"({int(ends_np[-1])}, {self.spec.ref_width}) for {self.spec.name}"
            )
        if not (np.diff(np.r_[0, ends_np]) >= 2).all():
            raise ValueError("Every motion clip must have at least 2 frames")

        self.ref = ref
        self.ends_np = ends_np
        self.ends = torch.as_tensor(ends_np, dtype=torch.long, device=self._device)
        self.clip_starts = torch.cat((self.ends.new_zeros(1), self.ends[:-1]))
        self.future_offsets = torch.as_tensor(
            resolve_future_offsets(cfg.future_frame_offsets),
            dtype=torch.long,
            device=self._device,
        )
        if int(self.future_offsets[0].item()) != 1:
            raise ValueError("First future_frame_offset must be 1 for t+1 lookahead and VFF")

        self.training = bool(cfg.training)
        self.reset_perturbation = bool(cfg.reset_perturbation) and self.training
        if cfg.sampler is None and self.training and isinstance(cfg.params, Mapping):
            if cfg.params.get("source_core_index") or cfg.params.get("source_core_sha256"):
                raise ValueError(
                    "FlashMimicMotionCommand refuses to silently fall back to uniform Sampling "
                    "when source_core_index/source_core_sha256 is configured; bind a verified "
                    "PrototypeCriticalSampling instance or pass allow_uniform_fallback=True via build_mba_env_cfg."
                )
        self.sampler = (
            cfg.sampler
            if cfg.sampler is not None
            else Sampling(self.ref, ends_np, device=self._device)
        )
        if hasattr(self.sampler, "critical") and int(self.sampler.critical.shape[0]) != self.num_envs:
            raise ValueError(
                f"Sampler lane count ({int(self.sampler.critical.shape[0])}) does not match "
                f"env.num_envs ({self.num_envs})"
            )

        self.robot = env.scene[cfg.entity_name]
        self.dof = self.spec.dof
        self.num_bodies = len(self.spec.bodies)
        self.support_body_names = tuple(cfg.support_body_names)
        self.num_support = len(self.support_body_names)
        self.contact_foot_bodies = tuple(self.spec.resolved_contact_foot_bodies)

        # Unique ordered body list requested in UniLab's packed SceneTensorReadPlan.
        unique_bodies: list[str] = []
        for bname in (*self.spec.bodies, *self.support_body_names):
            if bname not in unique_bodies:
                unique_bodies.append(bname)
        self._all_read_bodies = tuple(unique_bodies)
        self._tracked_in_read = torch.tensor(
            [self._all_read_bodies.index(b) for b in self.spec.bodies],
            dtype=torch.long,
            device=self._device,
        )
        self._support_in_read = torch.tensor(
            [self._all_read_bodies.index(b) for b in self.support_body_names],
            dtype=torch.long,
            device=self._device,
        )

        # Sensor names injected into prepared MJCF for ground-only & foot contact forces.
        self._ground_sensor_names = tuple(
            ground_contact_sensor_name(b) for b in self.support_body_names
        )
        self._foot_all_sensor_names = tuple(
            all_contact_sensor_name(b) for b in self.contact_foot_bodies
        )
        self._contact_sensor_names = self._ground_sensor_names + self._foot_all_sensor_names

        # Policy <-> joint index permutation tensors.
        self.policy_to_joint = torch.tensor(
            self.spec.policy_to_joint, dtype=torch.long, device=self._device
        )
        self.joint_to_policy = torch.tensor(
            self.spec.joint_to_policy, dtype=torch.long, device=self._device
        )
        self.ankle_joint_indices = torch.tensor(
            self.spec.ankle_joint_indices, dtype=torch.long, device=self._device
        )

        # Joint limits in canonical joint order for reset clamping and joint-limit reward.
        if self.spec.joint_limits:
            pol_lo = torch.tensor(
                [lo for lo, _ in self.spec.joint_limits], dtype=torch.float32, device=self._device
            )
            pol_hi = torch.tensor(
                [hi for _, hi in self.spec.joint_limits], dtype=torch.float32, device=self._device
            )
            self.joint_limits_lo = pol_lo.index_select(0, self.joint_to_policy)
            self.joint_limits_hi = pol_hi.index_select(0, self.joint_to_policy)
        else:
            lo_np, hi_np = env.backend.get_joint_range()
            self.joint_limits_lo = torch.as_tensor(lo_np, dtype=torch.float32, device=self._device)
            self.joint_limits_hi = torch.as_tensor(hi_np, dtype=torch.float32, device=self._device)

        # Persistent episode/command state tensors.
        n = self.num_envs
        self.clip = torch.zeros((n,), dtype=torch.long, device=self._device)
        self.frame = torch.zeros((n,), dtype=torch.long, device=self._device)
        self.prev_frame = torch.zeros((n,), dtype=torch.long, device=self._device)
        self.episode_steps = torch.zeros((n,), dtype=torch.long, device=self._device)
        self.command_root = torch.zeros((n, 7), dtype=torch.float32, device=self._device)
        self.command_root[:, 3] = 1.0
        self.anchor_xy_delta = torch.zeros((n, 25, 2), dtype=torch.float32, device=self._device)
        self.anchor_displacement_error = torch.zeros((n, 2), dtype=torch.float32, device=self._device)
        self.ankle_vel_before_last_substep = torch.zeros((n, 4), dtype=torch.float32, device=self._device)
        self.support_peak_forces = torch.zeros(
            (n, self.num_support + 2), dtype=torch.float32, device=self._device
        )

        # Cached post-read body & joint state buffers (valid during shape probe before bind_read_phase).
        self._body_pos_all = torch.zeros(
            (n, len(self._all_read_bodies), 3), dtype=torch.float32, device=self._device
        )
        self._body_quat_all = torch.zeros(
            (n, len(self._all_read_bodies), 4), dtype=torch.float32, device=self._device
        )
        self._body_quat_all[..., 0] = 1.0
        self._body_lin_vel_all = torch.zeros(
            (n, len(self._all_read_bodies), 3), dtype=torch.float32, device=self._device
        )
        self._body_ang_vel_all = torch.zeros(
            (n, len(self._all_read_bodies), 3), dtype=torch.float32, device=self._device
        )
        self._joint_pos = torch.zeros((n, self.dof), dtype=torch.float32, device=self._device)
        self._joint_vel = torch.zeros((n, self.dof), dtype=torch.float32, device=self._device)

        # Per-env default joint positions (optionally perturbed by startup encoder-bias event).
        self.default_joint_pos = (
            self.robot.data.default_joint_pos(self._device).clone().to(dtype=torch.float32)
        )
        self._body_view: Any = None
        self._joint_view: Any = None
        self._has_contact_sensors = False

        # Expose metrics container for UniLab CommandManager.
        self.metrics["clip_progress"] = torch.zeros((n,), dtype=torch.float32, device=self._device)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        """Declare tracked + support bodies for UniLab's single packed read plan."""
        return self._all_read_bodies

    @property
    def tensor_state_entity(self) -> str:
        return self.cfg.entity_name

    def bind_read_phase(self) -> None:
        """Bind read-plan reference and verify full compiled MuJoCo contact sensor coverage."""
        read_plan = getattr(self._env.scene, "read_plan", None)
        if read_plan is None:
            raise RuntimeError("FlashMimicMotionCommand requires a compiled SceneTensorReadPlan")
        self._read_plan = read_plan
        available_sensors = set(self._env.backend.get_sensor_names())
        missing_sensors = [s for s in self._contact_sensor_names if s not in available_sensors]
        if missing_sensors:
            raise RuntimeError(
                f"FlashMimicMotionCommand missing required MuJoCo contact sensor(s): "
                f"{missing_sensors[:8]} (total missing: {len(missing_sensors)})"
            )
        compiled_model = getattr(self._env.backend, "_model", None) or getattr(
            self._env.backend, "_cpu_model", None
        )
        if compiled_model is not None and self._contact_sensor_names:
            from .env import _validate_compiled_contact_sensors

            _validate_compiled_contact_sensors(
                compiled_model, self.support_body_names, self.contact_foot_bodies
            )
        self._has_contact_sensors = bool(self._contact_sensor_names)

    @property
    def command(self) -> torch.Tensor:
        """Primary command tensor: packed current-frame reference joint pos & vel ``(N, 2*dof)``."""
        row = self.ref.index_select(0, self.frame)
        return row[:, 182 : 182 + 2 * self.dof]

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self._body_pos_all.index_select(1, self._tracked_in_read)

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self._body_quat_all.index_select(1, self._tracked_in_read)

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_all.index_select(1, self._tracked_in_read)

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_all.index_select(1, self._tracked_in_read)

    @property
    def support_body_pos_z(self) -> torch.Tensor:
        if self.num_support == 0:
            return torch.zeros((self.num_envs, 0), dtype=torch.float32, device=self._device)
        return self._body_pos_all.index_select(1, self._support_in_read)[..., 2]

    @property
    def robot_root_pos_w(self) -> torch.Tensor:
        return self._body_pos_all[:, self._tracked_in_read[0], :]

    @property
    def robot_root_quat_w(self) -> torch.Tensor:
        return self._body_quat_all[:, self._tracked_in_read[0], :]

    @property
    def robot_root_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_all[:, self._tracked_in_read[0], :]

    @property
    def robot_root_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_all[:, self._tracked_in_read[0], :]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self._joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self._joint_vel

    def ref_rows(self, frame_idx: torch.Tensor | None = None) -> torch.Tensor:
        idx = self.frame if frame_idx is None else frame_idx
        return self.ref.index_select(0, idx)

    def ref_joint_pos_joint_order(self, frame_idx: torch.Tensor | None = None) -> torch.Tensor:
        return self.ref_rows(frame_idx)[:, 182 : 182 + self.dof]

    def ref_joint_vel_joint_order(self, frame_idx: torch.Tensor | None = None) -> torch.Tensor:
        return self.ref_rows(frame_idx)[:, 182 + self.dof : 182 + 2 * self.dof]

    def next_ref_joint_vel_joint_order(self, frame_idx: torch.Tensor | None = None) -> torch.Tensor:
        base = self.frame if frame_idx is None else frame_idx
        clip_last = self.ends.index_select(0, self.clip) - 1
        nxt = torch.minimum(base + 1, clip_last)
        return self.ref.index_select(0, nxt)[:, 182 + self.dof : 182 + 2 * self.dof]

    def sync_state_from_read_plan(self) -> None:
        """Copy fresh packed tensor views from ``SceneTensorReadPlan`` into persistent buffers."""
        read_plan = getattr(self._env.scene, "read_plan", None)
        if read_plan is None or not read_plan.ready:
            return
        body_view = read_plan.body_tensor_view(self.robot, self._all_read_bodies)
        joint_view = read_plan.joint_tensor_view(self.robot)
        self._body_pos_all.copy_(body_view.pos_w)
        self._body_quat_all.copy_(body_view.quat_w)
        self._body_lin_vel_all.copy_(body_view.lin_vel_w)
        self._body_ang_vel_all.copy_(body_view.ang_vel_w)
        self._joint_pos.copy_(joint_view.joint_pos)
        self._joint_vel.copy_(joint_view.joint_vel)

    def snapshot_pre_step(self) -> None:
        """Capture pre-step root pose & reference frame before physics substeps."""
        self.prev_frame.copy_(self.frame)
        self.command_root[:, :3].copy_(self.robot_root_pos_w)
        self.command_root[:, 3:7].copy_(self.robot_root_quat_w)
        self.support_peak_forces.zero_()

    def capture_pre_last_substep_ankle_vel(self) -> None:
        """Record ankle joint velocities immediately prior to the final physics substep."""
        read_plan = getattr(self._env.scene, "read_plan", None)
        if read_plan is not None:
            read_plan.refresh()
            joint_view = read_plan.joint_tensor_view(self.robot)
            self.ankle_vel_before_last_substep.copy_(
                joint_view.joint_vel.index_select(1, self.ankle_joint_indices)
            )

    def accumulate_substep_contacts(self) -> None:
        """Update 4-substep peak net contact forces from the completed physics solve.

        Reads the solve-time ``sensordata`` directly without calling ``refresh_sensors()``,
        avoiding a post-integration forward pass that would shift contact impulses one
        physics state late relative to Direct ``TrainingEngine``.
        """
        if not self._has_contact_sensors:
            return
        backend = self._env.backend
        for idx, sname in enumerate(self._contact_sensor_names):
            raw = backend.get_sensor_view(sname)
            vec = torch.as_tensor(raw, dtype=torch.float32, device=self._device)
            mag = torch.linalg.norm(vec, dim=-1)
            torch.maximum(self.support_peak_forces[:, idx], mag, out=self.support_peak_forces[:, idx])

    def update_post_step_tracking(self) -> None:
        """Refresh post-physics state and 25-step anchor displacement window for ``prev_frame``."""
        self.sync_state_from_read_plan()
        self.episode_steps.add_(1)
        ref = self.ref_rows(self.prev_frame)
        drift_xy = self.robot_root_pos_w[:, :2] - ref[:, :2]
        fresh = (self.episode_steps == 1).unsqueeze(1)
        self.anchor_displacement_error.copy_(
            torch.where(fresh, torch.zeros_like(drift_xy), drift_xy - self.anchor_xy_delta[:, 0, :])
        )
        shifted = torch.cat((self.anchor_xy_delta[:, 1:, :], drift_xy.unsqueeze(1)), dim=1)
        self.anchor_xy_delta.copy_(
            torch.where(fresh.unsqueeze(-1), drift_xy.unsqueeze(1).expand_as(shifted), shifted)
        )

    def build_goal_observation(self, frame_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Compute 10-frame multi-scale lookahead goal matching ``mdp.transition`` to ``<=1e-6``."""
        f = self.frame if frame_idx is None else frame_idx
        clip_last = self.ends.index_select(0, self.clip) - 1
        cur = self.ref.index_select(0, f)
        cur_pos = cur[:, :3]
        cur_q = cur[:, 3:7]
        inv_yaw = quat_conj(yaw_quat(cur_q, 1.0))

        # Gather all 10 future frames in one batched index_select.
        g_idx = torch.minimum(f[:, None] + self.future_offsets[None, :], clip_last[:, None])
        fut = self.ref.index_select(0, g_idx.reshape(-1)).reshape(self.num_envs, 10, self.spec.ref_width)
        fut_pos = fut[..., :3]
        fut_q = fut[..., 3:7]
        fut_lin = fut[..., 7:10]
        fut_ang = fut[..., 10:13]
        fut_jpos = fut[..., 182 : 182 + self.dof].index_select(2, self.policy_to_joint)
        fut_jvel = 0.1 * fut[..., 182 + self.dof : 182 + 2 * self.dof].index_select(
            2, self.policy_to_joint
        )

        inv_exp = inv_yaw[:, None, :].expand(-1, 10, -1)
        xyz = quat_rotate(inv_exp, fut_pos - cur_pos[:, None, :])
        rot6 = quat_to_rot6d(quat_mul(inv_exp, fut_q))
        lin_b = quat_rotate_inv(fut_q, fut_lin)
        ang_b = quat_rotate_inv(fut_q, fut_ang)
        block = torch.cat((xyz, rot6, lin_b, ang_b, fut_jpos, fut_jvel), dim=-1)
        return block.reshape(self.num_envs, -1)

    def _sample_uniform(self, lo: float, hi: float, shape: tuple[int, ...]) -> torch.Tensor:
        return self._rng.uniform(lo, hi, shape, dtype=torch.float32)

    def _resample_command(self, reset_mask: torch.Tensor) -> None:
        if not bool(reset_mask.any()):
            return
        n = self.num_envs
        c_all, f_all = self.sampler.sample(n)
        c_new = c_all.to(device=self._device, dtype=torch.long)
        f_new = f_all.to(device=self._device, dtype=torch.long)
        self.clip.copy_(torch.where(reset_mask, c_new, self.clip))
        self.frame.copy_(torch.where(reset_mask, f_new, self.frame))
        self.prev_frame.copy_(torch.where(reset_mask, f_new, self.prev_frame))
        self.episode_steps.masked_fill_(reset_mask, 0)
        self.anchor_xy_delta.masked_fill_(reset_mask[:, None, None], 0.0)
        self.anchor_displacement_error.masked_fill_(reset_mask[:, None], 0.0)
        self.support_peak_forces.masked_fill_(reset_mask[:, None], 0.0)

        sel_ref = self.ref.index_select(0, self.frame)
        root_pos = sel_ref[:, 0:3].clone()
        root_quat = sel_ref[:, 3:7].clone()
        root_lin_vel = sel_ref[:, 7:10].clone()
        root_ang_vel = sel_ref[:, 10:13].clone()
        jpos = sel_ref[:, 182 : 182 + self.dof].clone()
        jvel = sel_ref[:, 182 + self.dof : 182 + 2 * self.dof].clone()

        if self.reset_perturbation:
            pr = self.cfg.pose_range
            vr = self.cfg.velocity_range
            roll = self._sample_uniform(pr["roll"][0], pr["roll"][1], (n,))
            pitch = self._sample_uniform(pr["pitch"][0], pr["pitch"][1], (n,))
            yaw = self._sample_uniform(pr["yaw"][0], pr["yaw"][1], (n,))
            root_quat = quat_mul(quat_from_euler_xyz(roll, pitch, yaw), root_quat)
            root_pos[:, 0] += self._sample_uniform(pr["x"][0], pr["x"][1], (n,))
            root_pos[:, 1] += self._sample_uniform(pr["y"][0], pr["y"][1], (n,))
            root_pos[:, 2] += self._sample_uniform(pr["z"][0], pr["z"][1], (n,))
            root_lin_vel[:, 0] += self._sample_uniform(vr["x"][0], vr["x"][1], (n,))
            root_lin_vel[:, 1] += self._sample_uniform(vr["y"][0], vr["y"][1], (n,))
            root_lin_vel[:, 2] += self._sample_uniform(vr["z"][0], vr["z"][1], (n,))
            root_ang_vel[:, 0] += self._sample_uniform(vr["roll"][0], vr["roll"][1], (n,))
            root_ang_vel[:, 1] += self._sample_uniform(vr["pitch"][0], vr["pitch"][1], (n,))
            root_ang_vel[:, 2] += self._sample_uniform(vr["yaw"][0], vr["yaw"][1], (n,))
            jlo, jhi = self.cfg.joint_position_range
            jpos = (jpos + self._sample_uniform(jlo, jhi, (n, self.dof))).clamp(
                self.joint_limits_lo[None, :], self.joint_limits_hi[None, :]
            )

        root_state = torch.cat((root_pos, root_quat, root_lin_vel, root_ang_vel), dim=-1).contiguous()
        self.robot.write_motion_state_tensor_to_sim(
            root_state, jpos.contiguous(), jvel.contiguous(), reset_mask
        )
        m7 = reset_mask[:, None]
        self.command_root.copy_(torch.where(m7, root_state[:, :7], self.command_root))

    def refresh_reset(self, reset_mask: torch.Tensor) -> None:
        """Sync packed tensor views after reset state commits (mask-preserving boundary)."""
        del reset_mask
        self.sync_state_from_read_plan()

    def post_compute_reset(self) -> None:
        """Mask-preserving post-compute boundary after reset."""
        self.sync_state_from_read_plan()

    def post_compute(self) -> None:
        """Sync packed tensor views after reset state commits so reset observations are current."""
        self.sync_state_from_read_plan()

    def _update_metrics(self) -> None:
        clip_start = self.clip_starts.index_select(0, self.clip)
        clip_len = (self.ends.index_select(0, self.clip) - clip_start).clamp_min(1).float()
        self.metrics["clip_progress"].copy_((self.frame - clip_start).float() / clip_len)

    def _update_command(self) -> None:
        terminated = self._env.termination_manager.terminated.bool()
        self.sampler.observe(self.prev_frame.to(torch.int32), terminated)
        if self.sampler.advance():
            self.sampler.refresh()
        clip_last = self.ends.index_select(0, self.clip) - 1
        can_advance = (~terminated) & (self.frame < clip_last)
        self.frame.copy_(torch.where(can_advance, self.frame + 1, self.frame))

    def relative_heading_and_anchor(
        self, frame_idx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact two-phase relative heading & anchor matching ``mdp.transition`` (``training==2``)."""
        ref = self.ref_rows(frame_idx)
        prior_q = self.command_root[:, 3:7]
        ref_q = ref[:, 3:7]
        heading = yaw_quat(quat_mul(prior_q, quat_conj(ref_q)), 0.5)
        anchor = torch.stack((self.command_root[:, 0], self.command_root[:, 1], ref[:, 2]), dim=-1)
        return heading, anchor

    def root_rotmat(self) -> torch.Tensor:
        return quat_to_rotmat(self.robot_root_quat_w)
