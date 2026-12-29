"""UniLab 1.7.0 MBA event terms for startup/reset domain randomization and periodic pushes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from unilab.managers.event_manager import EventTermCfg
from unilab.managers.manager_base import ManagerTermBase

from flashmimic.robots import G1, from_cfg

if TYPE_CHECKING:
    from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv


class StratifiedGeomFriction(ManagerTermBase):
    """Apply FlashMimic 64-bucket stratified or uniform ``[0.3, 1.6]`` per-env geom friction.

    Binds ``geom_friction`` on the cold path via ``entity.bind_geom_friction_write`` and
    samples fixed per-environment friction buckets once at initialization, reapplying
    cached values idempotently inside the UniLab reset transaction.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.cfg = cfg
        entity_name = str(cfg.params.get("entity_name", "robot"))
        self._entity = env.scene[entity_name]
        self._geom_ids, self._default_friction = self._entity.bind_geom_friction_write(
            None, term_name="stratified_geom_friction"
        )
        self._friction_stratified: Sequence[float] | None = cfg.params.get("friction_stratified")
        self._cached_friction: torch.Tensor | None = None

    def _ensure_table(self) -> torch.Tensor:
        if self._cached_friction is not None:
            return self._cached_friction
        n = self._env.num_envs
        device = self._env.device
        if self._friction_stratified is not None:
            n_low = int(self._friction_stratified[0])
            lo_a, lo_b = float(self._friction_stratified[1]), float(self._friction_stratified[2])
            hi_a, hi_b = float(self._friction_stratified[3]), float(self._friction_stratified[4])
            low = torch.linspace(lo_a, lo_b, n_low, device=device)
            high = torch.linspace(hi_a, hi_b, 64 - n_low, device=device)
            buckets = torch.cat((low, high), dim=0)
        else:
            buckets = self._env.rng.uniform(0.3, 1.6, (64,), dtype=torch.float32)
        idx = torch.randint(
            0, 64, (n, 1), generator=self._env.rng.generator, device=device, dtype=torch.long
        )
        mu = buckets[idx]
        table = self._default_friction.to(device=device, dtype=torch.float32).unsqueeze(0).expand(n, -1, -1).clone()
        table[..., 0] = mu
        self._cached_friction = table
        return table

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        **_unused: Any,
    ) -> None:
        ids = (
            torch.arange(env.num_envs, dtype=torch.long, device=env.device)
            if env_ids is None
            else torch.as_tensor(env_ids, dtype=torch.long, device=env.device).reshape(-1)
        )
        if ids.numel() == 0:
            return
        table = self._ensure_table()
        self._entity.write_geom_friction_to_sim(
            table.index_select(0, ids),
            self._geom_ids,
            ids,
            term_name="stratified_geom_friction",
        )


class MassInertiaWristLoadAndComDR(ManagerTermBase):
    """Apply FlashMimic body mass, inertia, optional wrist-load, and torso CoM randomization.

    Binds ``body_mass``, ``body_inertia``, and ``body_ipos`` on the cold path via UniLab's
    public entity binding API and samples fixed per-environment values once, reapplying
    idempotently inside the reset transaction.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.cfg = cfg
        entity_name = str(cfg.params.get("entity_name", "robot"))
        self._spec = from_cfg(cfg.params.get("robot", G1.name))
        self._entity = env.scene[entity_name]
        self._wrist_load_dr: Sequence[float] | None = cfg.params.get("wrist_load_dr")
        com_raw = cfg.params.get("com_range", (0.025, 0.05, 0.05))
        self._com_range = (float(com_raw[0]), float(com_raw[1]), float(com_raw[2]))

        body_ids, _ = self._entity.find_bodies(list(self._spec.mass_bodies), preserve_order=True)
        self._mass_body_ids, self._default_mass = self._entity.bind_body_mass_write(
            body_ids, term_name="flashmimic_mass_inertia_dr"
        )
        self._inertia_body_ids, self._default_inertia = self._entity.bind_body_inertia_write(
            body_ids, term_name="flashmimic_mass_inertia_dr"
        )
        self._torso_body_ids, self._default_ipos = self._entity.bind_body_ipos_write(
            [body_ids[0]], term_name="flashmimic_mass_inertia_dr"
        )
        self._cached_mass: torch.Tensor | None = None
        self._cached_inertia: torch.Tensor | None = None
        self._cached_ipos: torch.Tensor | None = None

    def _ensure_tables(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cached_mass is not None:
            assert self._cached_inertia is not None and self._cached_ipos is not None
            return self._cached_mass, self._cached_inertia, self._cached_ipos

        n = self._env.num_envs
        device = self._env.device
        num_parts = len(self._mass_body_ids)
        base_mass = self._default_mass.to(device=device, dtype=torch.float32).unsqueeze(0).expand(n, -1).clone()
        base_inertia = (
            self._default_inertia.to(device=device, dtype=torch.float32).unsqueeze(0).expand(n, -1, -1).clone()
        )
        base_ipos = (
            self._default_ipos.to(device=device, dtype=torch.float32).unsqueeze(0).expand(n, -1, -1).clone()
        )

        factor = self._env.rng.uniform(0.8, 2.5, (n, num_parts), dtype=torch.float32)
        if self._spec is not G1:
            factor[:, 0] = self._env.rng.uniform(
                float(self._spec.torso_scale[0]),
                float(self._spec.torso_scale[1]),
                (n,),
                dtype=torch.float32,
            )
        mass = base_mass * factor
        inertia = base_inertia * factor.unsqueeze(-1)

        if self._wrist_load_dr is not None and num_parts >= 3:
            prob, max_kg = float(self._wrist_load_dr[0]), float(self._wrist_load_dr[1])
            if prob > 0.0 and max_kg > 0.0:
                has_load = (self._env.rng.uniform(0.0, 1.0, (n, 1), dtype=torch.float32) < prob).float()
                extra = has_load * self._env.rng.uniform(0.0, max_kg, (n, 2), dtype=torch.float32)
                old_w = mass[:, 1:3].clone()
                ratio = (old_w + extra) / old_w
                mass[:, 1:3] = old_w + extra
                inertia[:, 1:3] = inertia[:, 1:3] * ratio.unsqueeze(-1)

        com_scale = torch.tensor(self._com_range, dtype=torch.float32, device=device).view(1, 1, 3)
        ipos = base_ipos + self._env.rng.uniform(-1.0, 1.0, (n, 1, 3), dtype=torch.float32) * com_scale

        self._cached_mass = mass
        self._cached_inertia = inertia
        self._cached_ipos = ipos
        return mass, inertia, ipos

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        **_unused: Any,
    ) -> None:
        ids = (
            torch.arange(env.num_envs, dtype=torch.long, device=env.device)
            if env_ids is None
            else torch.as_tensor(env_ids, dtype=torch.long, device=env.device).reshape(-1)
        )
        if ids.numel() == 0:
            return
        mass, inertia, ipos = self._ensure_tables()
        self._entity.write_body_mass_to_sim(
            mass.index_select(0, ids),
            self._mass_body_ids,
            ids,
            term_name="flashmimic_mass_inertia_dr",
        )
        self._entity.write_body_inertia_to_sim(
            inertia.index_select(0, ids),
            self._inertia_body_ids,
            ids,
            term_name="flashmimic_mass_inertia_dr",
        )
        self._entity.write_body_ipos_to_sim(
            ipos.index_select(0, ids),
            self._torso_body_ids,
            ids,
            term_name="flashmimic_mass_inertia_dr",
        )


def randomize_startup_default_joint_bias(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    command_name: str = "motion",
    bias_range: float = 0.01,
) -> None:
    """Apply FlashMimic startup ±0.01 rad per-env default joint position bias."""
    cmd: Any = env.command_manager.get_term(command_name)
    ids = (
        torch.arange(env.num_envs, dtype=torch.long, device=env.device)
        if env_ids is None
        else torch.as_tensor(env_ids, dtype=torch.long, device=env.device).reshape(-1)
    )
    if ids.numel() == 0:
        return
    base = cmd.robot.data.default_joint_pos(env.device).index_select(0, ids).to(dtype=torch.float32)
    delta = env.rng.uniform(
        -float(bias_range), float(bias_range), (int(ids.numel()), cmd.dof), dtype=torch.float32
    )
    cmd.default_joint_pos[ids] = base + delta


def push_robot_root_velocity(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    entity_name: str = "robot",
    lin_vel_range: tuple[float, float, float] = (0.5, 0.5, 0.2),
    ang_vel_range: tuple[float, float, float] = (0.52, 0.52, 0.78),
) -> None:
    """Periodic 4-6 s root linear and angular velocity push perturbation matching ``mdp.transition``."""
    entity = env.scene[entity_name]
    ids = (
        torch.arange(env.num_envs, dtype=torch.long, device=env.device)
        if env_ids is None
        else torch.as_tensor(env_ids, dtype=torch.long, device=env.device).reshape(-1)
    )
    if ids.numel() == 0:
        return
    k = int(ids.numel())
    lin_scale = torch.tensor(lin_vel_range, dtype=torch.float32, device=env.device).view(1, 3)
    ang_scale = torch.tensor(ang_vel_range, dtype=torch.float32, device=env.device).view(1, 3)
    lin_delta = env.rng.uniform(-1.0, 1.0, (k, 3), dtype=torch.float32) * lin_scale
    ang_delta = env.rng.uniform(-1.0, 1.0, (k, 3), dtype=torch.float32) * ang_scale
    entity.apply_root_velocity_delta_to_sim(
        lin_delta, ang_delta, env_ids=ids, term_name="push_robot_root_velocity"
    )
