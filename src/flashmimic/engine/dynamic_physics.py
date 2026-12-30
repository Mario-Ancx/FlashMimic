"""Robot-agnostic opt-in physics extensions for dynamic and airborne humanoid motions.

All mechanisms default strictly OFF and are 100% physics-based and robot-agnostic
(zero clip-ID, filename, or category branching):

1. Extended reference excitation gate on 2nd-order action smoothness and swing-foot
   clearance when airborne or tilted (via ``acceleration_gate`` extended fields).
2. Physics-feasible domain randomization (``physics_feasible_dr``):
   - Computes per-clip takeoff friction demand ``mu_req_clip`` from smoothed Newtonian
     root acceleration during grounded frames near airborne/tilted phases, enforcing
     ``mu_env >= min(friction_cap, mu_req_clip)`` without altering normal locomotion
     low-friction DR.
   - Computes per-clip peak wrist linear speed ``v_wrist_max`` purely from reference
     kinematics and exempts clips exceeding ``wrist_speed_threshold`` from extra wrist
     load DR while preserving full wrist DR on normal motions.
3. 3D dynamic-excitation coverage sampling (``excitation_sampling``):
   - Extends the 2D ``(pelvis_z, xy_speed)`` motion histogram with a pure-physics 3rd
     excitation tier axis (grounded / agile / airborne / extreme-dynamic) blended with
     the 2D baseline balance.
4. Training-only upper-body lookahead reward (``upper_body_lead``):
   - Evaluates upper-body/arm tracked links and joints (resolved from ``RobotSpec``)
     against ``ref[min(c_last, f + lead_frames)]`` while keeping lower-body/root rewards,
     actor observations, PD decoder, and deployment contracts unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import logging
import math
import os
from typing import Any

import numpy as np
import torch

from .acceleration_gate import (
    ACC_GATE_LOG_EPS_ROOT,
    AccelerationGateConfig,
    ENGINE_CTRL_DT,
    RefAccLayout,
    resolve_ref_acc_layout,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - warp available in GPU runtime envs
    wp = None  # type: ignore[assignment]

GRAVITY_MPS2: float = 9.81

ALLOWED_PHYSICS_DR_KEYS = frozenset({
    "enabled",
    "friction_cap",
    "wrist_speed_threshold",
    "grounded_foot_z",
    "ballistic_foot_z",
    "ballistic_r22_max",
    "takeoff_window",
})

ALLOWED_UPPER_BODY_LEAD_KEYS = frozenset({
    "enabled",
    "lead_frames",
    "wrist_pos_boost",
    "arm_jpos_scale",
    "arm_jvel_scale",
})

ALLOWED_EXCITATION_SAMPLING_KEYS = frozenset({
    "enabled",
    "ang_vel_med",
    "ang_vel_high",
    "tilt_r22_med",
    "tilt_r22_air",
    "tilt_r22_inv",
    "airborne_foot_z",
    "power",
    "max_bin_boost",
    "blend_with_2d",
    "late_blend_with_2d",
    "late_anneal_start_frac",
    "late_anneal_end_frac",
    "split_inverted_tier",
    "inverted_tier_floor",
    "inverted_tier_floor_post_blend",
    "inverted_tier_floor_late",
    "inverted_tier_uniform",
    "inverted_tier_uniform_blend",
    "inverted_root_z_min",
    "inverted_foot_z_min",
    "air_rot_requires_airborne",
    "propagate_t3_to_clip",
})


def _req_float(name: str, val: Any, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    v = float(val)
    if not (lo <= v <= hi):
        raise ValueError(f"{name} must be in [{lo:g}, {hi:g}], got {v!r}")
    return v


def _req_int(name: str, val: Any, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"{name} must be an int in [{lo}, {hi}], got {val!r}")
    return int(val)


@dataclass(frozen=True)
class PhysicsFeasibleDRConfig:
    """Validated physics-based DR feasibility bounds (100% clip-ID-free)."""

    enabled: bool = True
    friction_cap: float = 0.85
    wrist_speed_threshold: float = 4.5  # m/s
    grounded_foot_z: float = 0.12       # m (ankle body link center near floor)
    ballistic_foot_z: float = 0.20      # m (both feet clearly airborne)
    ballistic_r22_max: float = 0.60     # cos(tilt) (< 0.60 => > 53 deg tilt)
    takeoff_window: int = 15            # control frames (~0.30 s at 50 Hz)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"physics_feasible_dr.enabled must be bool, got {self.enabled!r}")
        object.__setattr__(self, "friction_cap", _req_float("friction_cap", self.friction_cap, 0.1, 3.0))
        object.__setattr__(
            self,
            "wrist_speed_threshold",
            _req_float("wrist_speed_threshold", self.wrist_speed_threshold, 0.5, 50.0),
        )
        object.__setattr__(
            self, "grounded_foot_z", _req_float("grounded_foot_z", self.grounded_foot_z, 0.01, 1.0)
        )
        object.__setattr__(
            self, "ballistic_foot_z", _req_float("ballistic_foot_z", self.ballistic_foot_z, 0.02, 2.0)
        )
        object.__setattr__(
            self, "ballistic_r22_max", _req_float("ballistic_r22_max", self.ballistic_r22_max, -1.0, 1.0)
        )
        object.__setattr__(self, "takeoff_window", _req_int("takeoff_window", self.takeoff_window, 1, 60))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_physics_feasible_dr_config(raw: Any) -> PhysicsFeasibleDRConfig | None:
    if raw is None or raw is False:
        return None
    if isinstance(raw, PhysicsFeasibleDRConfig):
        return raw if raw.enabled else None
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"physics_feasible_dr must be a mapping, False, or None, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw.keys()) - ALLOWED_PHYSICS_DR_KEYS)
    if unknown:
        raise ValueError(f"Unknown physics_feasible_dr field(s): {unknown}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"physics_feasible_dr.enabled must be strict bool, got {enabled!r}")
    cfg = PhysicsFeasibleDRConfig(
        enabled=enabled,
        friction_cap=raw.get("friction_cap", 0.85),
        wrist_speed_threshold=raw.get("wrist_speed_threshold", 4.5),
        grounded_foot_z=raw.get("grounded_foot_z", 0.12),
        ballistic_foot_z=raw.get("ballistic_foot_z", 0.20),
        ballistic_r22_max=raw.get("ballistic_r22_max", 0.60),
        takeoff_window=raw.get("takeoff_window", 15),
    )
    return cfg if cfg.enabled else None


@dataclass(frozen=True)
class UpperBodyLeadConfig:
    """Training-only upper-body/arm reward target lead (zero eval/deploy contract edits)."""

    enabled: bool = True
    lead_frames: int = 1
    wrist_pos_boost: float = 0.8
    arm_jpos_scale: float = 1.5
    arm_jvel_scale: float = 1.5

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"upper_body_lead.enabled must be bool, got {self.enabled!r}")
        object.__setattr__(self, "lead_frames", _req_int("lead_frames", self.lead_frames, 0, 5))
        object.__setattr__(
            self, "wrist_pos_boost", _req_float("wrist_pos_boost", self.wrist_pos_boost, 0.0, 5.0)
        )
        object.__setattr__(
            self, "arm_jpos_scale", _req_float("arm_jpos_scale", self.arm_jpos_scale, 0.5, 4.0)
        )
        object.__setattr__(
            self, "arm_jvel_scale", _req_float("arm_jvel_scale", self.arm_jvel_scale, 0.5, 4.0)
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_upper_body_lead_config(raw: Any) -> UpperBodyLeadConfig | None:
    if raw is None or raw is False:
        return None
    if isinstance(raw, UpperBodyLeadConfig):
        return raw if raw.enabled else None
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"upper_body_lead must be a mapping, False, or None, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw.keys()) - ALLOWED_UPPER_BODY_LEAD_KEYS)
    if unknown:
        raise ValueError(f"Unknown upper_body_lead field(s): {unknown}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"upper_body_lead.enabled must be strict bool, got {enabled!r}")
    cfg = UpperBodyLeadConfig(
        enabled=enabled,
        lead_frames=raw.get("lead_frames", 1),
        wrist_pos_boost=raw.get("wrist_pos_boost", 0.8),
        arm_jpos_scale=raw.get("arm_jpos_scale", 1.5),
        arm_jvel_scale=raw.get("arm_jvel_scale", 1.5),
    )
    return cfg if cfg.enabled else None


# ---------------------------------------------------------------------------
# 1. Offline Clip-Level Kinematic Physics DR Feasibility Computation
# ---------------------------------------------------------------------------


def _raycast_vertical_obbs_clip_np(
    foot_xy: np.ndarray,  # (T, 2, 2)
    z0: np.ndarray,       # (T,)
    box_pos: np.ndarray,  # (K, 3)
    box_rot: np.ndarray,  # (K, 3, 3)
    box_half: np.ndarray, # (K, 3)
    box_active: np.ndarray,  # (K,)
    floor_z: float = 0.0,
) -> np.ndarray:
    """Exact NumPy mirror of ``terrain._raycast_vertical_obbs_at_xy`` for 2 feet."""
    active_idx = np.flatnonzero(box_active > 0.5)
    t_len = int(foot_xy.shape[0])
    best_z = np.full((t_len, 2), float(floor_z), dtype=np.float32)
    if active_idx.size == 0 or t_len == 0:
        return best_z
    b_pos = box_pos[active_idx].astype(np.float32, copy=False)
    b_rot = box_rot[active_idx].astype(np.float32, copy=False)
    b_half = box_half[active_idx].astype(np.float32, copy=False)

    ray_o = np.empty((t_len, 2, 3), dtype=np.float32)
    ray_o[:, :, :2] = foot_xy
    ray_o[:, :, 2] = z0[:, None]

    pr = ray_o[:, :, None, :] - b_pos[None, None, :, :]
    o = np.einsum("tfmi,mia->tfma", pr, b_rot)
    d = -b_rot[:, 2, :]

    par = np.abs(d) < 1.0e-8
    sd = np.where(par, 1.0, d)
    inv = 1.0 / sd
    t1 = (-b_half[None, None, :, :] - o) * inv[None, None, :, :]
    t2 = (b_half[None, None, :, :] - o) * inv[None, None, :, :]
    inside = np.abs(o) <= b_half[None, None, :, :]
    t_lo = np.where(par[None, None, :, :], np.where(inside, -1.0e9, 1.0e9), np.minimum(t1, t2))
    t_hi = np.where(par[None, None, :, :], np.where(inside, 1.0e9, -1.0e9), np.maximum(t1, t2))

    t_enter = t_lo.max(axis=-1)
    t_exit = t_hi.min(axis=-1)
    hit = (t_exit >= t_enter) & (t_exit >= 0.0) & (t_enter >= 0.0)
    z_hit = np.where(hit, z0[:, None, None] - t_enter, float(floor_z))
    return np.maximum(best_z, z_hit.max(axis=-1)).astype(np.float32, copy=False)


def compute_clip_physics_dr_bounds(
    ref: torch.Tensor | np.ndarray,
    ends: torch.Tensor | np.ndarray,
    spec: Any,
    cfg: PhysicsFeasibleDRConfig,
    *,
    ctrl_dt: float = ENGINE_CTRL_DT,
    terrain_pack: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute per-clip ``(min_friction, disable_wrist_dr, stats)`` purely from reference physics."""
    from flashmimic.tasks.analytical_terrain import DEFAULT_RAY_ORIGIN_Z_OFFSET

    ends_np = (
        ends.detach().cpu().numpy().astype(np.int64, copy=False)
        if isinstance(ends, torch.Tensor)
        else np.asarray(ends, dtype=np.int64)
    )
    roles = spec.body_role_indices
    foot_l, foot_r = int(roles[3]), int(roles[4])
    wrist_l, wrist_r = int(roles[7]), int(roles[8])
    fl_x_col, fl_y_col, fl_z_col = 13 * foot_l + 0, 13 * foot_l + 1, 13 * foot_l + 2
    fr_x_col, fr_y_col, fr_z_col = 13 * foot_r + 0, 13 * foot_r + 1, 13 * foot_r + 2
    wl_v_sl = slice(13 * wrist_l + 7, 13 * wrist_l + 10)
    wr_v_sl = slice(13 * wrist_r + 7, 13 * wrist_r + 10)

    n_clips = int(len(ends_np))
    starts_np = np.concatenate(([0], ends_np[:-1]))
    min_friction = np.zeros(n_clips, dtype=np.float32)
    disable_wrist = np.zeros(n_clips, dtype=np.bool_)
    mu_raw_arr = np.zeros(n_clips, dtype=np.float32)
    vw_arr = np.zeros(n_clips, dtype=np.float32)
    has_air = np.zeros(n_clips, dtype=np.bool_)

    t_c2r: np.ndarray | None = None
    t_pos = t_rot = t_half = t_act = None
    t_floor_z = 0.0
    if terrain_pack is not None:
        t_c2r = terrain_pack.clip_to_row.detach().cpu().numpy().astype(np.int64, copy=False)
        t_pos = terrain_pack.table_pos.detach().cpu().numpy()
        t_rot = terrain_pack.table_rot.detach().cpu().numpy()
        t_half = terrain_pack.table_half.detach().cpu().numpy()
        t_act = terrain_pack.table_active.detach().cpu().numpy()
        t_floor_z = float(terrain_pack.floor_z)

    dt = float(ctrl_dt)
    g = GRAVITY_MPS2
    win = int(cfg.takeoff_window)
    is_torch_cuda = isinstance(ref, torch.Tensor) and ref.is_cuda

    def _compute_min_fz_agl(
        ci: int, sub_fl_xyz: np.ndarray, sub_fr_xyz: np.ndarray, sub_root_z: np.ndarray
    ) -> np.ndarray:
        if t_c2r is not None and int(t_c2r[ci]) > 0:
            row = int(t_c2r[ci])
            fxy = np.stack([sub_fl_xyz[:, :2], sub_fr_xyz[:, :2]], axis=1)
            z0 = sub_root_z + float(DEFAULT_RAY_ORIGIN_Z_OFFSET)
            gz = _raycast_vertical_obbs_clip_np(
                fxy, z0, t_pos[row], t_rot[row], t_half[row], t_act[row], floor_z=t_floor_z
            )
            return np.minimum(sub_fl_xyz[:, 2] - gz[:, 0], sub_fr_xyz[:, 2] - gz[:, 1])
        return np.minimum(sub_fl_xyz[:, 2], sub_fr_xyz[:, 2])

    if is_torch_cuda:
        dev = ref.device
        ends_t = torch.as_tensor(ends_np, dtype=torch.long, device=dev)
        vw_t = torch.zeros(n_clips, dtype=torch.float32, device=dev)
        air_t = torch.zeros(n_clips, dtype=torch.int32, device=dev)
        chunk = 1 << 20
        n_frames = int(ref.shape[0])
        for a in range(0, n_frames, chunk):
            b = min(a + chunk, n_frames)
            seg = ref[a:b]
            f_idx = torch.arange(a, b, dtype=torch.long, device=dev)
            c_idx = torch.searchsorted(ends_t, f_idx, right=True).clamp_max(max(n_clips - 1, 0))
            vw = torch.maximum(
                torch.linalg.norm(seg[:, wl_v_sl], dim=-1),
                torch.linalg.norm(seg[:, wr_v_sl], dim=-1),
            )
            vw_t.scatter_reduce_(0, c_idx, vw, reduce="amax", include_self=True)
            min_fz = torch.minimum(seg[:, fl_z_col], seg[:, fr_z_col])
            qx, qy = seg[:, 4], seg[:, 5]
            r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
            air_f = ((min_fz > cfg.ballistic_foot_z) | (r22 < cfg.ballistic_r22_max)).to(torch.int32)
            air_t.scatter_reduce_(0, c_idx, air_f, reduce="amax", include_self=True)
        vw_arr[:] = vw_t.cpu().numpy()
        has_air[:] = air_t.cpu().numpy() > 0
        disable_wrist[:] = vw_arr > cfg.wrist_speed_threshold
        air_clips = np.flatnonzero(has_air)
        cols_air = [fl_x_col, fl_y_col, fl_z_col, fr_x_col, fr_y_col, fr_z_col, 2, 4, 5, 7, 8, 9]
        batch_clips = 512
        for b0 in range(0, len(air_clips), batch_clips):
            sub_clips = air_clips[b0 : b0 + batch_clips]
            slices = [ref[int(starts_np[ci]) : int(ends_np[ci]), cols_air] for ci in sub_clips]
            lens = [int(s.shape[0]) for s in slices]
            cat_np = torch.cat(slices, dim=0).detach().cpu().numpy()
            off = 0
            for ci, t_len in zip(sub_clips, lens):
                sub = cat_np[off : off + t_len]
                off += t_len
                min_fz = _compute_min_fz_agl(int(ci), sub[:, 0:3], sub[:, 3:6], sub[:, 6])
                qx, qy = sub[:, 7], sub[:, 8]
                r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
                air = (min_fz > cfg.ballistic_foot_z) | (r22 < cfg.ballistic_r22_max)
                if not air.any():
                    continue
                vr = sub[:, 9:12]
                vr_s = vr.copy()
                if t_len >= 5:
                    vr_s[1:-1] = 0.25 * vr[:-2] + 0.5 * vr[1:-1] + 0.25 * vr[2:]
                a_r = np.gradient(vr_s, dt, axis=0)
                a_xy = np.linalg.norm(a_r[:, :2], axis=-1)
                a_z = a_r[:, 2]
                grounded = (min_fz < cfg.grounded_foot_z) & ((a_z + g) > 0.5 * g)
                near_air = np.zeros(t_len, dtype=np.bool_)
                for ia in np.flatnonzero(air):
                    near_air[max(0, int(ia) - win) : min(t_len, int(ia) + win + 1)] = True
                cand = grounded & near_air
                if cand.any():
                    mu_f = a_xy[cand] / np.maximum(a_z[cand] + g, 0.5 * g)
                    mu_req = float(mu_f.max())
                    mu_raw_arr[ci] = mu_req
                    min_friction[ci] = min(cfg.friction_cap, mu_req)
    else:
        ref_np = (
            ref.detach().cpu().numpy()
            if isinstance(ref, torch.Tensor)
            else np.asarray(ref, dtype=np.float32)
        )
        for ci in range(n_clips):
            s, e = int(starts_np[ci]), int(ends_np[ci])
            seg = ref_np[s:e]
            t_len = e - s
            vw_l = np.linalg.norm(seg[:, wl_v_sl], axis=-1)
            vw_r = np.linalg.norm(seg[:, wr_v_sl], axis=-1)
            v_wmax = float(max(vw_l.max(), vw_r.max()))
            vw_arr[ci] = v_wmax
            disable_wrist[ci] = v_wmax > cfg.wrist_speed_threshold

            min_fz = _compute_min_fz_agl(
                ci,
                seg[:, fl_x_col : fl_z_col + 1],
                seg[:, fr_x_col : fr_z_col + 1],
                seg[:, 2],
            )
            qx, qy = seg[:, 4], seg[:, 5]
            r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
            air = (min_fz > cfg.ballistic_foot_z) | (r22 < cfg.ballistic_r22_max)
            if air.any():
                vr = seg[:, 7:10]
                vr_s = vr.copy()
                if t_len >= 5:
                    vr_s[1:-1] = 0.25 * vr[:-2] + 0.5 * vr[1:-1] + 0.25 * vr[2:]
                a_r = np.gradient(vr_s, dt, axis=0)
                a_xy = np.linalg.norm(a_r[:, :2], axis=-1)
                a_z = a_r[:, 2]
                grounded = (min_fz < cfg.grounded_foot_z) & ((a_z + g) > 0.5 * g)
                near_air = np.zeros(t_len, dtype=np.bool_)
                for ia in np.flatnonzero(air):
                    near_air[max(0, int(ia) - win) : min(t_len, int(ia) + win + 1)] = True
                cand = grounded & near_air
                if cand.any():
                    mu_f = a_xy[cand] / np.maximum(a_z[cand] + g, 0.5 * g)
                    mu_req = float(mu_f.max())
                    mu_raw_arr[ci] = mu_req
                    min_friction[ci] = min(cfg.friction_cap, mu_req)

    n_fric_gt25 = int((min_friction > 0.25).sum())
    n_wrist_ex = int(disable_wrist.sum())
    stats = {
        "num_clips": n_clips,
        "terrain_aware_agl": terrain_pack is not None,
        "friction_gt_0p25_count": n_fric_gt25,
        "friction_gt_0p25_frac": float(n_fric_gt25 / max(n_clips, 1)),
        "wrist_exempt_count": n_wrist_ex,
        "wrist_exempt_frac": float(n_wrist_ex / max(n_clips, 1)),
        "mu_req_p90": float(np.percentile(mu_raw_arr, 90)) if n_clips > 0 else 0.0,
        "mu_req_max": float(mu_raw_arr.max()) if n_clips > 0 else 0.0,
        "v_wrist_p90": float(np.percentile(vw_arr, 90)) if n_clips > 0 else 0.0,
        "v_wrist_max": float(vw_arr.max()) if n_clips > 0 else 0.0,
    }
    return min_friction, disable_wrist, stats


class PhysicsFeasibleDRController:
    """CUDA-graph-safe per-clip friction floor and wrist-load DR exemption controller."""

    def __init__(
        self,
        engine: Any,
        m_cpu: Any,
        cfg: PhysicsFeasibleDRConfig,
    ) -> None:
        self.cfg = cfg
        terrain_pack = engine.terrain.pack if getattr(engine, "terrain", None) is not None else None
        min_fric_np, dis_wrist_np, self.stats = compute_clip_physics_dr_bounds(
            engine.ref,
            engine.ends,
            engine.spec,
            cfg,
            ctrl_dt=ENGINE_CTRL_DT,
            terrain_pack=terrain_pack,
        )
        dev = engine.device
        self.clip_min_friction = torch.as_tensor(min_fric_np, dtype=torch.float32, device=dev)
        self.clip_disable_wrist = torch.as_tensor(dis_wrist_np, dtype=torch.bool, device=dev)

        geom_fric = wp.to_torch(engine.m.geom_friction)
        self._geom_fric = geom_fric
        self._base_friction = geom_fric[:, 0, 0].clone()

        self._has_wrist_dr = engine.wrist_load_extra is not None
        self._wrist_states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._wrist_ids: list[int] = []
        if self._has_wrist_dr:
            parts = [m_cpu.body(name).id for name in engine.spec.mass_bodies]
            self._wrist_ids = parts[1:]
            mass = wp.to_torch(engine.m.body_mass)
            inertia = wp.to_torch(engine.m.body_inertia)
            self._body_mass = mass
            self._body_inertia = inertia
            self._loaded_wrist_mass = mass[:, self._wrist_ids].clone()
            self._base_wrist_mass = (self._loaded_wrist_mass - engine.wrist_load_extra).clamp_min(1e-6)
            inv_ratio = self._base_wrist_mass / self._loaded_wrist_mass.clamp_min(1e-8)
            self._loaded_wrist_inertia = inertia[:, self._wrist_ids].clone()
            self._base_wrist_inertia = self._loaded_wrist_inertia * inv_ratio[:, :, None]
            if os.getenv("FLASHMIMIC_FAST_PDR_APPLY", "1") != "0":
                if mass.is_cuda:
                    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev))):
                        self._snapshot_wrist_states(engine)
                else:
                    self._snapshot_wrist_states(engine)

    def _set_wrist_constants(self, engine: Any, mass: torch.Tensor, inertia: torch.Tensor) -> None:
        import mujoco_warp as mw
        from mujoco_warp._src.types import SetConstGroup

        for k, bid in enumerate(self._wrist_ids):
            self._body_mass[:, bid].copy_(mass[:, k])
            self._body_inertia[:, bid].copy_(inertia[:, k])
        groups = int(SetConstGroup.FIXED | SetConstGroup.INERT0)
        mw.set_const(engine.m, engine.d, groups=groups, restore=True)

    @torch.no_grad()
    def _snapshot_wrist_states(self, engine: Any) -> None:
        """Discover per-world MJWarp constants affected by wrist load for zero-set_const apply."""
        views = {}
        for name, value in vars(engine.m).items():
            if not isinstance(value, wp.array) or not all(value.shape):
                continue
            try:
                views[name] = wp.to_torch(value)
            except (TypeError, ValueError, RuntimeError) as exc:
                logging.getLogger(__name__).warning(
                    "Cannot inspect model field %s (%s), using per-step set_const", name, exc
                )
                return

        initial = {name: t.clone() for name, t in views.items()}
        states = []
        try:
            self._set_wrist_constants(engine, self._loaded_wrist_mass, self._loaded_wrist_inertia)
            loaded = {name: t.clone() for name, t in views.items()}
            self._set_wrist_constants(engine, self._base_wrist_mass, self._base_wrist_inertia)
            for name, target in views.items():
                if name not in ("body_mass", "body_inertia") and torch.equal(
                    loaded[name].contiguous().view(torch.uint8), target.contiguous().view(torch.uint8)
                ):
                    continue
                if target.shape[0] != engine.n:
                    logging.getLogger(__name__).warning(
                        "Wrist load affects unbatched model field %s, using per-step set_const", name
                    )
                    return
                states.append((target, loaded[name], target.clone()))
        finally:
            for name, target in views.items():
                target.copy_(initial[name])
        self._wrist_states = states

    def apply(self, engine: Any) -> None:
        """Apply feasible per-env friction & wrist mass/inertia matching ``engine.clip``."""
        clip_l = engine.clip.long()
        mu_req = self.clip_min_friction.index_select(0, clip_l)
        mu_eff = torch.maximum(self._base_friction, mu_req)
        self._geom_fric[:, :, 0].copy_(mu_eff[:, None].expand(-1, self._geom_fric.shape[1]))

        if self._has_wrist_dr:
            exempt = self.clip_disable_wrist.index_select(0, clip_l)
            if self._wrist_states:
                for target, loaded, base in self._wrist_states:
                    mask = exempt.view(-1, *([1] * (target.ndim - 1)))
                    torch.where(mask, base, loaded, out=target)
                return
            new_m = torch.where(exempt[:, None], self._base_wrist_mass, self._loaded_wrist_mass)
            new_i = torch.where(
                exempt[:, None, None], self._base_wrist_inertia, self._loaded_wrist_inertia
            )
            self._set_wrist_constants(engine, new_m, new_i)


# ---------------------------------------------------------------------------
# 2. Extended Reference Excitation Gate (Torch + Warp)
# ---------------------------------------------------------------------------


def compute_ref_ext_gate_torch(
    ref: torch.Tensor,
    ends: torch.Tensor,
    clip: torch.Tensor,
    frame: torch.Tensor,
    dof: int,
    cfg: AccelerationGateConfig,
    *,
    foot_l: int,
    foot_r: int,
    gather_fn=None,
    spec: Any | None = None,
    num_bodies: int | None = None,
    root_body_idx: int = 0,
    box_pos: torch.Tensor | None = None,
    box_rot: torch.Tensor | None = None,
    box_half: torch.Tensor | None = None,
    box_active: torch.Tensor | None = None,
    floor_z: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(w_gate, is_airborne_or_tilted_now)`` matching ``compute_ref_ext_gate_wp``."""
    from flashmimic.tasks.analytical_terrain import DEFAULT_RAY_ORIGIN_Z_OFFSET

    layout = resolve_ref_acc_layout(
        int(ref.shape[1]), dof, spec=spec, num_bodies=num_bodies, root_body_idx=root_body_idx
    )
    clip_l = clip.long()
    frame_l = frame.long()
    ends_l = ends.long()
    c_last = ends_l[clip_l] - 1
    prev_clip = (clip_l - 1).clamp_min(0)
    c_first = torch.where(clip_l > 0, ends_l[prev_clip], torch.zeros_like(c_last))

    def _gather(idx: torch.Tensor) -> torch.Tensor:
        return gather_fn(idx) if gather_fn is not None else ref.index_select(0, idx)

    def _min_foot_z_agl(row: torch.Tensor) -> torch.Tensor:
        fl_z = row[:, fl_z_col]
        fr_z = row[:, fr_z_col]
        if box_pos is None or box_rot is None or box_half is None or box_active is None:
            return torch.minimum(fl_z, fr_z)
        b_pos_np = box_pos.detach().cpu().numpy()
        b_rot_np = box_rot.detach().cpu().numpy()
        b_half_np = box_half.detach().cpu().numpy()
        b_act_np = box_active.detach().cpu().numpy()
        row_np = row.detach().cpu().numpy()
        gz_l = np.full((row_np.shape[0],), float(floor_z), dtype=np.float32)
        gz_r = np.full((row_np.shape[0],), float(floor_z), dtype=np.float32)
        for ei in range(row_np.shape[0]):
            if not (b_act_np[ei] > 0.5).any():
                continue
            fxy = np.array(
                [
                    [
                        [row_np[ei, fl_z_col - 2], row_np[ei, fl_z_col - 1]],
                        [row_np[ei, fr_z_col - 2], row_np[ei, fr_z_col - 1]],
                    ]
                ],
                dtype=np.float32,
            )
            z0 = np.array([row_np[ei, 2] + float(DEFAULT_RAY_ORIGIN_Z_OFFSET)], dtype=np.float32)
            gz = _raycast_vertical_obbs_clip_np(
                fxy, z0, b_pos_np[ei], b_rot_np[ei], b_half_np[ei], b_act_np[ei], floor_z=floor_z
            )
            gz_l[ei], gz_r[ei] = gz[0, 0], gz[0, 1]
        gz_l_t = torch.as_tensor(gz_l, dtype=fl_z.dtype, device=fl_z.device)
        gz_r_t = torch.as_tensor(gz_r, dtype=fr_z.dtype, device=fr_z.device)
        return torch.minimum(fl_z - gz_l_t, fr_z - gz_r_t)

    log_inv_r_tau = math.log(cfg.inv_root_dv_over_tau)
    log_inv_j_tau = math.log(cfg.inv_joint_ddq_over_tau)
    use_ang = cfg.root_ang_vel_scale is not None
    log_inv_w_tau = (
        math.log(1.0 / (cfg.root_ang_vel_scale * cfg.tau)) if use_ang else ACC_GATE_LOG_EPS_ROOT
    )
    rv_start = layout.root_vel_offset
    rv_end = rv_start + 3
    rw_start = rv_start + 3
    rw_end = rw_start + 3
    rq_start = 13 * root_body_idx + 3
    fl_z_col = 13 * int(foot_l) + 2
    fr_z_col = 13 * int(foot_r) + 2
    dq_start = layout.qd_offset
    dq_end = dq_start + dof

    peak_log_r = torch.full(
        (frame_l.shape[0],), ACC_GATE_LOG_EPS_ROOT, dtype=torch.float32, device=frame.device
    )
    win_air = torch.zeros(frame_l.shape[0], dtype=torch.bool, device=frame.device)

    row_now = _gather(frame_l)
    air_now = torch.zeros(frame_l.shape[0], dtype=torch.bool, device=frame.device)
    if cfg.airborne_foot_z is not None:
        air_now = air_now | (_min_foot_z_agl(row_now) > cfg.airborne_foot_z)
    if cfg.tilt_r22_max is not None:
        qx, qy = row_now[:, rq_start + 1], row_now[:, rq_start + 2]
        r22_now = 1.0 - 2.0 * (qx * qx + qy * qy)
        air_now = air_now | (r22_now < cfg.tilt_r22_max)

    for off in range(-cfg.window_back, cfg.window_fwd + 1):
        k = (frame_l + off).clamp(min=c_first, max=c_last)
        kn = (k + 1).clamp(max=c_last)
        row_k = _gather(k)
        row_kn = _gather(kn)

        if cfg.airborne_foot_z is not None:
            win_air = win_air | (_min_foot_z_agl(row_k) > cfg.airborne_foot_z)
        if cfg.tilt_r22_max is not None:
            qx_k, qy_k = row_k[:, rq_start + 1], row_k[:, rq_start + 2]
            win_air = win_air | ((1.0 - 2.0 * (qx_k * qx_k + qy_k * qy_k)) < cfg.tilt_r22_max)

        vr_k, vr_kn = row_k[:, rv_start:rv_end], row_kn[:, rv_start:rv_end]
        qj_k, qj_kn = row_k[:, dq_start:dq_end], row_kn[:, dq_start:dq_end]
        pre_r = (
            torch.maximum(vr_k.detach().abs(), vr_kn.detach().abs()).amax(dim=-1) * 1.0e-30
        ).clamp_min(1.0)
        pre_j = (
            torch.maximum(qj_k.detach().abs(), qj_kn.detach().abs()).amax(dim=-1) * 1.0e-30
        ).clamp_min(1.0)
        dv_r = vr_kn / pre_r[:, None] - vr_k / pre_r[:, None]
        ddq = qj_kn / pre_j[:, None] - qj_k / pre_j[:, None]
        raw_sr = dv_r.detach().abs().amax(dim=-1)
        raw_sj = ddq.detach().abs().amax(dim=-1)
        s_r = raw_sr.clamp_min(1.0e-30)
        s_j = raw_sj.clamp_min(1.0e-30)
        ur_u2 = ((dv_r / s_r[:, None]) ** 2).sum(dim=-1)
        uj_u2 = ((ddq / s_j[:, None]) ** 2).mean(dim=-1)
        log_a_r = torch.where(
            (kn > k) & (raw_sr > 0.0),
            torch.log(s_r) + torch.log(pre_r) + log_inv_r_tau,
            torch.full_like(s_r, ACC_GATE_LOG_EPS_ROOT),
        )
        log_a_j = torch.where(
            (kn > k) & (raw_sj > 0.0),
            torch.log(s_j) + torch.log(pre_j) + log_inv_j_tau,
            torch.full_like(s_j, ACC_GATE_LOG_EPS_ROOT),
        )
        if use_ang:
            wk = row_k[:, rw_start:rw_end]
            raw_sw = wk.detach().abs().amax(dim=-1)
            s_w = raw_sw.clamp_min(1.0e-30)
            uw_u2 = ((wk / s_w[:, None]) ** 2).sum(dim=-1)
            log_a_w = torch.where(
                raw_sw > 0.0,
                torch.log(s_w) + log_inv_w_tau,
                torch.full_like(s_w, ACC_GATE_LOG_EPS_ROOT),
            )
            m_log = torch.maximum(torch.maximum(log_a_r, log_a_j), log_a_w).clamp_min(
                ACC_GATE_LOG_EPS_ROOT
            )
            c_w = torch.where(raw_sw > 0.0, torch.exp(log_a_w - m_log), torch.zeros_like(m_log))
        else:
            m_log = torch.maximum(log_a_r, log_a_j).clamp_min(ACC_GATE_LOG_EPS_ROOT)
            c_w = torch.zeros_like(m_log)
            uw_u2 = torch.zeros_like(m_log)
        c_r = torch.where(
            (kn > k) & (raw_sr > 0.0), torch.exp(log_a_r - m_log), torch.zeros_like(m_log)
        )
        c_j = torch.where(
            (kn > k) & (raw_sj > 0.0), torch.exp(log_a_j - m_log), torch.zeros_like(m_log)
        )
        c_e = torch.exp(ACC_GATE_LOG_EPS_ROOT - m_log)
        sum_sq = c_r * c_r * ur_u2 + c_j * c_j * uj_u2 + c_w * c_w * uw_u2 + c_e * c_e
        log_r_k = m_log + 0.5 * torch.log(sum_sq)
        peak_log_r = torch.maximum(peak_log_r, log_r_k)

    lp = cfg.power * peak_log_r
    inv_denom = torch.where(
        lp > 80.0, torch.zeros_like(lp), 1.0 / (1.0 + torch.exp(lp.clamp_max(80.0)))
    )
    w_gate = cfg.w_min + (1.0 - cfg.w_min) * inv_denom
    w_gate = torch.where(win_air, torch.full_like(w_gate, cfg.w_min), w_gate)
    return w_gate, air_now


def build_arm_joint_mask(spec: Any, device: torch.device) -> torch.Tensor:
    """Canonical joint-order int32 mask (1 for upper-body/arm joints, 0 for lower/waist)."""
    mask = torch.zeros(spec.dof, dtype=torch.int32, device=device)
    p2j = spec.policy_to_joint
    for pol_idx in spec.upper_body_joint_indices:
        mask[int(p2j[int(pol_idx)])] = 1
    return mask


# ---------------------------------------------------------------------------
# 3. Fused Single-Launch Dynamic Physics Warp Reward Kernel + PyTorch Fallback
# ---------------------------------------------------------------------------

if wp is not None:
    from .fast_env import _huber, ref_view, reference_kernels
    from .mdp import F, IntVector, angle2, mix, quat, vec, yaw
    from .terrain import _raycast_vertical_obbs_at_xy

    wp.set_module_options({"max_unroll": 1, "enable_backward": False})

    @wp.func
    def compute_ref_ext_gate_wp(
        ref: F,
        ends: IntVector,
        clip: IntVector,
        f: int,
        i: int,
        body_cols: int,
        root_vel_col: int,
        root_quat_col: int,
        foot_l_z_col: int,
        foot_r_z_col: int,
        dof: int,
        gate_tau: float,
        gate_power: float,
        gate_w_min: float,
        gate_win_back: int,
        gate_win_fwd: int,
        gate_inv_root_dv: float,
        gate_inv_joint_ddq: float,
        gate_inv_root_omega: float,
        gate_air_foot_z: float,
        gate_tilt_r22_max: float,
        use_terrain_gz: int,
        box_pos: wp.array3d(dtype=float),
        box_rot: wp.array4d(dtype=float),
        box_half: wp.array3d(dtype=float),
        box_active: F,
        num_terrain_slots: int,
        floor_z: float,
        ray_z_offset: float,
        ref_base: int = 0,
    ) -> float:
        """Extended excitation gate: linear/joint accel + root angular vel + AGL airborne/tilt open."""
        if dof <= 0 or gate_tau <= 0.0:
            return float(-1.0)
        c_id = clip[i]
        c_first = int(0)
        if c_id > 0:
            c_first = ends[c_id - 1]
        c_first -= ref_base
        c_last = ends[c_id] - 1 - ref_base
        k_start = wp.max(c_first, f - gate_win_back)
        k_end = wp.min(c_last, f + gate_win_fwd)
        log_eps_root = float(-13.815510557964274)
        peak_log_r = log_eps_root
        inv_dof = 1.0 / float(dof)
        log_inv_tau = -wp.log(gate_tau)
        log_inv_r_tau = wp.log(gate_inv_root_dv) + log_inv_tau
        log_inv_j_tau = wp.log(gate_inv_joint_ddq) + log_inv_tau
        use_ang = gate_inv_root_omega > 0.0
        log_inv_w_tau = wp.where(
            use_ang, wp.log(wp.max(gate_inv_root_omega, 1.0e-30)) + log_inv_tau, log_eps_root
        )
        dq_base = body_cols + dof
        rw_col = root_vel_col + 3

        has_box = int(0)
        if use_terrain_gz != 0 and num_terrain_slots > 0:
            for s in range(num_terrain_slots):
                if box_active[i, s] > 0.5:
                    has_box = 1

        for k in range(k_start, k_end + 1):
            if gate_air_foot_z >= 0.0:
                fl_z = ref[k, foot_l_z_col]
                fr_z = ref[k, foot_r_z_col]
                if has_box != 0 and wp.min(fl_z, fr_z) > gate_air_foot_z:
                    z0_k = ref[k, 2] + ray_z_offset
                    gz_l = _raycast_vertical_obbs_at_xy(
                        ref[k, foot_l_z_col - 2], ref[k, foot_l_z_col - 1], z0_k, i,
                        num_terrain_slots, floor_z, box_pos, box_rot, box_half, box_active,
                    )
                    gz_r = _raycast_vertical_obbs_at_xy(
                        ref[k, foot_r_z_col - 2], ref[k, foot_r_z_col - 1], z0_k, i,
                        num_terrain_slots, floor_z, box_pos, box_rot, box_half, box_active,
                    )
                    fl_z = fl_z - gz_l
                    fr_z = fr_z - gz_r
                if wp.min(fl_z, fr_z) > gate_air_foot_z:
                    return gate_w_min
            if gate_tilt_r22_max > -1.5:
                qx = ref[k, root_quat_col + 1]
                qy = ref[k, root_quat_col + 2]
                if 1.0 - 2.0 * (qx * qx + qy * qy) < gate_tilt_r22_max:
                    return gate_w_min

            kn = wp.min(c_last, k + 1)
            log_a_r = log_eps_root
            log_a_j = log_eps_root
            ur_u2 = float(0.0)
            uj_u2 = float(0.0)
            has_r = False
            has_j = False
            if kn > k:
                vrx_k = ref[k, root_vel_col + 0]
                vrx_kn = ref[kn, root_vel_col + 0]
                vry_k = ref[k, root_vel_col + 1]
                vry_kn = ref[kn, root_vel_col + 1]
                vrz_k = ref[k, root_vel_col + 2]
                vrz_kn = ref[kn, root_vel_col + 2]
                max_vr = wp.max(
                    wp.max(wp.abs(vrx_k), wp.abs(vrx_kn)),
                    wp.max(
                        wp.max(wp.abs(vry_k), wp.abs(vry_kn)),
                        wp.max(wp.abs(vrz_k), wp.abs(vrz_kn)),
                    ),
                )
                pre_r = wp.max(1.0, max_vr * 1.0e-30)
                inv_pre_r = 1.0 / pre_r
                dvx = vrx_kn * inv_pre_r - vrx_k * inv_pre_r
                dvy = vry_kn * inv_pre_r - vry_k * inv_pre_r
                dvz = vrz_kn * inv_pre_r - vrz_k * inv_pre_r
                raw_sr = wp.max(wp.abs(dvx), wp.max(wp.abs(dvy), wp.abs(dvz)))
                s_r = wp.max(1.0e-30, raw_sr)
                inv_sr = 1.0 / s_r
                urx_u = dvx * inv_sr
                ury_u = dvy * inv_sr
                urz_u = dvz * inv_sr
                ur_u2 = urx_u * urx_u + ury_u * ury_u + urz_u * urz_u
                has_r = raw_sr > 0.0
                log_a_r = wp.where(
                    has_r, wp.log(s_r) + wp.log(pre_r) + log_inv_r_tau, log_eps_root
                )

                max_vj = float(0.0)
                for j in range(dof):
                    max_vj = wp.max(
                        max_vj,
                        wp.max(wp.abs(ref[k, dq_base + j]), wp.abs(ref[kn, dq_base + j])),
                    )
                pre_j = wp.max(1.0, max_vj * 1.0e-30)
                inv_pre_j = 1.0 / pre_j
                raw_sj = float(0.0)
                for j in range(dof):
                    ddqj = ref[kn, dq_base + j] * inv_pre_j - ref[k, dq_base + j] * inv_pre_j
                    raw_sj = wp.max(raw_sj, wp.abs(ddqj))
                s_j = wp.max(1.0e-30, raw_sj)
                inv_sj = 1.0 / s_j
                uj_u2_sum = float(0.0)
                for j in range(dof):
                    uj_u = (
                        ref[kn, dq_base + j] * inv_pre_j - ref[k, dq_base + j] * inv_pre_j
                    ) * inv_sj
                    uj_u2_sum += uj_u * uj_u
                uj_u2 = uj_u2_sum * inv_dof
                has_j = raw_sj > 0.0
                log_a_j = wp.where(
                    has_j, wp.log(s_j) + wp.log(pre_j) + log_inv_j_tau, log_eps_root
                )

            log_a_w = log_eps_root
            uw_u2 = float(0.0)
            has_w = False
            if use_ang:
                wx = ref[k, rw_col + 0]
                wy = ref[k, rw_col + 1]
                wz = ref[k, rw_col + 2]
                raw_sw = wp.max(wp.abs(wx), wp.max(wp.abs(wy), wp.abs(wz)))
                s_w = wp.max(1.0e-30, raw_sw)
                inv_sw = 1.0 / s_w
                uwx = wx * inv_sw
                uwy = wy * inv_sw
                uwz = wz * inv_sw
                uw_u2 = uwx * uwx + uwy * uwy + uwz * uwz
                has_w = raw_sw > 0.0
                log_a_w = wp.where(has_w, wp.log(s_w) + log_inv_w_tau, log_eps_root)

            m_log = wp.max(log_eps_root, wp.max(log_a_r, wp.max(log_a_j, log_a_w)))
            c_r = wp.where(has_r, wp.exp(log_a_r - m_log), 0.0)
            c_j = wp.where(has_j, wp.exp(log_a_j - m_log), 0.0)
            c_w = wp.where(has_w, wp.exp(log_a_w - m_log), 0.0)
            c_e = wp.exp(log_eps_root - m_log)
            sum_sq = c_r * c_r * ur_u2 + c_j * c_j * uj_u2 + c_w * c_w * uw_u2 + c_e * c_e
            log_r_k = m_log + 0.5 * wp.log(sum_sq)
            if log_r_k > peak_log_r:
                peak_log_r = log_r_k

        lp = gate_power * peak_log_r
        inv_denom = wp.where(lp > 80.0, 0.0, 1.0 / (1.0 + wp.exp(wp.min(lp, 80.0))))
        return gate_w_min + (1.0 - gate_w_min) * inv_denom

    @wp.kernel
    def _eval_ref_ext_gate_kernel(
        ref: F, ends: IntVector, clip: IntVector, frames: IntVector, out: wp.array(dtype=float),
        bcols: int, rv: int, rq: int, flz: int, frz: int, dof: int,
        tau: float, pw: float, wm: float, wb: int, wf: int, ir: float, ij: float, iw: float, az: float, r22: float,
        use_tgz: int, bpos: wp.array3d(dtype=float), brot: wp.array4d(dtype=float),
        bhalf: wp.array3d(dtype=float), bact: F, nslots: int, fz: float, rzoff: float,
    ):
        i = wp.tid()
        out[i] = compute_ref_ext_gate_wp(
            ref, ends, clip, frames[i], i, bcols, rv, rq, flz, frz, dof, tau, pw, wm, wb, wf, ir, ij, iw, az, r22,
            use_tgz, bpos, brot, bhalf, bact, nslots, fz, rzoff,
        )

    def launch_ref_ext_gate_eval(
        ref: torch.Tensor, ends: torch.Tensor, clips: torch.Tensor, frames: torch.Tensor,
        spec: Any, cfg: AccelerationGateConfig, *, device: str = "cpu",
        box_pos: torch.Tensor | None = None,
        box_rot: torch.Tensor | None = None,
        box_half: torch.Tensor | None = None,
        box_active: torch.Tensor | None = None,
        floor_z: float = 0.0,
    ) -> torch.Tensor:
        from flashmimic.tasks.analytical_terrain import DEFAULT_RAY_ORIGIN_Z_OFFSET

        wp.init()
        roles = spec.body_role_indices
        n = int(frames.shape[0])
        out = torch.zeros(n, dtype=torch.float32, device=frames.device)
        inv_w = 1.0 / float(cfg.root_ang_vel_scale) if cfg.root_ang_vel_scale is not None else -1.0
        air_z = float(cfg.airborne_foot_z) if cfg.airborne_foot_z is not None else -1.0
        r22_m = float(cfg.tilt_r22_max) if cfg.tilt_r22_max is not None else -2.0
        use_tgz = 1 if box_pos is not None else 0
        if box_pos is None:
            box_pos = torch.zeros((max(n, 1), 1, 3), dtype=torch.float32, device=frames.device)
            box_rot = torch.zeros((max(n, 1), 1, 3, 3), dtype=torch.float32, device=frames.device)
            box_half = torch.zeros((max(n, 1), 1, 3), dtype=torch.float32, device=frames.device)
            box_active = torch.zeros((max(n, 1), 1), dtype=torch.float32, device=frames.device)
            nslots = 0
        else:
            nslots = int(box_pos.shape[1])
        wp.launch(
            _eval_ref_ext_gate_kernel,
            n,
            device=device,
            inputs=[
                wp.from_torch(ref), wp.from_torch(ends), wp.from_torch(clips), wp.from_torch(frames),
                wp.from_torch(out), 13 * len(spec.bodies), 7, 3,
                13 * int(roles[3]) + 2, 13 * int(roles[4]) + 2, spec.dof,
                float(cfg.tau), float(cfg.power), float(cfg.w_min),
                int(cfg.window_back), int(cfg.window_fwd),
                float(cfg.inv_root_dv), float(cfg.inv_joint_ddq), inv_w, air_z, r22_m,
                use_tgz, wp.from_torch(box_pos), wp.from_torch(box_rot),
                wp.from_torch(box_half), wp.from_torch(box_active), nslots,
                float(floor_z), float(DEFAULT_RAY_ORIGIN_Z_OFFSET),
            ],
        )
        return out

    @wp.kernel
    def fused_rewards_dynamic_kernel(
        table: Any, old_frame: IntVector, ids: IntVector, pos: wp.array3d(dtype=float), rot: wp.array3d(dtype=float),
        cv: wp.array3d(dtype=float), com: wp.array3d(dtype=float), q: F, v: F, ankle_before: F, peak: F,
        stats: F, score: F, limits: F, delta: wp.array3d(dtype=float), error_out: F, acc_weight: wp.array(dtype=float),
        channels: F, ground_z_5pt: F, ankle_ids: IntVector, body_roles: IntVector, dof: int, num_support: int,
        upright_z: float, head_off: wp.vec3, fine_mode: int, reg_scale: float, use_terrain_gz: int,
        ends: IntVector, clip: IntVector, command_root: F, acc_gate_out: wp.array(dtype=float),
        arm_joint_mask: IntVector,
        body_cols: int, root_vel_col: int,
        gate_enabled: int, gate_tau: float, gate_power: float, gate_w_min: float,
        gate_win_back: int, gate_win_fwd: int, gate_inv_root_dv: float, gate_inv_joint_ddq: float,
        gate_inv_root_omega: float, gate_air_foot_z: float, gate_tilt_r22_max: float,
        gate_swing_foot: int,
        arm_lead_enabled: int, arm_lead_frames: int, wrist_pos_boost: float,
        arm_jpos_scale: float, arm_jvel_scale: float,
        box_pos: wp.array3d(dtype=float), box_rot: wp.array4d(dtype=float),
        box_half: wp.array3d(dtype=float), box_active: F,
        num_terrain_slots: int, floor_z: float, ray_z_offset: float,
        precomputed_w_gate: wp.array(dtype=float), use_precomputed_w_gate: int,
    ):
        """Single-launch fused reward kernel supporting extended excitation gate and upper-body lead."""
        i = wp.tid()
        ref, base = ref_view(table, i)
        f = old_frame[i] - base
        c_last = ends[clip[i]] - 1 - base
        f_arm = wp.where(arm_lead_enabled != 0, wp.min(c_last, f + arm_lead_frames), f)

        head_idx, knee_l, knee_r = body_roles[0], body_roles[1], body_roles[2]
        foot_l, foot_r, elbow_l, elbow_r = body_roles[3], body_roles[4], body_roles[5], body_roles[6]
        wrist_l, wrist_r = body_roles[7], body_roles[8]

        com1 = wp.vec3(com[i, 1, 0], com[i, 1, 1], com[i, 1, 2])
        b0 = ids[0]
        p0 = wp.vec3(pos[i, b0, 0], pos[i, b0, 1], pos[i, b0, 2])
        q0 = wp.quat(rot[i, b0, 1], rot[i, b0, 2], rot[i, b0, 3], rot[i, b0, 0])
        rf_p0, rf_q0 = vec(ref, f, 0), quat(ref, f, 3)
        rf_p0_arm, rf_q0_arm = vec(ref, f_arm, 0), quat(ref, f_arm, 3)

        drift = p0 - rf_p0
        fresh = stats[i, 3] == 1.0
        ex = wp.where(fresh, 0.0, drift[0] - delta[i, 0, 0])
        ey = wp.where(fresh, 0.0, drift[1] - delta[i, 0, 1])
        error_out[i, 0] = ex
        error_out[i, 1] = ey
        for k in range(24):
            delta[i, k, 0] = wp.where(fresh, drift[0], delta[i, k + 1, 0])
            delta[i, k, 1] = wp.where(fresh, drift[1], delta[i, k + 1, 1])
        delta[i, 24, 0] = drift[0]
        delta[i, 24, 1] = drift[1]

        omg0 = wp.vec3(cv[i, b0, 0], cv[i, b0, 1], cv[i, b0, 2])
        vel0 = wp.vec3(cv[i, b0, 3], cv[i, b0, 4], cv[i, b0, 5]) + wp.cross(omg0, p0 - com1)
        dvx, dvy = vel0[0] - ref[f, 7], vel0[1] - ref[f, 8]
        drift_sq = wp.dot(drift, drift)
        root_sq = angle2(wp.quat_inverse(q0) * rf_q0)
        r_root = (
            wp.exp(-drift_sq / 0.09)
            + wp.exp(-root_sq / 0.16)
            + wp.exp(-(dvx * dvx + dvy * dvy) / 0.0625)
            + wp.exp(-(ex * ex + ey * ey) / 0.04)
        )
        if fine_mode > 0:
            drift_c = wp.sqrt(drift_sq + 1.0e-5) - 3.1622777e-3
            root_pos_f = 0.5 * wp.exp(-drift_c / 0.06) + 0.5 * wp.exp(-drift_sq / 0.0064)
            root_z_f = wp.exp(-(drift[2] * drift[2]) / 0.001225)
            ang_c = wp.sqrt(root_sq + 2.5e-5) - 5.0e-3
            root_ori_f = 0.5 * wp.exp(-ang_c / 0.045) + 0.5 * wp.exp(-root_sq / 0.0036)
            if fine_mode == 2:
                r_root += 1.2 * root_pos_f + 0.8 * root_z_f + 1.0 * root_ori_f
            else:
                r_root += 1.0 * root_pos_f + 0.7 * root_z_f + 1.3 * root_ori_f

        prior_q = quat(command_root, i, 3)
        head_f = yaw(prior_q * wp.quat_inverse(rf_q0), 0.5)
        head_arm = yaw(prior_q * wp.quat_inverse(rf_q0_arm), 0.5)
        anc_f = wp.vec3(command_root[i, 0], command_root[i, 1], rf_p0[2])
        anc_arm = wp.vec3(command_root[i, 0], command_root[i, 1], rf_p0_arm[2])

        ep_lead = float(0.0)
        er_lead = float(0.0)
        lin_err = float(0.0)
        ang_err = float(0.0)
        track_sum = float(0.0)
        limb_cos = float(0.0)
        foot_loss = float(0.0)
        wrel_sum = float(0.0)
        loc_sum = float(0.0)
        oriw_sum = float(0.0)
        ee_mid_sum = float(0.0)
        wrist_boost_sum = float(0.0)
        a_prev = wp.vec3(0.0, 0.0, 0.0)
        b_prev = wp.vec3(0.0, 0.0, 0.0)

        for j in range(14):
            bj = ids[j]
            pj = wp.vec3(pos[i, bj, 0], pos[i, bj, 1], pos[i, bj, 2])
            qj = wp.quat(rot[i, bj, 1], rot[i, bj, 2], rot[i, bj, 3], rot[i, bj, 0])
            omgj = wp.vec3(cv[i, bj, 0], cv[i, bj, 1], cv[i, bj, 2])
            velj = wp.vec3(cv[i, bj, 3], cv[i, bj, 4], cv[i, bj, 5]) + wp.cross(omgj, pj - com1)

            is_arm_body = (j == elbow_l) or (j == elbow_r) or (j == wrist_l) or (j == wrist_r)
            use_arm_f = (arm_lead_enabled != 0) and is_arm_body
            fj = wp.where(use_arm_f, f_arm, f)
            rf_pj0 = wp.where(use_arm_f, rf_p0_arm, rf_p0)
            rf_qj0 = wp.where(use_arm_f, rf_q0_arm, rf_q0)

            tpj, tqj = vec(ref, fj, 13 * j), quat(ref, fj, 13 * j + 3)
            dv, dw = velj - vec(ref, fj, 13 * j + 7), omgj - vec(ref, fj, 13 * j + 10)
            lin_err += wp.dot(dv, dv)
            ang_err += wp.dot(dw, dw)

            if arm_lead_enabled != 0:
                hd_j = wp.where(use_arm_f, head_arm, head_f)
                an_j = wp.where(use_arm_f, anc_arm, anc_f)
                err_g = an_j + wp.quat_rotate(hd_j, tpj - rf_pj0) - pj
                ep_lead += wp.dot(err_g, err_g)
                er_lead += angle2(hd_j * tqj * wp.quat_inverse(qj))

            rel_p = pj - p0
            rel_t = tpj - rf_pj0
            is_ee = j == foot_l or j == foot_r or j == wrist_l or j == wrist_r
            if fine_mode > 0 and j > 0:
                dwrel = wp.dot(rel_p - rel_t, rel_p - rel_t)
                dwrel_c = wp.sqrt(dwrel + 4.0e-6) - 2.0e-3
                wrel_sum += 0.5 * wp.exp(-dwrel_c / 0.020) + 0.5 * wp.exp(-dwrel / 0.000625)
                ploc = wp.quat_rotate_inv(q0, rel_p)
                tloc = wp.quat_rotate_inv(rf_qj0, rel_t)
                dloc = wp.dot(ploc - tloc, ploc - tloc)
                dloc_c = wp.sqrt(dloc + 4.0e-6) - 2.0e-3
                loc_sum += 0.5 * wp.exp(-dloc_c / 0.020) + 0.5 * wp.exp(-dloc / 0.000625)
                qdot = wp.dot(qj, tqj)
                ori_w = wp.max(4.0 * (1.0 - qdot * qdot), 0.0)
                ow_c = wp.sqrt(ori_w + 2.5e-5) - 5.0e-3
                oriw_sum += 0.5 * wp.exp(-ow_c / 0.050) + 0.5 * wp.exp(-ori_w / 0.0049)
                if fine_mode == 2 and is_ee:
                    ee_mid_sum += 0.5 * wp.exp(-dwrel_c / 0.080) + 0.5 * wp.exp(-dwrel / 0.0025)

            if arm_lead_enabled != 0 and wrist_pos_boost > 0.0 and (j == wrist_l or j == wrist_r):
                dw_z = pj[2] - tpj[2]
                dw_rel = wp.dot(rel_p - rel_t, rel_p - rel_t)
                wrist_boost_sum += 0.5 * wp.exp(-(dw_z * dw_z) / 0.0025) + 0.5 * wp.exp(-dw_rel / 0.0049)

            off_a = wp.vec3(0.0, 0.0, 0.0)
            off_b = wp.vec3(0.0, 0.0, 0.0)
            if j == head_idx:
                off_a = wp.quat_rotate(qj, head_off)
                off_b = wp.quat_rotate(tqj, head_off)
            aj = wp.quat_rotate_inv(q0, rel_p + off_a)
            bj_loc = wp.quat_rotate_inv(rf_qj0, rel_t + off_b)
            d2 = wp.dot(aj - bj_loc, aj - bj_loc)
            if j == knee_l or j == knee_r or j == head_idx:
                track_sum += 0.3 * wp.exp(-d2 / 0.09) + 0.7 * wp.exp(-d2 / 0.01)
            elif is_ee:
                track_sum += 0.3 * wp.exp(-d2 / 0.09) + 0.7 * wp.exp(-d2 / 0.005625)

            if j == knee_l or j == knee_r or j == elbow_l or j == elbow_r:
                a_prev, b_prev = aj, bj_loc
            elif is_ee:
                da, db = aj - a_prev, bj_loc - b_prev
                limb_cos += wp.dot(da, db) / wp.max(wp.length(da) * wp.length(db), 1.0e-8)

            if j == foot_l or j == foot_r:
                fk = wp.where(j == foot_l, 0, 1)
                zf = tpj[2]
                rf = pj[2]
                if use_terrain_gz != 0:
                    zf = zf - ground_z_5pt[i, 1 + fk]
                    rf = rf - ground_z_5pt[i, 3 + fk]
                clear = _huber(zf - rf - 0.02)
                lateral = _huber(wp.sqrt(d2) - 0.03)
                touch = wp.where(zf > 0.15, wp.log(1.0 + peak[i, num_support + fk] / 25.0), 0.0)
                swing = wp.clamp((zf - 0.12) / 0.08, 0.0, 1.0)
                foot_loss += swing * (0.5 * (clear + lateral) + touch)

        sc0 = wp.where(arm_lead_enabled != 0, mix(ep_lead / 14.0, 0.30, 0.105), score[i, 0])
        sc1 = wp.where(arm_lead_enabled != 0, mix(er_lead / 14.0, 0.40, 0.15), score[i, 1])
        r_body = (
            sc0 + sc1 + (2.0 / 7.0) * track_sum + (0.5 + 0.125 * limb_cos)
            + wp.exp(-(lin_err / 14.0)) + wp.exp(-(ang_err / 14.0) / (3.14 * 3.14))
        )
        if arm_lead_enabled != 0 and wrist_pos_boost > 0.0:
            r_body += 0.5 * wrist_pos_boost * wrist_boost_sum

        anchor_z = ref[f, 2]
        if use_terrain_gz != 0:
            anchor_z = anchor_z - ground_z_5pt[i, 0]
        weight = 1.0 / (1.0 + wp.exp(-(anchor_z - upright_z) / 0.04))
        if gate_swing_foot != 0:
            fl_z_now = ref[f, 13 * foot_l + 2]
            fr_z_now = ref[f, 13 * foot_r + 2]
            if use_terrain_gz != 0:
                fl_z_now = fl_z_now - ground_z_5pt[i, 1]
                fr_z_now = fr_z_now - ground_z_5pt[i, 2]
            qx_now = ref[f, 4]
            qy_now = ref[f, 5]
            r22_now = 1.0 - 2.0 * (qx_now * qx_now + qy_now * qy_now)
            is_air_now = (
                gate_air_foot_z >= 0.0 and wp.min(fl_z_now, fr_z_now) > gate_air_foot_z
            ) or (gate_tilt_r22_max > -1.5 and r22_now < gate_tilt_r22_max)
            if is_air_now:
                weight = 0.0

        accel = float(0.0)
        for fk in range(2):
            f_body = wp.where(fk == 0, foot_l, foot_r)
            a0 = ankle_ids[2 * fk]
            a1 = ankle_ids[2 * fk + 1]
            acc0 = (v[i, 6 + a0] - ankle_before[i, 2 * fk]) / 0.005
            acc1 = (v[i, 6 + a1] - ankle_before[i, 2 * fk + 1]) / 0.005
            ftv = vec(ref, f, 13 * f_body + 7)
            accel += (acc0 * acc0 + acc1 * acc1) * wp.exp(-wp.dot(ftv, ftv) / 0.64)
        r_foot = -2.5 * weight * foot_loss - 2.5e-6 * accel

        lim = float(0.0)
        jpos_sum = float(0.0)
        jvel_sum = float(0.0)
        jpos_w_sum = float(0.0)
        jvel_w_sum = float(0.0)
        for j in range(dof):
            is_arm_j = (arm_lead_enabled != 0) and (arm_joint_mask[j] != 0)
            fj = wp.where(is_arm_j, f_arm, f)
            lo = limits[j, 0]
            hi = limits[j, 1]
            rj = ref[fj, body_cols + j]
            margin = 0.05 * (hi - lo)
            low = wp.min(lo + margin, wp.max(lo + 0.02, rj - 0.03))
            high = wp.max(hi - margin, wp.min(hi - 0.02, rj + 0.03))
            qj_val = q[i, 7 + j]
            lim += wp.max(low - qj_val, 0.0) + wp.max(qj_val - high, 0.0)
            if fine_mode > 0:
                dq = qj_val - rj
                dq2 = dq * dq
                dq_c = wp.sqrt(dq2 + 2.5e-5) - 5.0e-3
                jp_w = wp.where(is_arm_j, arm_jpos_scale, 1.0)
                jv_w = wp.where(is_arm_j, arm_jvel_scale, 1.0)
                jpos_sum += jp_w * (0.35 * wp.exp(-dq2 / 0.0225) + 0.65 * wp.exp(-dq_c / 0.035))
                dvj = v[i, 6 + j] - ref[fj, body_cols + dof + j]
                jvel_sum += jv_w * wp.exp(-(dvj * dvj) / 2.25)
                jpos_w_sum += jp_w
                jvel_w_sum += jv_w

        inv_jp = wp.where(jpos_w_sum > 0.0, 1.0 / jpos_w_sum, 1.0 / float(dof))
        inv_jv = wp.where(jvel_w_sum > 0.0, 1.0 / jvel_w_sum, 1.0 / float(dof))
        if fine_mode == 1:
            r_body += (
                (1.2 / 13.0) * wrel_sum + (0.8 / 13.0) * loc_sum + (1.0 / 13.0) * oriw_sum
                + (1.5 * inv_jp) * jpos_sum + (0.5 * inv_jv) * jvel_sum
            )
        elif fine_mode == 2:
            r_body += (
                (1.2 / 13.0) * wrel_sum + (0.8 / 13.0) * loc_sum + (1.2 / 13.0) * oriw_sum
                + (1.2 / 4.0) * ee_mid_sum + (1.3 * inv_jp) * jpos_sum + (0.3 * inv_jv) * jvel_sum
            )

        w_gate = float(1.0)
        if gate_enabled != 0:
            if use_precomputed_w_gate != 0:
                w_gate = precomputed_w_gate[old_frame[i]]
            else:
                w_gate = compute_ref_ext_gate_wp(
                    ref, ends, clip, f, i, body_cols, root_vel_col, 3,
                    13 * foot_l + 2, 13 * foot_r + 2, dof,
                    gate_tau, gate_power, gate_w_min, gate_win_back, gate_win_fwd,
                    gate_inv_root_dv, gate_inv_joint_ddq, gate_inv_root_omega,
                    gate_air_foot_z, gate_tilt_r22_max,
                    use_terrain_gz, box_pos, box_rot, box_half, box_active,
                    num_terrain_slots, floor_z, ray_z_offset, base,
                )
        acc_gate_out[i] = w_gate
        r_reg = reg_scale * (score[i, 2] + acc_weight[0] * w_gate * score[i, 3]) - 10.0 * lim
        channels[i, 0] = 0.02 * r_root
        channels[i, 1] = 0.02 * r_body
        channels[i, 2] = 0.02 * r_foot
        channels[i, 3] = 0.02 * r_reg

    fused_rewards_dynamic_kernel, fused_rewards_dynamic_cached = reference_kernels(
        fused_rewards_dynamic_kernel
    )


# ---------------------------------------------------------------------------
# 3b. Pure-Physics 3D Dynamic-Excitation Coverage Sampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExcitationSamplingConfig:
    """Opt-in pure-physics 3rd kinematic axis (dynamic excitation tier) for ``Sampling.balance``.

    Extends ``Sampling``'s 2D ``(pelvis_z, xy_speed)`` inverse-sqrt bin histogram to 3D
    ``(excitation_tier, pelvis_z, xy_speed)`` purely from reference kinematics:
      - Tier 0: standard grounded upright motion
      - Tier 1: agile turn / deep tilt (``max||omega|| >= ang_vel_med`` or ``min R22 < tilt_r22_med``)
      - Tier 2: ballistic airborne (``max min(foot_l_z, foot_r_z) > airborne_foot_z``)
      - Tier 3: extreme dynamic / inverted airborne
    """

    enabled: bool = True
    ang_vel_med: float = 3.0
    ang_vel_high: float = 6.5
    tilt_r22_med: float = 0.70
    tilt_r22_air: float = 0.50
    tilt_r22_inv: float = 0.0
    airborne_foot_z: float = 0.16
    power: float = 0.5
    max_bin_boost: float = 100.0
    blend_with_2d: float = 0.0
    late_blend_with_2d: float | None = None
    late_anneal_start_frac: float = 0.65
    late_anneal_end_frac: float = 0.90
    split_inverted_tier: bool = False
    inverted_tier_floor: float = 0.0
    inverted_tier_floor_post_blend: bool = False
    inverted_tier_floor_late: float | None = None
    inverted_tier_uniform: bool = False
    inverted_tier_uniform_blend: float = 0.0
    inverted_root_z_min: float = 0.0
    inverted_foot_z_min: float | None = None
    air_rot_requires_airborne: bool = True
    propagate_t3_to_clip: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"excitation_sampling.enabled must be bool, got {self.enabled!r}")
        if not isinstance(self.air_rot_requires_airborne, bool):
            raise ValueError(
                "excitation_sampling.air_rot_requires_airborne must be bool, "
                f"got {self.air_rot_requires_airborne!r}"
            )
        if not isinstance(self.propagate_t3_to_clip, bool):
            raise ValueError(
                "excitation_sampling.propagate_t3_to_clip must be bool, "
                f"got {self.propagate_t3_to_clip!r}"
            )
        object.__setattr__(self, "ang_vel_med", _req_float("ang_vel_med", self.ang_vel_med, 0.5, 50.0))
        object.__setattr__(self, "ang_vel_high", _req_float("ang_vel_high", self.ang_vel_high, 1.0, 100.0))
        if self.ang_vel_high < self.ang_vel_med:
            raise ValueError(f"ang_vel_high ({self.ang_vel_high}) < ang_vel_med ({self.ang_vel_med})")
        object.__setattr__(self, "tilt_r22_med", _req_float("tilt_r22_med", self.tilt_r22_med, -1.0, 1.0))
        object.__setattr__(self, "tilt_r22_air", _req_float("tilt_r22_air", self.tilt_r22_air, -1.0, 1.0))
        object.__setattr__(self, "tilt_r22_inv", _req_float("tilt_r22_inv", self.tilt_r22_inv, -1.0, 1.0))
        object.__setattr__(
            self, "airborne_foot_z", _req_float("airborne_foot_z", self.airborne_foot_z, 0.02, 2.0)
        )
        object.__setattr__(self, "power", _req_float("power", self.power, 0.05, 1.0))
        object.__setattr__(
            self, "max_bin_boost", _req_float("max_bin_boost", self.max_bin_boost, 1.0, 1000.0)
        )
        object.__setattr__(
            self, "blend_with_2d", _req_float("blend_with_2d", self.blend_with_2d, 0.0, 1.0)
        )
        if self.late_blend_with_2d is not None:
            object.__setattr__(
                self,
                "late_blend_with_2d",
                _req_float("late_blend_with_2d", self.late_blend_with_2d, 0.0, 1.0),
            )
        ls = _req_float("late_anneal_start_frac", self.late_anneal_start_frac, 0.0, 1.0)
        le = _req_float("late_anneal_end_frac", self.late_anneal_end_frac, 0.0, 1.0)
        if ls > le:
            raise ValueError(f"late_anneal_start_frac ({ls}) > late_anneal_end_frac ({le})")
        object.__setattr__(self, "late_anneal_start_frac", ls)
        object.__setattr__(self, "late_anneal_end_frac", le)
        if not isinstance(self.split_inverted_tier, bool):
            raise ValueError(
                f"excitation_sampling.split_inverted_tier must be bool, got {self.split_inverted_tier!r}"
            )
        object.__setattr__(
            self,
            "inverted_tier_floor",
            _req_float("inverted_tier_floor", self.inverted_tier_floor, 0.0, 0.40),
        )
        if not isinstance(self.inverted_tier_floor_post_blend, bool):
            raise ValueError(
                "excitation_sampling.inverted_tier_floor_post_blend must be bool, "
                f"got {self.inverted_tier_floor_post_blend!r}"
            )
        if self.inverted_tier_floor_late is not None:
            object.__setattr__(
                self,
                "inverted_tier_floor_late",
                _req_float("inverted_tier_floor_late", self.inverted_tier_floor_late, 0.0, 0.40),
            )
        if not isinstance(self.inverted_tier_uniform, bool):
            raise ValueError(
                "excitation_sampling.inverted_tier_uniform must be bool, "
                f"got {self.inverted_tier_uniform!r}"
            )
        object.__setattr__(
            self,
            "inverted_tier_uniform_blend",
            _req_float("inverted_tier_uniform_blend", self.inverted_tier_uniform_blend, 0.0, 1.0),
        )
        object.__setattr__(
            self,
            "inverted_root_z_min",
            _req_float("inverted_root_z_min", self.inverted_root_z_min, 0.0, 3.0),
        )
        if self.inverted_foot_z_min is not None:
            object.__setattr__(
                self,
                "inverted_foot_z_min",
                _req_float("inverted_foot_z_min", self.inverted_foot_z_min, 0.02, 2.0),
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_excitation_sampling_config(raw: Any) -> ExcitationSamplingConfig | None:
    if raw is None or raw is False:
        return None
    if isinstance(raw, ExcitationSamplingConfig):
        return raw if raw.enabled else None
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"excitation_sampling must be a mapping, False, or None, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw.keys()) - ALLOWED_EXCITATION_SAMPLING_KEYS)
    if unknown:
        raise ValueError(f"Unknown excitation_sampling field(s): {unknown}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"excitation_sampling.enabled must be strict bool, got {enabled!r}")
    cfg = ExcitationSamplingConfig(
        enabled=enabled,
        ang_vel_med=raw.get("ang_vel_med", 3.0),
        ang_vel_high=raw.get("ang_vel_high", 6.5),
        tilt_r22_med=raw.get("tilt_r22_med", 0.70),
        tilt_r22_air=raw.get("tilt_r22_air", 0.50),
        tilt_r22_inv=raw.get("tilt_r22_inv", 0.0),
        airborne_foot_z=raw.get("airborne_foot_z", 0.16),
        power=raw.get("power", 0.5),
        max_bin_boost=raw.get("max_bin_boost", 100.0),
        blend_with_2d=raw.get("blend_with_2d", 0.0),
        late_blend_with_2d=raw.get("late_blend_with_2d"),
        late_anneal_start_frac=raw.get("late_anneal_start_frac", 0.65),
        late_anneal_end_frac=raw.get("late_anneal_end_frac", 0.90),
        split_inverted_tier=raw.get("split_inverted_tier", False),
        inverted_tier_floor=raw.get("inverted_tier_floor", 0.0),
        inverted_tier_floor_post_blend=raw.get("inverted_tier_floor_post_blend", False),
        inverted_tier_floor_late=raw.get("inverted_tier_floor_late"),
        inverted_tier_uniform=raw.get("inverted_tier_uniform", False),
        inverted_tier_uniform_blend=raw.get("inverted_tier_uniform_blend", 0.0),
        inverted_root_z_min=raw.get("inverted_root_z_min", 0.0),
        inverted_foot_z_min=raw.get("inverted_foot_z_min"),
        air_rot_requires_airborne=raw.get("air_rot_requires_airborne", True),
        propagate_t3_to_clip=raw.get("propagate_t3_to_clip", False),
    )
    return cfg if cfg.enabled else None


@torch.no_grad()
def compute_excitation_bin_balance(
    sampler: Any,
    ref: torch.Tensor,
    spec: Any,
    cfg: ExcitationSamplingConfig,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute pure-physics 3D ``(tier, z, speed)`` inverse-power bin balance."""
    dev = sampler.device
    n_bins = int(sampler.sizes.shape[0])
    roles = spec.body_role_indices
    fl_z_col = 13 * int(roles[3]) + 2
    fr_z_col = 13 * int(roles[4]) + 2

    height = torch.zeros(n_bins, dtype=torch.float64, device=dev)
    speed = torch.zeros(n_bins, dtype=torch.float32, device=dev)
    max_omega = torch.zeros(n_bins, dtype=torch.float32, device=dev)
    min_r22 = torch.full((n_bins,), 2.0, dtype=torch.float32, device=dev)
    max_min_fz = torch.full((n_bins,), -10.0, dtype=torch.float32, device=dev)
    has_inv_air = torch.zeros(n_bins, dtype=torch.int32, device=dev)
    inv_fz_thresh = (
        float(cfg.inverted_foot_z_min)
        if cfg.inverted_foot_z_min is not None
        else float(cfg.airborne_foot_z)
    )
    inv_rz_thresh = float(cfg.inverted_root_z_min)

    n_frames = int(ref.shape[0])
    chunk = 1 << 20
    for a in range(0, n_frames, chunk):
        b = min(a + chunk, n_frames)
        piece = ref[a:b]
        if piece.device != dev:
            piece = piece.to(dev, non_blocking=True)
        f = torch.arange(a, b, dtype=torch.long, device=dev)
        idx = sampler.bin(f)
        height.scatter_add_(0, idx, piece[:, 2].double())
        speed.scatter_reduce_(0, idx, piece[:, 7:9].norm(dim=1), "amax", include_self=True)
        omega = piece[:, 10:13].norm(dim=1)
        max_omega.scatter_reduce_(0, idx, omega, "amax", include_self=True)
        qx, qy = piece[:, 4], piece[:, 5]
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        min_r22.scatter_reduce_(0, idx, r22, "amin", include_self=True)
        min_fz = torch.minimum(piece[:, fl_z_col], piece[:, fr_z_col])
        max_min_fz.scatter_reduce_(0, idx, min_fz, "amax", include_self=True)
        if cfg.split_inverted_tier:
            frame_t4 = (min_fz > inv_fz_thresh) & (r22 < cfg.tilt_r22_inv)
            if inv_rz_thresh > 0.0:
                frame_t4 = frame_t4 & (piece[:, 2] > inv_rz_thresh)
            has_inv_air.scatter_reduce_(0, idx, frame_t4.to(torch.int32), "amax", include_self=True)

    sizes_d = sampler.sizes.double()
    active_mask = sampler.weights > 0.0
    sizes_eff = torch.where(active_mask, sizes_d, torch.zeros_like(sizes_d))

    z = (height / sizes_d.clamp_min(1.0)).float()
    z_bin = (z / 0.1).floor().clamp(0, 10).long()
    v_bin = (speed / 0.5).floor().clamp(0, 10).long()

    is_air = max_min_fz > cfg.airborne_foot_z
    is_t4 = torch.zeros(n_bins, dtype=torch.bool, device=dev)
    if cfg.split_inverted_tier:
        is_t4 = has_inv_air > 0
        if cfg.propagate_t3_to_clip:
            n_clips = int(sampler.base.shape[0])
            clip_t4 = torch.zeros(n_clips, dtype=torch.int32, device=dev)
            clip_t4.scatter_reduce_(
                0, sampler.ids.long(), is_t4.to(torch.int32), reduce="amax", include_self=True
            )
            is_t4 = clip_t4.index_select(0, sampler.ids.long()) > 0
    if cfg.air_rot_requires_airborne:
        is_t3 = is_air & ((min_r22 < cfg.tilt_r22_air) | (max_omega >= cfg.ang_vel_high))
    else:
        is_t3 = (
            (is_air & (min_r22 < cfg.tilt_r22_air))
            | (min_r22 < cfg.tilt_r22_inv)
            | (max_omega >= cfg.ang_vel_high)
        )
    if cfg.propagate_t3_to_clip:
        n_clips = int(sampler.base.shape[0])
        clip_t3 = torch.zeros(n_clips, dtype=torch.int32, device=dev)
        clip_t3.scatter_reduce_(
            0, sampler.ids.long(), is_t3.to(torch.int32), reduce="amax", include_self=True
        )
        is_t3 = clip_t3.index_select(0, sampler.ids.long()) > 0
    is_t3 = is_t3 & (~is_t4)
    is_t2 = (~is_t4) & (~is_t3) & is_air
    is_t1 = (~is_t4) & (~is_t3) & (~is_t2) & ((max_omega >= cfg.ang_vel_med) | (min_r22 < cfg.tilt_r22_med))
    tier = torch.zeros(n_bins, dtype=torch.long, device=dev)
    tier = torch.where(is_t1, torch.ones_like(tier), tier)
    tier = torch.where(is_t2, torch.full_like(tier, 2), tier)
    tier = torch.where(is_t3, torch.full_like(tier, 3), tier)
    if cfg.split_inverted_tier:
        tier = torch.where(is_t4, torch.full_like(tier, 4), tier)

    num_tiers = 5 if cfg.split_inverted_tier else 4
    cell_3d = tier * 121 + z_bin * 11 + v_bin
    mass_3d = torch.zeros(num_tiers * 121, dtype=torch.float64, device=dev)
    mass_3d.scatter_add_(0, cell_3d, sizes_eff)

    raw_w = torch.where(
        active_mask & (mass_3d[cell_3d] > 0.0),
        sizes_eff / mass_3d[cell_3d].clamp_min(1.0).pow(cfg.power),
        torch.zeros_like(sizes_eff),
    )
    total_raw = float(raw_w.sum().item())
    if total_raw <= 0.0:
        raise ValueError("excitation_sampling produced zero total balance weight")
    bal_3d = raw_w / total_raw

    total_frames_eff = float(sizes_eff.sum().item())
    unif_bal = sizes_eff / max(total_frames_eff, 1.0)
    if cfg.max_bin_boost < 1000.0:
        bal_3d = torch.minimum(bal_3d, unif_bal * float(cfg.max_bin_boost))
        bal_3d = bal_3d / bal_3d.sum().clamp_min(1e-12)

    def _apply_t4_floor(bal: torch.Tensor, target_floor: float) -> torch.Tensor:
        if not (cfg.split_inverted_tier and target_floor > 0.0):
            return bal
        t4_active = active_mask & is_t4
        t4_mass = float(bal[t4_active].sum().item())
        u_blend = 1.0 if cfg.inverted_tier_uniform else float(cfg.inverted_tier_uniform_blend)
        if t4_mass > 0.0 and (t4_mass < target_floor or u_blend > 0.0):
            eff_target = max(target_floor, t4_mass)
            rest_mass = max(1.0 - t4_mass, 1e-12)
            cell_vals = bal * (eff_target / t4_mass)
            if u_blend > 0.0:
                t4_frames = float(sizes_eff[t4_active].sum().item())
                unif_vals = sizes_eff * (eff_target / max(t4_frames, 1.0))
                t4_vals = (1.0 - u_blend) * cell_vals + u_blend * unif_vals
            else:
                t4_vals = cell_vals
            out = torch.where(
                t4_active,
                t4_vals,
                bal * ((1.0 - eff_target) / rest_mass),
            )
            return out / out.sum().clamp_min(1e-12)
        return bal

    if not cfg.inverted_tier_floor_post_blend:
        bal_3d = _apply_t4_floor(bal_3d, float(cfg.inverted_tier_floor))

    old_bal = sampler.balance.double()
    if cfg.blend_with_2d > 0.0:
        a_2d = float(cfg.blend_with_2d)
        new_bal = (1.0 - a_2d) * bal_3d + a_2d * old_bal
        new_bal = new_bal / new_bal.sum().clamp_min(1e-12)
    else:
        new_bal = bal_3d

    if cfg.inverted_tier_floor_post_blend:
        new_bal = _apply_t4_floor(new_bal, float(cfg.inverted_tier_floor))

    tier_defs = (
        (0, "tier0_grounded"),
        (1, "tier1_agile"),
        (2, "tier2_airborne"),
        (3, "tier3_extreme_dynamic"),
    ) + (((4, "tier4_inverted_airborne"),) if cfg.split_inverted_tier else ())
    tier_stats: dict[str, Any] = {}
    for t_id, t_name in tier_defs:
        tm = active_mask & (tier == t_id)
        f_frac = float(sizes_eff[tm].sum().item() / max(total_frames_eff, 1.0))
        b2_frac = float(old_bal[tm].sum().item())
        b3_frac = float(new_bal[tm].sum().item())
        tier_stats[t_name] = {
            "bins": int(tm.sum().item()),
            "frame_pct": round(100.0 * f_frac, 4),
            "bal_2d_pct": round(100.0 * b2_frac, 4),
            "bal_3d_pct": round(100.0 * b3_frac, 4),
            "lift_vs_2d": round(b3_frac / max(b2_frac, 1e-12), 2),
            "lift_vs_uniform": round(b3_frac / max(f_frac, 1e-12), 2),
        }
    return new_bal.to(dtype=sampler.balance.dtype), {"config": cfg.to_dict(), "tiers": tier_stats}


def apply_excitation_balance_to_sampler(
    sampler: Any,
    ref: torch.Tensor,
    spec: Any,
    cfg: ExcitationSamplingConfig,
) -> dict[str, Any]:
    """Replace ``sampler.balance`` in-place with pure-physics 3D excitation balance & refresh CDF."""
    orig_2d = sampler.balance.clone()
    new_bal, audit = compute_excitation_bin_balance(sampler, ref, spec, cfg)
    has_late_stage = (
        cfg.late_blend_with_2d is not None or cfg.inverted_tier_floor_late is not None
    )
    if has_late_stage and hasattr(sampler, "install_excitation_schedule"):
        if cfg.inverted_tier_floor_post_blend or cfg.inverted_tier_floor_late is not None:
            late_blend = (
                cfg.late_blend_with_2d
                if cfg.late_blend_with_2d is not None
                else cfg.blend_with_2d
            )
            late_floor = (
                cfg.inverted_tier_floor_late
                if cfg.inverted_tier_floor_late is not None
                else cfg.inverted_tier_floor
            )
            late_cfg = ExcitationSamplingConfig(
                **{
                    **cfg.to_dict(),
                    "blend_with_2d": late_blend,
                    "inverted_tier_floor": late_floor,
                    "late_blend_with_2d": None,
                    "inverted_tier_floor_late": None,
                }
            )
            bal_late, _ = compute_excitation_bin_balance(sampler, ref, spec, late_cfg)
            sampler.install_excitation_schedule(
                bal_2d=bal_late,
                bal_3d=new_bal,
                start_blend=0.0,
                end_blend=1.0,
                start_frac=cfg.late_anneal_start_frac,
                end_frac=cfg.late_anneal_end_frac,
            )
        else:
            # Recover pure 3D balance for smooth two-stage in-place interpolation during training.
            if cfg.blend_with_2d < 1.0:
                pure_cfg = ExcitationSamplingConfig(
                    **{**cfg.to_dict(), "blend_with_2d": 0.0, "late_blend_with_2d": None}
                )
                bal_3d_pure, _ = compute_excitation_bin_balance(sampler, ref, spec, pure_cfg)
            else:
                bal_3d_pure = orig_2d.clone()
            sampler.install_excitation_schedule(
                bal_2d=orig_2d,
                bal_3d=bal_3d_pure,
                start_blend=cfg.blend_with_2d,
                end_blend=cfg.late_blend_with_2d,
                start_frac=cfg.late_anneal_start_frac,
                end_frac=cfg.late_anneal_end_frac,
            )
    sampler.balance.copy_(new_bal)
    sampler.refresh()
    return audit


# ---------------------------------------------------------------------------
# 4. TrainingEngine Lifecycle Helpers
# ---------------------------------------------------------------------------


def init_engine_dynamic_physics(engine: Any, env_cfg: Mapping[str, Any], m_cpu: Any) -> None:
    """Attach optional physics-feasible DR, excitation sampling & dynamic reward args to engine."""
    pdr_cfg = parse_physics_feasible_dr_config(env_cfg.get("physics_feasible_dr"))
    engine.physics_dr_cfg = pdr_cfg
    engine.physics_dr_ctrl = (
        PhysicsFeasibleDRController(engine, m_cpu, pdr_cfg) if pdr_cfg is not None else None
    )

    lead_cfg = parse_upper_body_lead_config(env_cfg.get("upper_body_lead"))
    engine.upper_body_lead_cfg = lead_cfg
    engine._arm_joint_mask = build_arm_joint_mask(engine.spec, engine.device)

    exc_cfg = parse_excitation_sampling_config(env_cfg.get("excitation_sampling"))
    engine.excitation_sampling_cfg = exc_cfg
    if exc_cfg is not None and hasattr(engine, "sampler"):
        sampler = engine.sampler
        if hasattr(sampler, "flat_sampler") and hasattr(sampler, "flat_total_frames"):
            flat_ref = engine.ref[: int(sampler.flat_total_frames)]
            audit = apply_excitation_balance_to_sampler(
                sampler.flat_sampler, flat_ref, engine.spec, exc_cfg
            )
            audit["target"] = "flat_sampler_only"
            engine.excitation_sampling_audit = audit
        else:
            audit = apply_excitation_balance_to_sampler(sampler, engine.ref, engine.spec, exc_cfg)
            audit["target"] = "full_sampler"
            engine.excitation_sampling_audit = audit
    else:
        engine.excitation_sampling_audit = None

    acc_cfg = getattr(engine, "acc_gate_cfg", None)
    use_dyn_rew = (acc_cfg is not None and acc_cfg.is_extended) or (lead_cfg is not None)
    engine._dynamic_rew_enabled = bool(use_dyn_rew)
    engine._fe_dynamic_rew_args = None
    engine._dynamic_dummy_terrain = None
    engine._precomputed_w_gate = None
    if use_dyn_rew and getattr(engine, "terrain", None) is None:
        dev = engine.device
        engine._dynamic_dummy_terrain = (
            torch.zeros((1, 1, 3), dtype=torch.float32, device=dev),
            torch.zeros((1, 1, 3, 3), dtype=torch.float32, device=dev),
            torch.zeros((1, 1, 3), dtype=torch.float32, device=dev),
            torch.zeros((1, 1), dtype=torch.float32, device=dev),
        )
        if (
            acc_cfg is not None
            and acc_cfg.is_extended
            and wp is not None
            and (not engine.ref.is_cuda or os.getenv("FLASHMIMIC_PRECOMPUTE_CUDA_GATE", "1") != "0")
            and str(dev).startswith("cuda")
        ):
            engine._precomputed_w_gate = precompute_flat_ref_ext_gate_gpu(
                engine.ref, engine.ends, engine.spec, acc_cfg, device=dev
            )


@torch.no_grad()
def precompute_flat_ref_ext_gate_gpu(
    ref_cpu: torch.Tensor,
    ends_t: torch.Tensor,
    spec: Any,
    cfg: AccelerationGateConfig,
    *,
    device: torch.device | str = "cuda:0",
    chunk_frames: int = 1 << 20,
) -> torch.Tensor:
    """Precompute exact ``compute_ref_ext_gate_wp`` for a flat CPU or CUDA motion table."""
    from flashmimic.tasks.analytical_terrain import DEFAULT_RAY_ORIGIN_Z_OFFSET

    dev = torch.device(device)
    ends_cpu = ends_t.detach().to(device="cpu", dtype=torch.int64).contiguous()
    n_clips = int(ends_cpu.numel())
    n_frames = int(ends_cpu[-1].item()) if n_clips > 0 else 0
    out = torch.empty(n_frames, dtype=torch.float32, device=dev)
    if n_frames == 0:
        return out

    roles = spec.body_role_indices
    bcols = 13 * len(spec.bodies)
    flz = 13 * int(roles[3]) + 2
    frz = 13 * int(roles[4]) + 2
    inv_w = 1.0 / float(cfg.root_ang_vel_scale) if cfg.root_ang_vel_scale is not None else -1.0
    air_z = float(cfg.airborne_foot_z) if cfg.airborne_foot_z is not None else -1.0
    r22_m = float(cfg.tilt_r22_max) if cfg.tilt_r22_max is not None else -2.0

    bpos = torch.zeros((1, 1, 3), dtype=torch.float32, device=dev)
    brot = torch.zeros((1, 1, 3, 3), dtype=torch.float32, device=dev)
    bhalf = torch.zeros((1, 1, 3), dtype=torch.float32, device=dev)
    bact = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    wp_bpos, wp_brot, wp_bhalf, wp_bact = (wp.from_torch(x) for x in (bpos, brot, bhalf, bact))

    c0 = 0
    f0 = 0
    while c0 < n_clips:
        target_end = f0 + int(chunk_frames)
        c1 = int(torch.searchsorted(ends_cpu, target_end, right=True).item())
        if c1 <= c0:
            c1 = c0 + 1
        c1 = min(c1, n_clips)
        f1 = int(ends_cpu[c1 - 1].item())
        m = f1 - f0

        ref_gpu = ref_cpu[f0:f1]
        if ref_cpu.device != dev:
            ref_gpu = ref_gpu.to(dev, non_blocking=False)
        if not ref_gpu.is_contiguous():
            ref_gpu = ref_gpu.contiguous()
        ends_local = (ends_cpu[c0:c1] - f0).to(dev, dtype=torch.int32).contiguous()
        starts_local = torch.empty_like(ends_local)
        starts_local[0] = 0
        if c1 - c0 > 1:
            starts_local[1:] = ends_local[:-1]
        lengths_local = ends_local - starts_local
        clips_local = torch.repeat_interleave(
            torch.arange(c1 - c0, device=dev, dtype=torch.int32), lengths_local
        )
        frames_local = torch.arange(m, device=dev, dtype=torch.int32)
        out_slice = out[f0:f1]

        wp.launch(
            _eval_ref_ext_gate_kernel,
            m,
            device=str(dev),
            inputs=[
                wp.from_torch(ref_gpu),
                wp.from_torch(ends_local),
                wp.from_torch(clips_local),
                wp.from_torch(frames_local),
                wp.from_torch(out_slice),
                bcols, 7, 3, flz, frz, spec.dof,
                float(cfg.tau), float(cfg.power), float(cfg.w_min),
                int(cfg.window_back), int(cfg.window_fwd),
                float(cfg.inv_root_dv), float(cfg.inv_joint_ddq), inv_w, air_z, r22_m,
                0, wp_bpos, wp_brot, wp_bhalf, wp_bact, 0, 0.0, float(DEFAULT_RAY_ORIGIN_Z_OFFSET),
            ],
        )
        del ref_gpu, ends_local, starts_local, lengths_local, clips_local, frames_local
        c0 = c1
        f0 = f1

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return out


def build_dynamic_reward_args(engine: Any) -> list[Any] | None:
    """Build single-launch args for ``fused_rewards_dynamic_kernel`` when active."""
    if not getattr(engine, "_dynamic_rew_enabled", False) or wp is None:
        return None
    from flashmimic.tasks.analytical_terrain import DEFAULT_RAY_ORIGIN_Z_OFFSET

    acc_cfg: AccelerationGateConfig | None = engine.acc_gate_cfg
    lead_cfg: UpperBodyLeadConfig | None = engine.upper_body_lead_cfg
    layout: RefAccLayout = engine._acc_gate_layout
    gate_on = 1 if acc_cfg is not None else 0
    inv_omega = (
        1.0 / float(acc_cfg.root_ang_vel_scale)
        if (acc_cfg is not None and acc_cfg.root_ang_vel_scale is not None)
        else -1.0
    )
    air_z = (
        float(acc_cfg.airborne_foot_z)
        if (acc_cfg is not None and acc_cfg.airborne_foot_z is not None)
        else -1.0
    )
    tilt_r22 = (
        float(acc_cfg.tilt_r22_max)
        if (acc_cfg is not None and acc_cfg.tilt_r22_max is not None)
        else -2.0
    )
    terr = getattr(engine, "terrain", None)
    if terr is not None:
        bpos, brot, bhalf, bact = (
            terr.env_box_pos,
            terr.env_box_rot,
            terr.env_box_half,
            terr.env_box_active,
        )
        nslots = int(terr.num_slots)
        floor_z = float(terr.floor_z)
    else:
        bpos, brot, bhalf, bact = engine._dynamic_dummy_terrain
        nslots = 0
        floor_z = 0.0
    pre_wg = getattr(engine, "_precomputed_w_gate", None)
    if pre_wg is not None:
        pre_wg_arr = pre_wg
        use_pre_wg = 1
    else:
        pre_wg_arr = torch.zeros(1, dtype=torch.float32, device=engine.device)
        engine._precomputed_w_gate_dummy = pre_wg_arr
        use_pre_wg = 0
    return engine._fe_rew_args + [
        engine.spec.dof,
        engine.contacts.num_support,
        engine.upright_anchor_z,
        engine._head_off_vec,
        engine.fine_mode_id,
        engine.reg_scale,
        int(engine.use_terrain_ground_z),
        wp.from_torch(engine.ends),
        wp.from_torch(engine.clip),
        wp.from_torch(engine.command_root),
        wp.from_torch(engine.acc_gate),
        wp.from_torch(engine._arm_joint_mask),
        layout.body_cols,
        layout.root_vel_offset,
        gate_on,
        float(acc_cfg.tau) if acc_cfg is not None else 1.0,
        float(acc_cfg.power) if acc_cfg is not None else 4.0,
        float(acc_cfg.w_min) if acc_cfg is not None else 0.0,
        int(acc_cfg.window_back) if acc_cfg is not None else 0,
        int(acc_cfg.window_fwd) if acc_cfg is not None else 0,
        float(acc_cfg.inv_root_dv) if acc_cfg is not None else 1.0,
        float(acc_cfg.inv_joint_ddq) if acc_cfg is not None else 1.0,
        inv_omega,
        air_z,
        tilt_r22,
        1 if (acc_cfg is not None and acc_cfg.gate_upright_swing_foot) else 0,
        1 if lead_cfg is not None else 0,
        int(lead_cfg.lead_frames) if lead_cfg is not None else 0,
        float(lead_cfg.wrist_pos_boost) if lead_cfg is not None else 0.0,
        float(lead_cfg.arm_jpos_scale) if lead_cfg is not None else 1.0,
        float(lead_cfg.arm_jvel_scale) if lead_cfg is not None else 1.0,
        wp.from_torch(bpos),
        wp.from_torch(brot),
        wp.from_torch(bhalf),
        wp.from_torch(bact),
        nslots,
        floor_z,
        float(DEFAULT_RAY_ORIGIN_Z_OFFSET),
        wp.from_torch(pre_wg_arr),
        use_pre_wg,
    ]


def launch_dynamic_rewards(engine: Any) -> None:
    kernel = fused_rewards_dynamic_cached if engine._cache_rewards else fused_rewards_dynamic_kernel
    wp.launch(kernel, engine.n, inputs=engine._fe_dynamic_rew_args)


def apply_dynamic_rewards_torch(
    engine: Any, frame: torch.Tensor, foot_terms: dict, regularizers: dict
) -> None:
    """Update PyTorch fallback rewards (``fast_env=False``) when extended ``acceleration_gate`` is active."""
    acc_cfg: AccelerationGateConfig | None = getattr(engine, "acc_gate_cfg", None)
    if acc_cfg is None or not acc_cfg.is_extended:
        return
    roles = engine.spec.body_role_indices
    terr = getattr(engine, "terrain", None) if getattr(engine, "use_terrain_ground_z", False) else None
    w_gate, air_now = compute_ref_ext_gate_torch(
        engine.ref,
        engine.ends,
        engine.clip,
        frame,
        engine.spec.dof,
        acc_cfg,
        foot_l=int(roles[3]),
        foot_r=int(roles[4]),
        gather_fn=engine._gather_ref,
        spec=engine.spec,
        box_pos=terr.env_box_pos if terr is not None else None,
        box_rot=terr.env_box_rot if terr is not None else None,
        box_half=terr.env_box_half if terr is not None else None,
        box_active=terr.env_box_active if terr is not None else None,
        floor_z=float(terr.floor_z) if terr is not None else 0.0,
    )
    engine.acc_gate.copy_(w_gate)
    regularizers["residual_action_acc_l2"] = (
        engine.reg_scale * engine.acc_weight * w_gate * engine.score[:, 3]
    )
    if acc_cfg.gate_upright_swing_foot:
        foot_terms["upright_swing_foot_clearance_penalty"] = torch.where(
            air_now,
            torch.zeros_like(foot_terms["upright_swing_foot_clearance_penalty"]),
            foot_terms["upright_swing_foot_clearance_penalty"],
        )
