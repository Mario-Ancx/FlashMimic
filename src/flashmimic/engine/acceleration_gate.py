"""Robot-agnostic reference-acceleration gate for late-window 2nd-order action smoothness.

Computes a dimensionless physical excitation signal purely from the reference motion:
    r_k = sqrt( ||(v_root(k+1) - v_root(k)) / (root_acc_scale * dt * tau)||_2^2
              + mean_j(((dq_ref_j(k+1) - dq_ref_j(k)) / (joint_acc_scale * dt * tau))^2)
              + 1e-12 )
    ratio(f)  = max_{k in [max(c_first, f - window_back), min(c_last, f + window_fwd)]} r_k
    w_gate(f) = w_min + (1 - w_min) / (1 + ratio(f)^power)

Overflow-safe isotropic scaling divides by a single frame-level scalar ``max_u >= 1.0``
before squaring and restores ``max_u`` after ``sqrt``, preserving exact Euclidean / RMS
invariance without component-wise saturation.

Packed MotionTable layout is resolved dynamically from ``RobotSpec`` / reference width:
``body_cols = 13 * num_bodies``, ``root_vel_offset = 13 * root_body_idx + 7``,
``q_offset = body_cols``, ``qd_offset = body_cols + dof``.

Default disabled (``None`` / ``False`` / ``enabled=False``) preserves bit-exact parity with
ungated smoothness regularization; when enabled, fuses into the reward kernel with zero
extra launches, static shapes, and CUDA-Graph / ``torch.compile`` safety.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any

import torch

try:
    import warp as wp
except ImportError:  # pragma: no cover - warp available in GPU runtime envs
    wp = None  # type: ignore[assignment]

ALLOWED_ACCELERATION_GATE_KEYS = frozenset({
    "enabled",
    "mode",
    "tau",
    "power",
    "w_min",
    "window_back",
    "window_fwd",
    "joint_acc_scale",
    "root_acc_scale",
    "root_ang_vel_scale",
    "airborne_foot_z",
    "tilt_r22_max",
    "gate_upright_swing_foot",
})

_MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "default": {
        "tau": 1.15,
        "power": 4.0,
        "w_min": 0.0,
        "window_back": 1,
        "window_fwd": 4,
        "joint_acc_scale": 150.0,
        "root_acc_scale": 9.81,
        "root_ang_vel_scale": None,
        "airborne_foot_z": None,
        "tilt_r22_max": None,
        "gate_upright_swing_foot": False,
    },
    "tight": {
        "tau": 1.20,
        "power": 4.0,
        "w_min": 0.0,
        "window_back": 4,
        "window_fwd": 12,
        "joint_acc_scale": 150.0,
        "root_acc_scale": 9.81,
        "root_ang_vel_scale": 4.5,
        "airborne_foot_z": 0.16,
        "tilt_r22_max": 0.65,
        "gate_upright_swing_foot": True,
    },
}

ACC_GATE_SQRT_EPS: float = 1.0e-12
ACC_GATE_SQRT_EPS_ROOT: float = 1.0e-6
ACC_GATE_LOG_EPS_ROOT: float = math.log(ACC_GATE_SQRT_EPS_ROOT)
ACC_GATE_TAU_MIN: float = 1.0e-6
ACC_GATE_TAU_MAX: float = 1.0e6
ACC_GATE_POWER_MIN: float = 0.25
ACC_GATE_POWER_MAX: float = 16.0
ACC_GATE_SCALE_MIN: float = 1.0e-6
ACC_GATE_SCALE_MAX: float = 1.0e6
ACC_GATE_DT_MIN: float = 1.0e-4
ACC_GATE_DT_MAX: float = 1.0

ENGINE_SIM_DT: float = 0.005
ENGINE_SUBSTEPS: int = 4
ENGINE_CTRL_DT: float = ENGINE_SUBSTEPS * ENGINE_SIM_DT


def _req_finite_float(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"acceleration_gate.{name} must be a finite number, got {val!r}")
    return float(val)


def _req_float_range(name: str, val: Any, lo: float, hi: float) -> float:
    v = _req_finite_float(name, val)
    if not (lo <= v <= hi):
        raise ValueError(f"acceleration_gate.{name} must be in [{lo:g}, {hi:g}], got {v!r}")
    return v


def _req_int_range(name: str, val: Any, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"acceleration_gate.{name} must be an int in [{lo}, {hi}], got {val!r}")
    return int(val)


def validate_engine_ctrl_dt(
    ctrl_dt: Any,
    sim_dt: Any = ENGINE_SIM_DT,
    *,
    n_substeps: int = ENGINE_SUBSTEPS,
    expected_sim_dt: float = ENGINE_SIM_DT,
    tol: float = 1.0e-9,
) -> float:
    """Fail-closed validation that ``ctrl_dt`` matches actual engine step ``n_substeps * sim_dt``."""
    sim_v = _req_float_range("sim_dt", sim_dt, ACC_GATE_DT_MIN, ACC_GATE_DT_MAX)
    ctrl_v = _req_float_range("ctrl_dt", ctrl_dt, ACC_GATE_DT_MIN, ACC_GATE_DT_MAX)
    if isinstance(n_substeps, bool) or not isinstance(n_substeps, int) or n_substeps < 1:
        raise ValueError(f"n_substeps must be an int >= 1, got {n_substeps!r}")
    exp_sim = _req_float_range("expected_sim_dt", expected_sim_dt, ACC_GATE_DT_MIN, ACC_GATE_DT_MAX)
    if abs(sim_v - exp_sim) > tol:
        raise ValueError(
            f"acceleration_gate requires env.sim_dt ({sim_v:g} s) to match engine timestep ({exp_sim:g} s)"
        )
    actual_ctrl_dt = n_substeps * exp_sim
    if abs(ctrl_v - actual_ctrl_dt) > tol:
        raise ValueError(
            f"acceleration_gate requires env.ctrl_dt ({ctrl_v:g} s) to match actual physics control step "
            f"{n_substeps} * {exp_sim:g} s = {actual_ctrl_dt:g} s"
        )
    return actual_ctrl_dt


@dataclass(frozen=True)
class RefAccLayout:
    """Resolved packed MotionTable column layout for reference-acceleration gating."""

    num_bodies: int
    body_cols: int
    root_vel_offset: int
    q_offset: int
    qd_offset: int
    dof: int
    ref_width: int


def resolve_ref_acc_layout(
    ref_width: int,
    dof: int,
    *,
    spec: Any | None = None,
    num_bodies: int | None = None,
    root_body_idx: int = 0,
) -> RefAccLayout:
    """Derive and validate packed MotionTable offsets dynamically."""
    if isinstance(dof, bool) or not isinstance(dof, int) or dof < 1:
        raise ValueError(f"n_dof must be >= 1, got {dof!r}")
    if isinstance(ref_width, bool) or not isinstance(ref_width, int) or ref_width <= 0:
        raise ValueError(f"acceleration_gate requires positive ref_width, got {ref_width!r}")
    if isinstance(root_body_idx, bool) or not isinstance(root_body_idx, int) or root_body_idx < 0:
        raise ValueError(f"acceleration_gate requires root_body_idx >= 0, got {root_body_idx!r}")

    if spec is not None:
        spec_dof = getattr(spec, "dof", None)
        spec_bodies = getattr(spec, "bodies", None)
        if spec_dof is not None and int(spec_dof) != dof:
            raise ValueError(f"acceleration_gate dof={dof} does not match spec.dof={spec_dof}")
        if spec_bodies is not None:
            nb = len(spec_bodies)
            if num_bodies is not None and int(num_bodies) != nb:
                raise ValueError(
                    f"acceleration_gate num_bodies={num_bodies} conflicts with len(spec.bodies)={nb}"
                )
            num_bodies = nb

    if num_bodies is not None:
        if isinstance(num_bodies, bool) or not isinstance(num_bodies, int) or num_bodies < 1:
            raise ValueError(f"acceleration_gate requires num_bodies >= 1, got {num_bodies!r}")
        body_cols = 13 * num_bodies
        expected_width = body_cols + 2 * dof
        if ref_width != expected_width:
            raise ValueError(
                f"acceleration_gate ref_width={ref_width} does not match "
                f"13 * {num_bodies} + 2 * {dof} = {expected_width}"
            )
    else:
        body_cols = ref_width - 2 * dof
        if body_cols < 13 or (body_cols % 13) != 0:
            raise ValueError(
                f"acceleration_gate cannot infer tracked body count from ref_width={ref_width}, dof={dof}: "
                f"body_cols={body_cols} must be a positive multiple of 13"
            )
        num_bodies = body_cols // 13

    if root_body_idx >= num_bodies:
        raise ValueError(f"acceleration_gate root_body_idx={root_body_idx} out of range [0, {num_bodies})")

    return RefAccLayout(
        num_bodies=num_bodies,
        body_cols=body_cols,
        root_vel_offset=13 * root_body_idx + 7,
        q_offset=body_cols,
        qd_offset=body_cols + dof,
        dof=dof,
        ref_width=ref_width,
    )


@dataclass(frozen=True)
class AccelerationGateConfig:
    """Validated physical reference-acceleration gate parameters for action smoothness."""

    enabled: bool = True
    mode: str = "default"
    tau: float = 1.15
    power: float = 4.0
    w_min: float = 0.0
    window_back: int = 1
    window_fwd: int = 4
    joint_acc_scale: float = 150.0  # rad/s^2
    root_acc_scale: float = 9.81    # m/s^2 (1g)
    ctrl_dt: float = 0.02           # s (50 Hz control rate)
    root_ang_vel_scale: float | None = None  # rad/s (opt-in angular velocity excitation)
    airborne_foot_z: float | None = None     # m (opt-in min(foot_l_z, foot_r_z) airborne open)
    tilt_r22_max: float | None = None        # cos(tilt) (opt-in R22 < tilt_r22_max open)
    gate_upright_swing_foot: bool = False    # opt-in gate off swing-foot clearance when airborne/tilted

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"acceleration_gate.enabled must be a strict bool, got {self.enabled!r}")
        if not isinstance(self.mode, str) or self.mode not in _MODE_DEFAULTS:
            raise ValueError(
                f"acceleration_gate.mode must be one of {sorted(_MODE_DEFAULTS)}, got {self.mode!r}"
            )
        if not isinstance(self.gate_upright_swing_foot, bool):
            raise ValueError(
                "acceleration_gate.gate_upright_swing_foot must be a strict bool, "
                f"got {self.gate_upright_swing_foot!r}"
            )
        tau = _req_float_range("tau", self.tau, ACC_GATE_TAU_MIN, ACC_GATE_TAU_MAX)
        power = _req_float_range("power", self.power, ACC_GATE_POWER_MIN, ACC_GATE_POWER_MAX)
        w_min = _req_finite_float("w_min", self.w_min)
        joint_acc_scale = _req_float_range(
            "joint_acc_scale", self.joint_acc_scale, ACC_GATE_SCALE_MIN, ACC_GATE_SCALE_MAX
        )
        root_acc_scale = _req_float_range(
            "root_acc_scale", self.root_acc_scale, ACC_GATE_SCALE_MIN, ACC_GATE_SCALE_MAX
        )
        ctrl_dt = _req_float_range("ctrl_dt", self.ctrl_dt, ACC_GATE_DT_MIN, ACC_GATE_DT_MAX)
        wb = _req_int_range("window_back", self.window_back, 0, 16)
        wf = _req_int_range("window_fwd", self.window_fwd, 0, 16)
        if not (0.0 <= w_min < 1.0):
            raise ValueError(f"acceleration_gate.w_min must be in [0.0, 1.0), got {w_min!r}")
        ang_scale = (
            None
            if self.root_ang_vel_scale is None
            else _req_float_range(
                "root_ang_vel_scale", self.root_ang_vel_scale, ACC_GATE_SCALE_MIN, ACC_GATE_SCALE_MAX
            )
        )
        air_z = (
            None
            if self.airborne_foot_z is None
            else _req_float_range("airborne_foot_z", self.airborne_foot_z, 0.0, 10.0)
        )
        tilt_r22 = (
            None
            if self.tilt_r22_max is None
            else _req_float_range("tilt_r22_max", self.tilt_r22_max, -1.0, 1.0)
        )
        if self.gate_upright_swing_foot and air_z is None and tilt_r22 is None:
            raise ValueError(
                "acceleration_gate.gate_upright_swing_foot=True requires airborne_foot_z and/or tilt_r22_max"
            )
        object.__setattr__(self, "tau", tau)
        object.__setattr__(self, "power", power)
        object.__setattr__(self, "w_min", w_min)
        object.__setattr__(self, "window_back", wb)
        object.__setattr__(self, "window_fwd", wf)
        object.__setattr__(self, "joint_acc_scale", joint_acc_scale)
        object.__setattr__(self, "root_acc_scale", root_acc_scale)
        object.__setattr__(self, "ctrl_dt", ctrl_dt)
        object.__setattr__(self, "root_ang_vel_scale", ang_scale)
        object.__setattr__(self, "airborne_foot_z", air_z)
        object.__setattr__(self, "tilt_r22_max", tilt_r22)

    @property
    def is_extended(self) -> bool:
        return (
            self.root_ang_vel_scale is not None
            or self.airborne_foot_z is not None
            or self.tilt_r22_max is not None
            or self.gate_upright_swing_foot
        )

    @property
    def inv_root_dv(self) -> float:
        return 1.0 / (self.root_acc_scale * self.ctrl_dt)

    @property
    def inv_joint_ddq(self) -> float:
        return 1.0 / (self.joint_acc_scale * self.ctrl_dt)

    @property
    def inv_root_dv_over_tau(self) -> float:
        return self.inv_root_dv / self.tau

    @property
    def inv_joint_ddq_over_tau(self) -> float:
        return self.inv_joint_ddq / self.tau

    @property
    def window_back_s(self) -> float:
        return self.window_back * self.ctrl_dt

    @property
    def window_fwd_s(self) -> float:
        return (self.window_fwd + 1) * self.ctrl_dt

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("ctrl_dt", None)
        if d.get("root_ang_vel_scale") is None:
            d.pop("root_ang_vel_scale", None)
        if d.get("airborne_foot_z") is None:
            d.pop("airborne_foot_z", None)
        if d.get("tilt_r22_max") is None:
            d.pop("tilt_r22_max", None)
        if not d.get("gate_upright_swing_foot", False):
            d.pop("gate_upright_swing_foot", None)
        return d


def parse_acceleration_gate_config(
    raw: Any, *, ctrl_dt: float = ENGINE_CTRL_DT
) -> AccelerationGateConfig | None:
    """Parse opt-in ``acceleration_gate`` config; returns None when absent, False, or disabled."""
    if raw is None or raw is False:
        return None
    if isinstance(raw, AccelerationGateConfig):
        return raw if raw.enabled else None
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"acceleration_gate must be a mapping, False, or None, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw.keys()) - ALLOWED_ACCELERATION_GATE_KEYS)
    if unknown:
        raise ValueError(f"Unknown acceleration_gate field(s): {unknown}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"acceleration_gate.enabled must be a strict bool, got {enabled!r}")
    mode = raw.get("mode", "default")
    if not isinstance(mode, str) or mode not in _MODE_DEFAULTS:
        raise ValueError(
            f"acceleration_gate.mode must be one of {sorted(_MODE_DEFAULTS)}, got {mode!r}"
        )
    defaults = _MODE_DEFAULTS[mode]
    cfg = AccelerationGateConfig(
        enabled=enabled,
        mode=mode,
        tau=raw.get("tau", defaults["tau"]),
        power=raw.get("power", defaults["power"]),
        w_min=raw.get("w_min", defaults["w_min"]),
        window_back=raw.get("window_back", defaults["window_back"]),
        window_fwd=raw.get("window_fwd", defaults["window_fwd"]),
        joint_acc_scale=raw.get("joint_acc_scale", defaults["joint_acc_scale"]),
        root_acc_scale=raw.get("root_acc_scale", defaults["root_acc_scale"]),
        ctrl_dt=ctrl_dt,
        root_ang_vel_scale=raw.get("root_ang_vel_scale", defaults["root_ang_vel_scale"]),
        airborne_foot_z=raw.get("airborne_foot_z", defaults["airborne_foot_z"]),
        tilt_r22_max=raw.get("tilt_r22_max", defaults["tilt_r22_max"]),
        gate_upright_swing_foot=raw.get(
            "gate_upright_swing_foot", defaults["gate_upright_swing_foot"]
        ),
    )
    return cfg if cfg.enabled else None


def init_engine_acceleration_gate(
    env_cfg: Mapping[str, Any],
    model: Any,
    spec: Any,
    num_envs: int,
    device: torch.device,
) -> tuple[AccelerationGateConfig | None, RefAccLayout, torch.Tensor]:
    """Validate and initialize TrainingEngine acceleration-gate config, layout, and buffer."""
    actual_sim_dt = float(model.opt.timestep)
    actual_ctrl_dt = ENGINE_SUBSTEPS * actual_sim_dt
    cfg = parse_acceleration_gate_config(env_cfg.get("acceleration_gate"), ctrl_dt=actual_ctrl_dt)
    if cfg is not None:
        validate_engine_ctrl_dt(
            env_cfg.get("ctrl_dt", actual_ctrl_dt),
            env_cfg.get("sim_dt", actual_sim_dt),
            n_substeps=ENGINE_SUBSTEPS,
            expected_sim_dt=actual_sim_dt,
        )
    layout = resolve_ref_acc_layout(spec.ref_width, spec.dof, spec=spec)
    buf = torch.ones(num_envs, dtype=torch.float32, device=device)
    return cfg, layout, buf


def build_gated_reward_args(
    base_rew_args: list[Any],
    engine: Any,
    cfg: AccelerationGateConfig | None,
    layout: RefAccLayout,
) -> list[Any] | None:
    """Build single-launch input argument list for ``fast_env.fused_rewards_gated_kernel``."""
    if cfg is None or wp is None:
        return None
    return base_rew_args + [
        engine.spec.dof,
        engine.contacts.num_support,
        engine.upright_anchor_z,
        engine._head_off_vec,
        engine.fine_mode_id,
        engine.reg_scale,
        int(engine.use_terrain_ground_z),
        wp.from_torch(engine.ends),
        wp.from_torch(engine.clip),
        wp.from_torch(engine.acc_gate),
        layout.body_cols,
        layout.root_vel_offset,
        float(cfg.tau),
        float(cfg.power),
        float(cfg.w_min),
        int(cfg.window_back),
        int(cfg.window_fwd),
        float(cfg.inv_root_dv),
        float(cfg.inv_joint_ddq),
    ]


def compute_ref_acc_gate_torch(
    ref: torch.Tensor,
    ends: torch.Tensor,
    clip: torch.Tensor,
    frame: torch.Tensor,
    dof: int,
    cfg: AccelerationGateConfig,
    *,
    gather_fn=None,
    spec: Any | None = None,
    num_bodies: int | None = None,
    root_body_idx: int = 0,
) -> torch.Tensor:
    """Exact PyTorch reference-acceleration gate matching ``fused_rewards_gated_kernel``."""
    if ref.ndim != 2:
        raise ValueError(f"acceleration_gate expects 2D packed ref tensor, got shape {tuple(ref.shape)}")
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
        if gather_fn is not None:
            return gather_fn(idx)
        return ref.index_select(0, idx)

    log_inv_r_tau = math.log(cfg.inv_root_dv_over_tau)
    log_inv_j_tau = math.log(cfg.inv_joint_ddq_over_tau)
    rv_start = layout.root_vel_offset
    rv_end = rv_start + 3
    dq_start = layout.qd_offset
    dq_end = dq_start + dof
    peak_log_r = torch.full(
        (frame_l.shape[0],), ACC_GATE_LOG_EPS_ROOT, dtype=torch.float32, device=frame.device
    )

    for off in range(-cfg.window_back, cfg.window_fwd + 1):
        k = (frame_l + off).clamp(min=c_first, max=c_last)
        kn = (k + 1).clamp(max=c_last)
        row_k = _gather(k)
        row_kn = _gather(kn)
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
        ur_u = dv_r / s_r[:, None]
        uj_u = ddq / s_j[:, None]
        ur_u2 = (ur_u * ur_u).sum(dim=-1)
        uj_u2 = (uj_u * uj_u).mean(dim=-1)
        log_a_r = torch.where(
            raw_sr > 0.0,
            torch.log(s_r) + torch.log(pre_r) + log_inv_r_tau,
            torch.full_like(s_r, ACC_GATE_LOG_EPS_ROOT),
        )
        log_a_j = torch.where(
            raw_sj > 0.0,
            torch.log(s_j) + torch.log(pre_j) + log_inv_j_tau,
            torch.full_like(s_j, ACC_GATE_LOG_EPS_ROOT),
        )
        m_log = torch.maximum(log_a_r, log_a_j).clamp_min(ACC_GATE_LOG_EPS_ROOT)
        c_r = torch.where(raw_sr > 0.0, torch.exp(log_a_r - m_log), torch.zeros_like(m_log))
        c_j = torch.where(raw_sj > 0.0, torch.exp(log_a_j - m_log), torch.zeros_like(m_log))
        c_e = torch.exp(ACC_GATE_LOG_EPS_ROOT - m_log)
        sum_sq = c_r * c_r * ur_u2 + c_j * c_j * uj_u2 + c_e * c_e
        log_r_k = m_log + 0.5 * torch.log(sum_sq)
        log_r_k = torch.where(kn > k, log_r_k, torch.full_like(log_r_k, ACC_GATE_LOG_EPS_ROOT))
        peak_log_r = torch.maximum(peak_log_r, log_r_k)

    lp = cfg.power * peak_log_r
    inv_denom = torch.where(
        lp > 80.0,
        torch.zeros_like(lp),
        1.0 / (1.0 + torch.exp(lp.clamp_max(80.0))),
    )
    return cfg.w_min + (1.0 - cfg.w_min) * inv_denom


if wp is not None:
    wp.set_module_options({"max_unroll": 1, "enable_backward": False})
    _F = wp.array2d(dtype=wp.float32)
    _IntVector = wp.array(dtype=wp.int32)

    @wp.func
    def compute_ref_acc_gate_wp(
        ref: _F,
        ends: _IntVector,
        clip: _IntVector,
        f: int,
        i: int,
        body_cols: int,
        root_vel_col: int,
        dof: int,
        gate_tau: float,
        gate_power: float,
        gate_w_min: float,
        gate_win_back: int,
        gate_win_fwd: int,
        gate_inv_root_dv: float,
        gate_inv_joint_ddq: float,
        ref_base: int = 0,
    ) -> float:
        """Compute reference-acceleration gate inside Warp kernels (exact parity with Torch)."""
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
        dq_base = body_cols + dof
        for k in range(k_start, k_end + 1):
            kn = wp.min(c_last, k + 1)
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

                log_a_r = wp.where(
                    raw_sr > 0.0, wp.log(s_r) + wp.log(pre_r) + log_inv_r_tau, log_eps_root
                )
                log_a_j = wp.where(
                    raw_sj > 0.0, wp.log(s_j) + wp.log(pre_j) + log_inv_j_tau, log_eps_root
                )
                m_log = wp.max(log_eps_root, wp.max(log_a_r, log_a_j))
                c_r = wp.where(raw_sr > 0.0, wp.exp(log_a_r - m_log), 0.0)
                c_j = wp.where(raw_sj > 0.0, wp.exp(log_a_j - m_log), 0.0)
                c_e = wp.exp(log_eps_root - m_log)
                sum_sq = c_r * c_r * ur_u2 + c_j * c_j * uj_u2 + c_e * c_e
                log_r_k = m_log + 0.5 * wp.log(sum_sq)
                if log_r_k > peak_log_r:
                    peak_log_r = log_r_k
        lp = gate_power * peak_log_r
        inv_denom = wp.where(lp > 80.0, 0.0, 1.0 / (1.0 + wp.exp(wp.min(lp, 80.0))))
        return gate_w_min + (1.0 - gate_w_min) * inv_denom

    @wp.kernel
    def apply_ref_acc_gate_kernel(
        ref: _F,
        ends: _IntVector,
        clip: _IntVector,
        old_frame: _IntVector,
        score: _F,
        acc_weight: wp.array(dtype=float),
        channels: _F,
        acc_gate_out: wp.array(dtype=float),
        dof: int,
        reg_scale: float,
        gate_tau: float,
        gate_power: float,
        gate_w_min: float,
        gate_win_back: int,
        gate_win_fwd: int,
        gate_inv_root_dv: float,
        gate_inv_joint_ddq: float,
    ):
        """Standalone Warp test/utility kernel delegating to ``compute_ref_acc_gate_wp``."""
        i = wp.tid()
        body_cols = ref.shape[1] - 2 * dof
        if dof <= 0 or gate_tau <= 0.0 or body_cols < 13 or (body_cols % 13) != 0:
            acc_gate_out[i] = float(-1.0)
            return
        w_gate = compute_ref_acc_gate_wp(
            ref, ends, clip, old_frame[i], i,
            body_cols, 7, dof,
            gate_tau, gate_power, gate_w_min,
            gate_win_back, gate_win_fwd,
            gate_inv_root_dv, gate_inv_joint_ddq,
        )
        acc_gate_out[i] = w_gate
        channels[i, 3] = (
            channels[i, 3] + 0.02 * reg_scale * acc_weight[0] * (w_gate - 1.0) * score[i, 3]
        )

    def launch_ref_acc_gate_kernel(
        ref: torch.Tensor,
        ends: torch.Tensor,
        clip: torch.Tensor,
        old_frame: torch.Tensor,
        score: torch.Tensor,
        acc_weight: torch.Tensor,
        channels: torch.Tensor,
        acc_gate_out: torch.Tensor,
        dof: int,
        reg_scale: float,
        cfg: AccelerationGateConfig,
        *,
        device: str | None = None,
    ) -> None:
        """Validated Python launcher for standalone ``apply_ref_acc_gate_kernel``."""
        if ref.ndim != 2:
            raise ValueError(
                f"acceleration_gate expects 2D packed ref tensor, got shape {tuple(ref.shape)}"
            )
        resolve_ref_acc_layout(int(ref.shape[1]), dof)
        n = int(old_frame.shape[0])
        wp_dev = device if device is not None else ("cuda:0" if ref.is_cuda else "cpu")
        wp.launch(
            apply_ref_acc_gate_kernel,
            n,
            device=wp_dev,
            inputs=[
                wp.from_torch(ref),
                wp.from_torch(ends),
                wp.from_torch(clip),
                wp.from_torch(old_frame),
                wp.from_torch(score),
                wp.from_torch(acc_weight),
                wp.from_torch(channels),
                wp.from_torch(acc_gate_out),
                dof,
                float(reg_scale),
                float(cfg.tau),
                float(cfg.power),
                float(cfg.w_min),
                int(cfg.window_back),
                int(cfg.window_fwd),
                float(cfg.inv_root_dv),
                float(cfg.inv_joint_ddq),
            ],
        )
