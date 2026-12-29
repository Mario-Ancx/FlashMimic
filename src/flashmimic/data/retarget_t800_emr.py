"""EngineAI T800 25-DoF from-scratch SMPL-X retargeting via unmodified upstream EMR.

Works against unmodified upstream ``Beat-in-our-hearts/EMR`` (``>=0.2.7``, including
``v0.2.10+`` where ``LocomotionConfig.from_dict`` raises ``ValueError`` on non-zero
``frames[].local_offset``) without requiring any forks or patches to upstream EMR:

  1. **Cross-version ``local_offset`` compatibility**: Before delegating to upstream
     ``LocomotionConfig.from_dict``, strips and stashes validated 3-float
     ``frames[].local_offset`` vectors (passing temporary ``[0.0, 0.0, 0.0]`` and
     stripping custom ``self_collision.pair_margin_overrides``), parses cleanly with
     upstream ``from_dict``, and injects the validated ``local_offset`` tuples back onto
     ``FrameSpec`` via ``dataclasses.replace(...)`` with an anti-silent-drop check.
  2. **Glitch-proof 3D arm orientation**: ``bone_arm_rotations_glitch_free`` computes
     upper-arm & forearm directions directly from 3D joint positions, preserves the
     anatomical elbow hinge normal ``+up = unit(u x v)``, and parallel-transports the
     hinge axis across straight-arm segments to reject SMPL axial-spin glitches.
  3. **Packed JAX QP subclass**: ``T800LocomotionRetargeter`` extends upstream
     ``LocomotionRetargeter`` with exact ``local_offset`` kinematics & velocity Jacobian,
     decoupled upper-body arm-only Jacobian & shoulder-anchored 3D arm targets, 150-iter
     deep-crouch initialization + reversed-prefix / 4-substep recovery, arm-torso /
     arm-hip capsule safety margins, and ``self_collision.max_rows`` support.

All ``emr`` and ``jax`` imports remain strictly lazy so base ``flashmimic`` installs work
without installing EMR or JAX.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from flashmimic.config import default_configs_dir
from flashmimic.robots import T800

from .kinematics import (
    SMPL_PLACEHOLDER_SHAPES,
    compute_fk_motion_fields,
    load_kinematics_model,
)
from .motion_store import mmap as _build_mmap_cmd, sha, validate_manifest, write_json
from .robot_motions import robot_field_shapes_for_spec

T800_REQUIRED_LOCAL_OFFSET_LINKS: tuple[str, ...] = (
    "LINK_ELBOW_PITCH_L",
    "LINK_ELBOW_YAW_L",
    "LINK_ELBOW_PITCH_R",
    "LINK_ELBOW_YAW_R",
)

# Exact standard upstream EMR SelfCollisionSpec fields (Beat-in-our-hearts/EMR).
UPSTREAM_EMR_SELF_COLLISION_KEYS: frozenset[str] = frozenset(
    {
        "max_rows",
        "gain",
        "margin",
        "selection",
        "extra_pairs",
        "zero_pose_clearance",
        "penalty",
        "pairs_per_link",
        "multi_links",
        "capsules",
        "correction_steps",
        "correction_tol",
    }
)

_PATCH_ATTR = "_flashmimic_orig_from_dict"
_RETARGETER_CLS: type | None = None

# SMPL 22-joint kinematic tree parents & Y-up -> Z-up basis transform.
SMPL_22_PARENTS: tuple[int, ...] = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19
)
_Y_UP_TO_Z_UP = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)


def default_t800_emr_config_path() -> Path:
    """Return the bundled ``configs/retarget/smplx_to_t800_emr.json`` path."""
    path = default_configs_dir() / "retarget" / "smplx_to_t800_emr.json"
    if not path.is_file():
        raise FileNotFoundError(f"Bundled T800 EMR config not found: {path}")
    return path


def parse_local_offset(frame_dict: dict[str, Any]) -> tuple[float, float, float]:
    """Parse and strictly validate a frame's ``local_offset`` as 3 finite floats."""
    robot_name = frame_dict.get("robot", "<unknown>")
    if "local_offset" not in frame_dict or frame_dict["local_offset"] is None:
        return (0.0, 0.0, 0.0)
    raw = frame_dict["local_offset"]
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(
            f"frame {robot_name}: local_offset must be a list/tuple of 3 finite floats, got {raw!r}"
        )
    out: list[float] = []
    for idx, x in enumerate(raw):
        if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
            raise ValueError(
                f"frame {robot_name}: local_offset[{idx}] must be a real number (not bool), got {x!r}"
            )
        val = float(x)
        if not math.isfinite(val):
            raise ValueError(
                f"frame {robot_name}: local_offset[{idx}] must be finite (no NaN/Inf), got {x!r}"
            )
        out.append(val)
    return (out[0], out[1], out[2])


def extract_pair_margin_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Extract optional arm-torso / arm-hip self-collision pair margin overrides."""
    sc = data.get("self_collision", {}) if isinstance(data, dict) else {}
    if not isinstance(sc, dict):
        return {}
    raw = sc.get("pair_margin_overrides")
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"self_collision.pair_margin_overrides must be a dict, got {raw!r}")
    out: dict[str, Any] = {}
    for key in (
        "forearm_torso_margin",
        "elbow_torso_margin",
        "shoulder_torso_margin",
        "forearm_hip_margin",
        "elbow_hip_margin",
        "arm_arm_margin",
        "override_zero_pose_clearance",
    ):
        if key in raw and raw[key] is not None:
            if key == "override_zero_pose_clearance":
                out[key] = bool(raw[key])
            else:
                if isinstance(raw[key], bool) or not isinstance(raw[key], (int, float)):
                    raise ValueError(
                        f"self_collision.pair_margin_overrides.{key} must be a real number, got {raw[key]!r}"
                    )
                val = float(raw[key])
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"self_collision.pair_margin_overrides.{key} must be finite >= 0, got {raw[key]!r}"
                    )
                out[key] = val
    return out


def sanitize_config_dict_for_upstream_emr(
    data: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[float, float, float]], dict[str, Any]]:
    """Strip & stash non-zero ``local_offset`` and custom pair overrides before upstream parsing.

    Prevents ``EMR v0.2.10+`` ``LocomotionConfig.from_dict`` from raising ``ValueError`` on
    non-zero ``frames[].local_offset`` (or rejecting custom ``pair_margin_overrides``), while
    preserving the exact parsed 3-float tuples for post-parse injection via ``dataclasses.replace``.
    """
    raw_frames = data.get("frames")
    if not isinstance(raw_frames, (list, tuple)):
        raise ValueError(f"frames must be a list/tuple, got {type(raw_frames).__name__}")
    parsed_offsets = [parse_local_offset(fd) for fd in raw_frames]
    pair_overrides = extract_pair_margin_overrides(data)

    sanitized = copy.deepcopy(data)
    for fd in sanitized["frames"]:
        if isinstance(fd, dict) and "local_offset" in fd:
            fd["local_offset"] = [0.0, 0.0, 0.0]
    sc = sanitized.get("self_collision")
    if isinstance(sc, dict):
        sanitized["self_collision"] = {
            k: v for k, v in sc.items() if k in UPSTREAM_EMR_SELF_COLLISION_KEYS
        }
    return sanitized, parsed_offsets, pair_overrides


def patch_locomotion_config_from_dict(config_cls: Any | None = None) -> Any:
    """Idempotently wrap ``LocomotionConfig.from_dict`` for EMR 0.2.7–0.2.10+ compatibility.

    Works seamlessly against:
      - legacy ``EMR 0.2.7–0.2.9`` (where upstream silently ignores ``local_offset``), and
      - strict ``EMR 0.2.10+`` (where upstream raises ``ValueError`` on non-zero ``local_offset``).
    """
    if config_cls is None:
        from emr.tasks.locomotion.config import LocomotionConfig

        config_cls = LocomotionConfig

    if hasattr(config_cls, _PATCH_ATTR):
        return config_cls

    orig_from_dict = config_cls.from_dict.__func__

    def _patched_from_dict(cls: Any, data: dict[str, Any], path: str | None = None) -> Any:
        sanitized, parsed_offsets, _ = sanitize_config_dict_for_upstream_emr(data)
        cfg = orig_from_dict(cls, sanitized, path)
        if len(cfg.frames) != len(parsed_offsets):
            raise ValueError(
                f"frame count mismatch after from_dict: {len(cfg.frames)} vs {len(parsed_offsets)}"
            )
        new_frames = tuple(
            dataclasses.replace(fs, local_offset=off)
            for fs, off in zip(cfg.frames, parsed_offsets, strict=True)
        )
        cfg = dataclasses.replace(cfg, frames=new_frames)
        for fs, expected in zip(cfg.frames, parsed_offsets, strict=True):
            if tuple(fs.local_offset) != expected:
                raise RuntimeError(
                    f"Silent drop detected on frame {fs.robot}: got {fs.local_offset}, expected {expected}"
                )
        return cfg

    setattr(config_cls, _PATCH_ATTR, orig_from_dict)
    config_cls.from_dict = classmethod(_patched_from_dict)
    return config_cls


def load_t800_emr_config(
    config_path: str | Path | None = None,
    *,
    config_cls: Any | None = None,
    require_nonzero_links: tuple[str, ...] = T800_REQUIRED_LOCAL_OFFSET_LINKS,
) -> tuple[Any, dict[str, Any]]:
    """Load T800 EMR config preserving ``frames[].local_offset`` and returning ``(cfg, pair_overrides)``."""
    cfg_cls = patch_locomotion_config_from_dict(config_cls)
    p = Path(config_path).expanduser().resolve() if config_path is not None else default_t800_emr_config_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    cfg = cfg_cls.from_dict(data, path=str(p))
    by_robot = {f.robot: f for f in cfg.frames}
    for link in require_nonzero_links:
        if link not in by_robot:
            raise ValueError(f"{p}: missing required local_offset frame {link}")
        off = by_robot[link].local_offset
        if not any(abs(v) > 0.0 for v in off):
            raise ValueError(
                f"{p}: required frame {link} has zero local_offset {off} (silent drop or misconfigured)"
            )
    return cfg, extract_pair_margin_overrides(data)


# ---------------------------------------------------------------------------
# Pure-NumPy SO(3) utilities, glitch-proof arm frames & SMPL local sanitizer
# ---------------------------------------------------------------------------


def _unit_np(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norm, 1e-12)


def _orthonormal_frame(primary: np.ndarray, hint: np.ndarray) -> np.ndarray:
    """Build right-handed ``(..., 3, 3)`` basis with col0=unit(primary), col1=unit(hint_perp)."""
    x = _unit_np(primary)
    y = hint - np.sum(hint * x, axis=-1, keepdims=True) * x
    y = _unit_np(y)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def _parallel_transport(h_prev: np.ndarray, u_prev: np.ndarray, u_curr: np.ndarray) -> np.ndarray:
    """Transport a unit vector ``h_prev`` orthogonal to ``u_prev`` onto ``u_curr``'s normal plane."""
    cross = np.cross(u_prev, u_curr)
    sin_a = float(np.linalg.norm(cross))
    cos_a = float(np.clip(np.dot(u_prev, u_curr), -1.0, 1.0))
    if sin_a < 1e-8:
        h = h_prev - np.dot(h_prev, u_curr) * u_curr
    else:
        axis = cross / sin_a
        h = (
            h_prev * cos_a
            + np.cross(axis, h_prev) * sin_a
            + axis * np.dot(axis, h_prev) * (1.0 - cos_a)
        )
        h = h - np.dot(h, u_curr) * u_curr
    n = float(np.linalg.norm(h))
    return h / n if n > 1e-12 else h_prev


def _rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    """Pure-NumPy Rodrigues map ``(..., 3) -> (..., 3, 3)``."""
    v = np.asarray(rv, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)
    k = np.where(small, 0.0, v / safe_theta)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    K = np.stack(
        [
            np.stack([z, -kz, ky], axis=-1),
            np.stack([kz, z, -kx], axis=-1),
            np.stack([-ky, kx, z], axis=-1),
        ],
        axis=-2,
    )
    sin_t = np.sin(theta)[..., None]
    cos_t = np.cos(theta)[..., None]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    R = eye + sin_t * K + (1.0 - cos_t) * (K @ K)
    # First-order exact for small angles
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    V = np.stack(
        [
            np.stack([z, -vz, vy], axis=-1),
            np.stack([vz, z, -vx], axis=-1),
            np.stack([-vy, vx, z], axis=-1),
        ],
        axis=-2,
    )
    return np.where(small[..., None], eye + V, R)


def _matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Pure-NumPy SO(3) logarithm ``(3, 3) -> (3,)`` with exact Shepperd handling at ``theta = pi``."""
    m = np.asarray(R, dtype=np.float64)
    tr = float(np.clip(0.5 * (m[0, 0] + m[1, 1] + m[2, 2] - 1.0), -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-8:
        return 0.5 * np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    if math.pi - theta < 1e-4:
        # Use Shepperd largest-diagonal quaternion extraction so symmetric mixed-axis
        # 180-degree rotations (where R - R^T == 0) preserve exact relative component signs.
        q = _matrix_to_quat_wxyz(m)
        v = q[1:]
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-12:
            return np.zeros(3, dtype=np.float64)
        angle = 2.0 * math.atan2(v_norm, float(q[0]))
        return angle * (v / v_norm)
    w = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    return (theta / (2.0 * math.sin(theta))) * w


def _matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3, 3)`` rotation matrices to unit ``(..., 4)`` wxyz quaternions."""
    from flashmimic.tasks.analytical_terrain import rotmat_to_quat_wxyz_np

    arr = np.asarray(R, dtype=np.float64)
    flat = arr.reshape(-1, 3, 3)
    out = np.stack([rotmat_to_quat_wxyz_np(m) for m in flat], axis=0)
    return out.reshape(*arr.shape[:-2], 4)


def _mat_geodesic_deg(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    rel = np.einsum("...ji,...jk->...ik", r1, r2)
    tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    return np.degrees(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0)))


def _mat_angle_deg(r: np.ndarray) -> np.ndarray:
    tr = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    return np.degrees(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0)))


def _slerp_mat(r_a: np.ndarray, r_b: np.ndarray, alpha: float) -> np.ndarray:
    rel = r_a.T @ r_b
    rv = _matrix_to_rotvec(rel)
    return r_a @ _rotvec_to_matrix(float(alpha) * rv)


def _clamp_rot_angle(r: np.ndarray, max_deg: float) -> np.ndarray:
    rv = _matrix_to_rotvec(r)
    ang = float(np.linalg.norm(rv))
    max_rad = math.radians(max_deg)
    if ang <= max_rad or ang < 1e-12:
        return r
    return _rotvec_to_matrix(rv * (max_rad / ang))


def bone_arm_rotations_glitch_free(
    rotations: np.ndarray,
    positions: np.ndarray,
    chain: Sequence[int],
    forward: Sequence[float] = (0.0, 0.0, 1.0),
    blend_deg: float = 20.0,
    reference: Sequence[float] | None = None,
    *,
    torso_indices: tuple[int, int, int, int] = (0, 9, 16, 17),
) -> tuple[np.ndarray, np.ndarray]:
    """Glitch-proof upper-arm and forearm world rotations ``[T, 3, 3]``.

    Derives bone unit vectors directly from 3D joint positions, preserves the anatomical
    elbow hinge normal ``+up = unit(u x v)`` without sign flips, and parallel-transports
    the hinge across straight-arm segments to eliminate SMPL axial-spin glitches.
    """
    s, e, w = chain
    single = rotations.ndim == 3
    rot = rotations[None] if single else rotations
    pos = positions[None] if single else positions
    t_len = len(rot)

    rs = rot[:, s]
    fwd = np.asarray(forward, dtype=np.float64)
    u = _unit_np(pos[:, e] - pos[:, s])
    v = _unit_np(pos[:, w] - pos[:, e])

    d0 = _unit_np(np.median(np.einsum("tji,tj->ti", rs, pos[:, e] - pos[:, s]), axis=0))
    n0 = _unit_np(np.cross(d0, fwd))
    if reference is None:
        rest = _orthonormal_frame(d0, n0)
    else:
        ref = _unit_np(np.asarray(reference, dtype=np.float64))
        rest = _orthonormal_frame(ref, np.cross(ref, fwd))

    plane = np.cross(u, v)
    sin_bend = np.linalg.norm(plane, axis=-1)
    cos_bend = np.clip(np.sum(u * v, axis=-1), -1.0, 1.0)
    up = plane / np.maximum(sin_bend[:, None], 1e-12)

    # Geometric torso-anchored fallback hinge from 3D joint positions.
    i_pel, i_sp3, i_lsh, i_rsh = torso_indices
    z_torso = _unit_np(pos[:, i_sp3] - pos[:, i_pel])
    x_left = _unit_np(pos[:, i_lsh] - pos[:, i_rsh])
    fwd_torso = _unit_np(np.cross(x_left, z_torso))
    own_torso = np.cross(u, fwd_torso)
    own_torso = own_torso - np.sum(own_torso * u, axis=-1, keepdims=True) * u
    ot_norm = np.linalg.norm(own_torso, axis=-1, keepdims=True)
    fallback_axis = np.cross(u, z_torso)
    fallback_axis = _unit_np(fallback_axis - np.sum(fallback_axis * u, axis=-1, keepdims=True) * u)
    own_torso = np.where(ot_norm > 0.15, own_torso / np.maximum(ot_norm, 1e-12), fallback_axis)

    own_raw = np.einsum("tij,j->ti", rs, n0)
    own_raw = _unit_np(own_raw - np.sum(own_raw * u, axis=-1, keepdims=True) * u)

    anchor_mask = (sin_bend >= 0.2588) & (cos_bend > -0.98)
    anchors = np.flatnonzero(anchor_mask)

    if len(anchors) == 0:
        own_clean = own_raw.copy()
        for t in range(t_len):
            if float(np.dot(own_clean[t], own_torso[t])) < -0.2:
                own_clean[t] = own_torso[t]
            if t > 0 and float(np.dot(own_clean[t], own_clean[t - 1])) < 0.7:
                own_clean[t] = _parallel_transport(own_clean[t - 1], u[t - 1], u[t])
    else:
        h_fwd = np.zeros((t_len, 3), dtype=np.float64)
        d_fwd = np.full(t_len, 1e9, dtype=np.float64)
        cur = None
        dist = 1e9
        for t in range(t_len):
            if anchor_mask[t]:
                cur = up[t]
                dist = 0.0
            elif cur is not None:
                cur = _parallel_transport(cur, u[t - 1], u[t])
                dist += 1.0
            if cur is not None:
                h_fwd[t] = cur
                d_fwd[t] = dist

        h_bwd = np.zeros((t_len, 3), dtype=np.float64)
        d_bwd = np.full(t_len, 1e9, dtype=np.float64)
        cur = None
        dist = 1e9
        for t in range(t_len - 1, -1, -1):
            if anchor_mask[t]:
                cur = up[t]
                dist = 0.0
            elif cur is not None:
                cur = _parallel_transport(cur, u[t + 1], u[t])
                dist += 1.0
            if cur is not None:
                h_bwd[t] = cur
                d_bwd[t] = dist

        w_f = np.where(d_fwd < 1e8, 1.0 / (d_fwd + 1.0), 0.0)
        w_b = np.where(d_bwd < 1e8, 1.0 / (d_bwd + 1.0), 0.0)
        agree = np.sum(h_fwd * h_bwd, axis=-1)
        h_bwd_aligned = np.where((agree < -0.5)[:, None], h_fwd, h_bwd)
        own_transport = _unit_np(w_f[:, None] * h_fwd + w_b[:, None] * h_bwd_aligned)

        dot_rt = np.sum(own_raw * own_transport, axis=-1, keepdims=True)
        raw_trust = np.clip((dot_rt - 0.35) / 0.35, 0.0, 1.0)
        own_clean = np.where(
            anchor_mask[:, None],
            up,
            _unit_np(raw_trust * own_raw + (1.0 - raw_trust) * own_transport),
        )

    k = float(np.sin(np.radians(blend_deg)))
    w_straight = k * np.clip(1.0 - sin_bend[:, None] / max(k, 1e-6), 0.0, 1.0) ** 2
    hinge = plane + w_straight * own_clean
    h_norm = np.linalg.norm(hinge, axis=-1, keepdims=True)
    hinge = np.where(h_norm > 1e-6, hinge, own_clean)

    ru = _orthonormal_frame(u, hinge) @ rest.T
    rf = _orthonormal_frame(v, hinge) @ rest.T
    return (ru[0], rf[0]) if single else (ru, rf)


def sanitize_smpl_local_rotations(
    local: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Surgically despike 1–2 frame SMPL local impulses and anatomical spine glitches."""
    n = len(local)
    out = np.asarray(local, dtype=np.float64).copy()
    repaired_frames = np.zeros(n, dtype=bool)
    impulse_count = 0
    spine_count = 0
    if n < 3:
        return out, repaired_frames, {"impulse_repairs": 0, "spine_repairs": 0}

    for j in range(1, 22):
        rj = out[:, j]
        d1 = _mat_geodesic_deg(rj[:-1], rj[1:])
        if float(d1.max()) < 45.0:
            continue
        t = 1
        while t < n - 1:
            if d1[t - 1] > 45.0 and d1[t] > 45.0:
                if float(_mat_geodesic_deg(rj[t - 1], rj[t + 1])) < 35.0:
                    out[t, j] = _slerp_mat(out[t - 1, j], out[t + 1, j], 0.5)
                    repaired_frames[t] = True
                    impulse_count += 1
                    t += 2
                    continue
            if t < n - 2 and d1[t - 1] > 45.0 and d1[t + 1] > 45.0:
                if float(_mat_geodesic_deg(rj[t - 1], rj[t + 2])) < 45.0:
                    out[t, j] = _slerp_mat(out[t - 1, j], out[t + 2, j], 1.0 / 3.0)
                    out[t + 1, j] = _slerp_mat(out[t - 1, j], out[t + 2, j], 2.0 / 3.0)
                    repaired_frames[t] = True
                    repaired_frames[t + 1] = True
                    impulse_count += 2
                    t += 3
                    continue
            t += 1

    for j, max_ang_deg, max_jump_deg in ((3, 60.0, 30.0), (6, 65.0, 35.0), (9, 65.0, 35.0)):
        rj = out[:, j]
        ang = _mat_angle_deg(rj)
        d1 = _mat_geodesic_deg(rj[:-1], rj[1:])
        if float(ang.max()) <= max_ang_deg and float(d1.max()) <= max_jump_deg:
            continue
        bad = ang > max_ang_deg
        for idx in np.flatnonzero(d1 > max_jump_deg):
            if ang[idx + 1] > ang[idx]:
                bad[idx + 1] = True
            else:
                bad[idx] = True
        if not np.any(bad):
            continue
        good = np.flatnonzero(~bad)
        if len(good) == 0:
            for t in range(n):
                out[t, j] = _clamp_rot_angle(out[t, j], max_ang_deg * 0.8)
            spine_count += n
        else:
            for t in np.flatnonzero(bad):
                pos_g = int(np.searchsorted(good, t))
                if pos_g == 0:
                    out[t, j] = out[good[0], j]
                elif pos_g >= len(good):
                    out[t, j] = out[good[-1], j]
                else:
                    g0, g1 = int(good[pos_g - 1]), int(good[pos_g])
                    alpha = (t - g0) / float(g1 - g0)
                    out[t, j] = _slerp_mat(out[g0, j], out[g1, j], alpha)
                spine_count += 1

    return out, repaired_frames, {"impulse_repairs": impulse_count, "spine_repairs": spine_count}


def _classify_t800_link(link_name: str) -> str:
    if "ELBOW_YAW" in link_name or "WRIST" in link_name:
        return "forearm"
    if "ELBOW_PITCH" in link_name:
        return "elbow"
    if "SHOULDER" in link_name:
        return "shoulder"
    if "BASE" in link_name or "WAIST" in link_name or "HEAD" in link_name:
        return "torso"
    if "HIP" in link_name:
        return "hip"
    return "other"


def _apply_pair_margin_overrides(
    caps: Any,
    model: Any,
    capsule_source: str,
    overrides: dict[str, Any],
) -> tuple[Any, dict[str, int]]:
    """Return a new ``CapsuleSelfCollision`` with targeted arm-torso / arm-hip margins."""
    if not overrides:
        return caps, {}

    import yaml
    from emr.robots.humanoid import resolve_sphere_source
    from emr.tasks.locomotion.constraints import CapsuleSelfCollision

    cap_data = yaml.safe_load(resolve_sphere_source(capsule_source).read_text(encoding="utf-8"))
    j2l = {model.link_joint_index(lname): lname for lname in cap_data["capsules"]}

    if isinstance(caps.margin, np.ndarray):
        new_margin = caps.margin.astype(np.float64, copy=True)
    else:
        new_margin = np.full(len(caps.pairs), float(caps.margin), dtype=np.float64)

    tfs0 = np.asarray(model.zero_pose_transforms(), dtype=np.float64)
    h0_old, _, _ = caps.distances(tfs0)
    d0_raw = np.asarray(h0_old, dtype=np.float64) + new_margin

    override_zpc = bool(overrides.get("override_zero_pose_clearance", True))
    stats: dict[str, int] = {}

    for idx, (ca, cb) in enumerate(caps.pairs):
        la = j2l.get(int(caps.joint_idx[ca]), "")
        lb = j2l.get(int(caps.joint_idx[cb]), "")
        ga, gb = _classify_t800_link(la), _classify_t800_link(lb)
        pair_types = frozenset((ga, gb))

        target: float | None = None
        tag: str | None = None
        if pair_types == frozenset(("forearm", "torso")) and "forearm_torso_margin" in overrides:
            target, tag = overrides["forearm_torso_margin"], "forearm_torso"
        elif pair_types == frozenset(("elbow", "torso")) and "elbow_torso_margin" in overrides:
            target, tag = overrides["elbow_torso_margin"], "elbow_torso"
        elif pair_types == frozenset(("shoulder", "torso")) and "shoulder_torso_margin" in overrides:
            target, tag = overrides["shoulder_torso_margin"], "shoulder_torso"
        elif pair_types == frozenset(("forearm", "hip")) and "forearm_hip_margin" in overrides:
            target, tag = overrides["forearm_hip_margin"], "forearm_hip"
        elif pair_types == frozenset(("elbow", "hip")) and "elbow_hip_margin" in overrides:
            target, tag = overrides["elbow_hip_margin"], "elbow_hip"
        elif ga in ("forearm", "elbow") and gb in ("forearm", "elbow") and "arm_arm_margin" in overrides:
            target, tag = overrides["arm_arm_margin"], "arm_arm"

        if target is not None and tag is not None:
            if not override_zpc or tag == "shoulder_torso":
                target = min(target, float(d0_raw[idx]))
            if target > new_margin[idx]:
                new_margin[idx] = target
                stats[tag] = stats.get(tag, 0) + 1

    new_caps = CapsuleSelfCollision(
        caps.robot,
        caps.joint_idx,
        caps.p0,
        caps.p1,
        caps.radius,
        caps.pairs,
        max_rows=caps.max_rows,
        gain=caps.gain,
        penalty=caps.penalty,
        margin=new_margin,
    )
    return new_caps, stats


def _build_t800_retargeter_class() -> type:
    """Lazily define ``T800LocomotionRetargeter`` subclassing upstream ``LocomotionRetargeter``."""
    try:
        from emr.human.body import HumanMotion
        from emr.tasks.locomotion.engine import LocomotionRetargeter
    except ImportError as exc:
        raise ImportError(
            "Upstream Beat-in-our-hearts/EMR (>=0.2.7) and JAX are required for T800 retargeting. "
            "Install upstream EMR into an optional retargeting environment first."
        ) from exc

    patch_locomotion_config_from_dict()

    class T800LocomotionRetargeter(LocomotionRetargeter):
        """EngineAI T800 25-DoF EMR retargeter compatible with unmodified upstream EMR >=0.2.7."""

        MAX_INIT_ITERS = 150

        def __init__(
            self,
            robot_or_model: Any,
            config: Any = None,
            *,
            human_model: str | None = None,
            self_collision: bool = True,
            floor: bool = True,
            pair_margin_overrides: dict[str, Any] | None = None,
            require_nonzero_links: tuple[str, ...] = T800_REQUIRED_LOCAL_OFFSET_LINKS,
        ) -> None:
            patch_locomotion_config_from_dict()
            if config is None or isinstance(config, (str, Path)):
                cfg_obj, file_overrides = load_t800_emr_config(
                    config, require_nonzero_links=require_nonzero_links
                )
            else:
                cfg_obj = config
                file_overrides = {}
                if getattr(cfg_obj, "path", None):
                    p = Path(cfg_obj.path)
                    if p.is_file():
                        file_overrides = extract_pair_margin_overrides(
                            json.loads(p.read_text(encoding="utf-8"))
                        )
                by_robot = {f.robot: f for f in cfg_obj.frames}
                for link in require_nonzero_links:
                    if link not in by_robot or not any(abs(v) > 0.0 for v in by_robot[link].local_offset):
                        raise ValueError(
                            f"T800LocomotionRetargeter requires non-zero local_offset on {link}"
                        )

            self._pair_margin_overrides: dict[str, Any] = (
                dict(pair_margin_overrides) if pair_margin_overrides is not None else dict(file_overrides)
            )
            self._margin_override_counts: dict[str, int] = {}

            super().__init__(
                robot_or_model,
                cfg_obj,
                human_model=human_model,
                self_collision=self_collision,
                floor=floor,
            )

        def capsule_self_collision(self) -> Any:
            caps = super().capsule_self_collision()
            if self._pair_margin_overrides and self.config.self_collision.capsules:
                caps, stats = _apply_pair_margin_overrides(
                    caps,
                    self.model,
                    self.config.self_collision.capsules,
                    self._pair_margin_overrides,
                )
                self._margin_override_counts = stats
            return caps

        def with_arm_frames(self, motion: HumanMotion, poses: np.ndarray) -> np.ndarray:
            af = self.config.arm_frames
            rc = self.config.rest_calibration
            out = np.array(poses, dtype=np.float64, copy=True)
            for chain in af.chains:
                upper, fore = bone_arm_rotations_glitch_free(
                    motion.rotations,
                    motion.positions,
                    motion.indices(chain),
                    af.forward,
                    af.blend_deg,
                    reference=rc.bones[chain[0]][1] if rc.enabled and chain[0] in rc.bones else None,
                )
                for name, rot in ((chain[0], upper), (chain[1], fore)):
                    for k, rj in enumerate(self.pose_rot_joints):
                        if rj == name:
                            out[:, k, 3:] = _matrix_to_quat_wxyz(rot)
            return out

        def _get_packed_runner(
            self, fps: float, sample_clip: dict[str, np.ndarray]
        ) -> tuple[dict[str, Any], float]:
            """Packed JAX QP tape runner with ``local_offset``, arm decoupling, 150-iter init & ``max_rows``."""
            import jax
            import jax.numpy as jnp
            import elastiqp.jax as eqp
            from frax.utils.rotation_utils import orientation_error_quat
            from emr.solvers.jax_setup import trim_heap as _trim_heap
            from emr.tasks.locomotion.constraints import (
                build_sole_floor_specs,
                k_smallest_1d,
                lag_keep_frames,
                lag_targets,
                sca_activity_xp,
                sole_floor_rows,
                vcap_step_xp,
            )

            keys = tuple(sorted(sample_clip.keys()))
            cache_key = (float(fps), keys)
            if (hit := self._packed_compiled.lookup(cache_key)) is not None:
                return hit, 0.0
            self._packed_compiled.make_room()

            cfg = self.config
            robot = self.model.robot
            so = self.config.solver
            nv = robot.nv
            nq = robot.nq
            n_fr = len(cfg.frames)
            steps = int(so.steps_per_frame)
            n_act = robot.nv - robot.nv_floating
            dt = 1.0 / float(fps)
            dt_init = 1.0 / float(cfg.gain)
            gain = float(cfg.gain)
            jl_gain = float(cfg.joint_limit_gain)
            fl_gain = float(cfg.floor.gain)
            fl_margin = float(cfg.floor.margin)
            root_sm_w = float(so.root_smooth_weight)
            solver_tol = float(so.solver_tol)
            v_max_step = self.v_max
            v_max_init = self.v_max * steps
            q_min = self.q_min
            q_max = self.q_max
            frame_joints = self._frame_joints
            frame_local_offsets = np.array([f.local_offset for f in cfg.frames], dtype=np.float64)
            if not np.all(np.isfinite(frame_local_offsets)):
                raise ValueError("Non-finite frame local_offset encountered before packed compilation")
            has_local_offsets = bool(np.any(frame_local_offsets != 0.0))

            # Decoupled upper-body arm-only Jacobian mask & shoulder-anchored 3D arm targets.
            frame_names = [f.robot for f in cfg.frames]
            jnames_all = list(robot.joint_names)
            l_arm_cols = [
                jnames_all.index(n)
                for n in (
                    "J13_SHOULDER_PITCH_L",
                    "J14_SHOULDER_ROLL_L",
                    "J15_SHOULDER_YAW_L",
                    "J16_ELBOW_PITCH_L",
                    "J17_ELBOW_YAW_L",
                )
            ]
            r_arm_cols = [
                jnames_all.index(n)
                for n in (
                    "J18_SHOULDER_PITCH_R",
                    "J19_SHOULDER_ROLL_R",
                    "J20_SHOULDER_YAW_R",
                    "J21_ELBOW_PITCH_R",
                    "J22_ELBOW_YAW_R",
                )
            ]
            jac_mask_np = np.ones((6 * n_fr, nv), dtype=np.float64)
            for fi, rname in enumerate(frame_names):
                if rname.endswith("_L") and ("SHOULDER" in rname or "ELBOW" in rname):
                    jac_mask_np[6 * fi : 6 * (fi + 1), :] = 0.0
                    jac_mask_np[6 * fi : 6 * (fi + 1), l_arm_cols] = 1.0
                elif rname.endswith("_R") and ("SHOULDER" in rname or "ELBOW" in rname):
                    jac_mask_np[6 * fi : 6 * (fi + 1), :] = 0.0
                    jac_mask_np[6 * fi : 6 * (fi + 1), r_arm_cols] = 1.0
            jac_mask_j = jnp.asarray(jac_mask_np)

            tfs0 = self.model.zero_pose_transforms()
            arm_anchor_specs = []
            for sh_link, el_link, wr_link, sh_off, el_off, wr_off in (
                (
                    "LINK_SHOULDER_YAW_L",
                    "LINK_ELBOW_PITCH_L",
                    "LINK_ELBOW_YAW_L",
                    np.array([0.0, -0.007404, 0.103288]),
                    np.array([0.0, -0.002777, -0.000199]),
                    np.array([0.029436, 0.009493, -0.132437]),
                ),
                (
                    "LINK_SHOULDER_YAW_R",
                    "LINK_ELBOW_PITCH_R",
                    "LINK_ELBOW_YAW_R",
                    np.array([0.0, 0.007404, 0.103288]),
                    np.array([0.0, 0.002777, -0.000199]),
                    np.array([0.029436, -0.009493, -0.132437]),
                ),
            ):
                if sh_link in frame_names and el_link in frame_names and wr_link in frame_names:
                    i_sh = frame_names.index(sh_link)
                    i_el = frame_names.index(el_link)
                    i_wr = frame_names.index(wr_link)
                    j_sh = int(frame_joints[i_sh])
                    j_el = int(frame_joints[i_el])
                    j_wr = int(frame_joints[i_wr])
                    ps0 = tfs0[j_sh, :3, 3] + tfs0[j_sh, :3, :3] @ sh_off
                    pe0 = tfs0[j_el, :3, 3] + tfs0[j_el, :3, :3] @ el_off
                    pw0 = tfs0[j_wr, :3, 3] + tfs0[j_wr, :3, :3] @ wr_off
                    arm_anchor_specs.append(
                        (
                            i_sh,
                            i_el,
                            i_wr,
                            j_sh,
                            jnp.asarray(sh_off),
                            float(np.linalg.norm(pe0 - ps0)),
                            float(np.linalg.norm(pw0 - pe0)),
                        )
                    )

            reg_diag = self._reg_diag
            lag_keep = float(so.lag_keep)
            lag_feet = self._lag_feet
            wf_np = np.concatenate(
                [np.repeat(self._w_pos[:, None], 3, 1), np.repeat(self._w_rot[:, None], 3, 1)],
                axis=1,
            ).reshape(-1)
            eye_act = np.hstack([np.zeros((n_act, robot.nv_floating)), np.eye(n_act)])
            G_box = np.vstack([eye_act, -eye_act])
            foot_specs = (
                build_sole_floor_specs(self.model, self._link_points_dict)
                if (self.floor and self._link_points_dict)
                else []
            )
            n_foot_rows = sum(len(ext) + kr for _, ext, _, kr in foot_specs)
            bcon = self._body_floor_con if self.floor else None
            sc_con = self.sc_caps if self.self_collision else None
            k_body = min(12, len(bcon.joint_idx)) if bcon is not None else 0
            # Honor configured self_collision.max_rows instead of hard-truncating at 16.
            sc_max_rows = (
                getattr(sc_con, "max_rows", None)
                or getattr(cfg.self_collision, "max_rows", None)
                or 16
            )
            k_sc = min(int(sc_max_rows), len(sc_con.pairs)) if sc_con is not None else 0
            noslip = self._noslip_task
            sca_spec = self._sca_spec
            vcap_spec = self._vcap_spec
            n_ineq = 2 * n_act + n_foot_rows + k_body + k_sc
            diag_idx = np.arange(nv)
            pen_arr = np.concatenate(
                [np.full(2 * n_act + n_foot_rows + k_body, 1e6)]
                + ([np.full(k_sc, float(sc_con.penalty))] if k_sc else [])
            )
            lo_j = jnp.asarray(frame_local_offsets)

            def _frame_tfs_with_offset(tfs_all: jax.Array) -> tuple[jax.Array, jax.Array]:
                tfs_f = tfs_all[frame_joints]
                if not has_local_offsets:
                    return tfs_f, jnp.zeros((n_fr, 3), dtype=tfs_f.dtype)
                r_w = jnp.einsum("nij,nj->ni", tfs_f[:, :3, :3], lo_j)
                tfs_off = tfs_f.at[:, :3, 3].add(r_w)
                return tfs_off, r_w

            def lean_step(
                q_cur: jax.Array,
                ws_x: jax.Array,
                ws_z: jax.Array,
                ref: dict[str, jax.Array],
                v_max_lim: np.ndarray,
                step_dt: float,
                add_root_sm: bool,
                v_ref_root: jax.Array,
                lam_base: jax.Array,
                v_ref_local: jax.Array,
                act_prev: jax.Array | None,
                track: bool = True,
                pre: tuple[jax.Array, ...] | None = None,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                tfs = robot.joint_to_world_transforms(q_cur) if pre is None else pre[0]
                jv, jw = robot._joint_jacobians(tfs)
                q_act = q_cur[robot.nq_floating :]
                vmax_j = jnp.asarray(v_max_lim)
                G_list = [jnp.asarray(G_box)]
                h_list = [
                    jnp.concatenate(
                        [
                            jnp.minimum(vmax_j, jl_gain * (jnp.asarray(q_max) - q_act)),
                            -jnp.maximum(-vmax_j, jl_gain * (jnp.asarray(q_min) - q_act)),
                        ]
                    )
                ]
                if foot_specs:
                    gf, hf, _ = sole_floor_rows(tfs, jv, jw, foot_specs, fl_gain, fl_margin)
                    G_list.extend(gf)
                    h_list.extend(hf)
                if k_body > 0 and bcon is not None:
                    gb, hb = bcon.active_rows(tfs, jv, jw, k_body, fl_gain)
                    G_list.append(gb)
                    h_list.append(hb)
                act_out = jnp.zeros(nv, dtype=q_cur.dtype) if act_prev is None else act_prev
                lam_local = lam_base
                if k_sc > 0 and sc_con is not None:
                    h_sc_all, pa_all, pb_all = sc_con.distances(tfs) if pre is None else pre[1:]
                    if act_prev is not None and sca_spec is not None:
                        act_out = sca_activity_xp(h_sc_all, act_prev, sca_spec)
                        lam_local = lam_base + sca_spec["weight"] * act_out
                    h_sck, isc_k = k_smallest_1d(h_sc_all, k_sc)
                    g_sc, h_sc = sc_con._rows_for(
                        tfs, jv, jw, isc_k, h_sck, pa_all, pb_all, float(sc_con.gain)
                    )
                    G_list.append(g_sc)
                    h_list.append(h_sc)
                elif act_prev is not None and sca_spec is not None:
                    lam_local = lam_base + sca_spec["weight"] * act_prev

                tfs_f, r_w = _frame_tfs_with_offset(tfs)
                target_pos = ref["frame_pos"]
                for i_sh, i_el, i_wr, j_sh, sh_off_j, l_up, l_fo in arm_anchor_specs:
                    p_sh_rob = tfs[j_sh, :3, 3] + tfs[j_sh, :3, :3] @ sh_off_j
                    u_h = target_pos[i_el] - target_pos[i_sh]
                    u_h = u_h / jnp.maximum(jnp.linalg.norm(u_h), 1e-8)
                    v_h = target_pos[i_wr] - target_pos[i_el]
                    v_h = v_h / jnp.maximum(jnp.linalg.norm(v_h), 1e-8)
                    p_el_t = p_sh_rob + l_up * u_h
                    p_wr_t = p_el_t + l_fo * v_h
                    target_pos = target_pos.at[i_el].set(p_el_t).at[i_wr].set(p_wr_t)

                wf = jnp.asarray(wf_np) if "lag_w" not in ref else jnp.asarray(wf_np) * ref["lag_w"]
                v_des_f = jnp.concatenate(
                    [
                        -gain * (tfs_f[:, :3, 3] - target_pos),
                        -gain * jax.vmap(orientation_error_quat)(tfs_f[:, :3, :3], ref["frame_rmat"]),
                    ],
                    axis=1,
                ).reshape(-1)
                jv_f = jv[frame_joints]
                jw_f = jw[frame_joints]
                if has_local_offsets:
                    jv_f = jv_f + jnp.cross(jw_f, r_w[:, :, None], axis=1)
                wj = (
                    wf[:, None] * jnp.concatenate([jv_f, jw_f], axis=1).reshape(6 * n_fr, nv)
                ) * jac_mask_j
                d_add = jnp.asarray(reg_diag) + lam_local
                c = (-(wj.T @ (wf * v_des_f)) if track else 0.0) - lam_local * v_ref_local
                if add_root_sm and root_sm_w > 0.0:
                    d_add, c = d_add.at[:3].add(root_sm_w), c.at[:3].add(-root_sm_w * v_ref_root)
                P = (wj.T @ wj).at[diag_idx, diag_idx].add(d_add)
                if noslip is not None:
                    P, c = noslip.add_to_qp(
                        P,
                        c,
                        ref["contact"]
                        if "contact" in ref
                        else jnp.zeros(noslip.num_feet, dtype=q_cur.dtype),
                        tfs,
                        jv,
                        jw,
                    )
                res = eqp.solve(
                    P,
                    c,
                    jnp.concatenate(G_list, axis=0),
                    jnp.concatenate(h_list, axis=0),
                    penalty=jnp.asarray(pen_arr),
                    eps_abs=solver_tol,
                    warm_start=(ws_x, jnp.zeros(0, dtype=q_cur.dtype), ws_z),
                    target_kappa=0.0,
                    ruiz=False,
                )
                return robot.integrate(q_cur, res.x, step_dt), res.x, res.z, act_out

            corr = self._sc_correction
            z3c, znvc = np.zeros(3), np.zeros(nv)

            def sc_pre(q: jax.Array) -> tuple[jax.Array, ...]:
                tfs = robot.joint_to_world_transforms(q)
                return (tfs, *sc_con.distances(tfs))

            def sc_correct(
                q: jax.Array,
                pre: tuple[jax.Array, ...],
                ws_x: jax.Array,
                ws_z: jax.Array,
                ref: dict[str, jax.Array],
            ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
                def fix(qp: tuple[jax.Array, tuple[jax.Array, ...]]) -> tuple[jax.Array, tuple[jax.Array, ...]]:
                    qn = lean_step(
                        qp[0], ws_x, ws_z, ref, v_max_step, corr["dt"], False, z3c, znvc, znvc, None, False, qp[1]
                    )[0]
                    return qn, sc_pre(qn)

                for _ in range(corr["steps"]):
                    q, pre = jax.lax.cond(pre[1].min() < -corr["tol"], fix, lambda qp: qp, (q, pre))
                return q, pre

            def carry0(
                q0: jax.Array,
                wx0: jax.Array,
                wz0: jax.Array,
                tgt: tuple[jax.Array, jax.Array] | None = None,
            ) -> tuple[Any, ...]:
                z_vp = jnp.zeros((steps, nv), dtype=q0.dtype)
                z_act = jnp.zeros(nv, dtype=q0.dtype)
                out = (q0, wx0, wz0, z_vp, z_act, z_act) + ((sc_pre(q0),) if corr is not None else ())
                if lag_keep > 0.0:
                    if tgt is None:
                        tgt = (
                            jnp.zeros((n_fr, 3), dtype=q0.dtype),
                            jnp.broadcast_to(jnp.eye(3, dtype=q0.dtype), (n_fr, 3, 3)),
                        )
                    out = (*out, tgt)
                return out

            max_init_iters = min(int(so.converge_max_iters), int(self.MAX_INIT_ITERS))
            init_tol = float(so.converge_tol)

            def init_fn(batch_firsts: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
                refs = jax.vmap(self.preprocess)(batch_firsts)
                q0 = jax.vmap(self._initial_q)(batch_firsts)
                bsz = q0.shape[0]
                z3 = jnp.zeros(3)
                znv = jnp.zeros(nv)

                def body(carry: Any) -> Any:
                    qc, wxc, wzc, done, it = carry
                    qn, vx, vz, _ = jax.vmap(
                        lambda q, x, z, r: lean_step(q, x, z, r, v_max_init, dt_init, False, z3, znv, znv, None)
                    )(qc, wxc, wzc, refs)
                    return (
                        jnp.where(done[:, None], qc, qn),
                        jnp.where(done[:, None], wxc, vx),
                        jnp.where(done[:, None], wzc, vz),
                        done | (jnp.max(jnp.abs(vx), axis=-1) <= init_tol),
                        it + 1,
                    )

                return jax.lax.while_loop(
                    lambda c: (~jnp.all(c[3])) & (c[4] < max_init_iters),
                    body,
                    (q0, jnp.zeros((bsz, nv)), jnp.zeros((bsz, n_ineq)), jnp.zeros(bsz, dtype=bool), jnp.int32(0)),
                )[:3]

            def scan_fn(
                init_carry: Any,
                block_frames: dict[str, jax.Array],
                is_start: jax.Array,
                init_q: jax.Array,
                init_wx: jax.Array,
                init_wz: jax.Array,
            ) -> tuple[Any, jax.Array]:
                def step_fn(carry: Any, xs: Any) -> tuple[Any, jax.Array]:
                    q_c, wx_c, wz_c, v_prev, act_c, vact_c = carry[:6]
                    pre_c = carry[6] if corr is not None else None
                    fr, start_flag, q0_i, wx0_i, wz0_i = xs

                    def on_cont(_: None) -> tuple[Any, jax.Array]:
                        ref = self.preprocess(fr)
                        ref_track = ref
                        if lag_keep > 0.0:
                            tfs_s = pre_c[0] if pre_c is not None else robot.joint_to_world_transforms(q_c)
                            tfs_f_s, _ = _frame_tfs_with_offset(tfs_s)
                            keep = lag_keep_frames(lag_keep, lag_feet, ref.get("contact"))
                            lp, lr = lag_targets(
                                tfs_f_s, *carry[-1], ref["frame_pos"], ref["frame_rmat"], keep
                            )
                            ref_track = {
                                **ref,
                                "frame_pos": lp,
                                "frame_rmat": lr,
                                "lag_w": jnp.repeat(1.0 / jnp.sqrt(1.0 - keep), 6),
                            }
                        vact, lam_cap = (
                            vcap_step_xp(v_prev, vact_c, vcap_spec, robot.nv_floating)
                            if vcap_spec is not None
                            else (vact_c, jnp.zeros(nv, dtype=q_c.dtype))
                        )
                        qc, wxc, wzc, act = q_c, wx_c, wz_c, act_c
                        vs = []
                        r_vel = ref["root_vel"] if "root_vel" in ref else jnp.zeros(3, dtype=q_c.dtype)
                        for k in range(steps):
                            lam_k = (
                                lam_cap
                                if k == 0
                                else lam_cap + (sca_spec["weight"] * act if sca_spec is not None else 0.0)
                            )
                            qc, wxc, wzc, act_k = lean_step(
                                qc,
                                wxc,
                                wzc,
                                ref_track,
                                v_max_step,
                                dt,
                                root_sm_w > 0.0,
                                r_vel if k == 0 else jnp.zeros(3, dtype=q_c.dtype),
                                lam_k,
                                v_prev[k],
                                act_c if k == 0 else None,
                                True,
                                pre_c if k == 0 else None,
                            )
                            act = act_k if k == 0 else act
                            vs.append(wxc)
                        out = (qc, wxc, wzc, jnp.stack(vs), act, vact)
                        if corr is not None:
                            qc, pre_n = sc_correct(qc, sc_pre(qc), wxc, wzc, ref)
                            out = (qc, *out[1:], pre_n)
                        if lag_keep > 0.0:
                            out = (*out, (ref["frame_pos"], ref["frame_rmat"]))
                        return out, qc

                    def on_start(_: None) -> tuple[Any, jax.Array]:
                        if lag_keep > 0.0:
                            ref0 = self.preprocess(fr)
                            return carry0(q0_i, wx0_i, wz0_i, (ref0["frame_pos"], ref0["frame_rmat"])), q0_i
                        return carry0(q0_i, wx0_i, wz0_i), q0_i

                    return jax.lax.cond(start_flag, on_start, on_cont, None)

                return jax.lax.scan(step_fn, init_carry, (block_frames, is_start, init_q, init_wx, init_wz))

            t0 = time.perf_counter()
            tb = self.TAPE_BLOCK
            ic = self.INIT_CHUNK
            c_init = (
                jax.jit(init_fn)
                .lower(
                    {
                        k: np.broadcast_to(sample_clip[k][:1], (ic, *sample_clip[k].shape[1:])).copy()
                        for k in keys
                    }
                )
                .compile()
            )
            c_scan = (
                jax.jit(scan_fn)
                .lower(
                    carry0(jnp.zeros(nq).at[3].set(1.0), jnp.zeros(nv), jnp.zeros(n_ineq)),
                    {
                        k: np.broadcast_to(sample_clip[k][:1], (tb, *sample_clip[k].shape[1:])).copy()
                        for k in keys
                    },
                    np.zeros(tb, dtype=bool),
                    np.zeros((tb, nq)),
                    np.zeros((tb, nv)),
                    np.zeros((tb, n_ineq)),
                )
                .compile()
            )
            runner = self._packed_compiled[cache_key] = {
                "init": c_init,
                "scan": c_scan,
                "n_ineq": n_ineq,
                "keys": keys,
                "carry0": jax.jit(carry0)
                .lower(jnp.zeros(nq).at[3].set(1.0), jnp.zeros(nv), jnp.zeros(n_ineq))
                .compile(),
            }
            gc.collect()
            _trim_heap()
            return runner, time.perf_counter() - t0

        def recover_clip(self, frames: dict[str, np.ndarray], fps: float) -> np.ndarray | None:
            """Reversed-prefix warmup + 4-substep tight-tolerance recovery preserving pair overrides."""
            n = len(frames["poses"])
            starts = sorted({s for s in (16, 32, 64, 96, 128, n // 2, n - 1) if 0 < s < n})
            trials = [{k: np.concatenate([v[s:0:-1], v]) for k, v in frames.items()} for s in starts]
            qs, _ = self.retarget_frames(trials, fps, devices=1, bucket=512)
            for s, trial in zip(starts, qs, strict=True):
                q = np.asarray(trial[s:])
                chk = self.sanity(q)
                if not chk["nonfinite"] and chk["limit_violation_config"] <= 1e-5:
                    return q
            cfg_hp = dataclasses.replace(
                self.config,
                solver=dataclasses.replace(
                    self.config.solver,
                    steps_per_frame=max(4, self.config.solver.steps_per_frame * 2),
                    solver_tol=min(1e-6, self.config.solver.solver_tol),
                ),
            )
            eng_hp = T800LocomotionRetargeter(
                self.model,
                cfg_hp,
                human_model=self.config.human_model,
                self_collision=self.self_collision,
                floor=self.floor,
                pair_margin_overrides=self._pair_margin_overrides,
                require_nonzero_links=(),
            )
            qs_hp, _ = eng_hp.retarget_frames([frames], fps, devices=1, bucket=512)
            q_hp = np.asarray(qs_hp[0])
            chk_hp = eng_hp.sanity(q_hp)
            if not chk_hp["nonfinite"] and chk_hp["limit_violation_config"] <= 1e-5:
                return q_hp
            return None

    return T800LocomotionRetargeter


def get_t800_retargeter_class() -> type:
    """Return ``T800LocomotionRetargeter`` (lazily importing upstream EMR on first call)."""
    global _RETARGETER_CLS
    if _RETARGETER_CLS is None:
        _RETARGETER_CLS = _build_t800_retargeter_class()
    return _RETARGETER_CLS


def load_smpl_npz_to_human_motion(path: str | Path, *, sanitize: bool = True) -> Any:
    """Convert a 50 Hz FlashMimic motion-store ``.npz`` with paired SMPL fields to EMR ``HumanMotion``."""
    from emr.human.body import HumanMotion
    from emr.human.smplx import SMPLX_BODY_JOINTS

    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        if int(z["fps"].item()) != 50:
            raise ValueError(f"Expected 50 Hz clip, got fps={z['fps'].item()} in {p}")
        pose_rv = np.asarray(z["smpl_pose"], dtype=np.float64).reshape(-1, 24, 3)[:, :22, :]
        local = _rotvec_to_matrix(pose_rv)
        joints = np.asarray(z["smpl_joints"][:, :22], dtype=np.float64)
        trans = np.asarray(z["smpl_transl"], dtype=np.float64)

    rot_raw = local.copy()
    rot_raw[:, 0] = _Y_UP_TO_Z_UP @ rot_raw[:, 0]
    for k in range(1, 22):
        rot_raw[:, k] = rot_raw[:, SMPL_22_PARENTS[k]] @ rot_raw[:, k]
    offsets = joints[:, 1:] - joints[:, SMPL_22_PARENTS[1:]]
    rest_bones_all = np.einsum("tkji,tkj->tki", rot_raw[:, SMPL_22_PARENTS[1:]], offsets)
    rest_bones = np.median(rest_bones_all, axis=0)
    residual = float(np.linalg.norm(rest_bones_all - rest_bones, axis=-1).max())
    rest = np.zeros((22, 3), dtype=np.float64)
    for k, off in enumerate(rest_bones, 1):
        rest[k] = rest[SMPL_22_PARENTS[k]] + off

    pos = joints - joints[:, :1] + ((trans + joints[:, 0]) @ _Y_UP_TO_Z_UP.T)[:, None]
    if sanitize:
        local_clean, repaired, san_stats = sanitize_smpl_local_rotations(local)
        if san_stats["impulse_repairs"] > 0 or san_stats["spine_repairs"] > 0:
            rot = local_clean.copy()
            rot[:, 0] = _Y_UP_TO_Z_UP @ rot[:, 0]
            for k in range(1, 22):
                rot[:, k] = rot[:, SMPL_22_PARENTS[k]] @ rot[:, k]
            if np.any(repaired):
                pos = pos.copy()
                rf = np.flatnonzero(repaired)
                for k in range(1, 22):
                    pos[rf, k] = pos[rf, SMPL_22_PARENTS[k]] + np.einsum(
                        "tij,j->ti", rot[rf, SMPL_22_PARENTS[k]], rest_bones[k - 1]
                    )
        else:
            rot = rot_raw
    else:
        rot = rot_raw
        san_stats = {"impulse_repairs": 0, "spine_repairs": 0}

    ankle = float(np.percentile(pos[:, [7, 8], 2].min(axis=1), 2))
    h = float(rest[[7, 8], 1].mean() - rest[[10, 11], 1].min() + 0.02)
    return HumanMotion(
        "smplx",
        50,
        SMPLX_BODY_JOINTS,
        SMPL_22_PARENTS,
        pos,
        rot,
        rest,
        rest_ground=float(rest[[7, 8], 1].mean() - h),
        floor_z=ankle - h,
        meta={"source": p.name, "max_rest_residual_m": residual, **san_stats},
    )


def retarget_manifest_to_t800(
    source_manifest: str | Path,
    output_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    shard: str = "0/1",
    chunk_size: int = 128,
    build_store: bool = True,
    build_mmap: bool = False,
    sanitize: bool = True,
    xml_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run sharded EMR T800 retargeting from a 50 Hz SMPL-paired motion manifest."""
    try:
        from emr.solvers import configure_jax_env, set_cpu_device_count
        from emr.solvers.jax_setup import trim_heap
    except ImportError as exc:
        raise ImportError(
            "Upstream Beat-in-our-hearts/EMR (>=0.2.7) and JAX are required for "
            "`flashmimic-prepare-data retarget-t800`. Install upstream EMR first."
        ) from exc

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    configure_jax_env()
    set_cpu_device_count(1)

    m_path = Path(source_manifest).expanduser().resolve(strict=True)
    src_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    validate_manifest(src_manifest)
    src_manifest_sha = sha(m_path)
    smpl_clips = [c for c in src_manifest["clips"] if c.get("has_smpl") is True]
    if not smpl_clips:
        raise ValueError(f"No clips with has_smpl=true found in {m_path}")
    # Preserve exact canonical T800 ordering: sorted by (num_frames, id).
    smpl_clips.sort(key=lambda c: (int(c["num_frames"]), str(c["id"])))
    total_paired = len(smpl_clips)

    parts = shard.split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid shard {shard!r}; expected '<i>/<N>'")
    shard_idx, shard_total = int(parts[0]), int(parts[1])
    if shard_total < 1 or not (0 <= shard_idx < shard_total):
        raise ValueError(f"Invalid shard {shard!r}")
    indexed_clips = [(g_idx, c) for g_idx, c in enumerate(smpl_clips) if g_idx % shard_total == shard_idx]

    cfg_p = Path(config_path).expanduser().resolve() if config_path is not None else default_t800_emr_config_path()
    cfg_sha = sha(cfg_p)
    Retargeter = get_t800_retargeter_class()
    engine = Retargeter("engineai_t800", cfg_p, human_model="smplx", self_collision=True)
    emr_jnames = [str(x) for x in engine.model.joint_names]
    if set(emr_jnames) != set(T800.joints) or len(emr_jnames) != T800.dof:
        raise ValueError(f"EMR T800 joint ABI mismatch: {emr_jnames}")
    q_perm = list(range(7)) + [7 + emr_jnames.index(n) for n in T800.joints]

    import shutil

    out_root = Path(output_dir).expanduser().resolve()
    is_sharded = shard_total > 1
    shard_root = (
        out_root / "shards" / f"shard_{shard_idx:03d}_of_{shard_total:03d}"
        if is_sharded
        else out_root
    )
    chunks_dir = shard_root / f"chunks_s{shard_idx:03d}"
    store_dir = shard_root / "motion-store"
    # Clear stale shard outputs from previous runs so switching between store and --no-store is safe.
    if is_sharded and (shard_root / "shard_status.json").exists():
        (shard_root / "shard_status.json").unlink()
    if chunks_dir.exists():
        shutil.rmtree(chunks_dir)
    if store_dir.exists():
        shutil.rmtree(store_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    mj_model = load_kinematics_model(T800, xml_path=xml_path) if build_store else None
    if build_store:
        (store_dir / "clips").mkdir(parents=True, exist_ok=True)

    manifest_clips: list[dict[str, Any]] = []
    recovered: list[str] = []
    max_head_residual_rad = 0.0
    t0 = time.perf_counter()

    for ci in range(0, len(indexed_clips), max(1, int(chunk_size))):
        batch = indexed_clips[ci : ci + max(1, int(chunk_size))]
        # Verify source archive SHA-256 digests fail-closed before retargeting.
        frames_list = []
        for _, c in batch:
            src_clip_path = m_path.parent / c["path"]
            if not src_clip_path.is_file():
                raise FileNotFoundError(f"Source SMPL clip missing: {src_clip_path}")
            expected_src_sha = c.get("sha256")
            if isinstance(expected_src_sha, str) and expected_src_sha:
                actual_src_sha = sha(src_clip_path)
                if actual_src_sha != expected_src_sha.strip().lower():
                    raise ValueError(
                        f"Source clip SHA-256 mismatch for {c['id']} ({src_clip_path}): "
                        f"expected {expected_src_sha}, got {actual_src_sha}"
                    )
            hm = load_smpl_npz_to_human_motion(src_clip_path, sanitize=sanitize)
            if int(hm.num_frames) != int(c["num_frames"]):
                raise ValueError(
                    f"Source clip frame count mismatch for {c['id']}: "
                    f"loaded {hm.num_frames}, manifest declares {c['num_frames']}"
                )
            frames_list.append(engine.frames(hm))

        qs, _ = engine.retarget_frames(frames_list, 50, devices=1, bucket=512)
        q_concat_list: list[np.ndarray] = []
        offsets = [0]
        for (g_idx, c), fr, q in zip(batch, frames_list, qs, strict=True):
            q_arr = np.asarray(q, dtype=np.float64)
            expected_shape = (int(c["num_frames"]), 7 + T800.dof)
            if q_arr.shape != expected_shape:
                raise ValueError(
                    f"EMR solver output shape mismatch for {c['id']}: got {q_arr.shape}, expected {expected_shape}"
                )
            chk = engine.sanity(q_arr)
            q_ordered = q_arr[:, q_perm]
            head_res = float(np.abs(q_ordered[:, -2:]).max())
            if chk["nonfinite"] or chk["limit_violation_config"] > 1e-5 or head_res > 1e-5:
                q_rec = engine.recover_clip(fr, 50)
                if q_rec is None:
                    raise RuntimeError(
                        f"Unrecoverable T800 retargeting clip {c['id']}: {chk}, head_residual_rad={head_res:.3e}"
                    )
                q_arr = np.asarray(q_rec, dtype=np.float64)
                if q_arr.shape != expected_shape:
                    raise ValueError(
                        f"Recovered solver output shape mismatch for {c['id']}: got {q_arr.shape}, expected {expected_shape}"
                    )
                chk = engine.sanity(q_arr)
                q_ordered = q_arr[:, q_perm]
                head_res = float(np.abs(q_ordered[:, -2:]).max())
                if chk["nonfinite"] or chk["limit_violation_config"] > 1e-5 or head_res > 1e-5:
                    raise RuntimeError(
                        f"Recovered T800 clip {c['id']} still exceeds tolerance: {chk}, head_residual_rad={head_res:.3e}"
                    )
                recovered.append(str(c["id"]))

            max_head_residual_rad = max(max_head_residual_rad, head_res)
            q_ordered = q_ordered.copy()
            q_ordered[:, -2:] = 0.0  # Zero head pitch/yaw after verifying head_residual <= 1e-5 rad.
            q_concat_list.append(q_ordered.astype(np.float32))
            offsets.append(offsets[-1] + len(q_ordered))

            if build_store and mj_model is not None:
                with np.load(m_path.parent / c["path"], allow_pickle=False) as raw_src:
                    smpl_fields = {k: np.asarray(raw_src[k], dtype=np.float32) for k in SMPL_PLACEHOLDER_SHAPES}
                fields = compute_fk_motion_fields(
                    T800,
                    q_ordered[:, 0:3],
                    q_ordered[:, 3:7],
                    q_ordered[:, 7:],
                    fps=50.0,
                    model=mj_model,
                    smpl_fields=smpl_fields,
                    velocity_mode="gradient",
                )
                rel = f"clips/{g_idx:06d}.npz"
                clip_path = store_dir / rel
                tmp = clip_path.with_suffix(f".tmp-{os.getpid()}")
                with tmp.open("wb") as stream:
                    np.savez(stream, fps=np.asarray(50, dtype=np.int32), **fields)
                tmp.replace(clip_path)
                manifest_clips.append(
                    {
                        "id": str(c["id"]),
                        "source_clip_id": int(g_idx),
                        "path": rel,
                        "num_frames": int(len(q_ordered)),
                        "fps": 50,
                        "sha256": sha(clip_path),
                        "has_smpl": True,
                    }
                )

        chunk_path = chunks_dir / f"chunk_{ci // max(1, int(chunk_size)):04d}.npz"
        tmp_c = chunk_path.with_suffix(f".tmp-{os.getpid()}.npz")
        with tmp_c.open("wb") as fh:
            np.savez_compressed(
                fh,
                q_concat=np.concatenate(q_concat_list, axis=0),
                offsets=np.asarray(offsets, dtype=np.int64),
                global_indices=np.asarray([g_idx for g_idx, _ in batch], dtype=np.int64),
                ids=np.asarray([str(c["id"]) for _, c in batch]),
                joint_names=np.asarray(T800.joints),
                fps=np.int32(50),
            )
        tmp_c.replace(chunk_path)
        gc.collect()
        trim_heap()

    result: dict[str, Any] = {
        "schema": "flashmimic.t800_retarget.v1",
        "config": str(cfg_p),
        "config_sha256": cfg_sha,
        "source_manifest_sha256": src_manifest_sha,
        "shard": f"{shard_idx}/{shard_total}",
        "shard_idx": shard_idx,
        "shard_total": shard_total,
        "total_paired_clips": total_paired,
        "clips": len(indexed_clips),
        "global_indices": [g_idx for g_idx, _ in indexed_clips],
        "recovered_clips": recovered,
        "max_head_residual_rad": max_head_residual_rad,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }

    if build_store:
        fields_spec = robot_field_shapes_for_spec(T800) | SMPL_PLACEHOLDER_SHAPES
        manifest_doc = {
            "schema": "unilab.sonic.motion",
            "version": 1,
            "fps": 50,
            "joint_order": list(T800.joints),
            "body_order": list(T800.bodies),
            "fields": [
                {"name": k, "dtype": "float32", "shape": ["num_frames", *tail]}
                for k, tail in fields_spec.items()
            ],
            "clips": manifest_clips,
            "metadata": {
                "materializer": "flashmimic.data.retarget_t800_emr",
                "config_sha256": cfg_sha,
                "source_manifest_sha256": src_manifest_sha,
                "shard": f"{shard_idx}/{shard_total}",
                "ordering": "(num_frames, id)",
                "total_paired_clips": total_paired,
            },
        }
        validate_manifest(manifest_doc)
        out_manifest = store_dir / "manifest.json"
        write_json(out_manifest, manifest_doc)
        result["manifest"] = str(out_manifest)
        result["manifest_sha256"] = sha(out_manifest)
        if build_mmap and not is_sharded:
            from argparse import Namespace

            mmap_dir = out_root / "mmap"
            _build_mmap_cmd(Namespace(manifest=str(out_manifest), output=str(mmap_dir), robot="t800"))
            result["mmap_dir"] = str(mmap_dir)
        elif build_mmap and is_sharded:
            result["note"] = (
                "Sharded run isolated under shards/; run `flashmimic-prepare-data merge-t800-shards "
                "--output <dir> --manifest <source_manifest> --mmap` after all shards complete."
            )

    if is_sharded:
        write_json(shard_root / "shard_status.json", result)
    write_json(out_root / f"retarget_status_s{shard_idx:03d}.json", result)
    return result


def merge_t800_shards(
    output_dir: str | Path,
    *,
    source_manifest: str | Path,
    build_mmap: bool = False,
    xml_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify complete disjoint shard coverage and publish the unified canonical T800 store.

    Checks that all shards ``0..N-1`` under ``<output_dir>/shards/`` exist, agree on
    ``source_manifest_sha256`` and ``config_sha256``, and cover ``0..total_paired-1`` in
    exact ``(num_frames, id)`` order with verified per-clip SHA-256 digests before publishing
    ``<output_dir>/motion-store/manifest.json`` (and optional ``<output_dir>/mmap``).
    """
    import shutil

    m_path = Path(source_manifest).expanduser().resolve(strict=True)
    src_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    validate_manifest(src_manifest)
    src_manifest_sha = sha(m_path)

    expected_smpl = [c for c in src_manifest["clips"] if c.get("has_smpl") is True]
    if not expected_smpl:
        raise ValueError(f"No clips with has_smpl=true found in {m_path}")
    expected_smpl.sort(key=lambda c: (int(c["num_frames"]), str(c["id"])))
    total_expected = len(expected_smpl)

    out_root = Path(output_dir).expanduser().resolve(strict=True)
    shards_dir = out_root / "shards"
    if not shards_dir.is_dir():
        raise FileNotFoundError(f"Shards directory not found: {shards_dir}")

    status_files = sorted(shards_dir.glob("shard_*_of_*/shard_status.json"))
    if not status_files:
        raise FileNotFoundError(f"No shard_status.json files found under {shards_dir}")

    statuses = [json.loads(p.read_text(encoding="utf-8")) for p in status_files]
    shard_totals = {int(s["shard_total"]) for s in statuses}
    if len(shard_totals) != 1:
        raise ValueError(f"Conflicting shard_total across shards: {sorted(shard_totals)}")
    shard_total = next(iter(shard_totals))
    seen_shard_ids = {int(s["shard_idx"]) for s in statuses}
    expected_shard_ids = set(range(shard_total))
    if seen_shard_ids != expected_shard_ids:
        missing_s = sorted(expected_shard_ids - seen_shard_ids)
        raise ValueError(f"Incomplete T800 shards under {shards_dir}: missing shards {missing_s}")

    if len(status_files) > shard_total:
        raise ValueError(
            f"Duplicate or extra T800 shard_status.json files under {shards_dir}: "
            f"expected {shard_total}, found {len(status_files)}"
        )

    cfg_shas = {str(s["config_sha256"]) for s in statuses}
    if len(cfg_shas) != 1:
        raise ValueError(f"Conflicting EMR config_sha256 across shards: {sorted(cfg_shas)}")
    cfg_sha = next(iter(cfg_shas))

    for s in statuses:
        if str(s.get("source_manifest_sha256")) != src_manifest_sha:
            raise ValueError(
                f"Shard {s.get('shard')} source_manifest_sha256 ({s.get('source_manifest_sha256')}) "
                f"!= {src_manifest_sha}"
            )
        if int(s.get("total_paired_clips", -1)) != total_expected:
            raise ValueError(
                f"Shard {s.get('shard')} total_paired_clips ({s.get('total_paired_clips')}) "
                f"!= {total_expected}"
            )

    # Collect per-clip records from shard manifests (or chunks if --no-store), enforcing disjoint global indices.
    seen_global_indices: set[int] = set()
    merged_by_gidx: dict[int, tuple[Path, dict[str, Any]]] = {}
    chunk_by_gidx: dict[int, tuple[np.ndarray, str]] = {}
    for sf, s in zip(status_files, statuses, strict=True):
        s_dir = sf.parent
        s_manifest_path = s_dir / "motion-store" / "manifest.json"
        if s_manifest_path.is_file():
            s_doc = json.loads(s_manifest_path.read_text(encoding="utf-8"))
            validate_manifest(s_doc, robot="t800")
            for clip in s_doc["clips"]:
                g_idx = int(clip["source_clip_id"])
                if g_idx in seen_global_indices:
                    raise ValueError(f"Duplicate global clip index {g_idx} across T800 shards")
                clip_file = s_manifest_path.parent / str(clip["path"])
                if not clip_file.is_file():
                    raise FileNotFoundError(f"Shard clip missing: {clip_file}")
                if sha(clip_file) != str(clip["sha256"]):
                    raise ValueError(f"Shard clip SHA-256 mismatch: {clip_file}")
                seen_global_indices.add(g_idx)
                merged_by_gidx[g_idx] = (clip_file, clip)
        else:
            for cf in sorted(s_dir.glob("chunks_s*/chunk_*.npz")):
                with np.load(cf, allow_pickle=False) as z:
                    q_concat = np.asarray(z["q_concat"], dtype=np.float64)
                    offsets = z["offsets"]
                    g_indices = z["global_indices"]
                    ids = z["ids"]
                    for k_i, g_val in enumerate(g_indices):
                        g_idx = int(g_val)
                        if g_idx in seen_global_indices:
                            raise ValueError(f"Duplicate global clip index {g_idx} across T800 shards")
                        q_clip = q_concat[int(offsets[k_i]) : int(offsets[k_i + 1])]
                        head_res = float(np.abs(q_clip[:, -2:]).max())
                        if head_res > 1e-5:
                            raise ValueError(
                                f"Chunk {cf} clip {str(ids[k_i])!r} violates T800 head-joint zero constraint: "
                                f"max |head_rad|={head_res:.6g} > 1e-5"
                            )
                        seen_global_indices.add(g_idx)
                        chunk_by_gidx[g_idx] = (q_clip, str(ids[k_i]))

    expected_set = set(range(total_expected))
    if seen_global_indices != expected_set:
        missing = sorted(expected_set - seen_global_indices)
        extra = sorted(seen_global_indices - expected_set)
        raise ValueError(
            f"T800 shard coverage mismatch: missing={len(missing)} ({missing[:5]}), "
            f"extra={len(extra)} ({extra[:5]})"
        )

    final_store = out_root / "motion-store"
    if (final_store / "clips").exists():
        shutil.rmtree(final_store / "clips")
    (final_store / "clips").mkdir(parents=True, exist_ok=True)
    mj_model = load_kinematics_model(T800, xml_path=xml_path) if chunk_by_gidx else None

    final_clips: list[dict[str, Any]] = []
    for g_idx, src_clip in enumerate(expected_smpl):
        exp_id = str(src_clip["id"])
        exp_frames = int(src_clip["num_frames"])
        rel = f"clips/{g_idx:06d}.npz"
        dst_clip = final_store / rel

        if g_idx in merged_by_gidx:
            src_shard_file, shard_entry = merged_by_gidx[g_idx]
            if str(shard_entry["id"]) != exp_id or int(shard_entry["num_frames"]) != exp_frames:
                raise ValueError(
                    f"Merged clip mismatch at global index {g_idx}: shard has "
                    f"({shard_entry['id']!r}, {shard_entry['num_frames']}), expected ({exp_id!r}, {exp_frames})"
                )
            if dst_clip.exists():
                dst_clip.unlink()
            try:
                os.link(src_shard_file, dst_clip)
            except OSError:
                shutil.copyfile(src_shard_file, dst_clip)
            final_clips.append(
                {
                    "id": exp_id,
                    "source_clip_id": int(g_idx),
                    "path": rel,
                    "num_frames": exp_frames,
                    "fps": 50,
                    "sha256": str(shard_entry["sha256"]),
                    "has_smpl": True,
                }
            )
        else:
            q_ord, cid = chunk_by_gidx[g_idx]
            if cid != exp_id or len(q_ord) != exp_frames:
                raise ValueError(
                    f"Merged chunk mismatch at global index {g_idx}: chunk has "
                    f"({cid!r}, {len(q_ord)}), expected ({exp_id!r}, {exp_frames})"
                )
            src_clip_path = m_path.parent / src_clip["path"]
            if sha(src_clip_path) != str(src_clip["sha256"]):
                raise ValueError(f"Source SMPL clip SHA-256 mismatch: {src_clip_path}")
            with np.load(src_clip_path, allow_pickle=False) as raw_src:
                smpl_fields = {k: np.asarray(raw_src[k], dtype=np.float32) for k in SMPL_PLACEHOLDER_SHAPES}
            fields = compute_fk_motion_fields(
                T800,
                q_ord[:, 0:3],
                q_ord[:, 3:7],
                q_ord[:, 7:],
                fps=50.0,
                model=mj_model,
                smpl_fields=smpl_fields,
                velocity_mode="gradient",
            )
            tmp = dst_clip.with_suffix(f".tmp-{os.getpid()}")
            with tmp.open("wb") as stream:
                np.savez(stream, fps=np.asarray(50, dtype=np.int32), **fields)
            tmp.replace(dst_clip)
            final_clips.append(
                {
                    "id": exp_id,
                    "source_clip_id": int(g_idx),
                    "path": rel,
                    "num_frames": exp_frames,
                    "fps": 50,
                    "sha256": sha(dst_clip),
                    "has_smpl": True,
                }
            )

    fields_spec = robot_field_shapes_for_spec(T800) | SMPL_PLACEHOLDER_SHAPES
    manifest_doc = {
        "schema": "unilab.sonic.motion",
        "version": 1,
        "fps": 50,
        "joint_order": list(T800.joints),
        "body_order": list(T800.bodies),
        "fields": [
            {"name": k, "dtype": "float32", "shape": ["num_frames", *tail]}
            for k, tail in fields_spec.items()
        ],
        "clips": final_clips,
        "metadata": {
            "materializer": "flashmimic.data.retarget_t800_emr:merge_t800_shards",
            "config_sha256": cfg_sha,
            "source_manifest_sha256": src_manifest_sha,
            "merged_shards": shard_total,
            "ordering": "(num_frames, id)",
            "total_paired_clips": total_expected,
        },
    }
    validate_manifest(manifest_doc, robot="t800")
    out_manifest = final_store / "manifest.json"
    write_json(out_manifest, manifest_doc)

    summary: dict[str, Any] = {
        "schema": "flashmimic.t800_merge.v1",
        "merged_shards": shard_total,
        "clips": len(final_clips),
        "frames": sum(int(c["num_frames"]) for c in final_clips),
        "manifest": str(out_manifest),
        "manifest_sha256": sha(out_manifest),
        "source_manifest_sha256": src_manifest_sha,
        "config_sha256": cfg_sha,
        "ordering": "(num_frames, id)",
    }
    if build_mmap:
        from argparse import Namespace

        mmap_dir = out_root / "mmap"
        _build_mmap_cmd(Namespace(manifest=str(out_manifest), output=str(mmap_dir), robot="t800"))
        summary["mmap_dir"] = str(mmap_dir)
    write_json(out_root / "merge_receipt.json", summary)
    return summary
