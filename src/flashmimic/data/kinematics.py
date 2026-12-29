"""Mesh-free MuJoCo forward kinematics, official time-grid resampling, and velocities.

Builds kinematics-only MuJoCo models directly from the bundled robot MJCFs (stripping
visual mesh/texture references so external ``.STL``/``.obj`` downloads are never required
for motion-store construction) and computes all 14 canonical 50 Hz ``unilab.sonic.motion``
fields for any registered ``RobotSpec`` (Unitree G1 29-DoF or EngineAI T800 25-DoF).

Supports both:
  - ``velocity_mode="official"``: exact upstream ``Humanoid_Batch.fk_batch`` convention
    (``np.gradient`` linear velocity + forward-difference angular velocity smoothed with
    1D Gaussian ``sigma=2, mode="nearest"``, and forward-difference ``dof_vels`` with the
    penultimate step repeated on the final frame), paired with the exact ``arange(0,
    (N-1)/fps_src, 1/fps_dst)`` time grid (residues ``{0, 2, 4} mod 5`` for 30 -> 50 Hz).
  - ``velocity_mode="gradient"``: unsmoothed centered finite-difference linear/joint
    velocities and centered SO(3) log angular velocities (matching the T800 store builder).
"""

from __future__ import annotations

import csv
from fractions import Fraction
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from flashmimic.robots import G1, T800, RobotSpec, robot_spec

from .robot_motions import robot_field_shapes_for_spec

SMPL_PLACEHOLDER_SHAPES: dict[str, tuple[int, ...]] = {
    "smpl_joints": (24, 3),
    "smpl_pose": (72,),
    "smpl_transl": (3,),
    "smpl_root_quat_w": (4,),
}

_ROBOT_ALIASES: dict[str, str] = {
    "g1": G1.name,
    "g1_29dof": G1.name,
    "unitree_g1": G1.name,
    "t800": T800.name,
    "engineai_t800": T800.name,
    "engineai_t800_25dof": T800.name,
}


def resolve_robot_spec(robot: str | RobotSpec) -> RobotSpec:
    """Resolve CLI robot names/aliases (``g1``, ``t800``, full names) to a ``RobotSpec``."""
    if isinstance(robot, RobotSpec):
        return robot
    key = str(robot).strip().lower()
    canonical = _ROBOT_ALIASES.get(key, key)
    return robot_spec(canonical)


def bundled_robot_xml_path(spec: RobotSpec) -> Path:
    """Return the bundled MJCF path for ``spec`` (G1 29-DoF or T800 25-DoF)."""
    assets_dir = Path(__file__).resolve().parents[1] / "assets"
    if spec is G1:
        path = assets_dir / "g1" / "g1_flashmimic.xml"
    elif spec is T800:
        path = assets_dir / "t800" / "t800_sonic.xml"
    else:
        raise ValueError(f"No bundled MJCF template registered for robot {spec.name!r}")
    if not path.is_file():
        raise FileNotFoundError(f"Bundled robot MJCF not found: {path}")
    return path


def load_kinematics_model(
    spec: RobotSpec,
    *,
    xml_path: str | Path | None = None,
) -> mujoco.MjModel:
    """Compile a mesh-free kinematics-only ``mujoco.MjModel`` for ``spec``.

    Strips visual mesh/texture/material assets and visual mesh geoms in memory so
    forward kinematics succeeds without external STL/OBJ downloads while keeping all
    bodies, inertials, joints, and kinematic transforms bit-exact.
    """
    src = (
        Path(xml_path).expanduser().resolve(strict=True)
        if xml_path is not None
        else bundled_robot_xml_path(spec)
    )
    root = ET.parse(src).getroot()

    # Strip external asset references (meshes, textures, materials, includes, hfields).
    for asset in list(root.findall("asset")):
        for child in list(asset):
            if child.tag in ("mesh", "texture", "material", "include", "hfield"):
                asset.remove(child)

    # Strip visual mesh geoms while keeping all bodies, joints, and collision primitives.
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom":
                if (
                    child.get("mesh") is not None
                    or child.get("type") == "mesh"
                    or child.get("class") == "visual"
                ):
                    parent.remove(child)
                else:
                    child.attrib.pop("material", None)
            elif child.tag == "default":
                for g in child.findall("geom"):
                    g.attrib.pop("material", None)
                    if g.get("type") == "mesh":
                        g.set("type", "sphere")
                        g.set("size", "0.001")

    xml_str = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_str)

    # Verify exact joint ABI and tracked body presence.
    actuated_joints = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(model.njnt)
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    )
    if actuated_joints != spec.joints:
        raise ValueError(
            f"MJCF joint order mismatch for {spec.name}: expected {len(spec.joints)} joints "
            f"matching RobotSpec, got {len(actuated_joints)}"
        )
    if model.nq != 7 + spec.dof:
        raise ValueError(f"Expected nq={7 + spec.dof} for {spec.name}, got {model.nq}")
    missing_bodies = [
        b for b in spec.bodies if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) < 0
    ]
    if missing_bodies:
        raise ValueError(f"MJCF missing tracked body(ies) for {spec.name}: {missing_bodies}")
    return model


def normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    """Normalize ``(..., 4)`` wxyz quaternions in float64."""
    q = np.asarray(quat, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion trailing dim 4, got {q.shape}")
    if not np.isfinite(q).all():
        raise ValueError("Non-finite quaternion values")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Zero-norm quaternion encountered")
    return q / norm


def quat_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert ``(..., 4)`` xyzw (scalar-last) quaternions to wxyz (scalar-first)."""
    q = np.asarray(quat_xyzw, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion trailing dim 4, got {q.shape}")
    return q[..., [3, 0, 1, 2]]


def euler_xyz_deg_to_quat_wxyz(euler_deg: np.ndarray) -> np.ndarray:
    """Convert extrinsic ``xyz`` Euler angles in degrees ``(T, 3)`` to unit ``wxyz`` quaternions.

    Matches ``scipy.spatial.transform.Rotation.from_euler("xyz", euler_deg, degrees=True)``
    (extrinsic ``R_z(rz) @ R_y(ry) @ R_x(rx)`` -> ``q_z * q_y * q_x``) in pure NumPy.
    """
    e = np.asarray(euler_deg, dtype=np.float64)
    if e.ndim != 2 or e.shape[1] != 3:
        raise ValueError(f"euler_deg must have shape (T, 3), got {e.shape}")
    half = np.deg2rad(e) * 0.5
    cx, sx = np.cos(half[:, 0]), np.sin(half[:, 0])
    cy, sy = np.cos(half[:, 1]), np.sin(half[:, 1])
    cz, sz = np.cos(half[:, 2]), np.sin(half[:, 2])
    zeros = np.zeros_like(cx)
    qx = np.stack([cx, sx, zeros, zeros], axis=-1)
    qy = np.stack([cy, zeros, sy, zeros], axis=-1)
    qz = np.stack([cz, zeros, zeros, sz], axis=-1)
    return normalize_quat_wxyz(_quat_mul_wxyz(_quat_mul_wxyz(qz, qy), qx))


def ensure_quat_continuity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Flip consecutive quaternion signs along axis 0 so ``dot(q[t-1], q[t]) >= 0``."""
    q = normalize_quat_wxyz(quat_wxyz).copy()
    for t in range(1, q.shape[0]):
        dots = np.sum(q[t - 1] * q[t], axis=-1, keepdims=True)
        q[t] = np.where(dots < 0.0, -q[t], q[t])
    return q


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def slerp_quats_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Vectorized SLERP between unit wxyz quaternions ``q0`` and ``q1`` at fraction ``alpha``."""
    a = normalize_quat_wxyz(q0)
    b = normalize_quat_wxyz(q1)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0.0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    t = np.asarray(alpha, dtype=np.float64)[..., None]
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    near_linear = sin_theta < 1e-6
    safe_sin = np.where(near_linear, 1.0, sin_theta)
    s0 = np.where(near_linear, 1.0 - t, np.sin((1.0 - t) * theta) / safe_sin)
    s1 = np.where(near_linear, t, np.sin(t * theta) / safe_sin)
    return normalize_quat_wxyz(s0 * a + s1 * b)


def gaussian_filter1d_nearest(
    arr: np.ndarray,
    *,
    sigma: float = 2.0,
    truncate: float = 4.0,
) -> np.ndarray:
    """Pure-NumPy 1D Gaussian filter along axis 0 with ``mode="nearest"``.

    Matches ``scipy.ndimage.gaussian_filter1d(arr, sigma, axis=0, mode="nearest")``
    without requiring SciPy.
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.shape[0] == 0 or sigma <= 0.0:
        return a.copy()
    radius = int(truncate * float(sigma) + 0.5)
    if radius <= 0:
        return a.copy()
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / float(sigma)) ** 2)
    kernel /= float(kernel.sum())
    pad_spec = [(radius, radius)] + [(0, 0)] * (a.ndim - 1)
    padded = np.pad(a, pad_spec, mode="edge")
    n = a.shape[0]
    out = np.zeros_like(a, dtype=np.float64)
    for offset, weight in enumerate(kernel):
        out += float(weight) * padded[offset : offset + n]
    return out


def _step_rotvec_wxyz(q_prev: np.ndarray, q_next: np.ndarray) -> np.ndarray:
    dq = _quat_mul_wxyz(q_next, _quat_conj_wxyz(q_prev))
    dq = np.where(dq[..., :1] < 0.0, -dq, dq)
    v = dq[..., 1:]
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(v_norm, np.clip(dq[..., :1], -1.0, 1.0))
    safe_norm = np.where(v_norm > 1e-10, v_norm, 1.0)
    return np.where(v_norm > 1e-10, angle * (v / safe_norm), 2.0 * v)


def angular_velocity_wxyz(quat_wxyz: np.ndarray, fps: float = 50.0) -> np.ndarray:
    """Compute world-frame angular velocity ``(T, ..., 3)`` from unit wxyz quaternions.

    Uses exact SO(3) log map on adjacent steps ``dq_t = q_{t+1} * conj(q_t)`` with central
    averaging on interior frames and one-sided values at endpoints (matching T800 store builder).
    """
    q = ensure_quat_continuity(quat_wxyz)
    n = q.shape[0]
    if n < 2:
        raise ValueError("At least 2 frames are required to compute angular velocity")
    step_vel = float(fps) * _step_rotvec_wxyz(q[:-1], q[1:])  # (T-1, ..., 3)
    if n == 2:
        return np.concatenate([step_vel, step_vel], axis=0)
    return np.concatenate([step_vel[:1], 0.5 * (step_vel[1:] + step_vel[:-1]), step_vel[-1:]], axis=0)


def official_angular_velocity_wxyz(
    quat_wxyz: np.ndarray,
    fps: float = 50.0,
    *,
    gaussian_sigma: float = 2.0,
) -> np.ndarray:
    """Compute world-frame angular velocity matching ``Humanoid_Batch._compute_angular_velocity``.

    Uses forward step ``dq_t = q_{t+1} * conj(q_t)`` with identity on the final slot,
    followed by 1D Gaussian smoothing (``sigma=2, mode="nearest"``) along axis 0.
    """
    q = ensure_quat_continuity(quat_wxyz)
    n = q.shape[0]
    if n < 2:
        raise ValueError("At least 2 frames are required to compute angular velocity")
    ang = np.zeros((*q.shape[:-1], 3), dtype=np.float64)
    ang[:-1] = float(fps) * _step_rotvec_wxyz(q[:-1], q[1:])
    if gaussian_sigma > 0.0:
        ang = gaussian_filter1d_nearest(ang, sigma=gaussian_sigma)
    return ang


def official_resampled_frame_count(n_src: int, src_fps: float, dst_fps: float = 50.0) -> int:
    """Return exact output frame count matching ``torch.arange(0, (n_src-1)/src_fps, 1/dst_fps)``.

    For 30 -> 50 Hz, produces residues ``{0, 2, 4} mod 5`` matching all 129,785 BONES-SEED
    clips (e.g. ``2296 -> 3825``) and all 40 LAFAN1 clips (``264,705 -> 441,120``).
    """
    if isinstance(n_src, bool) or not isinstance(n_src, int) or n_src < 2:
        raise ValueError(f"n_src must be an integer >= 2, got {n_src!r}")
    if abs(float(src_fps) - float(dst_fps)) < 1e-6:
        return int(n_src)
    ratio = Fraction(float(dst_fps)).limit_denominator(10000) / Fraction(float(src_fps)).limit_denominator(10000)
    return int(math.ceil(Fraction(n_src - 1) * ratio))


def resample_joint_trajectory(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    *,
    src_fps: float,
    dst_fps: float = 50.0,
    stride: int = 1,
    grid: str = "official",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample ``(root_pos, root_quat_wxyz, joint_pos)`` onto exact ``dst_fps`` grid.

    Applies optional integer ``stride`` first (e.g. ``stride=4`` on 120 Hz BONES-SEED CSVs
    -> 30 Hz intermediate). Under ``grid="official"`` (default), uses the exact upstream
    ``arange(0, (N_src - 1) / eff_src_fps, 1 / dst_fps)`` time grid matching
    ``Humanoid_Batch.interploate_pose`` (exact ``{0, 2, 4} mod 5`` lengths on 30 -> 50 Hz).
    """
    if stride < 1 or isinstance(stride, bool):
        raise ValueError(f"stride must be an integer >= 1, got {stride!r}")
    if not math.isfinite(src_fps) or src_fps <= 0.0:
        raise ValueError(f"src_fps must be positive finite, got {src_fps!r}")
    if not math.isfinite(dst_fps) or dst_fps <= 0.0:
        raise ValueError(f"dst_fps must be positive finite, got {dst_fps!r}")
    if grid not in ("official", "inclusive"):
        raise ValueError(f"grid must be 'official' or 'inclusive', got {grid!r}")

    rp = np.asarray(root_pos, dtype=np.float64)[::stride]
    rq = ensure_quat_continuity(np.asarray(root_quat_wxyz, dtype=np.float64)[::stride])
    jp = np.asarray(joint_pos, dtype=np.float64)[::stride]
    eff_fps = float(src_fps) / float(stride)

    if rp.ndim != 2 or rp.shape[1] != 3:
        raise ValueError(f"root_pos must have shape (T, 3), got {rp.shape}")
    if rq.ndim != 2 or rq.shape != (rp.shape[0], 4):
        raise ValueError(f"root_quat must have shape ({rp.shape[0]}, 4), got {rq.shape}")
    if jp.ndim != 2 or jp.shape[0] != rp.shape[0]:
        raise ValueError(f"joint_pos must have shape ({rp.shape[0]}, D), got {jp.shape}")
    if rp.shape[0] < 2:
        raise ValueError(f"Need at least 2 frames after stride={stride}, got {rp.shape[0]}")
    if not (np.isfinite(rp).all() and np.isfinite(rq).all() and np.isfinite(jp).all()):
        raise ValueError("Non-finite values in root_pos / root_quat / joint_pos")

    if abs(eff_fps - float(dst_fps)) < 1e-6:
        return rp, rq, jp

    n_src = rp.shape[0]
    if grid == "official":
        n_dst = official_resampled_frame_count(n_src, eff_fps, float(dst_fps))
    else:
        n_dst = int(math.floor((n_src - 1) * float(dst_fps) / eff_fps)) + 1
    if n_dst < 3:
        raise ValueError(
            f"Resampled clip has only {n_dst} frames (< 3 required for 50 Hz motion store)"
        )
    t_src = np.minimum(np.arange(n_dst, dtype=np.float64) * (eff_fps / float(dst_fps)), n_src - 1.0)
    idx0 = np.floor(t_src).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n_src - 1)
    alpha = t_src - idx0

    rp_out = (1.0 - alpha[:, None]) * rp[idx0] + alpha[:, None] * rp[idx1]
    jp_out = (1.0 - alpha[:, None]) * jp[idx0] + alpha[:, None] * jp[idx1]
    rq_out = ensure_quat_continuity(slerp_quats_wxyz(rq[idx0], rq[idx1], alpha))
    return rp_out, rq_out, jp_out


def validate_robot_fields_for_spec(fields: dict[str, np.ndarray], spec: RobotSpec) -> int:
    """Validate all 10 robot motion-store fields against ``spec`` (G1, T800, ...)."""
    expected = robot_field_shapes_for_spec(spec)
    if set(fields) != set(expected):
        raise ValueError(
            f"Robot fields mismatch for {spec.name}: got {sorted(fields)}, expected {sorted(expected)}"
        )
    frames = int(len(fields["root_pos"]))
    if frames < 3:
        raise ValueError(f"Motion store requires at least 3 frames, got {frames}")
    for key, tail in expected.items():
        val = fields[key]
        if val.shape != (frames, *tail) or val.dtype != np.float32:
            raise ValueError(f"Invalid robot field {key}: {val.shape}, {val.dtype}")
        if not np.isfinite(val).all():
            raise ValueError(f"Non-finite robot field: {key}")
    for key in ("root_quat", "body_quat_w"):
        norms = np.linalg.norm(fields[key], axis=-1)
        if not np.allclose(norms, 1.0, atol=2e-5, rtol=0.0):
            raise ValueError(f"Non-unit quaternion in {key}")
    return frames


def zero_smpl_placeholder_fields(num_frames: int) -> dict[str, np.ndarray]:
    """Return canonical finite zero/identity SMPL placeholder arrays for ``has_smpl=False``."""
    out = {
        k: np.zeros((num_frames, *tail), dtype=np.float32)
        for k, tail in SMPL_PLACEHOLDER_SHAPES.items()
    }
    out["smpl_root_quat_w"][:, 0] = 1.0
    return out


def compute_fk_motion_fields(
    spec: RobotSpec,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    *,
    fps: float = 50.0,
    model: mujoco.MjModel | None = None,
    xml_path: str | Path | None = None,
    smpl_fields: dict[str, np.ndarray] | None = None,
    velocity_mode: str = "gradient",
) -> dict[str, np.ndarray]:
    """Compute all 14 canonical 50 Hz motion-store ``float32`` fields via MuJoCo FK.

    Args:
        spec: Target ``RobotSpec`` (``G1`` or ``T800``).
        root_pos: ``(T, 3)`` root positions in world frame (m).
        root_quat_wxyz: ``(T, 4)`` unit root quaternions in ``wxyz`` order.
        joint_pos: ``(T, spec.dof)`` joint angles in canonical ``spec.joints`` SDK order (rad).
        fps: Frame rate (must be ``50.0`` for canonical store archives).
        model: Optional pre-compiled kinematics ``mujoco.MjModel`` for batch speed.
        xml_path: Optional custom MJCF path when ``model`` is not provided.
        smpl_fields: Optional paired SMPL arrays; if ``None``, fills canonical placeholders.
        velocity_mode: ``"gradient"`` (unsmoothed centered gradient & SO(3) log, matching
            T800 store builder) or ``"official"`` (Gaussian sigma=2 smoothed body linear &
            forward angular velocities + forward-diff ``dof_vels``, matching upstream
            ``Humanoid_Batch.fk_batch`` for BONES-SEED G1 & LAFAN1).
    """
    if velocity_mode not in ("gradient", "official"):
        raise ValueError(f"velocity_mode must be 'gradient' or 'official', got {velocity_mode!r}")
    rp = np.asarray(root_pos, dtype=np.float64)
    rq = ensure_quat_continuity(np.asarray(root_quat_wxyz, dtype=np.float64))
    jp = np.asarray(joint_pos, dtype=np.float64)

    n = int(rp.shape[0])
    if n < 3:
        raise ValueError(f"Motion clip requires at least 3 frames, got {n}")
    if rp.shape != (n, 3):
        raise ValueError(f"root_pos shape {rp.shape} != ({n}, 3)")
    if rq.shape != (n, 4):
        raise ValueError(f"root_quat shape {rq.shape} != ({n}, 4)")
    if jp.shape != (n, spec.dof):
        raise ValueError(f"joint_pos shape {jp.shape} != ({n}, {spec.dof}) for {spec.name}")
    if not (np.isfinite(rp).all() and np.isfinite(rq).all() and np.isfinite(jp).all()):
        raise ValueError("Non-finite input pose values")

    mj_model = model if model is not None else load_kinematics_model(spec, xml_path=xml_path)
    data = mujoco.MjData(mj_model)
    body_ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.bodies]
    if any(bid < 0 for bid in body_ids):
        raise ValueError(f"MJCF missing one or more tracked bodies for {spec.name}")

    nb = len(spec.bodies)
    body_pos = np.empty((n, nb, 3), dtype=np.float64)
    body_quat = np.empty((n, nb, 4), dtype=np.float64)
    for t in range(n):
        data.qpos[0:3] = rp[t]
        data.qpos[3:7] = rq[t]
        data.qpos[7 : 7 + spec.dof] = jp[t]
        mujoco.mj_fwdPosition(mj_model, data)
        body_pos[t] = data.xpos[body_ids]
        body_quat[t] = data.xquat[body_ids]

    body_quat = ensure_quat_continuity(body_quat)
    root_pos_fk = body_pos[:, 0, :]
    root_quat_fk = body_quat[:, 0, :]

    dt = 1.0 / float(fps)
    if velocity_mode == "official":
        body_lin_vel = gaussian_filter1d_nearest(np.gradient(body_pos, dt, axis=0), sigma=2.0)
        body_ang_vel = official_angular_velocity_wxyz(body_quat, fps=fps, gaussian_sigma=2.0)
        dq = (jp[1:] - jp[:-1]) / dt
        joint_vel = np.concatenate([dq, dq[-2:-1]], axis=0)
    else:
        body_lin_vel = np.gradient(body_pos, dt, axis=0)
        body_ang_vel = angular_velocity_wxyz(body_quat, fps=fps)
        joint_vel = np.gradient(jp, dt, axis=0)

    robot_fields = {
        "root_pos": np.ascontiguousarray(root_pos_fk, dtype=np.float32),
        "root_quat": np.ascontiguousarray(root_quat_fk, dtype=np.float32),
        "root_lin_vel_w": np.ascontiguousarray(body_lin_vel[:, 0, :], dtype=np.float32),
        "root_ang_vel_w": np.ascontiguousarray(body_ang_vel[:, 0, :], dtype=np.float32),
        "joint_pos": np.ascontiguousarray(jp, dtype=np.float32),
        "joint_vel": np.ascontiguousarray(joint_vel, dtype=np.float32),
        "body_pos_w": np.ascontiguousarray(body_pos, dtype=np.float32),
        "body_quat_w": np.ascontiguousarray(body_quat, dtype=np.float32),
        "body_lin_vel_w": np.ascontiguousarray(body_lin_vel, dtype=np.float32),
        "body_ang_vel_w": np.ascontiguousarray(body_ang_vel, dtype=np.float32),
    }
    validate_robot_fields_for_spec(robot_fields, spec)

    if smpl_fields is None:
        smpl = zero_smpl_placeholder_fields(n)
    else:
        smpl = {}
        for k, tail in SMPL_PLACEHOLDER_SHAPES.items():
            val = np.ascontiguousarray(smpl_fields[k], dtype=np.float32)
            if val.shape != (n, *tail) or not np.isfinite(val).all():
                raise ValueError(f"Invalid SMPL field {k}: shape={val.shape}")
            smpl[k] = val

    return {**robot_fields, **smpl}


def _load_bones_headered_csv(
    p: Path,
    header: list[str],
    rows: list[list[float]],
    spec: RobotSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse upstream BONES-SEED CSV (Frame, root_translate{X,Y,Z} [cm], root_rotate{X,Y,Z} [deg], *_dof [deg])."""
    col_idx = {name.strip(): i for i, name in enumerate(header)}
    req_root = (
        "root_translateX",
        "root_translateY",
        "root_translateZ",
        "root_rotateX",
        "root_rotateY",
        "root_rotateZ",
    )
    missing = [c for c in req_root if c not in col_idx]
    if missing:
        raise ValueError(f"BONES-SEED CSV {p} missing required root column(s): {missing}")

    joint_indices: list[int] = []
    for jname in spec.joints:
        dof_col = f"{jname}_dof"
        if dof_col in col_idx:
            joint_indices.append(col_idx[dof_col])
        elif jname in col_idx:
            joint_indices.append(col_idx[jname])
        else:
            raise ValueError(f"BONES-SEED CSV {p} missing joint column {dof_col!r}")

    arr = np.asarray(rows, dtype=np.float64)
    root_pos = (
        np.stack(
            [
                arr[:, col_idx["root_translateX"]],
                arr[:, col_idx["root_translateY"]],
                arr[:, col_idx["root_translateZ"]],
            ],
            axis=1,
        )
        / 100.0
    )
    euler_deg = np.stack(
        [
            arr[:, col_idx["root_rotateX"]],
            arr[:, col_idx["root_rotateY"]],
            arr[:, col_idx["root_rotateZ"]],
        ],
        axis=1,
    )
    root_quat = euler_xyz_deg_to_quat_wxyz(euler_deg)
    joint_pos = np.deg2rad(arr[:, joint_indices])
    return root_pos, ensure_quat_continuity(root_quat), joint_pos


def load_csv_trajectory(
    csv_path: str | Path,
    spec: RobotSpec,
    *,
    quat_order: str = "xyzw",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a robot trajectory CSV in either BONES-SEED headered or numeric ``(T, 7+D)`` format.

    Automatically detects:
      1. Upstream BONES-SEED flat CSVs with header columns ``root_translate{X,Y,Z}`` (cm),
         ``root_rotate{X,Y,Z}`` (Euler ``xyz`` degrees), and ``<joint>_dof`` (degrees).
      2. Numeric ``(T, 7 + D)`` CSVs ``[root_pos(3) [m], root_quat(4), joint_pos(D) [rad]]``
         (such as upstream LAFAN1 G1 CSVs with ``quat_order="xyzw"`` or ``"wxyz"``).
    """
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz', got {quat_order!r}")
    p = Path(csv_path)
    header: list[str] | None = None
    is_bones_header = False
    rows: list[list[float]] = []
    expected_cols = 7 + spec.dof
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for lineno, raw in enumerate(reader, 1):
            if not raw or all(not cell.strip() for cell in raw):
                continue
            try:
                vals = [float(cell) for cell in raw]
            except ValueError:
                if lineno == 1:
                    header = [cell.strip() for cell in raw]
                    header_set = set(header)
                    is_bones_header = (
                        "root_translateX" in header_set and "root_rotateX" in header_set
                    )
                    continue
                raise ValueError(f"Non-numeric CSV row at {p}:{lineno}") from None
            if is_bones_header and header is not None:
                if len(vals) != len(header):
                    raise ValueError(
                        f"CSV {p}:{lineno} has {len(vals)} columns, expected {len(header)} matching header"
                    )
            elif len(vals) != expected_cols:
                raise ValueError(
                    f"CSV {p}:{lineno} has {len(vals)} columns, expected {expected_cols} "
                    f"(3 root_pos + 4 root_quat + {spec.dof} joints for {spec.name})"
                )
            rows.append(vals)
    if len(rows) < 2:
        raise ValueError(f"CSV {p} has fewer than 2 numeric rows ({len(rows)})")
    if is_bones_header and header is not None:
        return _load_bones_headered_csv(p, header, rows, spec)
    arr = np.asarray(rows, dtype=np.float64)
    root_pos = arr[:, 0:3]
    root_quat = quat_xyzw_to_wxyz(arr[:, 3:7]) if quat_order == "xyzw" else arr[:, 3:7]
    joint_pos = arr[:, 7 : 7 + spec.dof]
    return root_pos, ensure_quat_continuity(root_quat), joint_pos


def load_joint_trajectory_file(
    path: str | Path,
    spec: RobotSpec,
    *,
    default_fps: float = 50.0,
    quat_order: str = "wxyz",
) -> dict[str, Any]:
    """Load ``(root_pos, root_quat_wxyz, joint_pos, fps)`` from ``.npz`` or ``.csv``."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        rp, rq, jp = load_csv_trajectory(p, spec, quat_order=quat_order)
        return {
            "id": p.stem,
            "root_pos": rp,
            "root_quat_wxyz": rq,
            "joint_pos": jp,
            "fps": float(default_fps),
            "smpl_fields": None,
            "has_smpl": False,
        }
    if suffix != ".npz":
        raise ValueError(f"Unsupported trajectory file format {p.suffix!r}; expected .npz or .csv")

    with np.load(p, allow_pickle=False) as raw:
        keys = set(raw.files)
        fps_val = float(raw["fps"].item()) if "fps" in keys else float(default_fps)
        if "qpos" in keys and "joint_pos" not in keys:
            qpos = np.asarray(raw["qpos"], dtype=np.float64)
            if qpos.ndim != 2 or qpos.shape[1] != 7 + spec.dof:
                raise ValueError(
                    f"{p}: qpos shape {qpos.shape} != (T, {7 + spec.dof}) for {spec.name}"
                )
            rp = qpos[:, 0:3]
            rq_raw = qpos[:, 3:7]
            jp = qpos[:, 7 : 7 + spec.dof]
        else:
            pos_key = next((k for k in ("root_pos", "root_trans_offset", "root_pos_w") if k in keys), None)
            quat_key = next(
                (k for k in ("root_quat", "root_quat_wxyz", "root_quat_xyzw", "root_rot") if k in keys),
                None,
            )
            jpos_key = next((k for k in ("joint_pos", "dof_pos", "dof") if k in keys), None)
            if pos_key is None or quat_key is None or jpos_key is None:
                raise ValueError(
                    f"{p}: missing required keys (need root_pos/root_quat/joint_pos or qpos), found {sorted(keys)}"
                )
            rp = np.asarray(raw[pos_key], dtype=np.float64)
            rq_raw = np.asarray(raw[quat_key], dtype=np.float64)
            jp = np.asarray(raw[jpos_key], dtype=np.float64)
            if quat_key == "root_quat_xyzw":
                quat_order = "xyzw"
            elif quat_key == "root_quat_wxyz":
                quat_order = "wxyz"

        rq = quat_xyzw_to_wxyz(rq_raw) if quat_order == "xyzw" else rq_raw
        has_smpl = all(k in keys for k in SMPL_PLACEHOLDER_SHAPES)
        smpl_fields = (
            {k: np.asarray(raw[k], dtype=np.float32) for k in SMPL_PLACEHOLDER_SHAPES}
            if has_smpl
            else None
        )
        # Reorder joints automatically if explicit joint_names are stored in the NPZ.
        if "joint_names" in keys:
            src_jnames = [str(x) for x in raw["joint_names"].tolist()]
            if src_jnames != list(spec.joints):
                if set(src_jnames) != set(spec.joints):
                    raise ValueError(
                        f"{p}: joint_names do not match {spec.name} joints"
                    )
                perm = [src_jnames.index(n) for n in spec.joints]
                jp = jp[:, perm]

    return {
        "id": p.stem,
        "root_pos": rp,
        "root_quat_wxyz": ensure_quat_continuity(rq),
        "joint_pos": jp,
        "fps": fps_val,
        "smpl_fields": smpl_fields,
        "has_smpl": has_smpl,
    }
