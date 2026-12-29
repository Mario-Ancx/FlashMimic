"""Mesh-free MuJoCo forward kinematics, resampling, and velocity extraction for G1 & T800.

Builds kinematics-only MuJoCo models directly from the bundled robot MJCFs (stripping
visual mesh/texture references so external ``.STL``/``.obj`` downloads are never required
for motion-store construction) and computes all 14 canonical 50 Hz ``unilab.sonic.motion``
fields for any registered ``RobotSpec`` (Unitree G1 29-DoF or EngineAI T800 25-DoF).
"""

from __future__ import annotations

import csv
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
    src = Path(xml_path).expanduser().resolve(strict=True) if xml_path is not None else bundled_robot_xml_path(spec)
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


def angular_velocity_wxyz(quat_wxyz: np.ndarray, fps: float = 50.0) -> np.ndarray:
    """Compute world-frame angular velocity ``(T, ..., 3)`` from unit wxyz quaternions.

    Uses exact SO(3) log map on adjacent steps ``dq_t = q_{t+1} * conj(q_t)`` with central
    averaging on interior frames and one-sided values at endpoints (matching ``store_v2.py``).
    """
    q = ensure_quat_continuity(quat_wxyz)
    n = q.shape[0]
    if n < 2:
        raise ValueError("At least 2 frames are required to compute angular velocity")
    dq = _quat_mul_wxyz(q[1:], _quat_conj_wxyz(q[:-1]))
    dq = np.where(dq[..., :1] < 0.0, -dq, dq)
    v = dq[..., 1:]
    v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(v_norm, np.clip(dq[..., :1], -1.0, 1.0))
    safe_norm = np.where(v_norm > 1e-10, v_norm, 1.0)
    rotvec = np.where(v_norm > 1e-10, angle * (v / safe_norm), 2.0 * v)
    step_vel = float(fps) * rotvec  # (T-1, ..., 3)
    if n == 2:
        return np.concatenate([step_vel, step_vel], axis=0)
    return np.concatenate([step_vel[:1], 0.5 * (step_vel[1:] + step_vel[:-1]), step_vel[-1:]], axis=0)


def resample_joint_trajectory(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    *,
    src_fps: float,
    dst_fps: float = 50.0,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample ``(root_pos, root_quat_wxyz, joint_pos)`` onto exact ``dst_fps`` grid.

    Applies optional integer ``stride`` first (e.g. ``stride=4`` on 120 Hz BONES-SEED CSVs
    -> 30 Hz intermediate), then duration-preserving linear + SLERP resampling to ``dst_fps``
    with ``N_dst = floor((N_src - 1) * dst_fps / eff_src_fps) + 1`` (zero extrapolation).
    """
    if stride < 1 or isinstance(stride, bool):
        raise ValueError(f"stride must be an integer >= 1, got {stride!r}")
    if not math.isfinite(src_fps) or src_fps <= 0.0:
        raise ValueError(f"src_fps must be positive finite, got {src_fps!r}")
    if not math.isfinite(dst_fps) or dst_fps <= 0.0:
        raise ValueError(f"dst_fps must be positive finite, got {dst_fps!r}")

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
    """
    if abs(float(fps) - 50.0) > 1e-6:
        raise ValueError(f"Canonical motion store requires fps=50.0, got {fps!r}")
    rp = np.asarray(root_pos, dtype=np.float64)
    rq = ensure_quat_continuity(root_quat_wxyz)
    jp = np.asarray(joint_pos, dtype=np.float64)

    n = int(rp.shape[0])
    if n < 3:
        raise ValueError(f"Need at least 3 frames for finite-difference velocities, got {n}")
    if rp.shape != (n, 3) or rq.shape != (n, 4) or jp.shape != (n, spec.dof):
        raise ValueError(
            f"Shape mismatch for {spec.name} (dof={spec.dof}): "
            f"root_pos={rp.shape}, root_quat={rq.shape}, joint_pos={jp.shape}"
        )
    if not (np.isfinite(rp).all() and np.isfinite(rq).all() and np.isfinite(jp).all()):
        raise ValueError("Non-finite values in input pose/joint trajectory")

    mj_model = model if model is not None else load_kinematics_model(spec, xml_path=xml_path)
    mj_data = mujoco.MjData(mj_model)
    body_ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.bodies]

    body_pos = np.empty((n, len(body_ids), 3), dtype=np.float64)
    body_quat = np.empty((n, len(body_ids), 4), dtype=np.float64)
    for t in range(n):
        mj_data.qpos[0:3] = rp[t]
        mj_data.qpos[3:7] = rq[t]
        mj_data.qpos[7 : 7 + spec.dof] = jp[t]
        mujoco.mj_kinematics(mj_model, mj_data)
        body_pos[t] = mj_data.xpos[body_ids]
        body_quat[t] = mj_data.xquat[body_ids]

    body_quat = ensure_quat_continuity(body_quat)
    dt = 1.0 / float(fps)

    # Root body is bodies[0]; using FK root keeps root_* consistent with body_*[0].
    root_pos_fk = body_pos[:, 0, :]
    root_quat_fk = body_quat[:, 0, :]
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


def load_csv_trajectory(
    csv_path: str | Path,
    spec: RobotSpec,
    *,
    quat_order: str = "xyzw",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a numeric ``(T, 7 + D)`` CSV trajectory ``[root_pos(3), root_quat(4), joint_pos(D)]``.

    Supports optional text header lines and configurable root quaternion ordering
    (``xyzw`` default for upstream LAFAN1/Unitree CSVs, or ``wxyz``).
    """
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz', got {quat_order!r}")
    p = Path(csv_path)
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
                    # Skip optional text header row.
                    continue
                raise ValueError(f"Non-numeric CSV row at {p}:{lineno}") from None
            if len(vals) != expected_cols:
                raise ValueError(
                    f"CSV {p}:{lineno} has {len(vals)} columns, expected {expected_cols} "
                    f"(3 root_pos + 4 root_quat + {spec.dof} joints for {spec.name})"
                )
            rows.append(vals)
    if len(rows) < 2:
        raise ValueError(f"CSV {p} has fewer than 2 numeric rows ({len(rows)})")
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
