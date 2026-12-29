"""Zero-trust NumPy-only deployment contract for FlashMimic on Unitree G1 29-DoF.

This module MUST NOT import ``torch``, ``unilab``, ``unisim``, or ``mjwarp``.
It defines the exact canonical joint/motor tables, pure-NumPy quaternion and
rot6 math, 1749D SuperMimic pure-proprioceptive observation builder (with
onboard-IMU t=0 yaw alignment and 10-frame chronological ring buffer),
reference_residual + soft-knee + VFF action decoder, and zero-dependency
FBM1 binary motion-pack codec shared with the C++ ``unitree_rl_lab`` adapter.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 1. Canonical 29-DoF G1 joint orders, motor ratings, and training PD gains
# ---------------------------------------------------------------------------

SONIC_ACTION_DIM = 29
SUPERMIMIC_GOAL_FRAMES = 10
SUPERMIMIC_GOAL_FRAME_DIM = 3 + 6 + 3 + 3 + 29 + 29  # 73
SUPERMIMIC_GOAL_DIM = SUPERMIMIC_GOAL_FRAMES * SUPERMIMIC_GOAL_FRAME_DIM  # 730
ACTOR_OBS_DIM = 1749
HISTORY_LENGTH = 10

# Canonical SDK / MuJoCo / Entity joint order (0..28).
SONIC_JOINT_ORDER: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# IsaacLab BFS interleaved policy joint order (0..28).
SONIC_POLICY_JOINT_ORDER: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)

# Maps policy index i -> SDK index joint_ids_map[i] (identical to unitree_rl_lab joint_ids_map).
SONIC_POLICY_TO_JOINT: tuple[int, ...] = tuple(
    SONIC_JOINT_ORDER.index(name) for name in SONIC_POLICY_JOINT_ORDER
)
SONIC_JOINT_IDS_MAP: tuple[int, ...] = SONIC_POLICY_TO_JOINT

# Maps SDK index j -> policy index joint_to_policy[j].
SONIC_JOINT_TO_POLICY: tuple[int, ...] = tuple(
    SONIC_POLICY_JOINT_ORDER.index(name) for name in SONIC_JOINT_ORDER
)

POLICY_TO_JOINT_ARR = np.asarray(SONIC_POLICY_TO_JOINT, dtype=np.int64)
JOINT_TO_POLICY_ARR = np.asarray(SONIC_JOINT_TO_POLICY, dtype=np.int64)

# From src/flashmimic/assets/g1/locomotion_task.xml keyframe "stand" (SDK order).
SONIC_DEFAULT_JOINT_POS_SDK = np.asarray(
    [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        0.0, 0.0, 0.0,
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)
SONIC_DEFAULT_JOINT_POS_POLICY = SONIC_DEFAULT_JOINT_POS_SDK[POLICY_TO_JOINT_ARR].copy()

# Exact canonical G1 training PD gains and motor effort limits from g1_flashmimic.xml (SDK order).
# Note: g1_flashmimic.xml assigns 7520-22 (139 Nm, kp=99.098) to hip_pitch, whereas
# unitree_rl_lab's dance_102 deploy.yaml uses 7520-14 (88 Nm, kp=40.2) on hip_pitch.
SONIC_KP_SDK = np.asarray(
    [
        99.098, 99.098, 40.179, 99.098, 28.501, 28.501,
        99.098, 99.098, 40.179, 99.098, 28.501, 28.501,
        40.179, 28.501, 28.501,
        14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778,
        14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778,
    ],
    dtype=np.float32,
)
SONIC_KD_SDK = np.asarray(
    [
        6.309, 6.309, 2.558, 6.309, 1.814, 1.814,
        6.309, 6.309, 2.558, 6.309, 1.814, 1.814,
        2.558, 1.814, 1.814,
        0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068,
        0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068,
    ],
    dtype=np.float32,
)
SONIC_TORQUE_LIMIT_SDK = np.asarray(
    [
        139.0, 139.0, 88.0, 139.0, 50.0, 50.0,
        139.0, 139.0, 88.0, 139.0, 50.0, 50.0,
        88.0, 50.0, 50.0,
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
    ],
    dtype=np.float32,
)
# Official Unitree G1-29DoF Rev 1.0 (g1_29dof_rev_1_0) Mode 5 rated motor limits (Nm, SDK order).
# Ankles pitch/roll (4,5,10,11) and waist roll/pitch (13,14) are 35 Nm (distinct from Mode 12 50 Nm).
G1_HW_TORQUE_REVISION = "g1_29dof_rev_1_0"
G1_HW_KNOWN_TORQUE_REVISIONS: tuple[str, ...] = (G1_HW_TORQUE_REVISION,)
G1_SIM_MODE12_TORQUE_REVISION = "simulation_mode12"
G1_HW_HIP_PITCH_INDICES: tuple[int, int] = (0, 6)
G1_HW_HIP_PITCH_139NM = 139.0
G1_HW_JOINT_LIMIT_ENVELOPE_TOL_RAD = 1e-4
RELAXED_ORIENTATION_WARN_RAD = 1.5708  # ~pi/2 rad (90 deg) advisory warning threshold
IMU_QUAT_NORM_MIN = 0.95
IMU_QUAT_NORM_MAX = 1.05
_FLOAT32_MAX = float(np.finfo(np.float32).max)
G1_HW_TORQUE_LIMIT_SDK = np.asarray(
    [
        88.0, 139.0, 88.0, 139.0, 35.0, 35.0,
        88.0, 139.0, 88.0, 139.0, 35.0, 35.0,
        88.0, 35.0, 35.0,
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
    ],
    dtype=np.float32,
)


def _check_finite_float(val: Any, *, context: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{context} must be a finite numeric scalar, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > _FLOAT32_MAX:
        raise ValueError(f"{context} must be finite and representable in float32, got {val!r}")
    return fv


def validate_imu_and_orientation(
    pelvis_quat_wxyz: Sequence[float] | np.ndarray,
    pelvis_ang_vel_b: Sequence[float] | np.ndarray,
    bad_orientation_limit_rad: float | None,
) -> tuple[bool, float, str | None]:
    """Validate finite gyro, usable quaternion norm, and (when limit > 0) bounded tilt.

    Matches C++17 ``check_imu_and_orientation``:
      - Broken / non-finite / zero-norm IMU ALWAYS faults even if tilt guard is disabled.
      - Setting ``bad_orientation_limit_rad`` to ``None`` or ``<= 0.0`` disables tilt termination
        so backflips, prone/supine, and ground get-up motions can run cleanly (use overhead hoist).
    """
    q = np.asarray(pelvis_quat_wxyz, dtype=np.float64).reshape(4)
    w = np.asarray(pelvis_ang_vel_b, dtype=np.float64).reshape(3)
    if not bool(np.all(np.isfinite(w))):
        return False, float("nan"), "non-finite IMU gyroscope component"
    if not bool(np.all(np.isfinite(q))):
        return False, float("nan"), "non-finite IMU quaternion component"
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < IMU_QUAT_NORM_MIN or norm > IMU_QUAT_NORM_MAX:
        return False, float("nan"), f"IMU quaternion norm {norm:.6f} outside usable range [0.95, 1.05]"
    q_unit = (q / norm).astype(np.float32)
    g_b = quat_apply_inverse(q_unit, np.asarray([0.0, 0.0, -1.0], dtype=np.float32))
    if not bool(np.all(np.isfinite(g_b))):
        return False, float("nan"), "non-finite projected gravity vector"
    gz = float(np.clip(-float(g_b[2]), -1.0, 1.0))
    tilt_rad = abs(math.acos(gz))
    if not math.isfinite(tilt_rad):
        return False, float("nan"), "non-finite IMU tilt computation"
    if bad_orientation_limit_rad is None:
        return True, tilt_rad, None
    limit = float(bad_orientation_limit_rad)
    if not math.isfinite(limit):
        return False, tilt_rad, f"non-finite bad_orientation_limit_rad={bad_orientation_limit_rad!r}"
    if limit <= 0.0:
        return True, tilt_rad, None
    if tilt_rad > limit:
        return (
            False,
            tilt_rad,
            f"IMU tilt {tilt_rad:.4f} rad ({math.degrees(tilt_rad):.1f} deg) exceeds "
            f"bad_orientation_limit_rad={limit:.4f} (set bad_orientation_limit_rad: 0 or null "
            f"for backflips / ground get-up with overhead hoist)",
        )
    return True, tilt_rad, None


# Exact joint limits from g1_flashmimic.xml (SDK order, rad).
SONIC_JOINT_LIMIT_LOW_SDK = np.asarray(
    [
        -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618,
        -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618,
        -2.618, -0.52, -0.52,
        -3.0892, -1.5882, -2.618, -1.0472, -1.97222, -1.61443, -1.61443,
        -3.0892, -2.2515, -2.618, -1.0472, -1.97222, -1.61443, -1.61443,
    ],
    dtype=np.float32,
)
SONIC_JOINT_LIMIT_HIGH_SDK = np.asarray(
    [
        2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
        2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
        2.618, 0.52, 0.52,
        2.6704, 2.2515, 2.618, 2.0944, 1.97222, 1.61443, 1.61443,
        2.6704, 1.5882, 2.618, 2.0944, 1.97222, 1.61443, 1.61443,
    ],
    dtype=np.float32,
)


def compute_sonic_action_scale_policy() -> np.ndarray:
    """Return exact canonical G1 training action scale in ``SONIC_POLICY_JOINT_ORDER``."""
    natural_frequency = 10.0 * 2.0 * math.pi
    stiffness_5020 = 0.003609725 * natural_frequency**2
    stiffness_7520_14 = 0.010177520 * natural_frequency**2
    stiffness_7520_22 = 0.025101925 * natural_frequency**2
    stiffness_4010 = 0.00425 * natural_frequency**2
    values: dict[str, float] = {}
    for side in ("left", "right"):
        values[f"{side}_hip_pitch_joint"] = 0.25 * 139.0 / stiffness_7520_22
        values[f"{side}_hip_roll_joint"] = 0.25 * 139.0 / stiffness_7520_22
        values[f"{side}_hip_yaw_joint"] = 0.25 * 88.0 / stiffness_7520_14
        values[f"{side}_knee_joint"] = 0.25 * 139.0 / stiffness_7520_22
        values[f"{side}_ankle_pitch_joint"] = 0.25 * 50.0 / (2.0 * stiffness_5020)
        values[f"{side}_ankle_roll_joint"] = 0.25 * 50.0 / (2.0 * stiffness_5020)
        values[f"{side}_shoulder_pitch_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_shoulder_roll_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_shoulder_yaw_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_elbow_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_wrist_roll_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_wrist_pitch_joint"] = 0.25 * 5.0 / stiffness_4010
        values[f"{side}_wrist_yaw_joint"] = 0.25 * 5.0 / stiffness_4010
    values["waist_yaw_joint"] = 0.25 * 88.0 / stiffness_7520_14
    values["waist_roll_joint"] = 0.25 * 50.0 / (2.0 * stiffness_5020)
    values["waist_pitch_joint"] = 0.25 * 50.0 / (2.0 * stiffness_5020)
    return np.asarray([values[name] for name in SONIC_POLICY_JOINT_ORDER], dtype=np.float32)


SONIC_ACTION_SCALE_POLICY = compute_sonic_action_scale_policy()
SONIC_ACTION_SCALE_SDK = SONIC_ACTION_SCALE_POLICY[JOINT_TO_POLICY_ARR].copy()

# 8-term 1749D pure-proprioceptive actor layout.
ACTOR_OBS_LAYOUT: tuple[tuple[str, int, int, int], ...] = (
    # (name, frame_dim, history_length, total_dim)
    ("base_ang_vel", 3, 10, 30),
    ("joint_pos", 29, 10, 290),
    ("joint_vel", 29, 10, 290),
    ("actions", 29, 10, 290),
    ("gravity_dir", 3, 10, 30),
    ("root_rotation", 6, 10, 60),
    ("reference_joint_pos", 29, 1, 29),
    ("goal", 730, 1, 730),
)
assert sum(item[3] for item in ACTOR_OBS_LAYOUT) == ACTOR_OBS_DIM

SLICE_BASE_ANG_VEL = slice(0, 30)
SLICE_JOINT_POS = slice(30, 320)
SLICE_JOINT_POS_NEWEST = slice(320 - 29, 320)
SLICE_JOINT_VEL = slice(320, 610)
SLICE_ACTIONS = slice(610, 900)
SLICE_GRAVITY_DIR = slice(900, 930)
SLICE_ROOT_ROTATION = slice(930, 990)
SLICE_REFERENCE_JOINT_POS = slice(990, 1019)
SLICE_GOAL = slice(1019, 1749)
# Inside goal frame 0 (t+1): [dpos(3), rot6(6), lin_vel(3), ang_vel(3), q(29), 0.1*dq(29)]
SLICE_VFF_DQ_SCALED = slice(1019 + 44, 1019 + 73)  # 1063:1092


# ---------------------------------------------------------------------------
# 2. Pure-NumPy wxyz quaternion & rot6 math (matching unisim.utils.math)
# ---------------------------------------------------------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return (q / np.maximum(norm, np.float32(1e-12))).astype(np.float32)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    ).astype(np.float32)


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    w = q[..., 0]
    x, y, z = q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.stack(
        (
            vx + w * tx + y * tz - z * ty,
            vy + w * ty + z * tx - x * tz,
            vz + w * tz + x * ty - y * tx,
        ),
        axis=-1,
    ).astype(np.float32)


def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    w = q[..., 0]
    x, y, z = q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.stack(
        (
            vx - w * tx + y * tz - z * ty,
            vy - w * ty + z * tx - x * tz,
            vz - w * tz + x * ty - y * tx,
        ),
        axis=-1,
    ).astype(np.float32)


def quat_to_rot6(q: np.ndarray) -> np.ndarray:
    """First two columns of rotation matrix, flattened row-major: [R00,R01,R10,R11,R20,R21]."""
    q = np.asarray(q, dtype=np.float32)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack(
        (
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
        ),
        axis=-1,
    ).astype(np.float32)


def yaw_only_quat(q: np.ndarray) -> np.ndarray:
    """Extract pure z-axis heading quaternion from wxyz quaternion."""
    q = np.asarray(q, dtype=np.float32)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    half = 0.5 * np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = np.zeros_like(half)
    return np.stack((np.cos(half), zero, zero, np.sin(half)), axis=-1).astype(np.float32)


def compute_yaw_alignment_quat(robot_quat_0_wxyz: np.ndarray, ref_quat_0_wxyz: np.ndarray) -> np.ndarray:
    """Compute yaw-only alignment q_align = yaw(q_robot_0) * conj(yaw(q_ref_0)).

    Multiplying reference world orientations by q_align aligns the reference
    trajectory's initial heading to the robot's onboard IMU heading at t=0
    while preserving true physical gravity roll/pitch (zero mocap required).
    """
    q_robot_yaw = yaw_only_quat(quat_normalize(robot_quat_0_wxyz))
    q_ref_yaw = yaw_only_quat(quat_normalize(ref_quat_0_wxyz))
    return quat_normalize(quat_mul(q_robot_yaw, quat_conjugate(q_ref_yaw)))


def quat_to_rpy_xyz(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion(s) to ZYX/intrinsic-roll-pitch-yaw [roll, pitch, yaw] in rad."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.stack((roll, pitch, yaw), axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. SuperMimic 730D goal computation (pure NumPy, reference-only)
# ---------------------------------------------------------------------------

def _validate_future_frame_offsets(raw_offsets: Sequence[int] | np.ndarray) -> list[int]:
    if isinstance(raw_offsets, np.ndarray):
        if raw_offsets.ndim != 1:
            raise ValueError(
                f"future_frame_offsets must be 1-D of length {SUPERMIMIC_GOAL_FRAMES}, got {raw_offsets.shape}"
            )
        raw_offsets = raw_offsets.tolist()
    if isinstance(raw_offsets, (str, bytes)) or not isinstance(raw_offsets, Sequence):
        raise TypeError(
            f"future_frame_offsets must be a sequence of ints, got {type(raw_offsets).__name__}"
        )
    if len(raw_offsets) != SUPERMIMIC_GOAL_FRAMES:
        raise ValueError(
            f"future_frame_offsets must have length {SUPERMIMIC_GOAL_FRAMES}, got {len(raw_offsets)}"
        )
    offsets: list[int] = []
    for idx, raw in enumerate(raw_offsets):
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise TypeError(f"future_frame_offsets[{idx}] must be an int, got {raw!r}")
        val = int(raw)
        if val < 1:
            raise ValueError(
                f"future_frame_offsets[{idx}] must be >= 1 (1-indexed future frames), got {val}"
            )
        if offsets and val <= offsets[-1]:
            raise ValueError(
                f"future_frame_offsets must be strictly increasing, got {list(raw_offsets)}"
            )
        offsets.append(val)
    return offsets


def extract_future_frame_offsets(
    run_config: Mapping[str, Any] | None,
    *,
    fps: float = 50.0,
) -> list[int]:
    """Extract 1-indexed 10-frame supermimic_goal offsets from run_config (default [1..10])."""
    if not isinstance(run_config, Mapping):
        return list(range(1, SUPERMIMIC_GOAL_FRAMES + 1))
    cfg = run_config.get("config", run_config)
    env = cfg.get("env", {}) if isinstance(cfg, Mapping) else {}
    commands = env.get("commands", {}) if isinstance(env, Mapping) else {}
    motion = commands.get("motion", {}) if isinstance(commands, Mapping) else {}
    params = motion.get("params", {}) if isinstance(motion, Mapping) else {}
    raw_offsets = params.get("future_frame_offsets") if isinstance(params, Mapping) else None
    dt = params.get("supermimic_goal_dt") if isinstance(params, Mapping) else None
    if raw_offsets is None and isinstance(run_config.get("flashmimic"), Mapping):
        raw_offsets = run_config["flashmimic"].get("future_frame_offsets")
    if raw_offsets is not None:
        if dt is not None and abs(float(dt) - 0.02) > 1e-9:
            raise ValueError(
                "Cannot combine explicit future_frame_offsets with non-default supermimic_goal_dt"
            )
        return _validate_future_frame_offsets(raw_offsets)
    dt_val = 0.02 if dt is None else dt
    if isinstance(dt_val, bool) or not isinstance(dt_val, (int, float)) or not 0.02 <= float(dt_val) <= 0.2:
        raise ValueError("supermimic_goal_dt must be None or in [0.02, 0.2] s")
    steps = float(dt_val) * float(fps)
    step = int(round(steps))
    if step < 1 or abs(steps - step) > 1e-6:
        raise ValueError(f"SuperMimic goal needs integral control-step frames, fps={fps}")
    return [step * k for k in range(1, SUPERMIMIC_GOAL_FRAMES + 1)]


def compute_supermimic_goal_at_frame(
    frame_idx: int,
    root_pos_w: np.ndarray,
    root_quat_w: np.ndarray,
    root_lin_vel_w: np.ndarray,
    root_ang_vel_w: np.ndarray,
    joint_pos_policy: np.ndarray,
    joint_vel_policy: np.ndarray,
    *,
    frame_step: int = 1,
    future_frame_offsets: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Compute 730D SuperMimic goal vector for a single clip frame index."""
    num_frames = int(root_pos_w.shape[0])
    last = num_frames - 1
    t0 = min(max(int(frame_idx), 0), last)
    if future_frame_offsets is None:
        offsets_arr = np.arange(1, SUPERMIMIC_GOAL_FRAMES + 1, dtype=np.int64) * int(frame_step)
    else:
        offsets_arr = np.asarray(_validate_future_frame_offsets(future_frame_offsets), dtype=np.int64)
    future_idx = np.minimum(t0 + offsets_arr, last)

    heading = yaw_only_quat(root_quat_w[t0])
    inv_heading = quat_conjugate(heading)
    inv_heading_b = np.broadcast_to(inv_heading, (SUPERMIMIC_GOAL_FRAMES, 4))

    f_pos = root_pos_w[future_idx]
    f_quat = root_quat_w[future_idx]
    inv_f_quat = quat_conjugate(f_quat)

    dpos = quat_apply(inv_heading_b, f_pos - root_pos_w[t0 : t0 + 1])
    rot6 = quat_to_rot6(quat_mul(inv_heading_b, f_quat))
    lin_vel = quat_apply(inv_f_quat, root_lin_vel_w[future_idx])
    ang_vel = quat_apply(inv_f_quat, root_ang_vel_w[future_idx])
    q_fut = joint_pos_policy[future_idx]
    dq_fut_scaled = joint_vel_policy[future_idx] * np.float32(0.1)

    features = np.concatenate((dpos, rot6, lin_vel, ang_vel, q_fut, dq_fut_scaled), axis=-1)
    return features.reshape(SUPERMIMIC_GOAL_DIM).astype(np.float32, copy=False)


def compute_supermimic_goal_sequence(
    root_pos_w: np.ndarray,
    root_quat_w: np.ndarray,
    root_lin_vel_w: np.ndarray,
    root_ang_vel_w: np.ndarray,
    joint_pos_policy: np.ndarray,
    joint_vel_policy: np.ndarray,
    *,
    frame_step: int = 1,
    future_frame_offsets: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized 730D SuperMimic goal computation for all T frames in a clip."""
    num_frames = int(root_pos_w.shape[0])
    out = np.empty((num_frames, SUPERMIMIC_GOAL_DIM), dtype=np.float32)
    for t in range(num_frames):
        out[t] = compute_supermimic_goal_at_frame(
            t,
            root_pos_w,
            root_quat_w,
            root_lin_vel_w,
            root_ang_vel_w,
            joint_pos_policy,
            joint_vel_policy,
            frame_step=frame_step,
            future_frame_offsets=future_frame_offsets,
        )
    return out


# ---------------------------------------------------------------------------
# 4. Standalone 1749D Observation Builder (history_length=10, IMU yaw align)
# ---------------------------------------------------------------------------

class _HistoryRingBuffer:
    """Matches unilab.managers._buffers.CircularBuffer chronological order & reset backfill."""

    def __init__(self, history_length: int, frame_dim: int) -> None:
        self.history_length = int(history_length)
        self.frame_dim = int(frame_dim)
        self._buf: deque[np.ndarray] = deque(maxlen=self.history_length)

    def reset(self, first_frame: np.ndarray) -> None:
        frame = np.asarray(first_frame, dtype=np.float32).reshape(self.frame_dim).copy()
        self._buf.clear()
        for _ in range(self.history_length):
            self._buf.append(frame.copy())

    def append(self, frame: np.ndarray) -> None:
        arr = np.asarray(frame, dtype=np.float32).reshape(self.frame_dim).copy()
        if not self._buf:
            self.reset(arr)
        else:
            self._buf.append(arr)

    def flatten(self) -> np.ndarray:
        # Chronological oldest -> newest: [t-(H-1), ..., t-1, t].
        return np.concatenate(list(self._buf), axis=0).astype(np.float32, copy=False)


class FlashMimicObsBuilder:
    """Zero-trust standalone 1749D actor observation builder.

    Pure proprioception + onboard pelvis IMU (wxyz) + reference motion frame.
    Zero linear velocity, zero root height, zero mocap / external localization.
    """

    def __init__(
        self,
        *,
        default_joint_pos_sdk: np.ndarray | None = None,
        action_clip_value: float = 20.0,
        enable_yaw_alignment: bool = True,
    ) -> None:
        self.default_joint_pos_sdk = (
            SONIC_DEFAULT_JOINT_POS_SDK.copy()
            if default_joint_pos_sdk is None
            else np.asarray(default_joint_pos_sdk, dtype=np.float32).reshape(29).copy()
        )
        self.action_clip_value = float(action_clip_value)
        self.enable_yaw_alignment = bool(enable_yaw_alignment)
        self.q_align = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        self._hist_ang_vel = _HistoryRingBuffer(HISTORY_LENGTH, 3)
        self._hist_joint_pos = _HistoryRingBuffer(HISTORY_LENGTH, 29)
        self._hist_joint_vel = _HistoryRingBuffer(HISTORY_LENGTH, 29)
        self._hist_actions = _HistoryRingBuffer(HISTORY_LENGTH, 29)
        self._hist_gravity = _HistoryRingBuffer(HISTORY_LENGTH, 3)
        self._hist_root_rot = _HistoryRingBuffer(HISTORY_LENGTH, 6)
        self._initialized = False

    def _compute_single_frame_terms(
        self,
        *,
        pelvis_quat_wxyz: np.ndarray,
        pelvis_ang_vel_b: np.ndarray,
        joint_pos_sdk: np.ndarray,
        joint_vel_sdk: np.ndarray,
        last_physical_action_policy: np.ndarray,
        ref_root_quat_wxyz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_robot = np.asarray(pelvis_quat_wxyz, dtype=np.float32).reshape(4)
        ang_vel = np.asarray(pelvis_ang_vel_b, dtype=np.float32).reshape(3)
        q_sdk = np.asarray(joint_pos_sdk, dtype=np.float32).reshape(29)
        dq_sdk = np.asarray(joint_vel_sdk, dtype=np.float32).reshape(29)
        last_u = np.clip(
            np.asarray(last_physical_action_policy, dtype=np.float32).reshape(29),
            -self.action_clip_value,
            self.action_clip_value,
        )
        q_ref = np.asarray(ref_root_quat_wxyz, dtype=np.float32).reshape(4)

        joint_pos_rel_pol = (q_sdk - self.default_joint_pos_sdk)[POLICY_TO_JOINT_ARR]
        joint_vel_rel_pol = dq_sdk[POLICY_TO_JOINT_ARR]
        gravity_b = quat_apply_inverse(q_robot, np.asarray([0.0, 0.0, -1.0], dtype=np.float32))
        q_ref_aligned = quat_mul(self.q_align, q_ref) if self.enable_yaw_alignment else q_ref
        root_rot6 = quat_to_rot6(quat_mul(quat_conjugate(q_robot), q_ref_aligned))
        return ang_vel, joint_pos_rel_pol, joint_vel_rel_pol, last_u, gravity_b, root_rot6

    def reset(
        self,
        *,
        pelvis_quat_wxyz: np.ndarray,
        pelvis_ang_vel_b: np.ndarray,
        joint_pos_sdk: np.ndarray,
        joint_vel_sdk: np.ndarray,
        ref_root_quat_wxyz: np.ndarray,
        ref_joint_pos_policy: np.ndarray,
        goal_vec: np.ndarray,
        last_physical_action_policy: np.ndarray | None = None,
    ) -> np.ndarray:
        """Reset ring buffers (backfilling 10 copies of frame 0) and lock t=0 IMU yaw alignment."""
        if self.enable_yaw_alignment:
            self.q_align = compute_yaw_alignment_quat(pelvis_quat_wxyz, ref_root_quat_wxyz)
        else:
            self.q_align = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        last_u = (
            np.zeros(29, dtype=np.float32)
            if last_physical_action_policy is None
            else np.asarray(last_physical_action_policy, dtype=np.float32).reshape(29)
        )
        ang_vel, q_rel, dq_rel, u_clip, grav, root_rot6 = self._compute_single_frame_terms(
            pelvis_quat_wxyz=pelvis_quat_wxyz,
            pelvis_ang_vel_b=pelvis_ang_vel_b,
            joint_pos_sdk=joint_pos_sdk,
            joint_vel_sdk=joint_vel_sdk,
            last_physical_action_policy=last_u,
            ref_root_quat_wxyz=ref_root_quat_wxyz,
        )
        self._hist_ang_vel.reset(ang_vel)
        self._hist_joint_pos.reset(q_rel)
        self._hist_joint_vel.reset(dq_rel)
        self._hist_actions.reset(u_clip)
        self._hist_gravity.reset(grav)
        self._hist_root_rot.reset(root_rot6)
        self._initialized = True
        return self._assemble(ref_joint_pos_policy, goal_vec)

    def update(
        self,
        *,
        pelvis_quat_wxyz: np.ndarray,
        pelvis_ang_vel_b: np.ndarray,
        joint_pos_sdk: np.ndarray,
        joint_vel_sdk: np.ndarray,
        last_physical_action_policy: np.ndarray,
        ref_root_quat_wxyz: np.ndarray,
        ref_joint_pos_policy: np.ndarray,
        goal_vec: np.ndarray,
    ) -> np.ndarray:
        """Push one 50 Hz proprioceptive frame and assemble the 1749D actor observation."""
        if not self._initialized:
            return self.reset(
                pelvis_quat_wxyz=pelvis_quat_wxyz,
                pelvis_ang_vel_b=pelvis_ang_vel_b,
                joint_pos_sdk=joint_pos_sdk,
                joint_vel_sdk=joint_vel_sdk,
                ref_root_quat_wxyz=ref_root_quat_wxyz,
                ref_joint_pos_policy=ref_joint_pos_policy,
                goal_vec=goal_vec,
                last_physical_action_policy=last_physical_action_policy,
            )
        ang_vel, q_rel, dq_rel, u_clip, grav, root_rot6 = self._compute_single_frame_terms(
            pelvis_quat_wxyz=pelvis_quat_wxyz,
            pelvis_ang_vel_b=pelvis_ang_vel_b,
            joint_pos_sdk=joint_pos_sdk,
            joint_vel_sdk=joint_vel_sdk,
            last_physical_action_policy=last_physical_action_policy,
            ref_root_quat_wxyz=ref_root_quat_wxyz,
        )
        self._hist_ang_vel.append(ang_vel)
        self._hist_joint_pos.append(q_rel)
        self._hist_joint_vel.append(dq_rel)
        self._hist_actions.append(u_clip)
        self._hist_gravity.append(grav)
        self._hist_root_rot.append(root_rot6)
        return self._assemble(ref_joint_pos_policy, goal_vec)

    def _assemble(self, ref_joint_pos_policy: np.ndarray, goal_vec: np.ndarray) -> np.ndarray:
        ref_q = np.asarray(ref_joint_pos_policy, dtype=np.float32).reshape(29)
        goal = np.asarray(goal_vec, dtype=np.float32).reshape(SUPERMIMIC_GOAL_DIM)
        obs = np.concatenate(
            (
                self._hist_ang_vel.flatten(),
                self._hist_joint_pos.flatten(),
                self._hist_joint_vel.flatten(),
                self._hist_actions.flatten(),
                self._hist_gravity.flatten(),
                self._hist_root_rot.flatten(),
                ref_q,
                goal,
            ),
            axis=0,
        ).astype(np.float32, copy=False)
        if obs.shape != (ACTOR_OBS_DIM,):
            raise RuntimeError(f"Expected 1749D obs, got {obs.shape}")
        return obs


# ---------------------------------------------------------------------------
# 5. Reference-Residual + Soft-Knee + VFF Action Decoder (+ Hardware Safety)
# ---------------------------------------------------------------------------

# Default hardware safety guardrail fault thresholds (shared bit-for-bit with C++17).
DEFAULT_JOINT_POS_FAULT_TOLERANCE_RAD = 0.25
DEFAULT_MAX_CONSECUTIVE_EMPTY_INTERSECTION_STEPS = 5


@dataclass(frozen=True)
class ActionDecoderConfig:
    normalized_action_mode: str = "reference_residual"
    normalized_action_gain: float = 2.25
    normalized_action_gain_max: float | None = 4.5
    normalized_action_atanh_bound: float | None = None
    normalized_action_gain_max_gate: str | None = None
    reference_velocity_feedforward: float = 0.0637
    action_clip_value: float = 20.0
    # Optional real-hardware safety guardrails (disabled by default for exact Sim2Sim parity).
    enable_joint_limit_clamp: bool = False
    joint_limit_margin_rad: float = 0.02
    enable_torque_guard: bool = False
    torque_guard_ratio: float = 0.90
    use_hw_88nm_hip_pitch_limit: bool = True
    joint_pos_fault_tolerance_rad: float = DEFAULT_JOINT_POS_FAULT_TOLERANCE_RAD
    max_consecutive_empty_intersection_steps: int = DEFAULT_MAX_CONSECUTIVE_EMPTY_INTERSECTION_STEPS
    bad_orientation_limit_rad: float | None = 1.0
    use_sim_mode12_torque_profile: bool = False
    hardware_torque_revision: str | None = G1_HW_TORQUE_REVISION
    joint_limit_low_sdk: tuple[float, ...] | None = None
    joint_limit_high_sdk: tuple[float, ...] | None = None
    torque_limit_model12_sdk: tuple[float, ...] | None = None
    torque_limit_g1_hw_sdk: tuple[float, ...] | None = None
    action_scale_policy: tuple[float, ...] | None = None

    @classmethod
    def from_run_config(cls, cfg: Mapping[str, Any]) -> "ActionDecoderConfig":
        env_cfg = cfg["config"]["env"] if "config" in cfg else cfg["env"]
        act = env_cfg["actions"]["joint_pos"]
        return cls(
            normalized_action_mode=str(act.get("normalized_action_mode", "direct")),
            normalized_action_gain=float(act.get("normalized_action_gain", 20.0)),
            normalized_action_gain_max=(
                None
                if act.get("normalized_action_gain_max") is None
                else float(act["normalized_action_gain_max"])
            ),
            normalized_action_atanh_bound=(
                None
                if act.get("normalized_action_atanh_bound") is None
                else float(act["normalized_action_atanh_bound"])
            ),
            normalized_action_gain_max_gate=act.get("normalized_action_gain_max_gate"),
            reference_velocity_feedforward=float(act.get("reference_velocity_feedforward", 0.0)),
            action_clip_value=float(act.get("action_clip_value", 20.0)),
        )


@dataclass(frozen=True)
class SafeTargetResult:
    joint_pos_target_sdk: np.ndarray  # safe clamped q_target in SDK order (29,)
    estimated_torque_sdk: np.ndarray  # estimated PD torque in SDK order (29,)
    safety_clamped: bool = False
    empty_intersection_clamped: bool = False
    empty_intersection_joint_mask: int = 0
    empty_intersection_joints: tuple[int, ...] = ()
    consecutive_empty_intersection_steps: int = 0
    ok: bool = True
    finite_ok: bool = True
    fault_joint: int = -1
    fault_reason: str | None = None


@dataclass(frozen=True)
class DecodedAction:
    physical_action_policy: np.ndarray  # unclipped u_phys (29,)
    clipped_physical_action_policy: np.ndarray  # executed clipped u in [-clip, clip] -> feeds sonic_last_action (29,)
    joint_pos_target_policy: np.ndarray  # q_target in policy order (29,)
    joint_pos_target_sdk: np.ndarray  # q_target in SDK/MuJoCo order (29,)
    safety_clamped: bool = False
    empty_intersection_clamped: bool = False
    empty_intersection_joint_mask: int = 0
    empty_intersection_joints: tuple[int, ...] = ()
    consecutive_empty_intersection_steps: int = 0


class FlashMimicActionDecoder:
    """Bit-exact NumPy mirror of SonicTensorFlashSACEnv + SonicTensorJointPositionAction."""

    def __init__(
        self,
        cfg: ActionDecoderConfig,
        *,
        default_joint_pos_sdk: np.ndarray | None = None,
        action_scale_policy: np.ndarray | None = None,
        kp_sdk: np.ndarray | None = None,
        kd_sdk: np.ndarray | None = None,
        joint_limit_low_sdk: np.ndarray | None = None,
        joint_limit_high_sdk: np.ndarray | None = None,
        torque_limit_model12_sdk: np.ndarray | None = None,
        torque_limit_g1_hw_sdk: np.ndarray | None = None,
    ) -> None:
        self.cfg = cfg
        self.default_joint_pos_sdk = (
            SONIC_DEFAULT_JOINT_POS_SDK.copy()
            if default_joint_pos_sdk is None
            else np.asarray(default_joint_pos_sdk, dtype=np.float32).reshape(29).copy()
        )
        self.default_joint_pos_policy = self.default_joint_pos_sdk[POLICY_TO_JOINT_ARR].copy()
        eff_scale_pol = action_scale_policy if action_scale_policy is not None else cfg.action_scale_policy
        self.action_scale_policy = (
            SONIC_ACTION_SCALE_POLICY.copy()
            if eff_scale_pol is None
            else np.asarray(eff_scale_pol, dtype=np.float32).reshape(29).copy()
        )
        if not (bool(np.all(np.isfinite(self.action_scale_policy))) and bool(np.all(self.action_scale_policy > 0.0))):
            raise ValueError("action_scale_policy must contain 29 strictly positive finite values")
        self.action_scale_sdk = self.action_scale_policy[JOINT_TO_POLICY_ARR].copy()
        self.kp_sdk = SONIC_KP_SDK.copy() if kp_sdk is None else np.asarray(kp_sdk, dtype=np.float32).reshape(29).copy()
        self.kd_sdk = SONIC_KD_SDK.copy() if kd_sdk is None else np.asarray(kd_sdk, dtype=np.float32).reshape(29).copy()
        eff_jlo = joint_limit_low_sdk if joint_limit_low_sdk is not None else cfg.joint_limit_low_sdk
        eff_jhi = joint_limit_high_sdk if joint_limit_high_sdk is not None else cfg.joint_limit_high_sdk
        eff_m12 = torque_limit_model12_sdk if torque_limit_model12_sdk is not None else cfg.torque_limit_model12_sdk
        eff_hw = torque_limit_g1_hw_sdk if torque_limit_g1_hw_sdk is not None else cfg.torque_limit_g1_hw_sdk
        self.joint_limit_low_sdk = (
            SONIC_JOINT_LIMIT_LOW_SDK.copy()
            if eff_jlo is None
            else np.asarray(eff_jlo, dtype=np.float32).reshape(29).copy()
        )
        self.joint_limit_high_sdk = (
            SONIC_JOINT_LIMIT_HIGH_SDK.copy()
            if eff_jhi is None
            else np.asarray(eff_jhi, dtype=np.float32).reshape(29).copy()
        )
        self.torque_limit_model12_sdk = (
            SONIC_TORQUE_LIMIT_SDK.copy()
            if eff_m12 is None
            else np.asarray(eff_m12, dtype=np.float32).reshape(29).copy()
        )
        self.torque_limit_g1_hw_sdk = (
            G1_HW_TORQUE_LIMIT_SDK.copy()
            if eff_hw is None
            else np.asarray(eff_hw, dtype=np.float32).reshape(29).copy()
        )
        if isinstance(cfg.torque_guard_ratio, bool) or not math.isfinite(float(cfg.torque_guard_ratio)) or float(cfg.torque_guard_ratio) <= 0.0:
            raise ValueError(f"torque_guard_ratio must be finite and > 0, got {cfg.torque_guard_ratio!r}")
        if cfg.normalized_action_mode not in ("reference_residual", "direct"):
            raise ValueError(f"Unsupported normalized_action_mode: {cfg.normalized_action_mode!r}")
        if not math.isfinite(float(cfg.normalized_action_gain)) or float(cfg.normalized_action_gain) <= 0.0:
            raise ValueError(f"normalized_action_gain must be finite and > 0, got {cfg.normalized_action_gain!r}")
        if cfg.normalized_action_gain_max is not None:
            g1 = float(cfg.normalized_action_gain_max)
            if not math.isfinite(g1) or g1 <= 0.0:
                raise ValueError(f"normalized_action_gain_max must be finite and > 0, got {g1!r}")
        if not math.isfinite(float(cfg.action_clip_value)) or float(cfg.action_clip_value) <= 0.0:
            raise ValueError(f"action_clip_value must be finite and > 0, got {cfg.action_clip_value!r}")
        if cfg.normalized_action_atanh_bound is not None:
            ab = float(cfg.normalized_action_atanh_bound)
            if not math.isfinite(ab) or ab <= 0.0 or ab > float(cfg.action_clip_value):
                raise ValueError(
                    f"normalized_action_atanh_bound must be finite and in (0, {float(cfg.action_clip_value)}], got {ab!r}"
                )
        if not math.isfinite(float(cfg.reference_velocity_feedforward)) or float(cfg.reference_velocity_feedforward) < 0.0:
            raise ValueError(
                f"reference_velocity_feedforward must be finite and >= 0, got {cfg.reference_velocity_feedforward!r}"
            )
        if not (bool(np.all(np.isfinite(self.torque_limit_g1_hw_sdk))) and bool(np.all(self.torque_limit_g1_hw_sdk > 0.0))):
            raise ValueError("torque_limit_g1_hw_sdk must contain 29 strictly positive finite values")
        if not (bool(np.all(np.isfinite(self.torque_limit_model12_sdk))) and bool(np.all(self.torque_limit_model12_sdk > 0.0))):
            raise ValueError("torque_limit_model12_sdk must contain 29 strictly positive finite values")
        self.consecutive_empty_intersection_steps: int = 0
        self.empty_intersection_clamped_steps: int = 0
        self.max_consecutive_empty_intersection_steps_seen: int = 0

    def reset_safety_guard_state(self) -> None:
        """Reset stateful safety-guard telemetry counters (mirrors C++17 reset)."""
        self.consecutive_empty_intersection_steps = 0
        self.empty_intersection_clamped_steps = 0
        self.max_consecutive_empty_intersection_steps_seen = 0

    def clamp_and_verify_target_sdk(
        self,
        raw_target_sdk: np.ndarray,
        *,
        current_joint_pos_sdk: np.ndarray | None = None,
        current_joint_vel_sdk: np.ndarray | None = None,
    ) -> SafeTargetResult:
        """Unified final safety checker matching C++17 ``FlashMimicControllerCore::clamp_and_verify_target_sdk``.

        When ``[pos_lo, pos_hi] ∩ [tau_lo, tau_hi]`` is empty due to a transient high-velocity
        impact (``|Kd * dq| > tau_cap``) while all inputs are finite and measured ``q_cur`` stays
        within the hard joint-limit tolerance, prioritizes strict position safety by clamping to the
        safe position boundary closest to the torque window (``pos_hi`` if ``tau_lo > pos_hi``,
        else ``pos_lo``), letting motor drivers saturate braking torque, and records telemetry.

        Hard faults (``ok=False``) trigger on non-finite/invalid inputs or parameters, inverted
        position window (``pos_lo > pos_hi``), measured over-travel outside
        ``[j_low - joint_pos_fault_tolerance_rad, j_high + joint_pos_fault_tolerance_rad]``, or
        consecutive empty-intersection steps exceeding ``max_consecutive_empty_intersection_steps``.
        """
        cfg = self.cfg
        zeros = np.zeros(29, dtype=np.float32)

        def _fault(
            *,
            finite_ok: bool,
            fault_joint: int,
            reason: str,
            empty_mask: int = 0,
            empty_joints: tuple[int, ...] = (),
            consec: int = 0,
        ) -> SafeTargetResult:
            return SafeTargetResult(
                joint_pos_target_sdk=zeros.copy(),
                estimated_torque_sdk=zeros.copy(),
                safety_clamped=False,
                empty_intersection_clamped=False,
                empty_intersection_joint_mask=empty_mask,
                empty_intersection_joints=empty_joints,
                consecutive_empty_intersection_steps=consec,
                ok=False,
                finite_ok=finite_ok,
                fault_joint=fault_joint,
                fault_reason=reason,
            )

        q_raw = np.asarray(raw_target_sdk, dtype=np.float32).reshape(29)
        if cfg.use_sim_mode12_torque_profile or not cfg.use_hw_88nm_hip_pitch_limit:
            tau_rated = self.torque_limit_model12_sdk
        else:
            tau_rated = self.torque_limit_g1_hw_sdk

        margin = np.float32(cfg.joint_limit_margin_rad)
        pos_fault_tol = np.float32(cfg.joint_pos_fault_tolerance_rad)
        ratio = np.float32(cfg.torque_guard_ratio)
        max_consec = cfg.max_consecutive_empty_intersection_steps

        if cfg.enable_joint_limit_clamp:
            if not math.isfinite(float(margin)) or float(margin) < 0.0:
                return _fault(finite_ok=False, fault_joint=-1, reason="invalid joint_limit_margin_rad")
            if not math.isfinite(float(pos_fault_tol)) or float(pos_fault_tol) < 0.0:
                return _fault(
                    finite_ok=False,
                    fault_joint=-1,
                    reason=f"invalid joint_pos_fault_tolerance_rad={cfg.joint_pos_fault_tolerance_rad}",
                )

        if cfg.enable_torque_guard:
            if current_joint_pos_sdk is None or current_joint_vel_sdk is None:
                return _fault(
                    finite_ok=False,
                    fault_joint=-1,
                    reason="torque guard requires current q and dq",
                )
            if (
                isinstance(cfg.torque_guard_ratio, bool)
                or not math.isfinite(float(ratio))
                or float(ratio) <= 0.0
            ):
                return _fault(finite_ok=False, fault_joint=-1, reason="torque_guard_ratio must be finite and > 0.0")
            if isinstance(max_consec, bool) or int(max_consec) < 0:
                return _fault(
                    finite_ok=False,
                    fault_joint=-1,
                    reason=(
                        "invalid max_consecutive_empty_intersection_steps="
                        f"{cfg.max_consecutive_empty_intersection_steps}"
                    ),
                )
            max_consec = int(max_consec)

        q_cur = (
            None
            if current_joint_pos_sdk is None
            else np.asarray(current_joint_pos_sdk, dtype=np.float32).reshape(29)
        )
        dq_cur = (
            None
            if current_joint_vel_sdk is None
            else np.asarray(current_joint_vel_sdk, dtype=np.float32).reshape(29)
        )

        q_out = np.empty(29, dtype=np.float32)
        tau_out = np.zeros(29, dtype=np.float32)
        safety_clamped = False
        empty_mask = 0
        empty_joints_list: list[int] = []
        first_empty_joint = -1

        for j in range(29):
            q_r = q_raw[j]
            kp = self.kp_sdk[j]
            kd = self.kd_sdk[j]
            tau_lim = tau_rated[j]
            q_c = q_cur[j] if q_cur is not None else np.float32(0.0)
            dq_c = dq_cur[j] if dq_cur is not None else np.float32(0.0)

            if (
                not np.isfinite(q_r)
                or (q_cur is not None and not np.isfinite(q_c))
                or (dq_cur is not None and not np.isfinite(dq_c))
                or not np.isfinite(kp)
                or not np.isfinite(kd)
                or not np.isfinite(tau_lim)
                or float(kp) <= 0.0
                or float(kd) < 0.0
                or float(tau_lim) <= 0.0
            ):
                return _fault(
                    finite_ok=False,
                    fault_joint=j,
                    reason=f"non-finite or invalid joint state/parameter on SDK joint {j}",
                )

            lo = np.float32(-np.inf)
            hi = np.float32(np.inf)
            pos_lo = np.float32(-np.inf)
            pos_hi = np.float32(np.inf)
            tau_lo = np.float32(-np.inf)

            if cfg.enable_joint_limit_clamp:
                j_low = self.joint_limit_low_sdk[j]
                j_high = self.joint_limit_high_sdk[j]
                pos_lo = np.float32(j_low + margin)
                pos_hi = np.float32(j_high - margin)
                if not (np.isfinite(pos_lo) and np.isfinite(pos_hi)):
                    return _fault(finite_ok=False, fault_joint=j, reason="invalid joint limits")
                if pos_lo > pos_hi:
                    return _fault(
                        finite_ok=True,
                        fault_joint=j,
                        reason=(
                            f"invalid empty position safety window [{float(pos_lo):.4f}, "
                            f"{float(pos_hi):.4f}] on SDK joint {j}"
                        ),
                    )
                if q_cur is not None:
                    hard_lo = np.float32(j_low - pos_fault_tol)
                    hard_hi = np.float32(j_high + pos_fault_tol)
                    if q_c < hard_lo or q_c > hard_hi:
                        return _fault(
                            finite_ok=True,
                            fault_joint=j,
                            reason=(
                                f"measured joint position q={float(q_c):.4f} rad exceeds hard limit "
                                f"tolerance [{float(hard_lo):.4f}, {float(hard_hi):.4f}] on SDK joint {j}"
                            ),
                        )
                if pos_lo > lo:
                    lo = pos_lo
                if pos_hi < hi:
                    hi = pos_hi

            if cfg.enable_torque_guard:
                tau_cap = np.float32(ratio * tau_lim)
                tau_lo = np.float32(q_c + np.float32(np.float32(kd * dq_c) - tau_cap) / kp)
                tau_hi = np.float32(q_c + np.float32(np.float32(kd * dq_c) + tau_cap) / kp)
                if not (np.isfinite(tau_lo) and np.isfinite(tau_hi)):
                    return _fault(finite_ok=False, fault_joint=j, reason="invalid torque bounds")
                if tau_lo > lo:
                    lo = tau_lo
                if tau_hi < hi:
                    hi = tau_hi

            if lo > hi:
                empty_mask |= 1 << j
                empty_joints_list.append(j)
                if first_empty_joint < 0:
                    first_empty_joint = j
                q_cmd = pos_hi if tau_lo > pos_hi else pos_lo
                safety_clamped = True
            else:
                q_cmd = q_r
                if q_cmd < lo:
                    q_cmd = lo
                    safety_clamped = True
                elif q_cmd > hi:
                    q_cmd = hi
                    safety_clamped = True

            if not np.isfinite(q_cmd):
                return _fault(finite_ok=False, fault_joint=j, reason="non-finite clamped target")

            q_out[j] = q_cmd
            if q_cur is not None and dq_cur is not None:
                tau_raw = np.float32(np.float32(kp * np.float32(q_cmd - q_c)) - np.float32(kd * dq_c))
                tau_out[j] = np.clip(tau_raw, np.float32(-tau_lim), tau_lim)

        empty_joints = tuple(empty_joints_list)
        if empty_mask != 0:
            next_consec = self.consecutive_empty_intersection_steps + 1
            self.consecutive_empty_intersection_steps = next_consec
            if next_consec > max_consec:
                return _fault(
                    finite_ok=True,
                    fault_joint=first_empty_joint,
                    reason=(
                        f"sustained empty intersection for {next_consec} consecutive steps "
                        f"(limit={max_consec}) on SDK joints {list(empty_joints)}"
                    ),
                    empty_mask=empty_mask,
                    empty_joints=empty_joints,
                    consec=next_consec,
                )
            self.empty_intersection_clamped_steps += 1
            if next_consec > self.max_consecutive_empty_intersection_steps_seen:
                self.max_consecutive_empty_intersection_steps_seen = next_consec
            return SafeTargetResult(
                joint_pos_target_sdk=q_out,
                estimated_torque_sdk=tau_out,
                safety_clamped=True,
                empty_intersection_clamped=True,
                empty_intersection_joint_mask=empty_mask,
                empty_intersection_joints=empty_joints,
                consecutive_empty_intersection_steps=next_consec,
                ok=True,
                finite_ok=True,
                fault_joint=-1,
                fault_reason=None,
            )

        self.consecutive_empty_intersection_steps = 0
        return SafeTargetResult(
            joint_pos_target_sdk=q_out,
            estimated_torque_sdk=tau_out,
            safety_clamped=safety_clamped,
            empty_intersection_clamped=False,
            empty_intersection_joint_mask=0,
            empty_intersection_joints=(),
            consecutive_empty_intersection_steps=0,
            ok=True,
            finite_ok=True,
            fault_joint=-1,
            fault_reason=None,
        )

    def decode(
        self,
        normalized_action_policy: np.ndarray,
        *,
        obs_1749: np.ndarray | None = None,
        ref_joint_pos_policy: np.ndarray | None = None,
        ref_joint_vel_next_policy: np.ndarray | None = None,
        current_joint_pos_sdk: np.ndarray | None = None,
        current_joint_vel_sdk: np.ndarray | None = None,
    ) -> DecodedAction:
        a = np.asarray(normalized_action_policy, dtype=np.float32).reshape(29)
        if not np.isfinite(a).all():
            raise ValueError("Normalized actor output contains NaN or Inf")
        a = np.clip(a, -1.0, 1.0)

        cfg = self.cfg
        if cfg.normalized_action_mode == "direct":
            u_phys = (a * np.float32(cfg.normalized_action_gain)).astype(np.float32)
        elif cfg.normalized_action_mode == "reference_residual":
            if obs_1749 is not None:
                obs = np.asarray(obs_1749, dtype=np.float32).reshape(ACTOR_OBS_DIM)
                q_ref = obs[SLICE_REFERENCE_JOINT_POS]
                dq_ref_next = obs[SLICE_VFF_DQ_SCALED] * np.float32(10.0)
                q_rel_newest = obs[SLICE_JOINT_POS_NEWEST]
            else:
                if ref_joint_pos_policy is None:
                    raise ValueError("reference_residual requires obs_1749 or ref_joint_pos_policy")
                q_ref = np.asarray(ref_joint_pos_policy, dtype=np.float32).reshape(29)
                dq_ref_next = (
                    np.zeros(29, dtype=np.float32)
                    if ref_joint_vel_next_policy is None
                    else np.asarray(ref_joint_vel_next_policy, dtype=np.float32).reshape(29)
                )
                q_rel_newest = (
                    (np.asarray(current_joint_pos_sdk, dtype=np.float32).reshape(29) - self.default_joint_pos_sdk)[
                        POLICY_TO_JOINT_ARR
                    ]
                    if current_joint_pos_sdk is not None
                    else np.zeros(29, dtype=np.float32)
                )

            base = (q_ref - self.default_joint_pos_policy) / self.action_scale_policy
            if cfg.reference_velocity_feedforward > 0.0:
                base_with_vff = base + (
                    np.float32(cfg.reference_velocity_feedforward) * dq_ref_next / self.action_scale_policy
                )
            else:
                base_with_vff = base

            g0 = np.float32(cfg.normalized_action_gain)
            if cfg.normalized_action_atanh_bound is None:
                u_phys = base_with_vff + g0 * a
            else:
                bound = np.float32(cfg.normalized_action_atanh_bound)
                residual = g0 * np.arctanh(np.clip(a, -1.0 + 1e-6, 1.0 - 1e-6))
                u_phys = base_with_vff + np.clip(residual, -bound, bound)

            if cfg.normalized_action_gain_max is not None:
                g1 = np.float32(cfg.normalized_action_gain_max)
                outer = (g1 - g0) * a * (a * a)
                if cfg.normalized_action_gain_max_gate == "tracking_error":
                    error = np.abs(q_rel_newest / self.action_scale_policy - base)
                    outer = outer * np.clip(error / g0, 0.0, 1.0)
                u_phys = u_phys + outer
            u_phys = u_phys.astype(np.float32)
        else:
            raise ValueError(f"Unsupported normalized_action_mode: {cfg.normalized_action_mode!r}")

        clip_val = np.float32(cfg.action_clip_value)
        u_clipped = np.clip(u_phys, -clip_val, clip_val).astype(np.float32)

        # Match SonicTensorJointPositionAction: reorder to SDK order, multiply by scale, add default_offset.
        u_sdk = u_clipped[JOINT_TO_POLICY_ARR]
        q_raw_sdk = (self.default_joint_pos_sdk + self.action_scale_sdk * u_sdk).astype(np.float32)
        safe = self.clamp_and_verify_target_sdk(
            q_raw_sdk,
            current_joint_pos_sdk=current_joint_pos_sdk,
            current_joint_vel_sdk=current_joint_vel_sdk,
        )
        if not safe.ok:
            raise ValueError(f"Command safety fault on joint {safe.fault_joint}: {safe.fault_reason}")

        q_target_sdk = safe.joint_pos_target_sdk
        safety_clamped = safe.safety_clamped
        q_target_policy = q_target_sdk[POLICY_TO_JOINT_ARR].astype(np.float32)
        if safety_clamped:
            u_exec = (q_target_policy - self.default_joint_pos_policy) / self.action_scale_policy
            u_clipped = np.clip(u_exec, -clip_val, clip_val).astype(np.float32)

        return DecodedAction(
            physical_action_policy=u_phys,
            clipped_physical_action_policy=u_clipped,
            joint_pos_target_policy=q_target_policy,
            joint_pos_target_sdk=q_target_sdk,
            safety_clamped=safety_clamped,
            empty_intersection_clamped=safe.empty_intersection_clamped,
            empty_intersection_joint_mask=safe.empty_intersection_joint_mask,
            empty_intersection_joints=safe.empty_intersection_joints,
            consecutive_empty_intersection_steps=safe.consecutive_empty_intersection_steps,
        )


# ---------------------------------------------------------------------------
# 6. Zero-Dependency Binary Motion Pack Format (FBM1) for C++ / Python
# ---------------------------------------------------------------------------
# Header (64 bytes, little-endian):
#   magic[4]              = b"FBM1"
#   version               = uint32 (1)
#   num_frames            = uint32 (T)
#   num_joints            = uint32 (29)
#   goal_dim              = uint32 (730)
#   record_floats         = uint32 (792 = 29 + 29 + 4 + 730)
#   fps                   = float32 (50.0)
#   safe_lead_in_frames   = uint32 (recommended smooth ramp frames from stand)
#   flags                 = uint32 (bit 0: policy_order_q_dq=1, bit 1: has_goal=1)
#   reserved[7]           = 7 * uint32 (0)
# Payload (T * 792 float32 little-endian):
#   per frame t:
#     [0:29]     q_ref_policy[29]
#     [29:58]    dq_ref_policy[29]
#     [58:62]    root_quat_ref_wxyz[4]
#     [62:792]   goal_vec[730]

FBM1_MAGIC = b"FBM1"
FBM1_VERSION = 1
FBM1_RECORD_FLOATS = 29 + 29 + 4 + SUPERMIMIC_GOAL_DIM  # 792
FBM1_EXPECTED_FPS = 50.0
FBM1_FPS_TOL = 1e-3
FBM1_FLAG_POLICY_ORDER = 1 << 0
FBM1_FLAG_HAS_GOAL = 1 << 1
FBM1_FLAG_HAS_FUTURE_OFFSETS = 1 << 2
FBM1_HEADER_STRUCT = struct.Struct("<4sIIIIIfII7I")
assert FBM1_HEADER_STRUCT.size == 64


@dataclass(frozen=True)
class BinaryMotionPack:
    fps: float
    safe_lead_in_frames: int
    q_ref_policy: np.ndarray  # (T, 29) float32
    dq_ref_policy: np.ndarray  # (T, 29) float32
    root_quat_ref_wxyz: np.ndarray  # (T, 4) float32
    goal_vec: np.ndarray  # (T, 730) float32
    future_frame_offsets: tuple[int, ...] | None = None

    @property
    def num_frames(self) -> int:
        return int(self.q_ref_policy.shape[0])


def write_motion_pack_bin(
    path: str | Path,
    *,
    q_ref_policy: np.ndarray,
    dq_ref_policy: np.ndarray,
    root_quat_ref_wxyz: np.ndarray,
    goal_vec: np.ndarray,
    fps: float = 50.0,
    safe_lead_in_frames: int = 50,
    future_frame_offsets: Sequence[int] | np.ndarray | None = None,
) -> Path:
    """Serialize a 50 Hz motion clip into the C++ zero-dependency FBM1 binary format."""
    q = np.ascontiguousarray(q_ref_policy, dtype=np.float32)
    dq = np.ascontiguousarray(dq_ref_policy, dtype=np.float32)
    quat = np.ascontiguousarray(root_quat_ref_wxyz, dtype=np.float32)
    goal = np.ascontiguousarray(goal_vec, dtype=np.float32)
    t_len = int(q.shape[0])
    if t_len <= 0:
        raise ValueError("FBM1 motion pack requires num_frames > 0")
    if not (math.isfinite(float(fps)) and abs(float(fps) - FBM1_EXPECTED_FPS) <= FBM1_FPS_TOL):
        raise ValueError(
            f"FBM1 motion pack requires 50 Hz fps (|fps - 50.0| <= {FBM1_FPS_TOL}), got {fps!r}"
        )
    if q.shape != (t_len, 29) or dq.shape != (t_len, 29) or quat.shape != (t_len, 4) or goal.shape != (
        t_len,
        SUPERMIMIC_GOAL_DIM,
    ):
        raise ValueError(
            f"FBM1 shape mismatch: q={q.shape}, dq={dq.shape}, quat={quat.shape}, goal={goal.shape}"
        )
    if not (np.isfinite(q).all() and np.isfinite(dq).all() and np.isfinite(quat).all() and np.isfinite(goal).all()):
        raise ValueError("FBM1 motion pack contains NaN or Inf")

    flags = FBM1_FLAG_POLICY_ORDER | FBM1_FLAG_HAS_GOAL
    reserved = [0, 0, 0, 0, 0, 0, 0]
    if future_frame_offsets is not None:
        validated_offsets = _validate_future_frame_offsets(future_frame_offsets)
        for k, off in enumerate(validated_offsets):
            if off > 65535:
                raise ValueError(f"FBM1 future_frame_offsets[{k}]={off} exceeds uint16 max 65535")
            reserved[k // 2] |= (int(off) & 0xFFFF) << ((k % 2) * 16)
        flags |= FBM1_FLAG_HAS_FUTURE_OFFSETS

    payload = np.ascontiguousarray(np.concatenate((q, dq, quat, goal), axis=1), dtype="<f4")
    assert payload.shape == (t_len, FBM1_RECORD_FLOATS)
    header = FBM1_HEADER_STRUCT.pack(
        FBM1_MAGIC,
        FBM1_VERSION,
        t_len,
        SONIC_ACTION_DIM,
        SUPERMIMIC_GOAL_DIM,
        FBM1_RECORD_FLOATS,
        float(fps),
        int(safe_lead_in_frames),
        flags,
        *reserved,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as stream:
        stream.write(header)
        stream.write(payload.tobytes())
    return out


def read_motion_pack_bin(path: str | Path) -> BinaryMotionPack:
    """Read an FBM1 binary motion pack."""
    raw = Path(path).read_bytes()
    if len(raw) < FBM1_HEADER_STRUCT.size:
        raise ValueError(f"Truncated FBM1 header in {path}")
    fields = FBM1_HEADER_STRUCT.unpack_from(raw, 0)
    magic, version, num_frames, num_joints, goal_dim, record_floats, fps, safe_lead_in, flags = fields[:9]
    reserved = fields[9:16]
    if magic not in (FBM1_MAGIC, b"FMM1") or version != FBM1_VERSION:
        raise ValueError(f"Invalid motion pack magic/version: {magic!r}, {version}")
    if num_frames == 0:
        raise ValueError(f"FBM1 motion pack contains zero frames: {path}")
    if not (math.isfinite(float(fps)) and abs(float(fps) - FBM1_EXPECTED_FPS) <= FBM1_FPS_TOL):
        raise ValueError(
            f"FBM1 motion pack requires 50 Hz fps (|fps - 50.0| <= {FBM1_FPS_TOL}), got fps={fps!r}: {path}"
        )
    if (num_joints, goal_dim, record_floats) != (SONIC_ACTION_DIM, SUPERMIMIC_GOAL_DIM, FBM1_RECORD_FLOATS):
        raise ValueError(f"Unexpected FBM1 geometry: {(num_joints, goal_dim, record_floats)}")
    parsed_offsets: tuple[int, ...] | None = None
    if flags & FBM1_FLAG_HAS_FUTURE_OFFSETS:
        offs = [
            int((int(reserved[k // 2]) >> ((k % 2) * 16)) & 0xFFFF)
            for k in range(SUPERMIMIC_GOAL_FRAMES)
        ]
        parsed_offsets = tuple(_validate_future_frame_offsets(offs))
    expected_bytes = FBM1_HEADER_STRUCT.size + num_frames * record_floats * 4
    if len(raw) != expected_bytes:
        raise ValueError(f"FBM1 byte size mismatch: got {len(raw)}, expected {expected_bytes}")
    table = np.frombuffer(raw, dtype="<f4", offset=FBM1_HEADER_STRUCT.size).reshape(num_frames, record_floats)
    if not np.isfinite(table).all():
        raise ValueError(f"FBM1 payload contains NaN or Inf: {path}")
    return BinaryMotionPack(
        fps=float(fps),
        safe_lead_in_frames=int(safe_lead_in),
        q_ref_policy=table[:, 0:29].astype(np.float32, copy=True),
        dq_ref_policy=table[:, 29:58].astype(np.float32, copy=True),
        root_quat_ref_wxyz=table[:, 58:62].astype(np.float32, copy=True),
        goal_vec=table[:, 62:792].astype(np.float32, copy=True),
        future_frame_offsets=parsed_offsets,
    )


def estimate_pd_torque_sdk(
    q_target_sdk: np.ndarray,
    q_sdk: np.ndarray,
    dq_sdk: np.ndarray,
    *,
    kp_sdk: np.ndarray | None = None,
    kd_sdk: np.ndarray | None = None,
    torque_limit_sdk: np.ndarray | None = None,
) -> np.ndarray:
    """Compute clipped PD actuator torque tau = clip(kp*(q_cmd - q) - kd*dq, -tau_lim, tau_lim)."""
    kp = SONIC_KP_SDK if kp_sdk is None else np.asarray(kp_sdk, dtype=np.float32)
    kd = SONIC_KD_SDK if kd_sdk is None else np.asarray(kd_sdk, dtype=np.float32)
    lim = SONIC_TORQUE_LIMIT_SDK if torque_limit_sdk is None else np.asarray(torque_limit_sdk, dtype=np.float32)
    tau = kp * (np.asarray(q_target_sdk, dtype=np.float32) - np.asarray(q_sdk, dtype=np.float32)) - kd * np.asarray(
        dq_sdk, dtype=np.float32
    )
    return np.clip(tau, -lim, lim).astype(np.float32)


def _assert_all_numbers_finite(obj: Any, *, context: str) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite numeric value {obj!r} at {context}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, context=f"{context}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_all_numbers_finite(item, context=f"{context}[{i}]")


def _parse_optional_array_29(
    mapping: Mapping[str, Any],
    key: str,
    *,
    context: str,
    require_positive: bool = False,
    require_nonneg: bool = False,
) -> np.ndarray | None:
    if key not in mapping or mapping[key] is None:
        return None
    raw = mapping[key]
    if not isinstance(raw, (list, tuple)) or len(raw) != 29:
        raise ValueError(f"{context}.{key} must be a 29-element float sequence")
    vals: list[float] = []
    for idx, item in enumerate(raw):
        fv = _check_finite_float(item, context=f"{context}.{key}[{idx}]")
        if require_positive and fv <= 0.0:
            raise ValueError(f"{context}.{key}[{idx}] must be > 0, got {fv!r}")
        if require_nonneg and fv < 0.0:
            raise ValueError(f"{context}.{key}[{idx}] must be >= 0, got {fv!r}")
        vals.append(fv)
    return np.asarray(vals, dtype=np.float32)


def _optional_bool(mapping: Mapping[str, Any], key: str, default: bool, *, context: str) -> bool:
    if key not in mapping:
        return default
    val = mapping[key]
    if not isinstance(val, bool):
        raise ValueError(f"{context}.{key} must be a boolean (true/false), got {val!r}")
    return val


def verify_deploy_yaml(deploy_yaml_path: str | Path) -> dict[str, Any]:
    """Validate basic sanity of ``deploy.yaml`` using standard ``yaml.safe_load`` and emit safety warnings.

    Rejects ONLY genuinely broken configs (bad YAML syntax, NaN/Inf, wrong joint count != 29,
    invalid step_dt outside 50 Hz, non-positive gains/clips/scales, negative VFF/margin,
    inverted joint limits, or non-positive atanh_bound when set).

    Never blocks custom actuator overrides (e.g. Mode 12 139 Nm hip_pitch, 50 Nm parallel
    ankle/waist, torque_guard_ratio > 1.0, widened joint limits, missing safety section, or
    disabled orientation/torque/clamp guards); instead collects prominent ``[WARNING]`` notices
    matching ``State_FlashMimic.cpp``'s startup safety banner.
    """
    import yaml

    p = Path(deploy_yaml_path)
    if p.is_dir():
        p = p / "params" / "deploy.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"deploy.yaml not found: {p}")

    doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"deploy.yaml must be a YAML mapping: {p}")
    _assert_all_numbers_finite(doc, context="root")

    warnings_out: list[str] = []
    info_out: list[str] = []

    step_dt = 0.02
    if "step_dt" in doc and doc["step_dt"] is not None:
        step_dt = _check_finite_float(doc["step_dt"], context="root.step_dt")
    if step_dt <= 0.0 or abs(step_dt - 0.02) > 1e-4:
        raise ValueError(f"step_dt must be finite and within 50 Hz contract (0.02 +/- 1e-4 s), got {step_dt!r}")

    if "joint_ids_map" in doc and doc["joint_ids_map"] is not None:
        jmap = doc["joint_ids_map"]
        if not isinstance(jmap, (list, tuple)) or len(jmap) != 29:
            raise ValueError("root.joint_ids_map must be a 29-element integer sequence")
        for idx, val in enumerate(jmap):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val >= 29:
                raise ValueError(f"root.joint_ids_map[{idx}] must be an integer in 0..28, got {val!r}")

    _parse_optional_array_29(doc, "stiffness", context="root", require_positive=True)
    _parse_optional_array_29(doc, "damping", context="root", require_nonneg=True)
    _parse_optional_array_29(doc, "default_joint_pos", context="root")

    actions = doc.get("actions")
    if isinstance(actions, Mapping) and isinstance(actions.get("JointPositionAction"), Mapping):
        jpa = actions["JointPositionAction"]
        _parse_optional_array_29(jpa, "scale", context="actions.JointPositionAction", require_positive=True)
        _parse_optional_array_29(jpa, "offset", context="actions.JointPositionAction")

    future_offsets = [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]
    obs = doc.get("observations")
    if isinstance(obs, Mapping):
        goal_obs = obs.get("flashmimic_supermimic_goal")
        if isinstance(goal_obs, Mapping) and isinstance(goal_obs.get("params"), Mapping):
            raw_off = goal_obs["params"].get("future_frame_offsets")
            if raw_off is not None:
                future_offsets = _validate_future_frame_offsets(raw_off)

    dec = doc.get("flashmimic_decoder")
    if dec is not None and not isinstance(dec, Mapping):
        raise ValueError("flashmimic_decoder must be a mapping when provided")
    dec = dec or {}

    mode_val = str(dec.get("normalized_action_mode", "reference_residual"))
    if mode_val not in ("reference_residual", "direct"):
        raise ValueError(f"Unsupported flashmimic_decoder.normalized_action_mode: {mode_val!r}")

    gain_g0 = _check_finite_float(dec.get("normalized_action_gain", 2.25), context="flashmimic_decoder.normalized_action_gain")
    if gain_g0 <= 0.0:
        raise ValueError(f"flashmimic_decoder.normalized_action_gain must be > 0, got {gain_g0!r}")

    gain_max: float | None = None
    if dec.get("normalized_action_gain_max") is not None:
        gain_max = _check_finite_float(dec["normalized_action_gain_max"], context="flashmimic_decoder.normalized_action_gain_max")
        if gain_max <= 0.0:
            raise ValueError(f"flashmimic_decoder.normalized_action_gain_max must be > 0, got {gain_max!r}")

    action_clip = _check_finite_float(dec.get("action_clip_value", 20.0), context="flashmimic_decoder.action_clip_value")
    if action_clip <= 0.0:
        raise ValueError(f"flashmimic_decoder.action_clip_value must be > 0, got {action_clip!r}")

    atanh_bound: float | None = None
    if dec.get("normalized_action_atanh_bound") is not None:
        atanh_bound = _check_finite_float(dec["normalized_action_atanh_bound"], context="flashmimic_decoder.normalized_action_atanh_bound")
        if atanh_bound <= 0.0 or atanh_bound > action_clip:
            raise ValueError(
                f"flashmimic_decoder.normalized_action_atanh_bound must be in (0.0, {action_clip}], got {atanh_bound!r}"
            )

    vff = _check_finite_float(
        dec.get("reference_velocity_feedforward", 0.0637),
        context="flashmimic_decoder.reference_velocity_feedforward",
    )
    if vff < 0.0:
        raise ValueError(f"flashmimic_decoder.reference_velocity_feedforward must be >= 0, got {vff!r}")

    raw_safe = dec.get("safety")
    safety_missing = raw_safe is None
    if not safety_missing and not isinstance(raw_safe, Mapping):
        raise ValueError("flashmimic_decoder.safety must be a mapping or null")
    safe: Mapping[str, Any] = raw_safe if isinstance(raw_safe, Mapping) else {}

    ctx = "flashmimic_decoder.safety"
    if safety_missing:
        clamp_on = True
        torque_on = True
        ratio = 0.90
        use_hw_88 = True
        use_sim_m12 = False
        ori_limit = 1.0
        margin = 0.02
        tol = DEFAULT_JOINT_POS_FAULT_TOLERANCE_RAD
        hw_arr = G1_HW_TORQUE_LIMIT_SDK.copy()
        m12_arr = SONIC_TORQUE_LIMIT_SDK.copy()
        jlo = SONIC_JOINT_LIMIT_LOW_SDK.copy()
        jhi = SONIC_JOINT_LIMIT_HIGH_SDK.copy()
        warnings_out.append(
            "[WARNING] flashmimic_decoder.safety omitted in deploy.yaml; State_FlashMimic will fall back "
            "to safe Unitree G1 Rev 1.0 Mode 5 defaults (clamp=ON, torque_guard=ON@0.90, bad_orientation=1.00 rad)."
        )
    else:
        clamp_on = _optional_bool(safe, "enable_joint_limit_clamp", False, context=ctx)
        torque_on = _optional_bool(safe, "enable_torque_guard", False, context=ctx)
        use_hw_88 = _optional_bool(safe, "use_hw_88nm_hip_pitch_limit", True, context=ctx)
        use_sim_m12 = _optional_bool(safe, "use_sim_mode12_torque_profile", False, context=ctx)
        ratio = _check_finite_float(safe.get("torque_guard_ratio", 0.90), context=f"{ctx}.torque_guard_ratio")
        if ratio <= 0.0:
            raise ValueError(f"{ctx}.torque_guard_ratio must be finite and > 0, got {ratio!r}")
        margin = _check_finite_float(safe.get("joint_limit_margin_rad", 0.02), context=f"{ctx}.joint_limit_margin_rad")
        if margin < 0.0:
            raise ValueError(f"{ctx}.joint_limit_margin_rad must be finite and >= 0, got {margin!r}")
        tol = _check_finite_float(
            safe.get("joint_pos_fault_tolerance_rad", DEFAULT_JOINT_POS_FAULT_TOLERANCE_RAD),
            context=f"{ctx}.joint_pos_fault_tolerance_rad",
        )
        if tol < 0.0:
            raise ValueError(f"{ctx}.joint_pos_fault_tolerance_rad must be finite and >= 0, got {tol!r}")
        consec_raw = safe.get(
            "max_consecutive_empty_intersection_steps", DEFAULT_MAX_CONSECUTIVE_EMPTY_INTERSECTION_STEPS
        )
        if consec_raw is not None and (isinstance(consec_raw, bool) or not isinstance(consec_raw, int) or consec_raw < 0):
            raise ValueError(f"{ctx}.max_consecutive_empty_intersection_steps must be an int >= 0, got {consec_raw!r}")

        if "bad_orientation_limit_rad" not in safe:
            ori_limit = 1.0
        elif safe["bad_orientation_limit_rad"] is None:
            ori_limit = 0.0
        else:
            raw_ori = _check_finite_float(safe["bad_orientation_limit_rad"], context=f"{ctx}.bad_orientation_limit_rad")
            ori_limit = 0.0 if raw_ori <= 0.0 else raw_ori

        hw_opt = _parse_optional_array_29(safe, "torque_limit_g1_hw_88nm_hip_pitch_sdk", context=ctx, require_positive=True)
        m12_opt = _parse_optional_array_29(safe, "torque_limit_sonic_model12_sdk", context=ctx, require_positive=True)
        jlo_opt = _parse_optional_array_29(safe, "joint_limit_low_sdk", context=ctx)
        jhi_opt = _parse_optional_array_29(safe, "joint_limit_high_sdk", context=ctx)
        hw_arr = G1_HW_TORQUE_LIMIT_SDK.copy() if hw_opt is None else hw_opt
        m12_arr = SONIC_TORQUE_LIMIT_SDK.copy() if m12_opt is None else m12_opt
        jlo = SONIC_JOINT_LIMIT_LOW_SDK.copy() if jlo_opt is None else jlo_opt
        jhi = SONIC_JOINT_LIMIT_HIGH_SDK.copy() if jhi_opt is None else jhi_opt

    eff_margin = margin if clamp_on else 0.0
    for j in range(29):
        if float(jlo[j]) + eff_margin > float(jhi[j]) - eff_margin:
            raise ValueError(
                f"joint_limit_low_sdk + margin > joint_limit_high_sdk - margin at SDK joint {j}"
            )

    # Prominent advisory checks (WARN ONLY, NEVER BLOCK) mirroring State_FlashMimic::log_safety_banner().
    if ori_limit <= 0.0:
        warnings_out.append(
            "[WARNING] ORIENTATION GUARD DISABLED (bad_orientation_limit_rad <= 0 / null) -- "
            "USE ONLY FOR FLIPS / GROUND GET-UP WITH OVERHEAD HOIST! (Broken/NaN IMU check remains active)"
        )
    else:
        ori_deg = math.degrees(ori_limit)
        info_out.append(
            f"[INFO] Orientation Guard ENABLED (limit={ori_limit:.2f} rad / {ori_deg:.1f} deg) -- "
            "TIP: For backflips, prone/supine, or ground get-up motions, disable orientation protection "
            "by setting 'bad_orientation_limit_rad: 0' (or null) in deploy.yaml (with overhead hoist)."
        )
        if ori_limit > RELAXED_ORIENTATION_WARN_RAD:
            warnings_out.append(
                f"[WARNING] Orientation limit ({ori_limit:.2f} rad / {ori_deg:.1f} deg) is relaxed beyond 90 deg "
                "for dynamic/inverted motions -- use overhead hoist!"
            )

    active_tau = m12_arr if (use_sim_m12 or not use_hw_88) else hw_arr
    if not torque_on:
        warnings_out.append(
            "[WARNING] TORQUE GUARD DISABLED -- RELYING ON MOTOR HARDWARE LIMITS"
        )
    elif ratio > 1.0:
        warnings_out.append(
            f"[WARNING] torque_guard_ratio={ratio:.2f} exceeds 1.00 (>100% of active torque table)!"
        )

    over_mode5: list[str] = []
    for j in range(29):
        m5 = float(G1_HW_TORQUE_LIMIT_SDK[j])
        act_nm = float(active_tau[j])
        eff_nm = act_nm * ratio if torque_on else act_nm
        if act_nm > m5 + 1e-3 or eff_nm > m5 + 1e-3:
            over_mode5.append(f"{SONIC_JOINT_ORDER[j]}[{j}]={act_nm:.1f}Nm (Mode5={m5:.1f}Nm)")
    if over_mode5:
        warnings_out.append(
            f"[WARNING] Active torque limits exceed Unitree G1 Rev 1.0 Mode 5 defaults on "
            f"{len(over_mode5)} joint(s): {', '.join(over_mode5)} -- verify your robot's actual actuator mode!"
        )

    if not clamp_on:
        warnings_out.append("[WARNING] JOINT LIMIT CLAMP DISABLED")

    widened_joints: list[str] = []
    for j in range(29):
        if (
            float(jlo[j]) < float(SONIC_JOINT_LIMIT_LOW_SDK[j]) - G1_HW_JOINT_LIMIT_ENVELOPE_TOL_RAD
            or float(jhi[j]) > float(SONIC_JOINT_LIMIT_HIGH_SDK[j]) + G1_HW_JOINT_LIMIT_ENVELOPE_TOL_RAD
        ):
            widened_joints.append(f"{SONIC_JOINT_ORDER[j]}[{j}]({float(jlo[j]):.3f},{float(jhi[j]):.3f})")
    if widened_joints:
        warnings_out.append(
            f"[WARNING] Configured joint limits exceed Rev 1.0 URDF defaults on {len(widened_joints)} "
            f"joint(s): {', '.join(widened_joints)} -- verify mechanical stops before running!"
        )

    return {
        "ok": True,
        "path": str(p),
        "step_dt": step_dt,
        "future_frame_offsets": future_offsets,
        "normalized_action_mode": mode_val,
        "normalized_action_gain": gain_g0,
        "normalized_action_gain_max": gain_max,
        "normalized_action_atanh_bound": atanh_bound,
        "reference_velocity_feedforward": vff,
        "action_clip_value": action_clip,
        "bad_orientation_limit_rad": ori_limit,
        "orientation_guard_enabled": ori_limit > 0.0,
        "torque_guard_ratio": ratio,
        "enable_joint_limit_clamp": clamp_on,
        "enable_torque_guard": torque_on,
        "use_sim_mode12_torque_profile": use_sim_m12,
        "use_hw_88nm_hip_pitch_limit": use_hw_88,
        "max_effective_torque_nm": [round(float(x * ratio), 4) for x in active_tau],
        "info": info_out,
        "warnings": warnings_out,
    }


def _cli_main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(
        description="FlashMimic Unitree G1 deployment contract & deploy.yaml sanity/safety summary verifier."
    )
    parser.add_argument(
        "--verify-deploy-yaml",
        required=True,
        help="Path to params/deploy.yaml (or bundle directory containing params/deploy.yaml) to check.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        summary = verify_deploy_yaml(args.verify_deploy_yaml)
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    for line in summary["info"]:
        print(line, file=sys.stderr)
    for warn in summary["warnings"]:
        print(warn, file=sys.stderr)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
