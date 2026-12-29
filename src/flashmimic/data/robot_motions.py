"""Canonical robot motion-store field shapes and validation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


def robot_field_shapes_for_spec(spec: Any) -> dict[str, tuple[int, ...]]:
    """Return canonical motion-store robot field shapes for a ``RobotSpec`` (G1, T800, ...)."""
    dof = int(spec.dof)
    num_bodies = len(spec.bodies)
    return {
        "root_pos": (3,),
        "root_quat": (4,),
        "root_lin_vel_w": (3,),
        "root_ang_vel_w": (3,),
        "joint_pos": (dof,),
        "joint_vel": (dof,),
        "body_pos_w": (num_bodies, 3),
        "body_quat_w": (num_bodies, 4),
        "body_lin_vel_w": (num_bodies, 3),
        "body_ang_vel_w": (num_bodies, 3),
    }


ROBOT_FIELD_SHAPES = {
    "root_pos": (3,),
    "root_quat": (4,),
    "root_lin_vel_w": (3,),
    "root_ang_vel_w": (3,),
    "joint_pos": (29,),
    "joint_vel": (29,),
    "body_pos_w": (14, 3),
    "body_quat_w": (14, 4),
    "body_lin_vel_w": (14, 3),
    "body_ang_vel_w": (14, 3),
}


def validate_robot_fields(fields: dict[str, np.ndarray]) -> int:
    """Validate persisted motion-store robot field ABI without modifying values or quaternion signs."""
    if set(fields) != set(ROBOT_FIELD_SHAPES):
        raise ValueError("Robot fields do not match the motion-store ABI")
    frames = len(fields["root_pos"])
    if frames < 3:
        raise ValueError("Official forward-difference endpoint requires at least three frames")
    for key, tail in ROBOT_FIELD_SHAPES.items():
        value = fields[key]
        if value.shape != (frames, *tail) or value.dtype != np.float32:
            raise ValueError(f"Invalid robot field {key}: {value.shape}, {value.dtype}")
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite robot field: {key}")
    for key in ("root_quat", "body_quat_w"):
        if not np.allclose(np.linalg.norm(fields[key], axis=-1), 1, atol=2e-5, rtol=0):
            raise ValueError(f"Non-unit quaternion: {key}")
    return frames
