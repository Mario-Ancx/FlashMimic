"""Bones-SEED ``smpl_filtered`` pairing and offline human-motion observation conversion.

Follows pinned GEAR-SONIC ``MotionLibBase.load_motion_with_skeleton`` and
``MotionCommand.smpl_root_quat_w`` without fabricating missing human poses from robot data.
Takes the released 50 Hz ``pose_aa`` and ``smpl_joints`` directly; ``original_*`` metadata is unused.

Works out-of-the-box with pure NumPy + Python stdlib ``pickle`` (zero ``gear_sonic`` or
``joblib`` hard dependency for standard PKL files), and lazily falls back to ``joblib``
only when loading joblib-compressed SMPL archives.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
import pickle
from typing import Any

import numpy as np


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


def _axis_angle_to_quat_wxyz(axis_angle: np.ndarray) -> np.ndarray:
    aa = np.asarray(axis_angle, dtype=np.float64)
    angles = np.linalg.norm(aa, axis=-1, keepdims=True)
    half = 0.5 * angles
    small = angles < 1e-8
    scale = np.where(small, 0.5 - (angles * angles) / 48.0, np.sin(half) / np.where(small, 1.0, angles))
    q = np.concatenate([np.cos(half), aa * scale], axis=-1)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(norm, 1e-12)


def _official_lerp_pose(pose: np.ndarray, src_fps: float, target_fps: float = 50.0) -> np.ndarray:
    """Match ``Humanoid_Batch.interploate_pose(None, pose, src_fps, target_fps)`` time grid."""
    from .kinematics import official_resampled_frame_count

    n_src = int(pose.shape[0])
    if n_src < 2:
        return np.ascontiguousarray(pose, dtype=np.float32)
    duration = (n_src - 1) * (1.0 / float(src_fps))
    n_tgt = official_resampled_frame_count(n_src, float(src_fps), float(target_fps))
    times = np.arange(n_tgt, dtype=np.float64) / float(target_fps)
    phase = np.clip(times / max(duration, 1e-12), 0.0, 1.0)
    pos = phase * float(n_src - 1)
    idx0 = np.floor(pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n_src - 1)
    blend = (pos - idx0)[:, None]
    out = (1.0 - blend) * pose[idx0].astype(np.float64) + blend * pose[idx1].astype(np.float64)
    return np.ascontiguousarray(out, dtype=np.float32)


def official_smpl_root_quat(pose_aa: np.ndarray) -> np.ndarray:
    """Convert Y-up root axis-angle to Z-up wxyz quaternion with SMPL base rotation removed.

    Matches upstream ``smpl_y_up=true`` (``rotations.smpl_root_ytoz_up`` followed by
    ``rotations.remove_smpl_base_rot(..., w_last=False)``) in pure NumPy without re-rotating
    already localized ``smpl_joints`` or requiring ``gear_sonic`` at import time.
    """
    axis_angle = np.asarray(pose_aa, dtype=np.float64)[..., :3]
    root = _axis_angle_to_quat_wxyz(axis_angle)
    # 90 deg rotation around +X maps Y-up (SMPL) -> Z-up (robot): [cos(pi/4), sin(pi/4), 0, 0]
    s = math.sqrt(0.5)
    q_ytoz = np.asarray([s, s, 0.0, 0.0], dtype=np.float64)
    root = _quat_mul_wxyz(q_ytoz, root)
    # Conjugate of SMPL base rest rotation [0.5, 0.5, 0.5, 0.5] (wxyz) -> [0.5, -0.5, -0.5, -0.5]
    q_base_conj = np.asarray([0.5, -0.5, -0.5, -0.5], dtype=np.float64)
    root = _quat_mul_wxyz(root, q_base_conj)
    norm = np.linalg.norm(root, axis=-1, keepdims=True)
    root = root / np.maximum(norm, 1e-12)
    return np.ascontiguousarray(root, dtype=np.float32)


def _finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid {name}: expected finite {shape}, got {array.shape}")
    return np.ascontiguousarray(array)


def convert_official_smpl(
    data: Mapping[str, Any] | None,
    target_frame_count: int,
    humanoid: Any = None,
) -> tuple[dict[str, np.ndarray], bool]:
    """Generate the four store human-motion fields and return the explicit pairing flag.

    Uses 50 Hz frames directly and resamples non-50 Hz ``pose_aa`` using ``humanoid`` when
    supplied or the identical pure-NumPy ``arange(0, duration, 1/50)`` grid otherwise.
    Callers must record ``has_smpl`` in the manifest for per-clip encoder gating rather
    than treating zero-filled arrays as valid pairs.
    """
    if isinstance(target_frame_count, bool) or target_frame_count < 1:
        raise ValueError("target_frame_count must be a positive integer")
    if int(target_frame_count) != target_frame_count:
        raise ValueError("target_frame_count must be a positive integer")
    count = int(target_frame_count)
    has_smpl = data is not None
    if data is None:
        pose = np.zeros((count, 72), dtype=np.float32)
        joints = np.zeros((count, 24, 3), dtype=np.float32)
        transl = np.zeros((count, 3), dtype=np.float32)
    else:
        fps = float(data["fps"])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid SMPL fps")
        pose = np.asarray(data["pose_aa"], dtype=np.float32)
        if pose.ndim != 2 or pose.shape[1] != 72 or not np.isfinite(pose).all():
            raise ValueError("Expected finite SMPL pose_aa [frames, 72]")
        pose = pose.copy()
        pose[:, -6:] = 0.0  # Upstream masks the last two hand joints.
        if fps != 50.0:
            if humanoid is not None:
                import torch

                pose = (
                    humanoid.interploate_pose(None, torch.from_numpy(pose)[None], fps, 50.0)[1][0]
                    .detach()
                    .cpu()
                    .numpy()
                )
            else:
                pose = _official_lerp_pose(pose, fps, 50.0)
        pose = _finite_array(pose, (count, 72), "pose_aa after official interpolation")
        joints = _finite_array(
            data.get("smpl_joints", np.zeros((count, 24, 3), dtype=np.float32)),
            (count, 24, 3),
            "smpl_joints",
        )
        # Preserve raw PKL translation without Y->Z root quaternion rotation.
        transl = _finite_array(
            data.get("transl", np.zeros((count, 3), dtype=np.float32)),
            (count, 3),
            "transl",
        )
    return {
        "smpl_pose": pose,
        "smpl_joints": joints,
        "smpl_transl": transl,
        "smpl_root_quat_w": official_smpl_root_quat(pose),
    }, has_smpl


def _load_pkl_mapping(path: Path) -> Mapping[str, Any]:
    """Load a PKL mapping via stdlib ``pickle`` first, falling back lazily to ``joblib``."""
    try:
        with path.open("rb") as fh:
            data = pickle.load(fh)
    except Exception as pkl_exc:
        try:
            import joblib
        except ImportError as imp_exc:
            raise ImportError(
                f"Failed to read {path} with stdlib pickle ({pkl_exc}); loading joblib-compressed "
                "SMPL PKLs requires optional dependency 'joblib' (`pip install joblib`)."
            ) from imp_exc
        data = joblib.load(path)
    if not isinstance(data, Mapping):
        raise ValueError(f"Official SMPL PKL must contain a field mapping: {path}")
    return data


def load_official_smpl(
    path_or_none: str | Path | None,
    target_frame_count: int,
    humanoid: Any = None,
) -> tuple[dict[str, np.ndarray], bool]:
    """Load a verified SMPL PKL (or return zero placeholders when explicitly ``None``).

    Uses Python stdlib ``pickle`` first and falls back lazily to ``joblib`` only for
    joblib-compressed archives. Fails closed on missing or corrupt declared paths rather
    than silently downgrading to unpaired.
    """
    if path_or_none is None:
        return convert_official_smpl(None, target_frame_count, humanoid)
    p = Path(path_or_none)
    if not p.is_file():
        raise FileNotFoundError(f"Declared SMPL PKL not found: {p}")
    data = _load_pkl_mapping(p)
    return convert_official_smpl(data, target_frame_count, humanoid)
