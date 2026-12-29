"""Lossless MJCF simplification and engine option validation helpers for humanoid training.

All optimizations are strictly opt-in (default OFF = bit-for-bit identical MJCF and MjModel).
"""

from __future__ import annotations

import math
from typing import Any
from xml.etree import ElementTree as ET

from flashmimic.robots import G1

# Statically verified unreachable Unitree G1 body pairs (minimum geom distance > 20 mm
# across 5,000 random/extreme poses in [jnt_range +- 0.1 rad] and full motion library poses).
G1_UNREACHABLE_BODY_PAIRS: tuple[tuple[str, str], ...] = (
    ("left_hip_yaw_link", "left_ankle_roll_link"),
    ("right_hip_yaw_link", "right_ankle_roll_link"),
    ("pelvis", "left_shoulder_yaw_link"),
    ("pelvis", "right_shoulder_yaw_link"),
    ("pelvis", "torso_link"),
    ("left_elbow_link", "left_wrist_yaw_link"),
    ("right_elbow_link", "right_wrist_yaw_link"),
    ("left_hip_roll_link", "right_hip_roll_link"),
)


def apply_mjcf_simplifications(
    root: ET.Element,
    spec: Any,
    *,
    disable_sensors: bool = False,
    prune_self_collision: bool = False,
) -> None:
    """Apply optional lossless sensor removal and unreachable self-collision pruning."""
    if spec is G1 and prune_self_collision:
        contact_el = root.find("contact")
        if contact_el is None:
            contact_el = ET.SubElement(root, "contact")
        existing = {
            tuple(sorted((el.get("body1", ""), el.get("body2", ""))))
            for el in contact_el.findall("exclude")
        }
        for b1, b2 in G1_UNREACHABLE_BODY_PAIRS:
            key = tuple(sorted((b1, b2)))
            if key not in existing:
                ET.SubElement(contact_el, "exclude", {"body1": b1, "body2": b2})
                existing.add(key)
    if disable_sensors:
        # TrainingEngine reads kinematics/qpos/qvel/efc.force directly and never reads
        # d.sensordata; stripping unused sensors removes sensor-sort and RNE overhead.
        for s in list(root.findall("sensor")):
            root.remove(s)


def append_terrain_box_slots(root: ET.Element, terrain_box_slots: int) -> None:
    """Append placeholder analytical terrain box geoms to an MJCF ``<worldbody>``."""
    if terrain_box_slots <= 0:
        return
    worldbody = root.find(".//worldbody")
    if worldbody is None:
        raise ValueError("MJCF missing <worldbody>")
    for idx in range(terrain_box_slots):
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"terrain_box_{idx:02d}",
                "type": "box",
                "pos": "0 0 -10",
                "quat": "1 0 0 0",
                "size": "0.01 0.01 0.01",
                "contype": "1",
                "conaffinity": "1",
                "condim": "3",
                "friction": "1.0 0.005 0.0001",
                "rgba": "0.76 0.45 0.24 1.0",
            },
        )


def apply_mjmodel_options(
    m: Any,
    *,
    disable_sensors: bool = False,
    noslip: bool = False,
) -> None:
    """Apply optional sensor-disable and noslip flags onto a compiled ``mujoco.MjModel``."""
    import mujoco as mj

    if disable_sensors:
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_SENSOR)
    if noslip:
        primal_noslip = getattr(mj.mjtEnableBit, "mjENBL_PRIMALNOSLIP", None)
        if primal_noslip is not None:
            m.opt.enableflags |= int(primal_noslip)
        m.opt.noslip_iterations = 2


def resolve_engine_optin_flags(fm: dict[str, Any], ap: dict[str, Any]) -> dict[str, bool]:
    """Validate and synchronize opt-in engine/actor flags fail-closed."""
    out: dict[str, bool] = {}
    for k in ("disable_sensors", "prune_self_collision", "exact_reflection_equivariance"):
        val = fm.get(k, False)
        if not isinstance(val, bool):
            raise ValueError(f"flashmimic.{k} must be a bool, got {val!r}")
        out[k] = val

    actor_cfg = ap.get("actor_config")
    kw = (
        actor_cfg.get("kwargs")
        if isinstance(actor_cfg, dict) and isinstance(actor_cfg.get("kwargs"), dict)
        else None
    )
    if kw is not None and "exact_reflection_equivariance" in kw:
        kw_val = kw["exact_reflection_equivariance"]
        if not isinstance(kw_val, bool):
            raise ValueError(
                f"actor_config.kwargs.exact_reflection_equivariance must be a bool, got {kw_val!r}"
            )
        if "exact_reflection_equivariance" in fm and fm["exact_reflection_equivariance"] != kw_val:
            raise ValueError(
                f"Conflicting flashmimic.exact_reflection_equivariance={fm['exact_reflection_equivariance']!r} "
                f"vs actor_config.kwargs.exact_reflection_equivariance={kw_val!r}"
            )
        out["exact_reflection_equivariance"] = kw_val
    elif out["exact_reflection_equivariance"] and isinstance(actor_cfg, dict):
        actor_cfg.setdefault("kwargs", {})["exact_reflection_equivariance"] = True

    if "lr_cosine_power" in ap and ap["lr_cosine_power"] is not None:
        raw_pow = ap["lr_cosine_power"]
        if isinstance(raw_pow, bool) or not isinstance(raw_pow, (int, float)):
            raise ValueError(
                f"algo_params.lr_cosine_power must be a positive finite float, got {raw_pow!r}"
            )
        fpow = float(raw_pow)
        if not (math.isfinite(fpow) and fpow > 0.0):
            raise ValueError(
                f"algo_params.lr_cosine_power must be positive and finite, got {raw_pow!r}"
            )
    if "min_log_temp" in ap and ap["min_log_temp"] is not None:
        raw_mlt = ap["min_log_temp"]
        if isinstance(raw_mlt, bool) or not isinstance(raw_mlt, (int, float)):
            raise ValueError(
                f"algo_params.min_log_temp must be a finite float or None, got {raw_mlt!r}"
            )
        if not math.isfinite(float(raw_mlt)):
            raise ValueError(f"algo_params.min_log_temp must be finite, got {raw_mlt!r}")
    if "clamp_finite_rewards_in_replay" in ap:
        raw_cl = ap["clamp_finite_rewards_in_replay"]
        if not isinstance(raw_cl, bool):
            raise ValueError(
                f"algo_params.clamp_finite_rewards_in_replay must be a strict bool, got {raw_cl!r}"
            )
    return out
