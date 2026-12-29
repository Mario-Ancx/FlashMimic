"""Lightweight MJCF preparation, drive validation, and shared MDP constants.

This module intentionally avoids importing ``mujoco_warp`` or ``warp`` so minimal CPU-only
installations can validate configurations, resolve UniLab MBA targets, and inspect MJCF
plants without optional GPU simulation extras.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from flashmimic.robots import G1, T800, RobotSpec, from_cfg

DEFAULT_FUTURE_OFFSETS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
MULTISCALE_1S_FUTURE_OFFSETS = (1, 2, 3, 5, 8, 12, 18, 26, 37, 50)
FINE_REWARD_MODES = {"off": 0, "dual": 1, "dual_ee": 2}


def resolve_future_offsets(raw: Sequence[int] | None = None) -> tuple[int, ...]:
    if raw is None:
        return DEFAULT_FUTURE_OFFSETS
    vals = tuple(int(x) for x in raw)
    if len(vals) != 10 or vals[0] < 1 or any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"invalid future_frame_offsets: {raw!r}")
    return vals


def _inline_mjcf_includes(root: ET.Element, base_dir: Path) -> None:
    i = 0
    while i < len(root):
        child = root[i]
        if child.tag == "include":
            rel = child.get("file")
            if not rel:
                raise ValueError("MJCF <include> missing file attribute")
            inc_path = (base_dir / rel).resolve()
            inc_root = ET.parse(inc_path).getroot()
            _inline_mjcf_includes(inc_root, inc_path.parent)
            root.remove(child)
            children = list(inc_root)
            for offset, sub in enumerate(children):
                root.insert(i + offset, sub)
            i += len(children)
        else:
            i += 1


def prepare_mjcf_xml(
    xml: str | Path,
    action: Mapping[str, Any],
    trim: bool = False,
    terrain_box_slots: int = 0,
    spec: RobotSpec | str | Mapping[str, Any] | None = None,
    *,
    disable_sensors: bool = False,
    prune_self_collision: bool = False,
) -> tuple[str, RobotSpec]:
    """Apply FlashMimic sole contact priority and optional trim/terrain/opt-in MJCF slots."""
    from flashmimic.engine.mjcf_opt import append_terrain_box_slots, apply_mjcf_simplifications

    if (
        isinstance(terrain_box_slots, bool)
        or not isinstance(terrain_box_slots, int)
        or not (0 <= terrain_box_slots <= 12)
    ):
        raise ValueError(f"invalid terrain_box_slots: {terrain_box_slots!r}")
    resolved_spec = from_cfg(action if spec is None else spec)
    xml_path = Path(xml)
    tree = ET.parse(xml_path)
    _inline_mjcf_includes(tree.getroot(), xml_path.parent)
    if resolved_spec is G1:
        for side in ("left", "right"):
            body = tree.find(f".//body[@name='{side}_ankle_roll_link']")
            if body is None:
                raise ValueError(f"MJCF missing body {side}_ankle_roll_link")
            for cls, count in (("foot", 4), ("foot_capsule", 7)):
                sole = body.findall(f"geom[@class='{cls}']")
                if len(sole) != count:
                    raise ValueError(f"{side} sole layout {cls}")
                for geom in sole:
                    geom.set("priority", "1")
        if trim:
            for side in ("left", "right"):
                name = side + "_linkage_brace_collision"
                (body,) = tree.findall(f".//geom[@name='{name}']/..")
                body.remove(body.find(f"geom[@name='{name}']"))
    elif resolved_spec is T800:
        for body_name in resolved_spec.resolved_contact_foot_bodies:
            body = tree.find(f".//body[@name='{body_name}']")
            sole = [] if body is None else body.findall("geom")
            if len(sole) != 3:
                raise ValueError(f"{body_name} sole layout")
            for geom in sole:
                geom.set("priority", "1")
    apply_mjcf_simplifications(
        tree.getroot(),
        resolved_spec,
        disable_sensors=bool(disable_sensors),
        prune_self_collision=bool(prune_self_collision),
    )
    append_terrain_box_slots(tree.getroot(), terrain_box_slots)
    if action.get("actuator_profile") or action.get("foot_condim") is not None:
        from flashmimic.engine.hardware_dr import apply_xml_overrides

        apply_xml_overrides(tree, action)
    return ET.tostring(tree.getroot(), encoding="unicode"), resolved_spec


def _resolve_scale_vector(raw_scale: Any, names: Sequence[str], dof: int) -> list[float]:
    def _pos_float(val: Any, label: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{label} must be a positive finite float, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"{label} must be finite and > 0, got {val!r}")
        return fval

    if isinstance(raw_scale, Mapping):
        expected = set(names)
        actual = set(raw_scale.keys())
        if expected != actual:
            missing = sorted(expected - actual)
            unknown = sorted(actual - expected)
            raise ValueError(f"action scale keys mismatch (missing={missing[:5]}, unknown={unknown[:5]})")
        return [_pos_float(raw_scale[j], f"scale[{j!r}]") for j in names]
    if isinstance(raw_scale, (list, tuple)):
        if len(raw_scale) != dof:
            raise ValueError(f"action scale length {len(raw_scale)} != dof {dof}")
        return [_pos_float(v, f"scale[{idx}]") for idx, v in enumerate(raw_scale)]
    scalar = _pos_float(raw_scale, "scale")
    return [scalar] * dof


def extract_drive(
    m: Any,
    action: Mapping[str, Any],
    spec: RobotSpec | str | Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Validate an already-compiled MjModel against the FlashMimic plant & decoder contract."""
    import mujoco as mj

    resolved_spec = from_cfg(action if spec is None else spec)
    dof = resolved_spec.dof
    names = [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]]
    if (
        names != list(action["actuator_names"])
        or tuple(names) != resolved_spec.joints
        or (m.nq, m.nv, m.nu) != (7 + dof, 6 + dof, dof)
        or m.opt.timestep != 0.005
        or m.opt.integrator != mj.mjtIntegrator.mjINT_IMPLICITFAST
    ):
        raise ValueError("plant")
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, dof + 1))
    g0 = action.get("normalized_action_gain")
    gmax = action.get("normalized_action_gain_max")
    if (
        action["normalized_action_mode"] != "reference_residual"
        or g0 is None
        or isinstance(g0, bool)
        or not (0.5 <= float(g0) <= 4.5)
        or gmax is None
        or isinstance(gmax, bool)
        or not (float(g0) <= float(gmax) <= 20.0)
        or action["action_clip_value"] != 20.0
    ):
        raise ValueError("decoder")
    resolved_spec.resolve_vff(action["reference_velocity_feedforward"])
    scale = _resolve_scale_vector(action["scale"], names, dof)
    return np.stack((
        m.actuator_gainprm[:, 0],
        -m.actuator_biasprm[:, 2],
        *m.actuator_forcerange.T,
        m.dof_armature[6:],
        scale,
        m.key("stand").qpos[7:],
    ))
