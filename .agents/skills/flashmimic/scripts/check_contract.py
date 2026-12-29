#!/usr/bin/env python3
"""0-GPU deterministic pre-flight contract verifier for FlashMimic.

Modes:
  - config: Thin CLI wrapper delegating directly to FlashMimic's canonical
            ``validate_training_config`` / ``load_yaml_or_json`` (single source of
            truth — zero duplicated schema logic).
  - mjcf:   Parse MJCF XML (recursive <include> with cycle detection, <default>/
            childclass inheritance, <contact> <pair>/<exclude>, and exact MuJoCo
            contype/conaffinity bitmask collision check against floor).
  - motion: Scan .npz motion files for NaN/Inf and joint velocity spikes.
  - mirror: Verify joint mirror involution, paired signs, finite limits, and exact
            unique-index coverage of asymmetric joint symmetric sub-range masks.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
from pathlib import Path
import sys
from typing import Any
from xml.etree import ElementTree as ET

_SRC_DIR = Path(__file__).resolve().parents[4] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _is_real(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _load_structured(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        import yaml

        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {path}, got {type(data).__name__}")
    return data


def check_config(
    path: Path,
    *,
    base_config: Path | None = None,
    allow_uniform_fallback: bool = False,
    verify_paths: bool = False,
    require_runnable: bool = False,
    allow_custom_robot: bool = False,
    core_index_override: str | None = None,
    progress_clock_override: str | None = None,
) -> dict[str, Any]:
    """Validate a FlashMimic YAML/JSON config via the package's single source of truth."""
    from flashmimic.config import load_yaml_or_json
    from flashmimic.engine.runner import validate_training_config

    raw = load_yaml_or_json(path)
    is_standalone = (
        ("config" in raw and isinstance(raw["config"], Mapping) and "env" in raw["config"])
        or ("env" in raw and "reward" in raw and "algo" in raw and "base_config" not in raw)
    )
    base_raw = (
        load_yaml_or_json(base_config)
        if (base_config is not None and not is_standalone)
        else None
    )
    del allow_custom_robot  # Retained for CLI backward compatibility.

    try:
        res = validate_training_config(
            raw,
            base_config=base_raw,
            core_index=core_index_override,
            progress_clock=progress_clock_override,  # type: ignore[arg-type]
            require_core_index=True,
            allow_uniform_fallback=allow_uniform_fallback,
            verify_paths=verify_paths,
            require_core_sha256=bool(require_runnable),
            require_runnable=require_runnable,
        )
    except (ValueError, FileNotFoundError, TypeError) as exc:
        return {
            "ok": False, "mode": "config", "path": str(path),
            "check_level": "schema_only", "errors": [str(exc)], "warnings": [], "details": {},
        }

    return {
        "ok": True,
        "mode": "config",
        "path": str(path),
        "check_level": "runnable_verified" if res.is_runnable else "schema_only",
        "errors": [],
        "warnings": list(res.warnings),
        "details": {
            "robot": res.robot_spec.name,
            "progress_clock": res.schedule_config.progress_clock,
            "updates_per_env_step": res.updates_per_env_step,
            "motion_table_storage": res.motion_table_storage,
            "requested_sampler": res.requested_sampler,
            "effective_sampler": res.effective_sampler,
            "sampler_fallback": res.sampler_fallback,
            "core_index_verified": res.core_index_verified_on_disk,
            "num_envs": res.num_envs,
            "batch_size": res.batch_size,
            "runnable_missing_fields": list(res.runnable_missing_fields),
        },
    }


def _inline_includes_recursive(elem: ET.Element, base_dir: Path, stack: set[Path]) -> None:
    """Recursively inline <include> anywhere in MJCF with cycle detection."""
    i = 0
    while i < len(elem):
        child = elem[i]
        if child.tag == "include":
            rel = child.get("file")
            if not rel:
                raise ValueError("MJCF <include> missing 'file' attribute")
            inc_path = (base_dir / rel).resolve()
            if inc_path in stack:
                raise ValueError(f"Cyclic MJCF <include> detected involving: {inc_path}")
            if not inc_path.is_file():
                raise FileNotFoundError(f"MJCF <include> target not found: {inc_path}")
            inc_root = ET.parse(inc_path).getroot()
            _inline_includes_recursive(inc_root, inc_path.parent, stack | {inc_path})
            elem.remove(child)
            children = list(inc_root)
            for offset, sub in enumerate(children):
                elem.insert(i + offset, sub)
            i += len(children)
        else:
            _inline_includes_recursive(child, base_dir, stack)
            i += 1


def _collect_geom_defaults(root: ET.Element) -> dict[str, dict[str, str]]:
    class_geom: dict[str, dict[str, str]] = {"": {}}

    def walk(elem: ET.Element, inherited: dict[str, str]) -> None:
        cur = dict(inherited)
        for child in elem:
            if child.tag == "geom":
                cur.update(child.attrib)
        class_geom[elem.get("class") or ""] = dict(cur)
        for child in elem:
            if child.tag == "default":
                walk(child, cur)

    for top_def in root.findall("default"):
        walk(top_def, class_geom[""])
    return class_geom


def _resolve_geom_attrs(
    geom: ET.Element, inherited_class: str, class_geom: dict[str, dict[str, str]]
) -> dict[str, str]:
    cls = geom.get("class") or inherited_class
    attrs = dict(class_geom.get("", {}))
    if cls and cls in class_geom:
        attrs.update(class_geom[cls])
    attrs.update(geom.attrib)
    return attrs


def _bitmasks_collide(g1: Mapping[str, str], g2: Mapping[str, str]) -> bool:
    """Exact MuJoCo collision eligibility: (contype1 & conaffinity2) | (contype2 & conaffinity1) != 0."""
    ct1, ca1 = int(g1.get("contype", "1")), int(g1.get("conaffinity", "1"))
    ct2, ca2 = int(g2.get("contype", "1")), int(g2.get("conaffinity", "1"))
    return ((ct1 & ca2) != 0) or ((ct2 & ca1) != 0)


def _is_active_collision_geom(attrs: Mapping[str, str]) -> bool:
    return int(attrs.get("contype", "1")) != 0 or int(attrs.get("conaffinity", "1")) != 0


def check_mjcf(
    xml_path: Path,
    *,
    foot_bodies: list[str],
    support_bodies: list[str],
    floor_geom: str = "floor",
    min_sole_priority: int = 1,
    allow_missing_floor: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    resolved_xml = xml_path.resolve()
    root = ET.parse(resolved_xml).getroot()
    _inline_includes_recursive(root, resolved_xml.parent, {resolved_xml})
    class_geom = _collect_geom_defaults(root)

    worldbodies = root.findall("worldbody")
    if not worldbodies:
        return {
            "ok": False, "mode": "mjcf", "path": str(xml_path),
            "errors": ["MJCF missing <worldbody>"], "warnings": [], "details": {},
        }

    explicit_pairs: dict[frozenset[str], dict[str, str]] = {}
    excluded_body_pairs: set[frozenset[str]] = set()
    for contact_blk in root.findall("contact"):
        for child in contact_blk:
            if child.tag == "pair" and child.get("geom1") and child.get("geom2"):
                explicit_pairs[frozenset({child.attrib["geom1"], child.attrib["geom2"]})] = dict(child.attrib)
            elif child.tag == "exclude" and child.get("body1") and child.get("body2"):
                excluded_body_pairs.add(frozenset({child.attrib["body1"], child.attrib["body2"]}))

    body_geoms: dict[str, list[dict[str, str]]] = {}
    world_geoms: list[dict[str, str]] = []

    def walk_body(elem: ET.Element, inherited_cls: str) -> None:
        cur_cls = elem.get("childclass") or inherited_cls
        target = body_geoms.setdefault(elem.get("name", ""), []) if elem.tag == "body" and elem.get("name") else world_geoms
        for child in elem:
            if child.tag == "geom":
                if elem.tag != "body" or elem.get("name"):
                    target.append(_resolve_geom_attrs(child, cur_cls, class_geom))
            elif child.tag == "body":
                walk_body(child, cur_cls)

    for wb in worldbodies:
        walk_body(wb, "")

    floor_attrs = next((g for g in world_geoms if g.get("name") == floor_geom), None)
    if floor_attrs is None:
        floor_attrs = next((g for g in world_geoms if g.get("type") == "plane"), None)
    floor_found = floor_attrs is not None
    floor_priority = int(floor_attrs.get("priority", "0")) if floor_attrs is not None else None
    floor_name = floor_attrs.get("name", "") if floor_attrs is not None else ""
    if not floor_found:
        msg = f"Floor geom {floor_geom!r} not found in MJCF; cannot verify sole-vs-floor collision bitmasks or priority"
        (warnings if allow_missing_floor else errors).append(msg)

    def _active_geoms(bname: str) -> list[dict[str, str]]:
        return [
            g for g in body_geoms[bname]
            if _is_active_collision_geom(g)
            or (floor_name and g.get("name") and frozenset({g["name"], floor_name}) in explicit_pairs)
        ]

    sole_summary: dict[str, Any] = {}
    all_sole_priorities: set[int] = set()
    for fb in foot_bodies:
        if fb not in body_geoms:
            errors.append(f"Foot body {fb!r} not found in MJCF")
            continue
        col_geoms = _active_geoms(fb)
        if not col_geoms:
            errors.append(f"Foot body {fb!r} has 0 active collision geoms")
            continue
        floor_colliding: list[dict[str, str]] = []
        non_colliding: list[str] = []
        if floor_attrs is not None:
            excl_world = frozenset({fb, "world"}) in excluded_body_pairs
            for idx, g in enumerate(col_geoms):
                gname = g.get("name", f"{fb}:geom_{idx}")
                pair_ov = explicit_pairs.get(frozenset({gname, floor_name})) if (gname and floor_name) else None
                if pair_ov is not None:
                    floor_colliding.append(g)
                    if "friction" in pair_ov:
                        warnings.append(f"Explicit <pair> overrides friction between {gname!r} and {floor_name!r}; verify DR overrides this pair")
                elif not excl_world and _bitmasks_collide(g, floor_attrs):
                    floor_colliding.append(g)
                else:
                    non_colliding.append(gname)
            if non_colliding:
                errors.append(f"Foot body {fb!r} has collision geom(s) that CANNOT collide with floor (contype/conaffinity mismatch or <exclude>): {non_colliding}")
        else:
            floor_colliding = col_geoms

        prios = [int(g.get("priority", "0")) for g in floor_colliding]
        types: dict[str, int] = {}
        for g in floor_colliding:
            t = g.get("type", "sphere")
            types[t] = types.get(t, 0) + 1
        sole_summary[fb] = {
            "collision_geom_count": len(col_geoms),
            "floor_colliding_count": len(floor_colliding) if floor_attrs is not None else None,
            "geom_types": types,
            "priorities": sorted(set(prios)),
        }
        all_sole_priorities.update(prios)
        if not prios:
            errors.append(f"Foot body {fb!r} has 0 geoms capable of colliding with floor")
        else:
            if len(set(prios)) > 1:
                errors.append(f"Foot body {fb!r} has inconsistent sole collision geom priorities: {sorted(set(prios))}")
            if min(prios) < min_sole_priority:
                errors.append(f"Foot body {fb!r} sole priority {min(prios)} < required {min_sole_priority}")
            if floor_priority is not None and min(prios) <= floor_priority:
                errors.append(f"Foot body {fb!r} sole priority ({min(prios)}) must be > floor priority ({floor_priority})")

    if len(all_sole_priorities) > 1:
        errors.append(f"Sole collision priorities differ across foot bodies: {sorted(all_sole_priorities)}")

    support_summary: dict[str, int] = {}
    for sb in support_bodies:
        if sb not in body_geoms:
            errors.append(f"Critic support body {sb!r} not found in MJCF")
            continue
        col_geoms = _active_geoms(sb)
        if floor_attrs is not None:
            excl_world = frozenset({sb, "world"}) in excluded_body_pairs
            valid_floor = [
                g for g in col_geoms
                if (g.get("name") and floor_name and frozenset({g["name"], floor_name}) in explicit_pairs)
                or (not excl_world and _bitmasks_collide(g, floor_attrs))
            ]
            support_summary[sb] = len(valid_floor)
            if not valid_floor:
                reason = "visual-only body" if not col_geoms else "collision geoms cannot collide with floor (contype/conaffinity mismatch or <exclude>)"
                errors.append(f"Critic support body {sb!r} mounts 0 floor-colliding geoms ({reason})")
        else:
            support_summary[sb] = len(col_geoms)
            if not col_geoms:
                errors.append(f"Critic support body {sb!r} mounts 0 active collision geoms (visual-only body)")

    return {
        "ok": len(errors) == 0,
        "mode": "mjcf",
        "path": str(xml_path),
        "errors": errors,
        "warnings": warnings,
        "details": {
            "floor_found": floor_found,
            "floor_verified": floor_found,
            "floor_priority": floor_priority,
            "explicit_pairs_count": len(explicit_pairs),
            "excluded_body_pairs_count": len(excluded_body_pairs),
            "total_bodies": len(body_geoms),
            "sole_summary": sole_summary,
            "support_body_collision_counts": support_summary,
            "runtime_broadcast_note": "Static XML check only; verify per-env geom_friction[:, :, 0] broadcast at runtime.",
        },
    }


def check_motion(
    npz_path: Path,
    *,
    max_vel: float = 120.0,
    vel_key: str = "auto",
    allow_missing_vel: bool = False,
) -> dict[str, Any]:
    import numpy as np

    errors: list[str] = []
    warnings: list[str] = []
    nonfinite_arrays: dict[str, int] = {}

    with np.load(npz_path, allow_pickle=False) as archive:
        keys = list(archive.files)
        for k in keys:
            arr = archive[k]
            if np.issubdtype(arr.dtype, np.number):
                bad = int(np.size(arr) - np.isfinite(arr).sum())
                if bad > 0:
                    nonfinite_arrays[k] = bad
                    errors.append(f"Array {k!r} contains {bad} non-finite (NaN/Inf) entries")

        if vel_key != "auto":
            resolved_vel_keys = [vel_key] if vel_key in keys else []
            if not resolved_vel_keys:
                errors.append(f"Requested velocity key {vel_key!r} not found in {keys}")
        else:
            resolved_vel_keys = [c for c in ("dof_vels", "joint_vel", "joint_vels", "qvel") if c in keys]

        vel_stats: dict[str, Any] = {}
        all_vel_stats: dict[str, Any] = {}
        if not resolved_vel_keys:
            (warnings if allow_missing_vel else errors).append(f"No joint velocity array found among keys {keys}")
        else:
            for vk in resolved_vel_keys:
                raw_vel = np.asarray(archive[vk], dtype=np.float64)
                base_stats: dict[str, Any] | None = None
                if vk == "qvel" and raw_vel.ndim >= 2 and raw_vel.shape[-1] > 6:
                    warnings.append("Split 'qvel' into 6-DoF floating-base velocities (lin m/s, ang rad/s) and joint velocities (rad/s)")
                    b_lin, b_ang = raw_vel[..., :3], raw_vel[..., 3:6]
                    base_stats = {
                        "base_lin_vel_max_abs_mps": float(np.abs(b_lin[np.isfinite(b_lin)]).max()) if np.isfinite(b_lin).any() else 0.0,
                        "base_ang_vel_max_abs_rps": float(np.abs(b_ang[np.isfinite(b_ang)]).max()) if np.isfinite(b_ang).any() else 0.0,
                    }
                    vel = raw_vel[..., 6:]
                else:
                    if vk == "qvel":
                        warnings.append("Checking 'qvel' with <= 6 columns; unable to separate floating base from joints")
                    vel = raw_vel
                finite_mask = np.isfinite(vel)
                abs_vel = np.abs(vel[finite_mask]) if finite_mask.any() else np.array([0.0])
                max_abs = float(abs_vel.max()) if abs_vel.size else 0.0
                if vel.ndim >= 2:
                    frame_max = np.where(finite_mask, np.abs(vel), np.inf).max(axis=tuple(range(1, vel.ndim)))
                    spike_frames = int((frame_max > max_vel).sum())
                else:
                    spike_frames = int((abs_vel > max_vel).sum())
                spike_elements = int((abs_vel > max_vel).sum())
                entry: dict[str, Any] = {
                    "key": vk, "shape": list(vel.shape), "raw_shape": list(raw_vel.shape),
                    "max_abs": max_abs,
                    "p99": float(np.percentile(abs_vel, 99.0)) if abs_vel.size else 0.0,
                    "p999": float(np.percentile(abs_vel, 99.9)) if abs_vel.size else 0.0,
                    "threshold": max_vel, "spike_frames": spike_frames, "spike_elements": spike_elements,
                }
                if base_stats is not None:
                    entry["floating_base_stats"] = base_stats
                all_vel_stats[vk] = entry
                if not vel_stats:
                    vel_stats = entry
                if max_abs > max_vel:
                    errors.append(
                        f"Joint velocity spike in {vk!r}: max |v|={max_abs:.2f} > {max_vel:.2f} rad/s "
                        f"({spike_frames} frame(s), {spike_elements} element(s))"
                    )

    return {
        "ok": len(errors) == 0,
        "mode": "motion",
        "path": str(npz_path),
        "errors": errors,
        "warnings": warnings,
        "details": {
            "keys": keys, "nonfinite_arrays": nonfinite_arrays,
            "velocity_stats": vel_stats, "all_velocity_stats": all_vel_stats,
            "scope_note": "Checks .npz finiteness and velocity spikes only; verify packed store body/joint order separately.",
        },
    }


def check_mirror(spec_path: Path, *, atol: float = 1e-5) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    data = _load_structured(spec_path)
    perm, sign = data.get("mirror_joint_perm"), data.get("mirror_joint_sign")
    names, limits, declared_sym = data.get("joint_names"), data.get("joint_limits"), data.get("symmetric_joint_bounds")

    if not isinstance(perm, list) or not isinstance(sign, list) or not perm:
        return {
            "ok": False, "mode": "mirror", "path": str(spec_path),
            "errors": ["mirror spec requires non-empty lists 'mirror_joint_perm' and 'mirror_joint_sign'"],
            "warnings": [], "details": {},
        }

    dof = len(perm)
    if len(sign) != dof:
        errors.append(f"Length mismatch: mirror_joint_perm ({dof}) != mirror_joint_sign ({len(sign)})")
    if names is not None and (not isinstance(names, list) or len(names) != dof):
        errors.append(f"joint_names length must equal {dof}")

    if any(isinstance(p, bool) or not isinstance(p, int) for p in perm) or sorted(perm) != list(range(dof)):
        errors.append("mirror_joint_perm must be a bijection of integers 0..dof-1")
    else:
        for i, p in enumerate(perm):
            if perm[p] != i:
                errors.append(f"mirror_joint_perm is not an involution: perm[{i}]={p}, perm[{p}]={perm[p]}")
        if len(sign) == dof:
            for i, s in enumerate(sign):
                if isinstance(s, bool) or s not in (-1, 1):
                    errors.append(f"mirror_joint_sign[{i}]={s!r} must be -1 or +1")
                elif sign[perm[i]] != s:
                    errors.append(f"Paired mirror signs disagree at ({i}, {perm[i]}): {s} vs {sign[perm[i]]}")

    computed_asym: dict[int, tuple[float, float]] = {}
    asym_verified = False
    if limits is None:
        warnings.append("joint_limits omitted; asymmetric joint limit masking was NOT verified")
    elif not errors:
        if not isinstance(limits, list) or len(limits) != dof:
            errors.append(f"joint_limits must be a list of length {dof}")
        else:
            parsed: list[tuple[float, float]] = []
            for j, pair in enumerate(limits):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(_is_real(x) for x in pair):
                    errors.append(f"joint_limits[{j}] must be finite [lo, hi], got {pair!r}")
                elif float(pair[0]) > float(pair[1]):
                    errors.append(f"Invalid joint_limits[{j}]: lo ({float(pair[0])}) > hi ({float(pair[1])})")
                else:
                    parsed.append((float(pair[0]), float(pair[1])))

            if len(parsed) == dof and not errors:
                for j, (lo, hi) in enumerate(parsed):
                    plo, phi = parsed[int(perm[j])]
                    sym_lo, sym_hi = (max(lo, -phi), min(hi, -plo)) if sign[j] < 0 else (max(lo, plo), min(hi, phi))
                    if sym_lo > sym_hi + atol:
                        errors.append(f"Joint {j} has empty symmetric mirror sub-range: [{sym_lo}, {sym_hi}]")
                    elif abs(sym_lo - lo) > atol or abs(sym_hi - hi) > atol:
                        computed_asym[j] = (sym_lo, sym_hi)

                if declared_sym is not None and not isinstance(declared_sym, list):
                    errors.append("symmetric_joint_bounds must be a list of [joint_idx, sym_lo, sym_hi]")
                elif isinstance(declared_sym, list):
                    seen: set[int] = set()
                    for row_i, row in enumerate(declared_sym):
                        if not isinstance(row, (list, tuple)) or len(row) != 3:
                            errors.append(f"symmetric_joint_bounds[{row_i}] must be [joint_idx, sym_lo, sym_hi]")
                            continue
                        idx, dlo, dhi = row
                        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < dof):
                            errors.append(f"symmetric_joint_bounds[{row_i}] invalid joint_idx: {idx!r}")
                            continue
                        if idx in seen:
                            errors.append(f"Duplicate joint index {idx} in symmetric_joint_bounds")
                            continue
                        seen.add(idx)
                        if not (_is_real(dlo) and _is_real(dhi)):
                            errors.append(f"Non-finite bound in symmetric_joint_bounds[{row_i}]: {row!r}")
                        elif float(dlo) > float(dhi):
                            errors.append(f"Inverted symmetric_joint_bounds[{row_i}]: [{dlo}, {dhi}]")
                        elif idx in computed_asym:
                            elo, ehi = computed_asym[idx]
                            if abs(float(dlo) - elo) > atol or abs(float(dhi) - ehi) > atol:
                                errors.append(f"Joint {idx} symmetric_joint_bounds [{dlo}, {dhi}] != expected [{elo}, {ehi}]")
                        else:
                            errors.append(f"Unexpected non-asymmetric joint index {idx} in symmetric_joint_bounds")
                    missing = sorted(set(computed_asym) - seen)
                    if missing:
                        errors.append(f"Missing asymmetric joint index(es) in symmetric_joint_bounds: {missing}")
                elif computed_asym:
                    errors.append(
                        f"Asymmetric joint limits detected ({sorted(computed_asym.items())}) "
                        "but 'symmetric_joint_bounds' list is missing"
                    )
                asym_verified = not errors

    return {
        "ok": not errors,
        "mode": "mirror",
        "path": str(spec_path),
        "errors": errors,
        "warnings": warnings,
        "details": {
            "dof": dof,
            "asymmetric_bounds_verified": asym_verified,
            "asymmetric_joint_bounds": [[j, lo, hi] for j, (lo, hi) in sorted(computed_asym.items())],
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FlashMimic 0-GPU pre-flight contract verifier.")
    sub = p.add_subparsers(dest="mode", required=True)

    p_cfg = sub.add_parser("config", help="Validate a FlashMimic YAML/JSON config.")
    p_cfg.add_argument("path", type=Path)
    p_cfg.add_argument("--base-config", type=Path, default=None, help="Optional base YAML/JSON to merge overlay onto.")
    p_cfg.add_argument("--allow-uniform-fallback", action="store_true")
    p_cfg.add_argument("--verify-paths", action="store_true")
    p_cfg.add_argument("--require-runnable", action="store_true")
    p_cfg.add_argument("--allow-custom-robot", action="store_true")
    p_cfg.add_argument("--core-index", type=str, default=None)
    p_cfg.add_argument("--progress-clock", choices=("wall_clock", "updates"), default=None)

    p_mj = sub.add_parser("mjcf", help="Validate MJCF sole collision bitmasks/priority & Critic support geoms.")
    p_mj.add_argument("path", type=Path)
    p_mj.add_argument("--foot-bodies", type=str, default="", help="Comma-separated foot body names.")
    p_mj.add_argument("--support-bodies", type=str, default="", help="Comma-separated Critic support body names.")
    p_mj.add_argument("--floor-geom", type=str, default="floor")
    p_mj.add_argument("--min-sole-priority", type=int, default=1)
    p_mj.add_argument("--allow-missing-floor", action="store_true")

    p_mot = sub.add_parser("motion", help="Scan a motion .npz file for NaN/Inf and velocity spikes.")
    p_mot.add_argument("path", type=Path)
    p_mot.add_argument("--max-vel", type=float, default=120.0)
    p_mot.add_argument("--vel-key", type=str, default="auto")
    p_mot.add_argument("--allow-missing-vel", action="store_true")

    p_mir = sub.add_parser("mirror", help="Validate mirror permutation involution, signs, and asymmetric limits.")
    p_mir.add_argument("path", type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.mode == "config":
            result = check_config(
                args.path,
                base_config=args.base_config,
                allow_uniform_fallback=args.allow_uniform_fallback,
                verify_paths=args.verify_paths,
                require_runnable=args.require_runnable,
                allow_custom_robot=args.allow_custom_robot,
                core_index_override=args.core_index,
                progress_clock_override=args.progress_clock,
            )
        elif args.mode == "mjcf":
            result = check_mjcf(
                args.path,
                foot_bodies=[x.strip() for x in args.foot_bodies.split(",") if x.strip()],
                support_bodies=[x.strip() for x in args.support_bodies.split(",") if x.strip()],
                floor_geom=args.floor_geom,
                min_sole_priority=args.min_sole_priority,
                allow_missing_floor=args.allow_missing_floor,
            )
        elif args.mode == "motion":
            result = check_motion(
                args.path, max_vel=args.max_vel, vel_key=args.vel_key, allow_missing_vel=args.allow_missing_vel
            )
        elif args.mode == "mirror":
            result = check_mirror(args.path)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
        encoded = json.dumps(result, indent=2, sort_keys=True, default=str)
    except Exception as exc:
        print(json.dumps({"ok": False, "mode": args.mode, "errors": [f"{type(exc).__name__}: {exc}"], "warnings": []}, indent=2, default=str))
        return 2

    print(encoded)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
