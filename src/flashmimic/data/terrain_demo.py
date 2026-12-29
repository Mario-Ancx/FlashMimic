"""Synthetic <=12-box analytical terrain-pack generator (``flashmimic-prepare-data terrain-demo``).

Generates deterministic multi-archetype ``TerrainPack`` ``.npz`` archives (stairs, elevated
platforms, stepping blocks, and flat pads) compatible with ``AnalyticalTerrainTable.load``,
``TerrainPack.load``, and ``flashmimic-train --config configs/g1_terrain.yaml --terrain-pack``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from flashmimic.tasks.analytical_terrain import (
    MAX_TERRAIN_BOXES,
    AnalyticalTerrainTable,
    pack_obbs_for_clip,
)

from .motion_store import sha

TERRAIN_DEMO_FAMILIES: tuple[str, ...] = (
    "stairs",
    "elevated_platform",
    "stepping_blocks",
    "flat_pad",
)


def _yaw_quat_wxyz(yaw_rad: float) -> list[float]:
    half = 0.5 * float(yaw_rad)
    w = math.cos(half)
    z = math.sin(half)
    if w < 0.0:
        w, z = -w, -z
    return [float(w), 0.0, 0.0, float(z)]


def _make_stairs_scene(rng: np.random.Generator) -> list[dict[str, Any]]:
    num_steps = int(rng.integers(4, 9))  # 4..8 steps (<= 12 boxes)
    riser = float(rng.uniform(0.13, 0.18))
    tread = float(rng.uniform(0.28, 0.34))
    width_half = float(rng.uniform(0.75, 1.05))
    x0 = float(rng.uniform(0.55, 0.85))
    obbs: list[dict[str, Any]] = []
    for k in range(num_steps):
        top_z = (k + 1) * riser
        hz = 0.5 * top_z
        cx = x0 + (k + 0.5) * tread
        obbs.append(
            {
                "pos_w": [cx, 0.0, hz],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "half_size": [0.5 * tread, width_half, hz],
            }
        )
    return obbs


def _make_platform_scene(rng: np.random.Generator) -> list[dict[str, Any]]:
    plat_h = float(rng.uniform(0.32, 0.55))
    step_h = 0.5 * plat_h
    plat_hx = float(rng.uniform(0.65, 1.05))
    plat_hy = float(rng.uniform(0.70, 1.05))
    step_hx = float(rng.uniform(0.22, 0.30))
    step_x = float(rng.uniform(0.55, 0.75))
    plat_x = step_x + step_hx + plat_hx
    return [
        {
            "pos_w": [step_x, 0.0, 0.5 * step_h],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "half_size": [step_hx, plat_hy, 0.5 * step_h],
        },
        {
            "pos_w": [plat_x, 0.0, 0.5 * plat_h],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "half_size": [plat_hx, plat_hy, 0.5 * plat_h],
        },
    ]


def _make_stepping_blocks_scene(rng: np.random.Generator) -> list[dict[str, Any]]:
    num_blocks = int(rng.integers(4, 9))  # 4..8 blocks
    obbs: list[dict[str, Any]] = []
    x = float(rng.uniform(0.45, 0.65))
    for k in range(num_blocks):
        h = float(rng.uniform(0.12, 0.32))
        hx = float(rng.uniform(0.18, 0.28))
        hy = float(rng.uniform(0.18, 0.28))
        y = (1.0 if (k % 2 == 0) else -1.0) * float(rng.uniform(0.12, 0.26))
        yaw = float(rng.uniform(-0.22, 0.22))
        obbs.append(
            {
                "pos_w": [x, y, 0.5 * h],
                "quat_wxyz": _yaw_quat_wxyz(yaw),
                "half_size": [hx, hy, 0.5 * h],
            }
        )
        x += float(rng.uniform(0.48, 0.66))
    return obbs


def _make_flat_pad_scene(rng: np.random.Generator) -> list[dict[str, Any]]:
    pad_h = float(rng.uniform(0.05, 0.14))
    pad_hx = float(rng.uniform(0.75, 1.35))
    pad_hy = float(rng.uniform(0.75, 1.25))
    pad_x = float(rng.uniform(0.95, 1.45))
    return [
        {
            "pos_w": [pad_x, 0.0, 0.5 * pad_h],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "half_size": [pad_hx, pad_hy, 0.5 * pad_h],
        }
    ]


def generate_terrain_demo_pack(
    output_path: str | Path,
    *,
    num_scenes: int = 16,
    seed: int = 42,
    floor_z: float = 0.0,
) -> dict[str, Any]:
    """Generate and verify a deterministic synthetic ``<=12-box`` ``TerrainPack`` ``.npz``."""
    if isinstance(num_scenes, bool) or not isinstance(num_scenes, int) or num_scenes < 1:
        raise ValueError(f"num_scenes must be an integer >= 1, got {num_scenes!r}")
    if isinstance(floor_z, bool) or not isinstance(floor_z, (int, float, np.integer, np.floating)):
        raise ValueError(f"floor_z must be a finite real number, got {floor_z!r}")
    floor_val = float(floor_z)
    if not math.isfinite(floor_val):
        raise ValueError(f"floor_z must be finite (no NaN/Inf), got {floor_z!r}")

    rng = np.random.default_rng(int(seed))
    builders = (
        _make_stairs_scene,
        _make_platform_scene,
        _make_stepping_blocks_scene,
        _make_flat_pad_scene,
    )

    clip_pos = np.empty((num_scenes, MAX_TERRAIN_BOXES, 3), dtype=np.float32)
    clip_quat = np.empty((num_scenes, MAX_TERRAIN_BOXES, 4), dtype=np.float32)
    clip_half = np.empty((num_scenes, MAX_TERRAIN_BOXES, 3), dtype=np.float32)
    clip_active = np.empty((num_scenes, MAX_TERRAIN_BOXES), dtype=np.float32)
    scene_names: list[str] = []
    scene_families: list[str] = []
    family_ids = np.empty((num_scenes,), dtype=np.int32)
    family_counts: dict[str, int] = {fam: 0 for fam in TERRAIN_DEMO_FAMILIES}
    parked_z = min(-10.0, floor_val - 10.0)

    for i in range(num_scenes):
        fam_idx = i % len(TERRAIN_DEMO_FAMILIES)
        fam_name = TERRAIN_DEMO_FAMILIES[fam_idx]
        obbs = builders[fam_idx](rng)
        if not (1 <= len(obbs) <= MAX_TERRAIN_BOXES):
            raise RuntimeError(f"Generated scene {i} had {len(obbs)} boxes")
        if floor_val != 0.0:
            for box in obbs:
                box["pos_w"][2] = float(box["pos_w"][2]) + floor_val
        pos, quat, half, active = pack_obbs_for_clip(obbs, num_slots=MAX_TERRAIN_BOXES)
        # Keep inactive parked slots strictly beneath floor_val.
        inactive_mask = active < 0.5
        if np.any(inactive_mask):
            pos[inactive_mask, 2] = np.float32(parked_z)
        clip_pos[i] = pos
        clip_quat[i] = quat
        clip_half[i] = half
        clip_active[i] = active
        scene_names.append(f"demo_{i:04d}_{fam_name}")
        scene_families.append(fam_name)
        family_ids[i] = fam_idx
        family_counts[fam_name] += 1

    out_p = Path(output_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(out_p.name + f".tmp-{os.getpid()}.npz")
    with tmp.open("wb") as fh:
        np.savez(
            fh,
            clip_box_pos=clip_pos,
            clip_box_quat=clip_quat,
            clip_box_half=clip_half,
            clip_box_active=clip_active,
            scene_names=np.asarray(scene_names),
            scene_families=np.asarray(scene_families),
            family_ids=family_ids,
            floor_z=np.asarray(floor_val, dtype=np.float32),
        )
    tmp.replace(out_p)

    # Readback validation through AnalyticalTerrainTable.load.
    table = AnalyticalTerrainTable.load(out_p)
    if table.num_clips != num_scenes or table.num_slots != MAX_TERRAIN_BOXES:
        raise RuntimeError(
            f"Terrain pack readback mismatch: clips={table.num_clips}, slots={table.num_slots}"
        )

    return {
        "schema": "flashmimic.terrain_demo.v1",
        "output": str(out_p),
        "sha256": sha(out_p),
        "num_scenes": num_scenes,
        "num_slots": MAX_TERRAIN_BOXES,
        "seed": int(seed),
        "floor_z": floor_val,
        "active_boxes_min": int(clip_active.sum(axis=1).min()),
        "active_boxes_max": int(clip_active.sum(axis=1).max()),
        "family_counts": family_counts,
    }
