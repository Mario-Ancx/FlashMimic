"""Upstream LAFAN1 Unitree G1 CSV -> canonical 50 Hz motion-store converter.

Converts public 30 Hz G1-retargeted LAFAN1 CSVs (e.g. ``LAFAN1_Retargeting_Dataset``
36-column format: ``[root_pos(3), root_quat_xyzw(4), joint_pos(29)]``) into:
  - ``full-40``: full-length 50 Hz clips (40 clips / 441,120 frames on canonical LAFAN1)
  - ``windows-862``: non-overlapping 10 s (500-frame) evaluation windows named
    ``{stem}_seg{idx:02d}`` (862 windows / 431,000 frames on canonical LAFAN1)
  - ``both``: emits both ``full40/`` and ``windows862/`` stores in one pass

Uses the bundled mesh-free G1 MuJoCo XML for exact 14-body FK and finite-difference
velocities, outputting 100% schema-valid ``unilab.sonic.motion`` stores ready for
``flashmimic-eval``, ``deploy/export_motion_pack.py``, and ``flashmimic-sim2sim``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from flashmimic.robots import G1

from .kinematics import (
    SMPL_PLACEHOLDER_SHAPES,
    compute_fk_motion_fields,
    load_csv_trajectory,
    load_kinematics_model,
    resample_joint_trajectory,
)
from .motion_store import mmap as _build_mmap_cmd, sha, validate_manifest, write_json
from .robot_motions import robot_field_shapes_for_spec


def _write_g1_store(
    clip_records: list[tuple[str, dict[str, np.ndarray]]],
    output_dir: Path,
    *,
    metadata: dict[str, Any],
    build_mmap: bool = False,
) -> dict[str, Any]:
    out = output_dir.resolve()
    clips_dir = out / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    fields_spec = robot_field_shapes_for_spec(G1) | SMPL_PLACEHOLDER_SHAPES

    manifest_clips: list[dict[str, Any]] = []
    total_frames = 0
    for idx, (clip_id, fields) in enumerate(clip_records):
        rel_path = f"clips/{idx:06d}.npz"
        clip_path = out / rel_path
        tmp = clip_path.with_suffix(f".tmp-{os.getpid()}")
        with tmp.open("wb") as stream:
            np.savez(stream, fps=np.asarray(50, dtype=np.int32), **fields)
        tmp.replace(clip_path)
        n_frames = int(len(fields["root_pos"]))
        total_frames += n_frames
        manifest_clips.append(
            {
                "id": clip_id,
                "source_clip_id": int(idx),
                "path": rel_path,
                "num_frames": n_frames,
                "fps": 50,
                "sha256": sha(clip_path),
                "has_smpl": False,
            }
        )

    manifest = {
        "schema": "unilab.sonic.motion",
        "version": 1,
        "fps": 50,
        "joint_order": list(G1.joints),
        "body_order": list(G1.bodies),
        "fields": [
            {"name": key, "dtype": "float32", "shape": ["num_frames", *tail]}
            for key, tail in fields_spec.items()
        ],
        "clips": manifest_clips,
        "metadata": metadata,
    }
    validate_manifest(manifest)
    manifest_path = out / "manifest.json"
    write_json(manifest_path, manifest)

    result: dict[str, Any] = {
        "store_dir": str(out),
        "manifest": str(manifest_path),
        "manifest_sha256": sha(manifest_path),
        "clips": len(manifest_clips),
        "frames": total_frames,
    }
    if build_mmap:
        from argparse import Namespace

        mmap_dir = out / "mmap"
        _build_mmap_cmd(Namespace(manifest=str(manifest_path), output=str(mmap_dir), robot="g1"))
        result["mmap_dir"] = str(mmap_dir)
    return result


def convert_lafan1_csvs(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    mode: str = "both",
    src_fps: float = 30.0,
    dst_fps: int = 50,
    window_frames: int = 500,
    quat_order: str = "xyzw",
    build_mmap: bool = False,
    xml_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert upstream LAFAN1 G1 CSV files into 50 Hz full-clip and/or 10 s window stores."""
    if mode not in ("windows-862", "full-40", "both"):
        raise ValueError(f"mode must be 'windows-862', 'full-40', or 'both', got {mode!r}")
    if int(dst_fps) != 50:
        raise ValueError(f"Canonical FlashMimic motion stores require dst_fps=50, got {dst_fps!r}")
    if isinstance(window_frames, bool) or int(window_frames) < 3:
        raise ValueError(f"window_frames must be an integer >= 3, got {window_frames!r}")

    in_dir = Path(input_dir).expanduser().resolve(strict=True)
    if not in_dir.is_dir():
        raise NotADirectoryError(f"LAFAN1 CSV input directory not found: {in_dir}")
    csv_files = sorted(in_dir.glob("*.csv"), key=lambda p: p.stem)
    if not csv_files:
        csv_files = sorted(in_dir.rglob("*.csv"), key=lambda p: p.stem)
    if not csv_files:
        raise FileNotFoundError(f"No *.csv files found under {in_dir}")
    stems = [p.stem for p in csv_files]
    if len(set(stems)) != len(stems):
        raise ValueError("Duplicate CSV file stems detected under LAFAN1 input directory")

    model = load_kinematics_model(G1, xml_path=xml_path)
    want_full = mode in ("full-40", "both")
    want_windows = mode in ("windows-862", "both")

    full_records: list[tuple[str, dict[str, np.ndarray]]] = []
    window_records: list[tuple[str, dict[str, np.ndarray]]] = []
    win_len = int(window_frames)

    for csv_path in csv_files:
        stem = csv_path.stem
        rp_src, rq_src, jp_src = load_csv_trajectory(csv_path, G1, quat_order=quat_order)
        rp_50, rq_50, jp_50 = resample_joint_trajectory(
            rp_src, rq_src, jp_src, src_fps=float(src_fps), dst_fps=50.0, stride=1
        )
        if want_full:
            fields_full = compute_fk_motion_fields(G1, rp_50, rq_50, jp_50, fps=50.0, model=model)
            full_records.append((stem, fields_full))

        if want_windows:
            n_windows = len(rp_50) // win_len
            for seg_idx in range(n_windows):
                a = seg_idx * win_len
                b = a + win_len
                fields_win = compute_fk_motion_fields(
                    G1, rp_50[a:b], rq_50[a:b], jp_50[a:b], fps=50.0, model=model
                )
                window_records.append((f"{stem}_seg{seg_idx:02d}", fields_win))

    if want_windows and not window_records:
        raise ValueError(
            f"No {win_len}-frame windows could be extracted from {len(csv_files)} CSV file(s) "
            "(all resampled clips were shorter than --window-frames)"
        )

    out_root = Path(output_dir).expanduser().resolve()
    summary: dict[str, Any] = {
        "schema": "flashmimic.lafan1_conversion.v1",
        "mode": mode,
        "source_csv_count": len(csv_files),
        "src_fps": float(src_fps),
        "dst_fps": 50,
        "window_frames": win_len,
        "outputs": {},
    }
    base_meta = {
        "materializer": "flashmimic.data.lafan1",
        "source_format": "lafan1_g1_csv",
        "src_fps": float(src_fps),
        "quat_order": quat_order,
        "source_csv_count": len(csv_files),
    }

    if want_full:
        target = out_root / "full40" if mode == "both" else out_root
        summary["outputs"]["full-40"] = _write_g1_store(
            full_records,
            target,
            metadata={**base_meta, "mode": "full-40"},
            build_mmap=build_mmap,
        )
    if want_windows:
        target = out_root / "windows862" if mode == "both" else out_root
        summary["outputs"]["windows-862"] = _write_g1_store(
            window_records,
            target,
            metadata={**base_meta, "mode": "windows-862", "window_frames": win_len},
            build_mmap=build_mmap,
        )
    return summary
