"""Upstream LAFAN1 Unitree G1 CSV -> canonical 50 Hz motion-store converter.

Converts public 30 Hz G1-retargeted LAFAN1 CSVs (``LAFAN1_Retargeting_Dataset``
36-column format: ``[root_pos(3), root_quat_xyzw(4), joint_pos(29)]``) onto the exact
upstream ``arange(0, (N_30 - 1) / 30, 1 / 50)`` time grid (mapping the 40 canonical
clips totaling 264,705 30 Hz frames to exactly 441,120 50 Hz frames and 862 disjoint
500-frame evaluation windows) using the bundled mesh-free G1 MuJoCo XML:
  - ``full-40``: full-length 50 Hz clips
  - ``windows-862``: non-overlapping 10 s (500-frame) evaluation windows named
    ``{stem}_seg{idx:02d}`` sliced directly from the full 50 Hz trajectories so window
    velocities match full-clip velocities bit-for-bit including endpoints
  - ``both``: emits both ``full40/`` and ``windows862/`` stores in one pass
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

# Exact 40 canonical LAFAN1 G1 CSV stems and verified (30 Hz -> 50 Hz) frame counts
# (sum_30hz = 264,705 -> sum_50hz = 441,120 -> sum(L_50 // 500) = 862 windows).
CANONICAL_LAFAN1_G1_CLIPS: tuple[tuple[str, int, int], ...] = (
    ("dance1_subject1", 3945, 6574),
    ("dance1_subject2", 3945, 6574),
    ("dance1_subject3", 3945, 6574),
    ("dance2_subject1", 6771, 11284),
    ("dance2_subject2", 6771, 11284),
    ("dance2_subject3", 6771, 11284),
    ("dance2_subject4", 6771, 11284),
    ("dance2_subject5", 6771, 11284),
    ("fallAndGetUp1_subject1", 5047, 8410),
    ("fallAndGetUp1_subject4", 5047, 8410),
    ("fallAndGetUp1_subject5", 5047, 8410),
    ("fallAndGetUp2_subject2", 4918, 8195),
    ("fallAndGetUp2_subject3", 4918, 8195),
    ("fallAndGetUp3_subject1", 3066, 5109),
    ("fight1_subject2", 7347, 12244),
    ("fight1_subject3", 7347, 12244),
    ("fight1_subject5", 7347, 12244),
    ("fightAndSports1_subject1", 7355, 12257),
    ("fightAndSports1_subject4", 7355, 12257),
    ("jumps1_subject1", 7334, 12222),
    ("jumps1_subject2", 7334, 12222),
    ("jumps1_subject5", 7334, 12222),
    ("run1_subject2", 7135, 11890),
    ("run1_subject5", 7135, 11890),
    ("run2_subject1", 7345, 12240),
    ("run2_subject4", 7345, 12240),
    ("sprint1_subject2", 8194, 13655),
    ("sprint1_subject4", 8194, 13655),
    ("walk1_subject1", 7840, 13065),
    ("walk1_subject2", 7840, 13065),
    ("walk1_subject5", 7840, 13065),
    ("walk2_subject1", 7146, 11909),
    ("walk2_subject3", 7146, 11909),
    ("walk2_subject4", 7146, 11909),
    ("walk3_subject1", 7399, 12330),
    ("walk3_subject2", 7399, 12330),
    ("walk3_subject3", 7399, 12330),
    ("walk3_subject4", 7399, 12330),
    ("walk3_subject5", 7399, 12330),
    ("walk4_subject1", 4918, 8195),
)


def _parse_order_file(order_file: Path) -> list[tuple[str, str | None]]:
    """Parse a sha256sum-style ``<sha256>  <name>.csv`` or plain stem order file."""
    entries: list[tuple[str, str | None]] = []
    for raw_line in order_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 64 and all(c in "0123456789abcdefABCDEF" for c in parts[0]):
            expected_sha = parts[0].lower()
            target_name = Path(parts[-1].lstrip("*")).stem
            entries.append((target_name, expected_sha))
        else:
            entries.append((Path(parts[0]).stem, None))
    if not entries:
        raise ValueError(f"Empty LAFAN1 order file: {order_file}")
    stems = [s for s, _ in entries]
    if len(set(stems)) != len(stems):
        raise ValueError(f"Duplicate entries in LAFAN1 order file: {order_file}")
    return entries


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
    velocity_mode: str = "official",
    order_file: str | Path | None = None,
    strict_canonical: bool = False,
    build_mmap: bool = False,
    xml_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert upstream LAFAN1 G1 CSV files into 50 Hz full-clip and/or 10 s window stores.

    Windows are sliced directly from the full 50 Hz converted arrays so per-window
    velocities match full-clip velocities bit-for-bit including window boundaries.
    """
    if mode not in ("windows-862", "full-40", "both"):
        raise ValueError(f"mode must be 'windows-862', 'full-40', or 'both', got {mode!r}")
    if int(dst_fps) != 50:
        raise ValueError(f"Canonical FlashMimic motion stores require dst_fps=50, got {dst_fps!r}")
    if isinstance(window_frames, bool) or int(window_frames) < 3:
        raise ValueError(f"window_frames must be an integer >= 3, got {window_frames!r}")
    if velocity_mode not in ("official", "gradient"):
        raise ValueError(f"velocity_mode must be 'official' or 'gradient', got {velocity_mode!r}")

    in_dir = Path(input_dir).expanduser().resolve(strict=True)
    if not in_dir.is_dir():
        raise NotADirectoryError(f"LAFAN1 CSV input directory not found: {in_dir}")
    discovered = sorted(in_dir.glob("*.csv"), key=lambda p: p.stem)
    if not discovered:
        discovered = sorted(in_dir.rglob("*.csv"), key=lambda p: p.stem)
    if not discovered:
        raise FileNotFoundError(f"No *.csv files found under {in_dir}")
    by_stem: dict[str, Path] = {}
    for p in discovered:
        if p.stem in by_stem:
            raise ValueError(
                f"Duplicate CSV file stem {p.stem!r} under LAFAN1 input directory: "
                f"{by_stem[p.stem]} vs {p}"
            )
        by_stem[p.stem] = p

    order_verified = False
    ordered_csvs: list[Path] = []
    if order_file is not None:
        order_p = Path(order_file).expanduser().resolve(strict=True)
        parsed = _parse_order_file(order_p)
        for stem, expected_sha in parsed:
            if stem not in by_stem:
                raise FileNotFoundError(
                    f"LAFAN1 order file {order_p} requires {stem}.csv under {in_dir}"
                )
            csv_p = by_stem[stem]
            if expected_sha is not None:
                actual_sha = sha(csv_p)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"LAFAN1 CSV SHA-256 mismatch for {csv_p.name}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
            ordered_csvs.append(csv_p)
        order_verified = True
    else:
        ordered_csvs = [by_stem[stem] for stem in sorted(by_stem)]

    canonical_by_stem = {stem: (n30, n50) for stem, n30, n50 in CANONICAL_LAFAN1_G1_CLIPS}
    canonical_order = [stem for stem, _, _ in CANONICAL_LAFAN1_G1_CLIPS]
    if strict_canonical:
        actual_order = [p.stem for p in ordered_csvs]
        if actual_order != canonical_order:
            raise ValueError(
                f"--strict-canonical requires the exact 40 canonical LAFAN1 G1 clips in canonical order "
                f"(got {len(actual_order)} clips; missing={sorted(set(canonical_order) - set(actual_order))[:5]})"
            )

    model = load_kinematics_model(G1, xml_path=xml_path)
    want_full = mode in ("full-40", "both")
    want_windows = mode in ("windows-862", "both")

    full_records: list[tuple[str, dict[str, np.ndarray]]] = []
    window_records: list[tuple[str, dict[str, np.ndarray]]] = []
    win_len = int(window_frames)

    for csv_path in ordered_csvs:
        stem = csv_path.stem
        rp_src, rq_src, jp_src = load_csv_trajectory(csv_path, G1, quat_order=quat_order)
        if strict_canonical:
            exp_n30, exp_n50 = canonical_by_stem[stem]
            if len(rp_src) != exp_n30:
                raise ValueError(
                    f"--strict-canonical frame count mismatch on {stem}: "
                    f"got {len(rp_src)} 30 Hz frames, expected {exp_n30}"
                )
        rp_50, rq_50, jp_50 = resample_joint_trajectory(
            rp_src, rq_src, jp_src, src_fps=float(src_fps), dst_fps=50.0, stride=1, grid="official"
        )
        if strict_canonical:
            _, exp_n50 = canonical_by_stem[stem]
            if len(rp_50) != exp_n50:
                raise ValueError(
                    f"--strict-canonical resampled count mismatch on {stem}: "
                    f"got {len(rp_50)} 50 Hz frames, expected {exp_n50}"
                )
        fields_full = compute_fk_motion_fields(
            G1, rp_50, rq_50, jp_50, fps=50.0, model=model, velocity_mode=velocity_mode
        )
        if want_full:
            full_records.append((stem, fields_full))

        if want_windows:
            n_windows = len(rp_50) // win_len
            for seg_idx in range(n_windows):
                a = seg_idx * win_len
                b = a + win_len
                fields_win = {
                    k: np.ascontiguousarray(v[a:b], dtype=np.float32)
                    for k, v in fields_full.items()
                }
                window_records.append((f"{stem}_seg{seg_idx:02d}", fields_win))

    if want_windows and not window_records:
        raise ValueError(
            f"No {win_len}-frame windows could be extracted from {len(ordered_csvs)} CSV file(s) "
            "(all resampled clips were shorter than --window-frames)"
        )

    out_root = Path(output_dir).expanduser().resolve()
    summary: dict[str, Any] = {
        "schema": "flashmimic.lafan1_conversion.v1",
        "mode": mode,
        "source_csv_count": len(ordered_csvs),
        "src_fps": float(src_fps),
        "dst_fps": 50,
        "velocity_mode": velocity_mode,
        "order_verified": order_verified,
        "strict_canonical": bool(strict_canonical),
        "window_frames": win_len,
        "outputs": {},
    }
    base_meta = {
        "materializer": "flashmimic.data.lafan1",
        "source_format": "lafan1_g1_csv",
        "src_fps": float(src_fps),
        "quat_order": quat_order,
        "velocity_mode": velocity_mode,
        "order_verified": order_verified,
        "strict_canonical": bool(strict_canonical),
        "source_csv_count": len(ordered_csvs),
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
