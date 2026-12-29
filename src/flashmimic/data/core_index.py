"""Deterministic balanced-bisecting prototype ``core_index.json`` builder.

Computes robot-agnostic 32-frame kinematic clip descriptors (for G1 29-DoF, T800 25-DoF,
or any registered ``RobotSpec``) directly on CPU from either a verified global ``mmap``
sidecar or verified per-clip ``.npz`` archives, applies the exact same manifest-aware
blacklist resolver used at training time (distinguishing packed positions from source IDs
and verifying pinned ``(position, clip_id)`` bindings fail-closed), runs balanced PCA
bisection to select ``K`` medoids (default ``4,096``), and writes a corpus-bound
``core_index.json`` carrying ``manifest_sha256``, ``eligible``, ``clip_ids``, ``core``,
and optional ``blacklist_sha256``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from flashmimic.engine.motion import (
    _read_npy_header,
    extract_manifest_source_ids,
    resolve_clip_blacklist,
)

from .motion_store import sha, validate_manifest

_CORE_FEATURE_MMAP_KEYS: tuple[str, ...] = (
    "joint_pos",
    "root_pos",
    "root_lin_vel_w",
    "root_ang_vel_w",
)


def _load_blacklist_positions(
    blacklist_path: Path,
    clips: list[dict[str, Any]],
) -> tuple[set[int], str]:
    """Resolve a JSON or JSONL blacklist file using the shared manifest-aware resolver."""
    clip_names = [str(c["id"]) for c in clips]
    src_ids = extract_manifest_source_ids(clips, path_label="<manifest>")
    return resolve_clip_blacklist(
        blacklist_path,
        manifest_clip_names=clip_names,
        manifest_source_ids=src_ids,
        num_clips=len(clips),
    )


def _extract_declared_drop_jump_ids(blacklist_path: Path) -> set[str]:
    """Extract optional ``dropped_jump_clips[].clip_id`` names from a JSON blacklist."""
    if blacklist_path.suffix.lower() == ".jsonl":
        return set()
    raw = blacklist_path.read_text(encoding="utf-8").strip()
    if not raw:
        return set()
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        return set()
    drops = doc.get("dropped_jump_clips")
    if not isinstance(drops, list):
        return set()
    out: set[str] = set()
    for rec in drops:
        if isinstance(rec, dict) and isinstance(rec.get("clip_id"), str) and rec["clip_id"]:
            out.add(str(rec["clip_id"]))
    return out


def _clip_feature_row(
    q: np.ndarray,
    z: np.ndarray,
    speed_xy: np.ndarray,
    yaw_rate: np.ndarray,
    clip_length: int,
) -> np.ndarray:
    """Compute canonical ``3*D + 8`` kinematic summary features from 32 sampled frames."""
    return np.concatenate(
        [
            q.mean(axis=0),
            q.std(axis=0),
            np.abs(np.diff(q, axis=0)).mean(axis=0),
            np.asarray(
                [
                    float(z.min()),
                    float(z.max()),
                    float(z[-1] - z[0]),
                    float(speed_xy.mean()),
                    float(speed_xy.max()),
                    float(yaw_rate.mean()),
                    float(yaw_rate.max()),
                    float(np.log(float(clip_length))),
                ],
                dtype=np.float64,
            ),
        ]
    ).astype(np.float32)


def _verify_mmap_for_core_features(
    sidecar: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    total_frames: int,
    dof: int,
    *,
    verify_sha: bool = False,
) -> dict[str, Path]:
    """Verify mmap metadata identity, source-ID binding, and O(1) array headers (SHA opt-in)."""
    meta_path = sidecar / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"mmap metadata.json not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != "unilab.sonic.global_mmap_store" or meta.get("version") != 1:
        raise ValueError(f"Unsupported mmap metadata schema/version in {meta_path}")
    if meta.get("source_manifest", {}).get("sha256") != sha(manifest_path):
        raise ValueError("mmap sidecar source_manifest.sha256 does not match manifest.json")
    if (
        "clip_count" in meta
        and meta["clip_count"] is not None
        and (type(meta["clip_count"]) is not int or meta["clip_count"] != len(manifest["clips"]))
    ):
        raise ValueError(
            f"mmap clip_count ({meta['clip_count']!r}) != manifest clip count ({len(manifest['clips'])})"
        )
    if meta.get("frame_count") != int(total_frames):
        raise ValueError(
            f"mmap frame_count ({meta.get('frame_count')!r}) disagrees with manifest.json ({total_frames})"
        )
    if meta.get("effective_joint_order") != manifest["joint_order"]:
        raise ValueError(f"mmap effective_joint_order disagrees with manifest: {meta_path}")
    if meta.get("effective_body_order") != manifest["body_order"]:
        raise ValueError(f"mmap effective_body_order disagrees with manifest: {meta_path}")

    manifest_src_ids = extract_manifest_source_ids(manifest["clips"], path_label=str(manifest_path))
    if "clip_source_ids" in meta:
        if (
            not isinstance(meta["clip_source_ids"], list)
            or any(type(x) is not int for x in meta["clip_source_ids"])
            or manifest_src_ids is None
            or meta["clip_source_ids"] != manifest_src_ids
        ):
            raise ValueError(f"mmap clip_source_ids disagrees with manifest: {meta_path}")
    elif manifest_src_ids is not None:
        raise ValueError(
            f"mmap metadata missing clip_source_ids required to match manifest source IDs: {meta_path}"
        )

    fields_meta = meta.get("fields")
    if not isinstance(fields_meta, dict):
        raise ValueError(f"mmap metadata missing 'fields' mapping: {meta_path}")

    expected_shapes = {
        "joint_pos": (int(total_frames), int(dof)),
        "root_pos": (int(total_frames), 3),
        "root_lin_vel_w": (int(total_frames), 3),
        "root_ang_vel_w": (int(total_frames), 3),
    }
    verified_paths: dict[str, Path] = {}
    for key in _CORE_FEATURE_MMAP_KEYS:
        entry = fields_meta.get(key)
        if not isinstance(entry, dict):
            raise ValueError(f"mmap metadata missing field {key!r}: {meta_path}")
        expected_rel = f"arrays/{key}.npy"
        if entry.get("path") != expected_rel:
            raise ValueError(
                f"mmap array path for {key!r} must equal {expected_rel!r}, got {entry.get('path')!r}"
            )
        arr_path = sidecar / expected_rel
        if not arr_path.is_file():
            raise FileNotFoundError(f"mmap array file missing: {arr_path}")
        if verify_sha:
            exp_sha = entry.get("sha256")
            if not isinstance(exp_sha, str) or len(exp_sha) != 64:
                raise ValueError(f"mmap metadata missing valid sha256 for {key!r}: {meta_path}")
            actual_sha = sha(arr_path)
            if actual_sha != exp_sha.strip().lower():
                raise ValueError(
                    f"mmap array SHA-256 mismatch for {key!r}: expected {exp_sha}, got {actual_sha} ({arr_path})"
                )
        shape, fortran_order, dtype = _read_npy_header(arr_path)
        if (
            shape != expected_shapes[key]
            or dtype != np.dtype(np.float32)
            or fortran_order
            or entry.get("shape") != list(expected_shapes[key])
            or entry.get("dtype") != "float32"
            or entry.get("order") != "C"
        ):
            raise ValueError(
                f"mmap array ABI mismatch for {key!r}: header=({shape}, {dtype}, F={fortran_order}), "
                f"expected=({expected_shapes[key]}, float32, C)"
            )
        verified_paths[key] = arr_path
    return verified_paths


def extract_corpus_features(
    manifest_path: Path,
    manifest: dict[str, Any],
    *,
    mmap_dir: Path | None = None,
    active_positions: np.ndarray,
    verify_sha: bool = False,
) -> np.ndarray:
    """Extract 32-frame kinematic summary vectors for ``active_positions`` clips."""
    clips = manifest["clips"]
    if len(active_positions) == 0:
        raise ValueError("No active clips remain after applying blacklist")

    if mmap_dir is not None:
        sidecar = Path(mmap_dir).resolve()
        lengths = np.asarray([int(c["num_frames"]) for c in clips], dtype=np.int64)
        ends = np.cumsum(lengths, dtype=np.int64)
        starts = np.r_[0, ends[:-1]]
        dof = len(manifest["joint_order"])
        verified_paths = _verify_mmap_for_core_features(
            sidecar, manifest_path, manifest, int(ends[-1]), dof, verify_sha=verify_sha
        )

        joint_pos_mm = np.load(verified_paths["joint_pos"], mmap_mode="r", allow_pickle=False)
        root_pos_mm = np.load(verified_paths["root_pos"], mmap_mode="r", allow_pickle=False)
        root_lv_mm = np.load(verified_paths["root_lin_vel_w"], mmap_mode="r", allow_pickle=False)
        root_av_mm = np.load(verified_paths["root_ang_vel_w"], mmap_mode="r", allow_pickle=False)

        parts: list[np.ndarray] = []
        n_chunks = min(256, len(active_positions))
        sample_grid = np.arange(32, dtype=np.int64)
        for idx_chunk in np.array_split(active_positions, max(1, n_chunks)):
            f = starts[idx_chunk, None] + ((lengths[idx_chunk] - 1)[:, None] * sample_grid[None, :]) // 31
            q = np.asarray(joint_pos_mm[f], dtype=np.float64)
            z = np.asarray(root_pos_mm[f, 2], dtype=np.float64)
            speed = np.linalg.norm(np.asarray(root_lv_mm[f, :2], dtype=np.float64), axis=-1)
            yaw = np.abs(np.asarray(root_av_mm[f, 2], dtype=np.float64))
            parts.append(
                np.column_stack(
                    (
                        q.mean(axis=1),
                        q.std(axis=1),
                        np.abs(np.diff(q, axis=1)).mean(axis=1),
                        z.min(axis=1),
                        z.max(axis=1),
                        z[:, -1] - z[:, 0],
                        speed.mean(axis=1),
                        speed.max(axis=1),
                        yaw.mean(axis=1),
                        yaw.max(axis=1),
                        np.log(lengths[idx_chunk].astype(np.float64)),
                    )
                )
            )
        feats = np.concatenate(parts, axis=0).astype(np.float32)
    else:
        store_dir = manifest_path.parent
        sample_grid = np.arange(32, dtype=np.int64)
        rows: list[np.ndarray] = []
        for pos in active_positions:
            clip = clips[int(pos)]
            clip_len = int(clip["num_frames"])
            clip_file = store_dir / clip["path"]
            if not clip_file.is_file():
                raise FileNotFoundError(f"Manifest clip file missing: {clip_file}")
            if verify_sha:
                expected_sha = clip.get("sha256")
                if isinstance(expected_sha, str) and expected_sha:
                    actual_sha = sha(clip_file)
                    if actual_sha != expected_sha.strip().lower():
                        raise ValueError(
                            f"Clip archive SHA-256 mismatch for {clip['id']} ({clip_file}): "
                            f"expected {expected_sha}, got {actual_sha}"
                        )
            f = ((clip_len - 1) * sample_grid) // 31
            with np.load(clip_file, allow_pickle=False) as raw:
                q = np.asarray(raw["joint_pos"][f], dtype=np.float64)
                z = np.asarray(raw["root_pos"][f, 2], dtype=np.float64)
                speed = np.linalg.norm(np.asarray(raw["root_lin_vel_w"][f, :2], dtype=np.float64), axis=-1)
                yaw = np.abs(np.asarray(raw["root_ang_vel_w"][f, 2], dtype=np.float64))
            rows.append(_clip_feature_row(q, z, speed, yaw, clip_len))
        feats = np.stack(rows, axis=0).astype(np.float32)

    if not np.isfinite(feats).all():
        raise ValueError("Non-finite feature values computed from motion corpus")
    return feats


def _bisect_group(rows: np.ndarray, x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Split ``rows`` into two balanced halves along its principal variance axis."""
    a = x[rows]
    delta = a - a.mean(axis=0)
    sq_norms = (delta**2).sum(axis=1)
    max_idx = int(sq_norms.argmax())
    if float(sq_norms[max_idx]) <= 1e-18:
        order = np.argsort(rows, kind="stable")
        if len(rows) > 1:
            perm = rng.permutation(len(rows))
            order = order[perm]
        left, right = np.array_split(rows[order], 2)
        return left, right
    axis = delta[max_idx].copy()
    for _ in range(3):
        axis = delta.T @ (delta @ axis)
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
    proj = delta @ axis
    left, right = np.array_split(rows[np.argsort(proj, kind="stable")], 2)
    return left, right


def select_prototypes(
    x: np.ndarray,
    *,
    num_prototypes: int = 4096,
    seed: int = 42,
) -> np.ndarray:
    """Select up to ``num_prototypes`` balanced-bisecting PCA medoids deterministically."""
    if isinstance(num_prototypes, bool) or not isinstance(num_prototypes, int) or num_prototypes < 1:
        raise ValueError(f"num_prototypes must be an integer >= 1, got {num_prototypes!r}")
    n = int(len(x))
    if n == 0:
        raise ValueError("Cannot select prototypes from an empty feature matrix")
    target = min(int(num_prototypes), n)
    if target == n:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    groups: list[np.ndarray] = [np.arange(n, dtype=np.int64)]

    while len(groups) * 2 <= target and all(len(g) >= 2 for g in groups):
        children: list[np.ndarray] = []
        for rows in groups:
            left, right = _bisect_group(rows, x, rng)
            children.append(left)
            children.append(right)
        groups = children

    while len(groups) < target:
        splittable = [i for i, g in enumerate(groups) if len(g) >= 2]
        if not splittable:
            break
        pick = max(splittable, key=lambda i: (len(groups[i]), -i))
        rows = groups.pop(pick)
        left, right = _bisect_group(rows, x, rng)
        groups.insert(pick, right)
        groups.insert(pick, left)

    medoids = [
        int(r[int(((x[r] - x[r].mean(axis=0)) ** 2).sum(axis=1).argmin())])
        for r in groups
        if len(r) > 0
    ]
    return np.asarray(medoids, dtype=np.int64)


def nearest_prototype_rms(x: np.ndarray, proto_indices: np.ndarray) -> np.ndarray:
    """Compute per-clip nearest-prototype standardized RMS distance on CPU."""
    centers = x[proto_indices]
    c_norm = (centers**2).sum(axis=1)
    n_blocks = min(128, max(1, len(x)))
    chunks: list[np.ndarray] = []
    for block in np.array_split(x, n_blocks):
        d2 = (block**2).sum(axis=1)[:, None] + c_norm[None, :] - 2.0 * (block @ centers.T)
        chunks.append(np.sqrt(np.maximum(d2.min(axis=1), 0.0) / max(1, x.shape[1])))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def build_core_index(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    mmap_dir: str | Path | None = None,
    blacklist_path: str | Path | None = None,
    num_prototypes: int = 4096,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a deterministic, corpus-bound ``core_index.json`` for ``PrototypeCriticalSampling``."""
    m_path = Path(manifest_path).expanduser().resolve(strict=True)
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    validate_manifest(manifest)

    from flashmimic.robots import REGISTERED_ROBOT_SPECS

    matched_spec = next(
        s
        for s in REGISTERED_ROBOT_SPECS
        if manifest["joint_order"] == list(s.joints) and manifest["body_order"] == list(s.bodies)
    )
    clips = manifest["clips"]
    n_total = len(clips)
    m_sha = sha(m_path)

    raw_src_ids = extract_manifest_source_ids(clips, path_label=str(m_path))
    all_eligible_ids = list(raw_src_ids) if raw_src_ids is not None else list(range(n_total))

    # If a blacklist declares dropped_jump_clips (e.g. G1's 5 >pi jump drops) and the input
    # manifest still contains those clips (129,785 -> 129,780), subset `eligible` cleanly so
    # runtime B2 subsetting drops the exact same jump clips before applying the packed blacklist.
    retained_manifest_positions = list(range(n_total))
    bl_p: Path | None = None
    if blacklist_path is not None:
        bl_p = Path(blacklist_path).expanduser().resolve(strict=True)
        drop_jump_names = _extract_declared_drop_jump_ids(bl_p)
        if drop_jump_names:
            present_jumps = [i for i, c in enumerate(clips) if str(c["id"]) in drop_jump_names]
            if present_jumps:
                jump_set = set(present_jumps)
                retained_manifest_positions = [i for i in range(n_total) if i not in jump_set]

    retained_clips = [clips[i] for i in retained_manifest_positions]
    eligible_ids = [all_eligible_ids[i] for i in retained_manifest_positions]
    clip_names = [str(c["id"]) for c in retained_clips]

    excluded_retained_positions: set[int] = set()
    bl_sha: str | None = None
    if bl_p is not None:
        excluded_retained_positions, bl_sha = _load_blacklist_positions(bl_p, retained_clips)

    active_retained_positions = [
        idx for idx in range(len(retained_clips)) if idx not in excluded_retained_positions
    ]
    if not active_retained_positions:
        raise ValueError("Blacklist excluded every clip in the manifest; cannot build core_index")

    active_manifest_positions = np.asarray(
        [retained_manifest_positions[idx] for idx in active_retained_positions], dtype=np.int64
    )

    raw_feats = extract_corpus_features(
        m_path,
        manifest,
        mmap_dir=Path(mmap_dir).expanduser().resolve(strict=True) if mmap_dir is not None else None,
        active_positions=active_manifest_positions,
    )
    mean = raw_feats.mean(axis=0)
    std = np.maximum(raw_feats.std(axis=0), 1e-5)
    norm_feats = ((raw_feats - mean) / std).astype(np.float32)

    local_proto_idx = select_prototypes(norm_feats, num_prototypes=num_prototypes, seed=seed)
    core_ids = [
        int(eligible_ids[active_retained_positions[int(lp)]]) for lp in local_proto_idx
    ]
    if len(core_ids) != len(set(core_ids)):
        raise RuntimeError("Prototype selection produced duplicate core IDs")

    dist = nearest_prototype_rms(norm_feats, local_proto_idx)
    percentiles = [round(float(v), 6) for v in np.percentile(dist, [50, 90, 99, 100])]

    doc: dict[str, Any] = {
        "schema": "flashmimic.core_index.v1",
        "robot": matched_spec.name,
        "manifest_sha256": m_sha,
        "seed": int(seed),
        "requested_prototypes": int(num_prototypes),
        "num_prototypes": len(core_ids),
        "total_clips": len(retained_clips),
        "active_clips": int(len(active_retained_positions)),
        "excluded_clips_count": len(excluded_retained_positions),
        "feature_dim": int(norm_feats.shape[1]),
        "nearest_z_rms_p50_p90_p99_max": percentiles,
        "eligible": eligible_ids,
        "clip_ids": clip_names,
        "core": core_ids,
    }
    if bl_sha is not None:
        doc["blacklist_sha256"] = bl_sha

    out_p = Path(output_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(out_p.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(out_p)
    out_sha = sha(out_p)

    return {
        "schema": "flashmimic.core_index.build_receipt.v1",
        "output": str(out_p),
        "sha256": out_sha,
        "robot": matched_spec.name,
        "manifest_sha256": m_sha,
        "total_clips": len(retained_clips),
        "active_clips": int(len(active_retained_positions)),
        "excluded_clips_count": len(excluded_retained_positions),
        "num_prototypes": len(core_ids),
        "feature_dim": int(norm_feats.shape[1]),
        "nearest_z_rms_p50_p90_p99_max": percentiles,
    }
