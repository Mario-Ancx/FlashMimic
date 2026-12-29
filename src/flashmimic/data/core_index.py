"""Deterministic balanced-bisecting prototype ``core_index.json`` builder.

Computes robot-agnostic 32-frame kinematic clip descriptors (for G1 29-DoF, T800 25-DoF,
or any registered ``RobotSpec``) directly on CPU from either a global ``mmap`` sidecar or
per-clip ``.npz`` archives, excludes optional blacklisted clips from prototype selection
and normalization statistics, runs balanced PCA bisection to select ``K`` medoids (default
``4,096``), and writes a corpus-bound ``core_index.json`` carrying ``manifest_sha256``,
``eligible``, ``clip_ids``, and ``core`` so ``flashmimic-train --core-index ...
--source-core-sha256 ...`` passes fail-closed on any corpus.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .motion_store import sha, validate_manifest


def _load_blacklist_positions(
    blacklist_path: Path,
    clips: list[dict[str, Any]],
) -> tuple[set[int], str]:
    """Resolve a JSON or JSONL blacklist file to 0-based manifest clip positions."""
    raw = blacklist_path.read_bytes()
    bl_sha = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8").strip()
    if not text:
        return set(), bl_sha

    id_to_pos = {str(c["id"]): i for i, c in enumerate(clips)}
    src_to_pos = {
        int(c["source_clip_id"]): i
        for i, c in enumerate(clips)
        if type(c.get("source_clip_id")) is int
    }
    n_clips = len(clips)
    excluded: set[int] = set()

    if blacklist_path.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, int) and not isinstance(row, bool):
                if 0 <= row < n_clips:
                    excluded.add(int(row))
            elif isinstance(row, dict):
                if isinstance(row.get("id"), str) and row["id"] in id_to_pos:
                    excluded.add(id_to_pos[row["id"]])
                elif isinstance(row.get("clip_id"), str) and row["clip_id"] in id_to_pos:
                    excluded.add(id_to_pos[row["clip_id"]])
                else:
                    for key in ("clip_idx", "idx", "index", "source_clip_id"):
                        val = row.get(key)
                        if type(val) is int:
                            if val in src_to_pos:
                                excluded.add(src_to_pos[val])
                            elif 0 <= val < n_clips:
                                excluded.add(val)
                            break
        return excluded, bl_sha

    doc = json.loads(text)
    if isinstance(doc, list):
        for item in doc:
            if type(item) is int and 0 <= item < n_clips:
                excluded.add(item)
            elif isinstance(item, str) and item in id_to_pos:
                excluded.add(id_to_pos[item])
        return excluded, bl_sha

    if not isinstance(doc, dict):
        raise ValueError(f"Unsupported blacklist JSON payload in {blacklist_path}")

    # Prefer string clip_ids when present so exclusions work identically on full or subset stores.
    matched_by_name = False
    if isinstance(doc.get("clip_ids"), list) and doc["clip_ids"]:
        matched_by_name = True
        for cid in doc["clip_ids"]:
            if isinstance(cid, str) and cid in id_to_pos:
                excluded.add(id_to_pos[cid])
        if isinstance(doc.get("dropped_jump_clips"), list):
            for rec in doc["dropped_jump_clips"]:
                if isinstance(rec, dict) and isinstance(rec.get("clip_id"), str):
                    if rec["clip_id"] in id_to_pos:
                        excluded.add(id_to_pos[rec["clip_id"]])
        if excluded:
            return excluded, bl_sha

    if isinstance(doc.get("source_clip_ids"), list) and src_to_pos:
        for sid in doc["source_clip_ids"]:
            if type(sid) is int and sid in src_to_pos:
                excluded.add(src_to_pos[sid])
        if excluded:
            return excluded, bl_sha

    items = doc.get("excluded_clips", doc.get("clip_indices", doc.get("clips", [])))
    if not matched_by_name or not excluded:
        for val in items:
            if type(val) is int and 0 <= val < n_clips:
                excluded.add(val)
    return excluded, bl_sha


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


def extract_corpus_features(
    manifest_path: Path,
    manifest: dict[str, Any],
    *,
    mmap_dir: Path | None = None,
    active_positions: np.ndarray,
) -> np.ndarray:
    """Extract 32-frame kinematic summary vectors for ``active_positions`` clips."""
    clips = manifest["clips"]
    if len(active_positions) == 0:
        raise ValueError("No active clips remain after applying blacklist")

    if mmap_dir is not None:
        sidecar = Path(mmap_dir).resolve()
        meta_path = sidecar / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"mmap metadata.json not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("source_manifest", {}).get("sha256") != sha(manifest_path):
            raise ValueError("mmap sidecar source_manifest.sha256 does not match manifest.json")
        lengths = np.asarray([int(c["num_frames"]) for c in clips], dtype=np.int64)
        ends = np.cumsum(lengths, dtype=np.int64)
        starts = np.r_[0, ends[:-1]]
        if int(ends[-1]) != int(meta.get("frame_count", -1)):
            raise ValueError("mmap frame_count disagrees with manifest.json")

        joint_pos_mm = np.load(sidecar / "arrays/joint_pos.npy", mmap_mode="r", allow_pickle=False)
        root_pos_mm = np.load(sidecar / "arrays/root_pos.npy", mmap_mode="r", allow_pickle=False)
        root_lv_mm = np.load(sidecar / "arrays/root_lin_vel_w.npy", mmap_mode="r", allow_pickle=False)
        root_av_mm = np.load(sidecar / "arrays/root_ang_vel_w.npy", mmap_mode="r", allow_pickle=False)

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
            f = ((clip_len - 1) * sample_grid) // 31
            with np.load(store_dir / clip["path"], allow_pickle=False) as raw:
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
        # Degenerate identical-feature cluster: deterministic tie-break via seeded axis.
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

    # Exact full-level power-of-two bisection (matches depth=12 for 4,096 prototypes).
    while len(groups) * 2 <= target and all(len(g) >= 2 for g in groups):
        children: list[np.ndarray] = []
        for rows in groups:
            left, right = _bisect_group(rows, x, rng)
            children.append(left)
            children.append(right)
        groups = children

    # Finish splitting largest leaves when target is not an exact power of two.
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

    has_src_ids = all(type(c.get("source_clip_id")) is int for c in clips)
    eligible_ids = [int(c["source_clip_id"]) for c in clips] if has_src_ids else list(range(n_total))
    clip_names = [str(c["id"]) for c in clips]

    excluded_positions: set[int] = set()
    bl_sha: str | None = None
    if blacklist_path is not None:
        bl_p = Path(blacklist_path).expanduser().resolve(strict=True)
        excluded_positions, bl_sha = _load_blacklist_positions(bl_p, clips)

    active_positions = np.asarray(
        [i for i in range(n_total) if i not in excluded_positions], dtype=np.int64
    )
    if len(active_positions) == 0:
        raise ValueError("Blacklist excluded every clip in the manifest; cannot build core_index")

    raw_feats = extract_corpus_features(
        m_path,
        manifest,
        mmap_dir=Path(mmap_dir).expanduser().resolve(strict=True) if mmap_dir is not None else None,
        active_positions=active_positions,
    )
    mean = raw_feats.mean(axis=0)
    std = np.maximum(raw_feats.std(axis=0), 1e-5)
    norm_feats = ((raw_feats - mean) / std).astype(np.float32)

    local_proto_idx = select_prototypes(norm_feats, num_prototypes=num_prototypes, seed=seed)
    global_proto_pos = active_positions[local_proto_idx]
    core_ids = [int(eligible_ids[int(pos)]) for pos in global_proto_pos]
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
        "total_clips": n_total,
        "active_clips": int(len(active_positions)),
        "excluded_clips_count": len(excluded_positions),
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
        "total_clips": n_total,
        "active_clips": int(len(active_positions)),
        "excluded_clips_count": len(excluded_positions),
        "num_prototypes": len(core_ids),
        "feature_dim": int(norm_feats.shape[1]),
        "nearest_z_rms_p50_p90_p99_max": percentiles,
    }
