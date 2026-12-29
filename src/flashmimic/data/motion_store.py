"""CPU orchestration for motion-store preparation: NPZ archives, dev subsets, and portable mmaps.

Delegates interpolation, forward kinematics, and velocities to ``robot_motions`` and
``smpl_motions``. Publishes ``manifest.json`` only after all clips succeed and pass validation.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import re
import time

import numpy as np


SMPL_SHAPES = {
    "smpl_joints": (24, 3),
    "smpl_pose": (72,),
    "smpl_transl": (3,),
    "smpl_root_quat_w": (4,),
}
KNOWN_G1_JUMP_CLIP_IDS: frozenset[str] = frozenset(
    {
        "confusion_003__A036",
        "horse_riding_R_002__A117",
        "reaching_up_R_001__A117",
        "walk_hands_on_back_loop_001__A034",
        "walk_hands_on_back_loop_001__A034_M",
    }
)
_ACTOR_SUFFIX_RE = re.compile(r"__([A-Za-z0-9]+?)(?:_M)?$")
_worker = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def stat_identity(path):
    stat = Path(path).stat()
    return {
        name: getattr(stat, name)
        for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    }


def package_provenance() -> dict[str, object]:
    """Return wheel-safe FlashMimic package metadata and SHA-256 digests of the real data modules."""
    import flashmimic

    try:
        pkg_version = importlib.metadata.version("flashmimic")
    except importlib.metadata.PackageNotFoundError:
        pkg_version = getattr(flashmimic, "__version__", "unknown")

    direct_url: dict[str, object] | None = None
    try:
        dist = importlib.metadata.distribution("flashmimic")
        raw_du = dist.read_text("direct_url.json")
        if raw_du:
            parsed_du = json.loads(raw_du)
            if isinstance(parsed_du, dict):
                direct_url = parsed_du
    except (importlib.metadata.PackageNotFoundError, OSError, json.JSONDecodeError):
        direct_url = None

    data_dir = Path(__file__).resolve().parent
    module_names = ("motion_store.py", "robot_motions.py", "smpl_motions.py")
    source_files = {name: sha(data_dir / name) for name in module_names if (data_dir / name).is_file()}
    if len(source_files) != len(module_names):
        missing = sorted(set(module_names) - set(source_files))
        raise FileNotFoundError(f"Missing required data module(s) in {data_dir}: {missing}")
    return {
        "package": "flashmimic",
        "version": pkg_version,
        "materializer": "flashmimic.data.motion_store",
        "direct_url": direct_url,
        "source_files": source_files,
    }


def validate_manifest(manifest, *, robot: str | None = None):
    from flashmimic.robots import REGISTERED_ROBOT_SPECS
    from .kinematics import resolve_robot_spec
    from .robot_motions import robot_field_shapes_for_spec

    matched_spec = None
    j_order = manifest.get("joint_order")
    b_order = manifest.get("body_order")
    for spec in REGISTERED_ROBOT_SPECS:
        if j_order == list(spec.joints) and b_order == list(spec.bodies):
            matched_spec = spec
            break
    if matched_spec is None:
        raise ValueError(
            "Invalid motion-store joint_order / body_order; expected a registered RobotSpec "
            f"({', '.join(s.name for s in REGISTERED_ROBOT_SPECS)})"
        )
    if robot is not None:
        expected_spec = resolve_robot_spec(robot)
        if matched_spec is not expected_spec:
            raise ValueError(
                f"Motion-store robot mismatch: --robot={robot!r} expects {expected_spec.name}, "
                f"but manifest matches {matched_spec.name}"
            )

    expected = robot_field_shapes_for_spec(matched_spec) | SMPL_SHAPES
    fields = manifest.get("fields", [])
    if (
        manifest.get("schema") != "unilab.sonic.motion"
        or type(manifest.get("version")) is not int
        or manifest["version"] != 1
        or len(fields) != len(expected)
        or {f.get("name") for f in fields} != set(expected)
        or any(
            f.get("dtype") != "float32" or f.get("shape") != ["num_frames", *expected[f["name"]]]
            for f in fields
        )
    ):
        raise ValueError("Invalid official-store schema, names or fields")
    clips = manifest.get("clips", [])
    if not clips or len({c.get("id") for c in clips}) != len(clips):
        raise ValueError("Empty or duplicate clip IDs")
    explicit_source_id_keys = ("source_clip_id", "clip_id", "source_idx")
    has_source_clip_ids = any("source_clip_id" in clip for clip in clips)
    seen_source_ids: set[int] = set()
    for clip in clips:
        relative = Path(clip["path"])
        digest = clip.get("sha256", "")
        if (
            not isinstance(clip.get("id"), str)
            or not clip["id"]
            or relative.is_absolute()
            or ".." in relative.parts
            or type(clip.get("num_frames")) is not int
            or clip["num_frames"] < 3
            or type(clip.get("fps")) is not int
            or clip["fps"] != 50
            or type(clip.get("has_smpl")) is not bool
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Invalid clip path, frames, fps, has_smpl or SHA")
        present_src_ids: dict[str, int] = {}
        for skey in explicit_source_id_keys:
            if skey in clip:
                sval = clip[skey]
                if type(sval) is not int or sval < 0:
                    raise ValueError(f"Invalid clip {skey}: {sval!r}")
                present_src_ids[skey] = sval
        if len(set(present_src_ids.values())) > 1:
            raise ValueError(
                f"Conflicting clip source IDs in manifest row {clip.get('id')!r}: {present_src_ids}"
            )
        if has_source_clip_ids:
            src_id = clip.get("source_clip_id")
            if type(src_id) is not int or src_id < 0 or src_id in seen_source_ids:
                raise ValueError("Invalid or duplicate clip source_clip_id")
            seen_source_ids.add(src_id)
    return expected


def validate_clip_archive(path, clip, shapes):
    if sha(path) != clip["sha256"]:
        raise ValueError("Clip SHA mismatch")
    with np.load(path, allow_pickle=False) as raw:
        if (
            raw["fps"].shape != ()
            or raw["fps"].dtype != np.int32
            or raw["fps"].item() != clip["fps"]
        ):
            raise ValueError("NPZ fps differs from clip metadata")
        for key, tail in shapes.items():
            value = raw[key]
            if (
                value.shape != (clip["num_frames"], *tail)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"NPZ field {key} differs from clip metadata")


def validate_selection(selection, official_root):
    """Read upstream filter defaults from pinned source and call the upstream filter directly."""
    import importlib
    from .robot_motions import OFFICIAL_COMMIT

    records = selection["records"]
    engineering = selection.get("engineering_only") is True
    if (
        selection.get("official_commit") != OFFICIAL_COMMIT
        or len(records) != selection.get("count")
        or len({r["source_relative_path"] for r in records}) != len(records)
        or len({r["id"] for r in records}) != len(records)
        or any(r["id"] != Path(r["source_relative_path"]).stem for r in records)
        or (not engineering and len(records) != 129785)
    ):
        raise ValueError("Invalid selection identity, cardinality or official commit")

    source = Path(official_root) / "gear_sonic/data_process/filter_and_copy_bones_data.py"
    module = importlib.import_module("gear_sonic.data_process.filter_and_copy_bones_data")
    if Path(module.__file__).resolve() != source.resolve():
        raise ValueError("Wrong official filter import source")
    defaults = []
    for node in ast.walk(ast.parse(source.read_text())):
        if (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--filter-keywords"
        ):
            defaults = ast.literal_eval(next(k.value for k in node.keywords if k.arg == "default"))
    if not defaults:
        raise ValueError("Official filter defaults unavailable")
    root = Path(selection["robot_root"])
    kept = set()
    for path in root.rglob("*.pkl"):
        if path.name == "metadata.pkl":
            continue
        if not module.should_filter_out(f"{path.parent.name}/{path.name}", defaults):
            kept.add(path.relative_to(root).as_posix())
    if len(kept) != 129785:
        raise ValueError(f"Official filter retained {len(kept)}, expected129785")
    selected = {r["source_relative_path"] for r in selection["records"]}
    if (not engineering and selected != kept) or not selected.issubset(kept):
        raise ValueError("Selection differs from actual official filtering")
    return {
        "script": identity(source),
        "keywords": defaults,
        "retained": len(kept),
        "engineering_only": engineering,
    }


def bounded_results(pool, records, window):
    """Maintain a bounded in-flight window so a failing clip aborts submission promptly."""
    source = iter(enumerate(records))
    pending = {}

    def submit():
        try:
            task = next(source)
        except StopIteration:
            return False
        pending[pool.submit(build_clip, task)] = task[0]
        return True

    for _ in range(window):
        if not submit():
            break
    try:
        while pending:
            done, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                index = pending.pop(future)
                yield index, future.result()
                submit()
    finally:
        for future in pending:
            future.cancel()


def worker_init(official_root, asset_root, csv_root, output):
    import torch
    from .robot_motions import OfficialRobotAdapter

    global _worker
    torch.set_num_threads(1)
    _worker = (
        OfficialRobotAdapter(official_root, asset_root=asset_root),
        Path(csv_root),
        Path(output),
    )


def build_clip(task):
    from .robot_motions import ROBOT_FIELD_SHAPES
    from .smpl_motions import load_official_smpl

    index, record = task
    adapter, csv_root, output = _worker
    relative = Path(record["source_relative_path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Source path escapes CSV root")
    csv_path = csv_root / relative.with_suffix(".csv")
    smpl_path = record["smpl_path"]
    inputs = {"csv": identity(csv_path), "smpl": identity(smpl_path) if smpl_path else None}
    receipt_path = output / "records" / f"{index:06d}.json"
    clip_path = output / "clips" / f"{index:06d}.npz"
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        if (
            old["inputs"] != inputs
            or old["clip"]["id"] != record["id"]
            or old.get("index") != index
            or old["clip"].get("path") != f"clips/{index:06d}.npz"
            or old["clip"].get("fps") != 50
            or old["clip"].get("has_smpl") is not record["has_smpl"]
            or type(old["clip"].get("num_frames")) is not int
        ):
            raise ValueError(f"Existing clip/input identity changed at {index}")
        validate_clip_archive(clip_path, old["clip"], ROBOT_FIELD_SHAPES | SMPL_SHAPES)
        return old["clip"]
    _, fields = adapter.convert_csv(csv_path)
    count = len(fields["root_pos"])
    smpl, has_smpl = load_official_smpl(smpl_path, count, adapter.humanoid)
    if has_smpl is not record["has_smpl"] or set(smpl) != set(SMPL_SHAPES):
        raise ValueError(f"SMPL pairing/fields mismatch at {index}")
    for name, tail in SMPL_SHAPES.items():
        value = smpl[name]
        if (
            value.shape != (count, *tail)
            or value.dtype != np.float32
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid SMPL field {name} at {index}")
    fields.update(smpl)
    temporary = clip_path.with_suffix(f".tmp-{os.getpid()}")
    with temporary.open("wb") as stream:
        np.savez(stream, fps=np.asarray(50, dtype=np.int32), **fields)
    temporary.replace(clip_path)
    clip = {
        "id": record["id"],
        "source_clip_id": int(index),
        "path": f"clips/{index:06d}.npz",
        "num_frames": count,
        "fps": 50,
        "sha256": sha(clip_path),
        "has_smpl": has_smpl,
    }
    write_json(receipt_path, {"index": index, "inputs": inputs, "clip": clip})
    return clip


def _load_exclusion_clip_ids(blacklist_path: str | Path | None) -> set[str]:
    if blacklist_path is None:
        return set()
    p = Path(blacklist_path).expanduser().resolve(strict=True)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return set()
    out: set[str] = set()
    if p.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                cid = row.get("clip_id") or row.get("id")
                if isinstance(cid, str) and cid:
                    out.add(cid)
        return out
    doc = json.loads(text)
    if isinstance(doc, dict):
        for cid in doc.get("clip_ids", ()):
            if isinstance(cid, str) and cid:
                out.add(cid)
        for rec in doc.get("dropped_jump_clips", ()):
            if isinstance(rec, dict) and isinstance(rec.get("clip_id"), str):
                out.add(rec["clip_id"])
    elif isinstance(doc, list):
        for item in doc:
            if isinstance(item, str) and item:
                out.add(item)
    return out


# Canonical 40 default exclusion substrings from upstream GR00T-WholeBodyControl
# filter_and_copy_bones_data.py (matched case-insensitively on "<parent_dir>/<filename>"),
# reducing the 142,220-clip raw BONES-SEED G1 inventory to 129,785 clips before the 5 jump drops.
OFFICIAL_BONES_FILTER_KEYWORDS: tuple[str, ...] = (
    "bed",
    "bike",
    "chair",
    "climb",
    "com_up_50cm",
    "sitting",
    "step_on",
    "seat",
    "table",
    "_sit_",
    "sit_",
    "ladder",
    "crutch",
    "_bed_",
    "_ride_",
    "scooter",
    "stepdown",
    "acrobatics_",
    "box_HSPU",
    "cartwheel",
    "50cm_box_",
    "on_box",
    "fall_from",
    "handstand_ff_",
    "on_1m",
    "form_box",
    "off_1m",
    "230m",
    "jump_over_obstacle_",
    "lift_crate_come_up_",
    "jump_to_shoulder_roll",
    "kozak_dance",
    "stair",
    "handstand",
    "box_jump",
    "monkey_jump",
    "safety_roll",
    "box_dips",
    "walking_on_edge",
    "push_obstacle",
)


def should_filter_bones_path(
    path: Path,
    keywords: tuple[str, ...] | list[str] = OFFICIAL_BONES_FILTER_KEYWORDS,
) -> bool:
    """Apply upstream ``filter_and_copy_bones_data.py`` lowercase parent/filename substring rule."""
    target = f"{path.parent.name}/{path.name}".lower()
    return any(str(kw).lower() in target for kw in keywords)


def _build_autodiscover_bones(args):
    """Build a G1 50 Hz motion store directly from an unmodified upstream BONES-SEED CSV tree."""
    import sys

    from flashmimic.robots import G1
    from .kinematics import (
        compute_fk_motion_fields,
        load_csv_trajectory,
        load_kinematics_model,
        resample_joint_trajectory,
    )
    from .robot_motions import ROBOT_FIELD_SHAPES, TRACKED_BODIES

    csv_root = Path(args.csv_root).expanduser().resolve(strict=True)
    if not csv_root.is_dir():
        raise NotADirectoryError(f"--csv-root directory not found: {csv_root}")

    discovered_csvs = list(csv_root.rglob("*.csv"))
    if not discovered_csvs:
        raise FileNotFoundError(f"No *.csv files found under {csv_root}")

    # Check duplicate stems fail-closed and sort strictly by canonical case-sensitive motion ID (stem).
    by_stem: dict[str, Path] = {}
    for p in sorted(discovered_csvs, key=lambda x: x.relative_to(csv_root).as_posix()):
        if p.stem in by_stem:
            raise ValueError(
                f"Duplicate clip stem {p.stem!r} discovered under {csv_root}: "
                f"{by_stem[p.stem]} vs {p}"
            )
        by_stem[p.stem] = p
    csv_files = [by_stem[stem] for stem in sorted(by_stem.keys())]

    keep_jumps = bool(getattr(args, "keep_known_jumps", False) or getattr(args, "for_t800", False))
    excluded_ids: set[str] = set()
    if not keep_jumps:
        excluded_ids.update(KNOWN_G1_JUMP_CLIP_IDS)
    excluded_ids.update(_load_exclusion_clip_ids(getattr(args, "blacklist", None)))

    # Apply exact 40-keyword official filter by default (or load directly from --official-root).
    use_official_filter = not bool(getattr(args, "no_official_filter", False))
    active_filter_keywords: list[str] = list(OFFICIAL_BONES_FILTER_KEYWORDS) if use_official_filter else []
    official_filter_fn = None

    if getattr(args, "official_root", None):
        import importlib

        off_root = Path(args.official_root).expanduser().resolve(strict=True)
        source = off_root / "gear_sonic/data_process/filter_and_copy_bones_data.py"
        if not source.is_file():
            raise FileNotFoundError(f"Official filter script not found under --official-root: {source}")
        off_str = str(off_root)
        if off_str not in sys.path:
            sys.path.insert(0, off_str)
        mod = importlib.import_module("gear_sonic.data_process.filter_and_copy_bones_data")
        actual_mod_file = Path(mod.__file__).resolve()
        if actual_mod_file != source.resolve():
            raise ValueError(
                f"Wrong official import source for filter_and_copy_bones_data: "
                f"{actual_mod_file} != {source.resolve()}"
            )
        official_filter_fn = mod.should_filter_out
        parsed_defaults: list[str] = []
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "--filter-keywords"
            ):
                parsed_defaults = ast.literal_eval(
                    next(k.value for k in node.keywords if k.arg == "default")
                )
        if parsed_defaults and use_official_filter:
            active_filter_keywords = list(parsed_defaults)

    raw_kw = getattr(args, "filter_keywords", None)
    extra_keywords: list[str] = []
    if raw_kw:
        extra_keywords = [tok.strip().lower() for tok in str(raw_kw).split(",") if tok.strip()]

    smpl_index: dict[str, Path] = {}
    if getattr(args, "smpl_root", None):
        smpl_root = Path(args.smpl_root).expanduser().resolve(strict=True)
        if not smpl_root.is_dir():
            raise NotADirectoryError(f"--smpl-root directory not found: {smpl_root}")
        for p in sorted(smpl_root.rglob("*.pkl"), key=lambda x: x.relative_to(smpl_root).as_posix()):
            if p.name == "metadata.pkl":
                continue
            if p.stem in smpl_index:
                raise ValueError(
                    f"Duplicate SMPL stem {p.stem!r} discovered under {smpl_root}: "
                    f"{smpl_index[p.stem]} vs {p}"
                )
            smpl_index[p.stem] = p

    selected: list[Path] = []
    dropped_jumps = 0
    dropped_filtered = 0
    for p in csv_files:
        cid = p.stem
        rel_parent_name = f"{p.parent.name}/{p.name}"
        if active_filter_keywords:
            if official_filter_fn is not None:
                if official_filter_fn(rel_parent_name, active_filter_keywords):
                    dropped_filtered += 1
                    continue
            elif should_filter_bones_path(p, active_filter_keywords):
                dropped_filtered += 1
                continue
        rel_str = p.relative_to(csv_root).as_posix()
        if extra_keywords and any(kw in rel_str.lower() for kw in extra_keywords):
            dropped_filtered += 1
            continue
        if cid in excluded_ids:
            dropped_jumps += 1
            continue
        selected.append(p)

    if not selected:
        raise ValueError("No BONES-SEED CSV clips remained after discovery and filtering")

    output = Path(args.output).expanduser().resolve()
    if output.exists():
        if not getattr(args, "resume", False):
            raise ValueError(f"Output exists ({output}); pass --resume or choose a fresh path")
        if (output / "manifest.json").exists():
            raise ValueError("Completed store exists; do not rebuild")
    else:
        (output / "clips").mkdir(parents=True)

    model = load_kinematics_model(G1, xml_path=getattr(args, "xml_path", None))
    src_fps = float(getattr(args, "src_fps", 120.0))
    stride = int(getattr(args, "stride", 4))
    quat_order = str(getattr(args, "quat_order", "xyzw"))
    velocity_mode = str(getattr(args, "velocity_mode", "official"))

    started = time.time()
    clips: list[dict[str, object]] = []
    for index, csv_path in enumerate(selected):
        rp_raw, rq_raw, jp_raw = load_csv_trajectory(csv_path, G1, quat_order=quat_order)
        rp_50, rq_50, jp_50 = resample_joint_trajectory(
            rp_raw, rq_raw, jp_raw, src_fps=src_fps, dst_fps=50.0, stride=stride, grid="official"
        )
        smpl_fields = None
        has_smpl = False
        smpl_path = smpl_index.get(csv_path.stem)
        if smpl_path is not None:
            from .smpl_motions import load_official_smpl

            smpl_fields, has_smpl = load_official_smpl(smpl_path, len(rp_50), humanoid=None)
        fields = compute_fk_motion_fields(
            G1,
            rp_50,
            rq_50,
            jp_50,
            fps=50.0,
            model=model,
            smpl_fields=smpl_fields,
            velocity_mode=velocity_mode,
        )
        rel = f"clips/{index:06d}.npz"
        clip_path = output / rel
        tmp = clip_path.with_suffix(f".tmp-{os.getpid()}")
        with tmp.open("wb") as stream:
            np.savez(stream, fps=np.asarray(50, dtype=np.int32), **fields)
        tmp.replace(clip_path)
        clips.append(
            {
                "id": csv_path.stem,
                "source_clip_id": int(index),
                "path": rel,
                "num_frames": int(len(rp_50)),
                "fps": 50,
                "sha256": sha(clip_path),
                "has_smpl": bool(has_smpl),
            }
        )

    all_fields = ROBOT_FIELD_SHAPES | SMPL_SHAPES
    manifest = {
        "schema": "unilab.sonic.motion",
        "version": 1,
        "fps": 50,
        "joint_order": list(G1.joints),
        "body_order": list(TRACKED_BODIES),
        "fields": [
            {"name": key, "dtype": "float32", "shape": ["num_frames", *tail]}
            for key, tail in all_fields.items()
        ],
        "clips": clips,
        "metadata": {
            "materializer": "flashmimic.data.motion_store",
            "mode": "upstream_bones_autodiscover",
            "ordering": "case_sensitive_stem",
            "official_filter_applied": bool(active_filter_keywords),
            "official_filter_keyword_count": len(active_filter_keywords),
            "kept_known_jumps": keep_jumps,
            "src_fps": src_fps,
            "stride": stride,
            "quat_order": quat_order,
            "velocity_mode": velocity_mode,
            "source_count": len(clips),
            "dropped_excluded_ids": dropped_jumps,
            "dropped_filtered": dropped_filtered,
            "unpaired_smpl": sum(not c["has_smpl"] for c in clips),
        },
    }
    validate_manifest(manifest, robot="g1")
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)
    completion = {
        "manifest": identity(manifest_path),
        "clips": len(clips),
        "frames": sum(int(c["num_frames"]) for c in clips),
        "dropped_excluded_ids": dropped_jumps,
        "dropped_filtered": dropped_filtered,
        "wall_seconds": time.time() - started,
        "gpu_hours": 0,
    }
    write_json(output / "completion.json", completion)
    if getattr(args, "mmap", None):
        mmap(argparse.Namespace(manifest=str(manifest_path), output=str(args.mmap), robot="g1"))
    print(json.dumps(completion), flush=True)


def build(args):
    if not getattr(args, "selection", None):
        _build_autodiscover_bones(args)
        return
    if not getattr(args, "official_root", None) or not getattr(args, "asset_root", None):
        raise ValueError(
            "--selection mode requires --official-root and --asset-root "
            "(or omit --selection for zero-config upstream BONES-SEED auto-discovery)"
        )
    from .robot_motions import OfficialRobotAdapter, ROBOT_FIELD_SHAPES, TRACKED_BODIES

    selection_path = Path(args.selection).resolve()
    selection = json.loads(selection_path.read_text())
    records = selection["records"]
    if len(records) != selection["count"] or len({r["id"] for r in records}) != len(records):
        raise ValueError("Selection count/duplicate IDs mismatch")
    output = Path(args.output).resolve()
    adapter = OfficialRobotAdapter(args.official_root, asset_root=args.asset_root)
    selection_audit = validate_selection(selection, args.official_root)
    prov = package_provenance()
    contract = {
        "schema": "sonic.official-store-build.v1",
        "selection": identity(selection_path),
        "csv_root": str(Path(args.csv_root).resolve()),
        "package_provenance": prov,
        "source_files": prov["source_files"],
        "official": adapter.provenance(),
        "selection_audit": selection_audit,
        "count": len(records),
        "workers": args.workers,
    }
    if output.exists():
        if not args.resume or json.loads((output / "build-contract.json").read_text()) != contract:
            raise ValueError("Output exists; --resume requires identical bound build contract")
        if (output / "manifest.json").exists():
            raise ValueError("Completed store exists; do not rebuild")
    else:
        (output / "clips").mkdir(parents=True)
        (output / "records").mkdir()
        write_json(output / "build-contract.json", contract)
    fields = ROBOT_FIELD_SHAPES | SMPL_SHAPES
    started = time.time()
    completed = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=worker_init,
        initargs=(args.official_root, args.asset_root, args.csv_root, str(output)),
    ) as pool:
        for index, clip in bounded_results(pool, records, window=args.workers * 4):
            completed[index] = clip
            if len(completed) % 128 == 0 or len(completed) == len(records):
                progress = {
                    "completed": len(completed),
                    "total": len(records),
                    "frames": sum(c["num_frames"] for c in completed.values()),
                    "wall_seconds": time.time() - started,
                    "at": time.time(),
                }
                write_json(output / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    clips = [completed[i] for i in range(len(records))]
    manifest = {
        "schema": "unilab.sonic.motion",
        "version": 1,
        "joint_order": list(adapter.joint_names),
        "body_order": list(TRACKED_BODIES),
        "fields": [
            {"name": key, "dtype": "float32", "shape": ["num_frames", *tail]}
            for key, tail in fields.items()
        ],
        "clips": clips,
        "metadata": {
            "materializer": "flashmimic.data.motion_store",
            "build_contract": identity(output / "build-contract.json"),
            "official_commit": selection["official_commit"],
            "source_count": len(clips),
            "unpaired_smpl": sum(not c["has_smpl"] for c in clips),
        },
    }
    validate_manifest(manifest)
    write_json(output / "manifest.json", manifest)
    write_json(
        output / "completion.json",
        {
            "manifest": identity(output / "manifest.json"),
            "clips": len(clips),
            "frames": sum(c["num_frames"] for c in clips),
            "wall_seconds": time.time() - started,
            "gpu_hours": 0,
        },
    )


def mmap(args):
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, robot=getattr(args, "robot", None))
    output = Path(args.output).resolve()
    (output / "arrays").mkdir(parents=True, exist_ok=False)
    count = sum(c["num_frames"] for c in manifest["clips"])
    arrays = {
        field["name"]: np.lib.format.open_memmap(
            output / "arrays" / f"{field['name']}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(count, *field["shape"][1:]),
        )
        for field in manifest["fields"]
    }
    offset = 0
    started = time.time()
    for i, clip in enumerate(manifest["clips"]):
        source = manifest_path.parent / clip["path"]
        if sha(source) != clip["sha256"]:
            raise ValueError(f"Clip SHA mismatch at {i}")
        frames = clip["num_frames"]
        with np.load(source, allow_pickle=False) as raw:
            if (
                raw["fps"].shape != ()
                or raw["fps"].dtype != np.int32
                or raw["fps"].item() != clip["fps"]
            ):
                raise ValueError(f"Clip FPS mismatch at {i}")
            for key, target in arrays.items():
                value = raw[key]
                if (
                    value.dtype != np.float32
                    or value.shape != target[offset : offset + frames].shape
                    or not np.isfinite(value).all()
                ):
                    raise ValueError(f"Bad array {key} at {i}")
                target[offset : offset + frames] = value
        offset += frames
        if (i + 1) % 2048 == 0:
            print(
                json.dumps(
                    {"clips": i + 1, "frames": offset, "wall_seconds": time.time() - started}
                ),
                flush=True,
            )
    entries, stats = {}, {}
    for key, array in arrays.items():
        array.flush()
        path = output / "arrays" / f"{key}.npy"
        entries[key] = {
            "path": f"arrays/{key}.npy",
            "sha256": sha(path),
            "shape": list(array.shape),
            "dtype": "float32",
            "order": "C",
        }
        stats[key] = stat_identity(path)
    metadata = {
        "schema": "unilab.sonic.global_mmap_store",
        "version": 1,
        "source_manifest": {
            "schema": manifest["schema"],
            "version": manifest["version"],
            "sha256": sha(manifest_path),
        },
        "clip_count": len(manifest["clips"]),
        "frame_count": count,
        "effective_joint_order": manifest["joint_order"],
        "effective_body_order": manifest["body_order"],
        "fields": entries,
    }
    from flashmimic.engine.motion import extract_manifest_source_ids

    manifest_src_ids = extract_manifest_source_ids(manifest["clips"], path_label=str(manifest_path))
    if manifest_src_ids is not None:
        metadata["clip_source_ids"] = manifest_src_ids
    write_json(output / "metadata.json", metadata)
    write_json(
        output / "trusted-receipt.json",
        {
            "schema": "unilab.sonic.global_mmap_trusted_receipt",
            "version": 1,
            "source_manifest_sha256": sha(manifest_path),
            "sidecar_metadata_sha256": sha(output / "metadata.json"),
            "field_sha256": {k: v["sha256"] for k, v in entries.items()},
            "field_stat": stats,
            "validation": "Every source NPZ SHA, field shape/dtype/finiteness checked before exact copy; all persisted mmap arrays SHA256 computed on this host.",
        },
    )


def subset(args):
    import copy
    import shutil

    full_path, parent_path = Path(args.manifest).resolve(), Path(args.parent).resolve()
    full, parent = json.loads(full_path.read_text()), json.loads(parent_path.read_text())
    validate_manifest(full)
    parent_ids = [clip["id"] for clip in parent["clips"]]
    if len(set(parent_ids)) != len(parent_ids):
        raise ValueError("Duplicate parent development IDs")
    index = {clip["id"]: i for i, clip in enumerate(full["clips"])}
    selected = [index[clip["id"]] for clip in parent["clips"] if clip["id"] in index]
    if len(parent["clips"]) != 1024 or len(full["clips"]) != 129785 or len(selected) != 1013:
        raise ValueError("Expected original1024 / official129785 / exact intersection1013")
    output = Path(args.output).resolve()
    (output / "clips").mkdir(parents=True, exist_ok=False)
    dev = copy.deepcopy(full)
    dev["clips"] = []
    for j, i in enumerate(selected):
        clip = copy.deepcopy(full["clips"][i])
        source = full_path.parent / clip["path"]
        if sha(source) != clip["sha256"]:
            raise ValueError("Source clip SHA mismatch")
        relative = f"clips/{j:06d}.npz"
        shutil.copyfile(source, output / relative)
        if sha(output / relative) != clip["sha256"]:
            raise ValueError("Copied clip SHA mismatch")
        clip["path"] = relative
        dev["clips"].append(clip)
    dev["metadata"] = {
        "materializer": "original-development/new-official intersection",
        "source_count": 1013,
        "parent_development_manifest": identity(parent_path),
        "source_manifest": identity(full_path),
    }
    dev["goal_subset"] = {"global_clip_indices": selected, "source_manifest": identity(full_path)}
    write_json(output / "manifest.json", dev)
    write_json(
        output / "cohort.json",
        {
            "schema": "sonic.official-development-intersection.v1",
            "authorization": args.authorization,
            "count": 1013,
            "parent_development_manifest": identity(parent_path),
            "full_manifest": identity(full_path),
            "development_manifest": identity(output / "manifest.json"),
            "clip_ids": [c["id"] for c in dev["clips"]],
            "new_full_indices": selected,
        },
    )


def verify(args):
    """Independently verify per-clip SHA-256 digests, array values, and optional mmap sidecar."""
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    shapes = validate_manifest(manifest, robot=getattr(args, "robot", None))
    count = sum(c["num_frames"] for c in manifest["clips"])
    arrays = {}
    sidecar_identity = None
    if args.mmap:
        sidecar = Path(args.mmap).resolve()
        metadata_path = sidecar / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        if (
            metadata.get("schema") != "unilab.sonic.global_mmap_store"
            or metadata.get("version") != 1
            or metadata.get("source_manifest", {}).get("sha256") != sha(manifest_path)
            or (
                "clip_count" in metadata
                and metadata["clip_count"] is not None
                and (type(metadata["clip_count"]) is not int or metadata["clip_count"] != len(manifest["clips"]))
            )
            or metadata.get("frame_count") != count
            or metadata.get("effective_joint_order") != manifest["joint_order"]
            or metadata.get("effective_body_order") != manifest["body_order"]
            or set(metadata.get("fields", {})) != set(shapes)
        ):
            raise ValueError("mmap metadata identity mismatch")
        from flashmimic.engine.motion import extract_manifest_source_ids

        manifest_src_ids = extract_manifest_source_ids(manifest["clips"], path_label=str(manifest_path))
        if "clip_source_ids" in metadata:
            if (
                not isinstance(metadata["clip_source_ids"], list)
                or any(type(x) is not int for x in metadata["clip_source_ids"])
                or manifest_src_ids is None
                or metadata["clip_source_ids"] != manifest_src_ids
            ):
                raise ValueError("mmap clip_source_ids mismatch with manifest")
        elif manifest_src_ids is not None:
            raise ValueError(
                f"mmap metadata missing clip_source_ids required to match manifest source IDs: {metadata_path}"
            )
        for key, tail in shapes.items():
            entry = metadata["fields"][key]
            expected_rel = f"arrays/{key}.npy"
            if entry.get("path") != expected_rel:
                raise ValueError(
                    f"mmap array path for {key!r} must equal {expected_rel!r}, got {entry.get('path')!r}"
                )
            path = sidecar / expected_rel
            if sha(path) != entry["sha256"]:
                raise ValueError(f"Persisted mmap SHA mismatch: {key}")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                array.shape != (count, *tail)
                or array.dtype != np.float32
                or not array.flags.c_contiguous
                or entry["shape"] != list(array.shape)
                or entry["dtype"] != "float32"
                or entry["order"] != "C"
            ):
                raise ValueError(f"Persisted mmap ABI mismatch: {key}")
            arrays[key] = array
        sidecar_identity = identity(metadata_path)
    started, offset = time.time(), 0
    for i, clip in enumerate(manifest["clips"]):
        source = manifest_path.parent / clip["path"]
        validate_clip_archive(source, clip, shapes)
        if arrays:
            with np.load(source, allow_pickle=False) as raw:
                for key, array in arrays.items():
                    if not np.array_equal(
                        raw[key].view(np.uint32),
                        array[offset : offset + clip["num_frames"]].view(np.uint32),
                    ):
                        raise ValueError(f"Persisted mmap differs from NPZ: {i}/{key}")
        offset += clip["num_frames"]
        if (i + 1) % 4096 == 0:
            print(
                json.dumps({"verified_clips": i + 1, "wall_seconds": time.time() - started}),
                flush=True,
            )
    manifest_id = identity(manifest_path)
    result = {
        "schema": "sonic.official-store-readback.v1",
        "status": "ok",
        "manifest": manifest_id,
        "source_manifest_sha256": manifest_id["sha256"],
        "mmap_metadata": sidecar_identity,
        "metadata_sha256": sidecar_identity["sha256"] if sidecar_identity is not None else None,
        "clips": len(manifest["clips"]),
        "frames": offset,
        "fields": list(shapes),
        "unpaired_smpl": sum(not c["has_smpl"] for c in manifest["clips"]),
        "all_clip_sha_verified": True,
        "all_fields_finite": True,
        "mmap_bitwise_equal_to_store": bool(arrays),
        "wall_seconds": time.time() - started,
        "at": time.time(),
        "gpu_hours": 0,
    }
    write_json(args.receipt, result)
    print(json.dumps(result), flush=True)


def infer_actor_id(clip_id: str) -> str:
    """Infer BONES-SEED actor identifier (``Axxx``) from a clip ID."""
    cid = str(clip_id).strip()
    m = _ACTOR_SUFFIX_RE.search(cid)
    if m is not None:
        return m.group(1)
    stem = cid[:-2] if cid.endswith("_M") else cid
    if "__" in stem:
        return stem.rsplit("__", 1)[-1]
    raise ValueError(f"Cannot infer actor id from clip_id={clip_id!r}")


def mirror_family_key(clip_id: str) -> str:
    """Return mirror-invariant clip family key (strips trailing ``_M``)."""
    cid = str(clip_id).strip()
    return cid[:-2] if cid.endswith("_M") else cid


def from_joints(args):
    """Build a schema-valid 50 Hz motion store from joint-angle trajectories (G1 or T800)."""
    from .kinematics import (
        compute_fk_motion_fields,
        load_joint_trajectory_file,
        load_kinematics_model,
        resample_joint_trajectory,
        resolve_robot_spec,
    )
    from .robot_motions import robot_field_shapes_for_spec

    spec = resolve_robot_spec(args.robot)
    src = Path(args.input).expanduser().resolve(strict=True)
    if src.is_file():
        files = [src]
    elif src.is_dir():
        files = sorted(
            [p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in (".npz", ".csv")],
            key=lambda p: p.relative_to(src).as_posix(),
        )
    else:
        raise FileNotFoundError(f"Input path not found: {src}")
    if not files:
        raise FileNotFoundError(f"No .npz or .csv trajectory files found under {src}")

    output = Path(args.output).expanduser().resolve()
    (output / "clips").mkdir(parents=True, exist_ok=True)
    model = load_kinematics_model(spec, xml_path=getattr(args, "xml_path", None))
    fields_spec = robot_field_shapes_for_spec(spec) | SMPL_SHAPES

    clips: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    started = time.time()
    for idx, path in enumerate(files):
        raw_qorder = str(getattr(args, "quat_order", "auto")).strip().lower()
        if raw_qorder == "auto":
            qorder = "xyzw" if path.suffix.lower() == ".csv" else "wxyz"
        else:
            qorder = raw_qorder
        loaded = load_joint_trajectory_file(
            path, spec, default_fps=float(args.fps), quat_order=qorder
        )
        cid = str(loaded["id"])
        if cid in seen_ids:
            cid = f"{cid}_{idx:04d}"
        seen_ids.add(cid)

        rp_50, rq_50, jp_50 = resample_joint_trajectory(
            loaded["root_pos"],
            loaded["root_quat_wxyz"],
            loaded["joint_pos"],
            src_fps=float(loaded["fps"]),
            dst_fps=50.0,
            stride=1,
        )
        smpl_fields = loaded["smpl_fields"] if (loaded["has_smpl"] and len(loaded["root_pos"]) == len(rp_50)) else None
        has_smpl = smpl_fields is not None
        velocity_mode = str(getattr(args, "velocity_mode", "gradient"))
        fields = compute_fk_motion_fields(
            spec,
            rp_50,
            rq_50,
            jp_50,
            fps=50.0,
            model=model,
            smpl_fields=smpl_fields,
            velocity_mode=velocity_mode,
        )
        rel = f"clips/{idx:06d}.npz"
        clip_path = output / rel
        tmp = clip_path.with_suffix(f".tmp-{os.getpid()}")
        with tmp.open("wb") as stream:
            np.savez(stream, fps=np.asarray(50, dtype=np.int32), **fields)
        tmp.replace(clip_path)
        clips.append(
            {
                "id": cid,
                "source_clip_id": int(idx),
                "path": rel,
                "num_frames": int(len(rp_50)),
                "fps": 50,
                "sha256": sha(clip_path),
                "has_smpl": has_smpl,
            }
        )

    manifest = {
        "schema": "unilab.sonic.motion",
        "version": 1,
        "fps": 50,
        "joint_order": list(spec.joints),
        "body_order": list(spec.bodies),
        "fields": [
            {"name": key, "dtype": "float32", "shape": ["num_frames", *tail]}
            for key, tail in fields_spec.items()
        ],
        "clips": clips,
        "metadata": {
            "materializer": "flashmimic.data.motion_store:from_joints",
            "robot": spec.name,
            "source_count": len(clips),
        },
    }
    validate_manifest(manifest, robot=spec.name)
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)

    summary: dict[str, object] = {
        "schema": "flashmimic.from_joints.v1",
        "robot": spec.name,
        "manifest": str(manifest_path),
        "manifest_sha256": sha(manifest_path),
        "clips": len(clips),
        "frames": sum(int(c["num_frames"]) for c in clips),
        "wall_seconds": round(time.time() - started, 3),
    }
    if getattr(args, "mmap", None):
        mmap_out = Path(args.mmap).expanduser().resolve()
        mmap(argparse.Namespace(manifest=str(manifest_path), output=str(mmap_out), robot=spec.name))
        summary["mmap_dir"] = str(mmap_out)
    print(json.dumps(summary), flush=True)


def split_manifest(args):
    """Deterministically filter a motion manifest by zero-leakage actor split (+ optional blacklist)."""
    import copy
    import shutil
    from flashmimic.config import default_configs_dir

    m_path = Path(args.manifest).expanduser().resolve(strict=True)
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    validate_manifest(manifest, robot=getattr(args, "robot", None))

    split_path = (
        Path(args.split_manifest).expanduser().resolve(strict=True)
        if getattr(args, "split_manifest", None)
        else (default_configs_dir() / "data" / "g1_actor_split_85_5_10.json")
    )
    split_doc = json.loads(split_path.read_text(encoding="utf-8"))
    actor_lists = split_doc.get("actor_lists")
    if not isinstance(actor_lists, dict) or args.split not in actor_lists:
        raise ValueError(
            f"Split {args.split!r} not found in {split_path}; available: {sorted(actor_lists or ())}"
        )

    target_actors = set(str(a) for a in actor_lists[args.split])
    other_actors: set[str] = set()
    for name, actors in actor_lists.items():
        if name != args.split:
            other_actors.update(str(a) for a in actors)
    if target_actors & other_actors:
        raise ValueError("Split manifest has overlapping actor IDs across partitions")

    excluded_ids = _load_exclusion_clip_ids(getattr(args, "blacklist", None))

    selected_clips: list[dict[str, object]] = []
    other_families: set[str] = set()
    kept_families: set[str] = set()
    kept_actors: set[str] = set()
    for clip in manifest["clips"]:
        cid = str(clip["id"])
        if cid in excluded_ids:
            continue
        actor = infer_actor_id(cid)
        fam = mirror_family_key(cid)
        if actor in target_actors:
            selected_clips.append(copy.deepcopy(clip))
            kept_families.add(fam)
            kept_actors.add(actor)
        elif actor in other_actors:
            other_families.add(fam)

    if not selected_clips:
        raise ValueError(f"Zero clips matched split={args.split!r} from {m_path}")
    if kept_families & other_families:
        raise ValueError("Zero-leakage mirror-family violation detected across splits")

    output = Path(args.output).expanduser().resolve()
    (output / "clips").mkdir(parents=True, exist_ok=True)

    out_clips: list[dict[str, object]] = []
    for idx, clip in enumerate(selected_clips):
        src_clip = m_path.parent / str(clip["path"])
        rel = f"clips/{idx:06d}.npz"
        dst_clip = output / rel
        if getattr(args, "copy_clips", False):
            shutil.copyfile(src_clip, dst_clip)
        else:
            if dst_clip.exists():
                dst_clip.unlink()
            try:
                os.link(src_clip, dst_clip)
            except OSError:
                shutil.copyfile(src_clip, dst_clip)
        clip["path"] = rel
        clip.pop("clip_id", None)
        clip.pop("source_idx", None)
        clip["source_clip_id"] = int(idx)
        out_clips.append(clip)

    out_manifest = copy.deepcopy(manifest)
    out_manifest["clips"] = out_clips
    out_manifest["metadata"] = {
        "materializer": "flashmimic.data.motion_store:split",
        "split": args.split,
        "split_manifest_sha256": sha(split_path),
        "source_manifest_sha256": sha(m_path),
        "actor_count": len(kept_actors),
        "clip_count": len(out_clips),
        "zero_leakage_verified": True,
    }
    validate_manifest(out_manifest, robot=getattr(args, "robot", None))
    out_manifest_path = output / "manifest.json"
    write_json(out_manifest_path, out_manifest)

    receipt = {
        "schema": "flashmimic.split_receipt.v1",
        "split": args.split,
        "manifest": str(out_manifest_path),
        "manifest_sha256": sha(out_manifest_path),
        "split_manifest_sha256": sha(split_path),
        "actors": len(kept_actors),
        "clips": len(out_clips),
        "frames": sum(int(c["num_frames"]) for c in out_clips),
        "zero_actor_overlap": True,
        "zero_mirror_family_overlap": True,
    }
    write_json(output / "split_receipt.json", receipt)
    if getattr(args, "mmap", None):
        mmap(
            argparse.Namespace(
                manifest=str(out_manifest_path),
                output=str(args.mmap),
                robot=getattr(args, "robot", None),
            )
        )
        receipt["mmap_dir"] = str(Path(args.mmap).expanduser().resolve())
    print(json.dumps(receipt), flush=True)


def core_index_cmd(args):
    from .core_index import build_core_index

    receipt = build_core_index(
        args.manifest,
        args.output,
        mmap_dir=args.mmap,
        blacklist_path=args.blacklist,
        num_prototypes=args.num_prototypes,
        seed=args.seed,
    )
    print(json.dumps(receipt, indent=2), flush=True)


def lafan1_cmd(args):
    from .lafan1 import convert_lafan1_csvs

    summary = convert_lafan1_csvs(
        args.input_dir,
        args.output,
        mode=args.mode,
        src_fps=args.src_fps,
        dst_fps=50,
        window_frames=args.window_frames,
        quat_order=args.quat_order,
        velocity_mode=args.velocity_mode,
        order_file=args.order_file,
        strict_canonical=bool(args.strict_canonical),
        build_mmap=bool(args.mmap),
        xml_path=args.xml_path,
    )
    print(json.dumps(summary, indent=2), flush=True)


def retarget_t800_cmd(args):
    from .retarget_t800_emr import retarget_manifest_to_t800

    summary = retarget_manifest_to_t800(
        args.manifest,
        args.output,
        config_path=args.config,
        shard=args.shard,
        chunk_size=args.chunk_size,
        build_store=not bool(args.no_store),
        build_mmap=bool(args.mmap),
        sanitize=not bool(args.no_sanitize),
        xml_path=args.xml_path,
    )
    print(json.dumps(summary, indent=2), flush=True)


def merge_t800_shards_cmd(args):
    from .retarget_t800_emr import merge_t800_shards

    summary = merge_t800_shards(
        args.output,
        source_manifest=args.manifest,
        build_mmap=bool(args.mmap),
        xml_path=args.xml_path,
    )
    print(json.dumps(summary, indent=2), flush=True)


def terrain_demo_cmd(args):
    from .terrain_demo import generate_terrain_demo_pack

    summary = generate_terrain_demo_pack(
        args.output,
        num_scenes=args.num_scenes,
        seed=args.seed,
        floor_z=args.floor_z,
    )
    print(json.dumps(summary, indent=2), flush=True)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    generate = sub.add_parser(
        "build",
        help="Build a 50 Hz G1 motion store from upstream BONES-SEED CSVs (with or without --selection).",
    )
    generate.add_argument("--csv-root", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--selection", default=None)
    generate.add_argument("--official-root", default=None)
    generate.add_argument("--asset-root", default=None)
    generate.add_argument("--smpl-root", default=None)
    generate.add_argument("--blacklist", default=None)
    generate.add_argument("--filter-keywords", default=None)
    generate.add_argument("--no-official-filter", action="store_true")
    generate.add_argument("--keep-known-jumps", action="store_true")
    generate.add_argument(
        "--for-t800",
        action="store_true",
        help="Retain the 5 G1-only jump clips so all 129,778 paired SMPL clips are preserved for T800 retargeting.",
    )
    generate.add_argument("--src-fps", type=float, default=120.0)
    generate.add_argument("--stride", type=int, default=4)
    generate.add_argument("--quat-order", choices=("xyzw", "wxyz"), default="xyzw")
    generate.add_argument("--velocity-mode", choices=("official", "gradient"), default="official")
    generate.add_argument("--xml-path", default=None)
    generate.add_argument("--mmap", default=None)
    generate.add_argument("--workers", type=int, default=8)
    generate.add_argument("--resume", action="store_true")
    generate.set_defaults(run=build)

    fj = sub.add_parser(
        "from-joints",
        help="Convert root pose + joint trajectories (.npz or .csv) to a 50 Hz G1/T800 motion store via MuJoCo FK.",
    )
    fj.add_argument("--input", required=True)
    fj.add_argument("--output", required=True)
    fj.add_argument("--robot", default="g1", help="Target robot: g1 | t800 (or full RobotSpec name)")
    fj.add_argument("--fps", type=float, default=50.0)
    fj.add_argument("--quat-order", choices=("auto", "wxyz", "xyzw"), default="auto")
    fj.add_argument("--velocity-mode", choices=("gradient", "official"), default="gradient")
    fj.add_argument("--xml-path", default=None)
    fj.add_argument("--mmap", default=None, help="Optional output directory to also materialize global mmap sidecar")
    fj.set_defaults(run=from_joints)

    sp = sub.add_parser(
        "split",
        help="Filter a G1 motion manifest by zero-leakage 517-actor 85/5/10 split manifest.",
    )
    sp.add_argument("--manifest", required=True)
    sp.add_argument("--split", choices=("train", "val", "test"), required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--split-manifest", default=None)
    sp.add_argument("--blacklist", default=None)
    sp.add_argument("--robot", default="g1")
    sp.add_argument("--copy-clips", action="store_true")
    sp.add_argument("--mmap", default=None)
    sp.set_defaults(run=split_manifest)

    memory = sub.add_parser("mmap", help="Pack a verified G1 or T800 motion store into a contiguous global mmap sidecar.")
    memory.add_argument("--manifest", required=True)
    memory.add_argument("--output", required=True)
    memory.add_argument("--robot", default=None, help="Optional robot check: g1 | t800")
    memory.set_defaults(run=mmap)

    dev = sub.add_parser("subset", help="Create deterministic development intersection subset store.")
    for key in ("manifest", "parent", "output", "authorization"):
        dev.add_argument("--" + key, required=True)
    dev.set_defaults(run=subset)

    check = sub.add_parser("verify", help="Verify per-clip SHA-256 digests, finiteness, and optional mmap bitwise parity.")
    check.add_argument("--manifest", required=True)
    check.add_argument("--mmap")
    check.add_argument("--receipt", required=True)
    check.add_argument("--robot", default=None, help="Optional robot check: g1 | t800")
    check.set_defaults(run=verify)

    ci = sub.add_parser(
        "core-index",
        help="Build a deterministic corpus-bound prototype core_index.json (default 4,096 prototypes).",
    )
    ci.add_argument("--manifest", required=True)
    ci.add_argument("--output", required=True)
    ci.add_argument("--mmap", default=None)
    ci.add_argument("--blacklist", default=None)
    ci.add_argument("--num-prototypes", type=int, default=4096)
    ci.add_argument("--seed", type=int, default=42)
    ci.set_defaults(run=core_index_cmd)

    lf = sub.add_parser(
        "lafan1",
        help="Convert upstream 30 Hz LAFAN1 G1 CSVs to 50 Hz full-40 and/or windows-862 evaluation stores.",
    )
    lf.add_argument("--input-dir", required=True)
    lf.add_argument("--output", required=True)
    lf.add_argument("--mode", choices=("windows-862", "full-40", "both"), default="both")
    lf.add_argument("--src-fps", type=float, default=30.0)
    lf.add_argument("--window-frames", type=int, default=500)
    lf.add_argument("--quat-order", choices=("xyzw", "wxyz"), default="xyzw")
    lf.add_argument("--velocity-mode", choices=("official", "gradient"), default="official")
    lf.add_argument("--order-file", default=None, help="Optional sha256sum/stem order manifest (e.g. sha40.txt)")
    lf.add_argument(
        "--strict-canonical",
        action="store_true",
        help="Enforce exact 40 canonical LAFAN1 G1 CSV stems and 30 Hz -> 50 Hz frame counts (264,705 -> 441,120).",
    )
    lf.add_argument("--mmap", action="store_true")
    lf.add_argument("--xml-path", default=None)
    lf.set_defaults(run=lafan1_cmd)

    rt = sub.add_parser(
        "retarget-t800",
        help="Retarget 50 Hz SMPL-paired clips to EngineAI T800 (25-DoF) via unmodified upstream EMR.",
    )
    rt.add_argument("--manifest", required=True)
    rt.add_argument("--output", required=True)
    rt.add_argument("--config", default=None)
    rt.add_argument("--shard", default="0/1")
    rt.add_argument("--chunk-size", type=int, default=128)
    rt.add_argument("--no-store", action="store_true")
    rt.add_argument("--mmap", action="store_true")
    rt.add_argument("--no-sanitize", action="store_true")
    rt.add_argument("--xml-path", default=None)
    rt.set_defaults(run=retarget_t800_cmd)

    mt = sub.add_parser(
        "merge-t800-shards",
        help="Verify complete disjoint T800 shard coverage and publish the canonical (num_frames, id) store.",
    )
    mt.add_argument("--manifest", required=True, help="Original paired source manifest.json")
    mt.add_argument("--output", required=True, help="T800 output directory containing shards/shard_*_of_*")
    mt.add_argument("--mmap", action="store_true")
    mt.add_argument("--xml-path", default=None)
    mt.set_defaults(run=merge_t800_shards_cmd)

    td = sub.add_parser(
        "terrain-demo",
        help="Generate a synthetic <=12-box analytical TerrainPack .npz (stairs, platforms, stepping blocks, flat pads).",
    )
    td.add_argument("--output", required=True)
    td.add_argument("--num-scenes", type=int, default=16)
    td.add_argument("--seed", type=int, default=42)
    td.add_argument("--floor-z", type=float, default=0.0)
    td.set_defaults(run=terrain_demo_cmd)

    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if getattr(args, "workers", 1) < 1:
        parser.error("workers must be positive")
    if args.command in ("verify", "core-index", "terrain-demo"):
        args.run(args)
    else:
        import fcntl

        output = Path(args.output).resolve()
        if args.command == "retarget-t800" and "/" in str(args.shard):
            s_idx, s_tot = (int(x) for x in str(args.shard).split("/", 1))
            if s_tot > 1:
                lock_path = output / "shards" / f"shard_{s_idx:03d}_of_{s_tot:03d}.lock"
            else:
                lock_path = output.with_name(output.name + ".lock")
        else:
            lock_path = output.with_name(output.name + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            args.run(args)


if __name__ == "__main__":
    main()
