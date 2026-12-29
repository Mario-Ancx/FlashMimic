"""One row per control frame. Exclusive clip ends. MuJoCo wxyz everywhere."""

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from flashmimic.robots import G1, RobotSpec

BODIES = list(G1.bodies)
ORDER = list(G1.policy_to_joint)
# 14 x (xyz wxyz v omega), q, dq (G1 29-DoF default)
WIDTH = G1.ref_width

EXPLICIT_MANIFEST_SOURCE_ID_KEYS: tuple[str, ...] = ("source_clip_id", "clip_id", "source_idx")


def extract_manifest_source_ids(
    clips: Sequence[Mapping[str, object]],
    *,
    path_label: str = "<manifest>",
) -> list[int] | None:
    """Extract explicit integer source clip IDs from manifest clip rows.

    Accepts ``source_clip_id``, ``clip_id`` (integer), and ``source_idx`` identically across
    store verification, core-index building, and training runtime. Rejects contradictory,
    partial, duplicate, boolean, or negative values fail-closed.
    """
    if not clips:
        return None
    out: list[int] = []
    missing_rows: list[int] = []
    for row_idx, c in enumerate(clips):
        if not isinstance(c, Mapping):
            return None
        present: dict[str, int] = {}
        for key in EXPLICIT_MANIFEST_SOURCE_ID_KEYS:
            if key in c and c[key] is not None:
                raw_val = c[key]
                if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 0:
                    raise ValueError(
                        f"Manifest clip[{row_idx}].{key} must be a non-negative integer, "
                        f"got {raw_val!r}: {path_label}"
                    )
                present[key] = int(raw_val)
        if not present:
            missing_rows.append(row_idx)
            continue
        if len(set(present.values())) > 1:
            raise ValueError(
                f"Conflicting clip source IDs in manifest {path_label} row {row_idx}: {present}"
            )
        out.append(next(iter(present.values())))
    if not out:
        return None
    if missing_rows:
        raise ValueError(
            f"Manifest {path_label} has partial explicit clip source IDs "
            f"(missing on rows {missing_rows[:6]}...)"
        )
    if len(set(out)) != len(out):
        raise ValueError(f"Manifest {path_label} contains duplicate explicit clip source IDs")
    return out


def pack(fields, spec: RobotSpec = G1):
    body = np.concatenate(
        [fields["body_" + k + "_w"] for k in ("pos", "quat", "lin_vel", "ang_vel")], axis=-1
    )
    nb, dof = len(spec.bodies), spec.dof
    if body.shape[1:] != (nb, 13) or fields["joint_pos"].shape[-1] != dof or fields["joint_vel"].shape[-1] != dof:
        raise ValueError((body.shape, fields["joint_pos"].shape, dof))
    return np.concatenate(
        (body.reshape(len(body), 13 * nb), fields["joint_pos"], fields["joint_vel"]), axis=-1
    )


def _strict_int(val: object, *, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{label} must be a strict int (not bool/float), got {val!r} ({type(val).__name__})")
    return int(val)


def resolve_clip_blacklist(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    manifest_clip_names: Sequence[str] | None = None,
    manifest_source_ids: Sequence[int] | None = None,
    num_clips: int | None = None,
    require_manifest_names: bool = False,
) -> tuple[set[int], str]:
    """Single manifest-aware blacklist resolver shared by ``core-index`` and training.

    Enforces:
      1. Optional SHA-256 digest authentication on the exact file bytes.
      2. Strict distinction between 0-based packed row positions (``excluded_clips``,
         ``clip_indices``, ``clip_idx``, ``idx``, ``index``) and explicit source IDs
         (``source_clip_ids``, ``source_clip_id``).
      3. Fail-closed positional + name verification whenever a blacklist declares both
         integer row positions AND string clip IDs against a manifest:
         - On a full corpus (``len(manifest_clip_names) == total_clips``) or whenever any
           declared blacklisted name appears in ``manifest_clip_names``, every ``(pos, name)``
           entry MUST match ``manifest_clip_names[pos] == name`` (reordered stores fail closed).
         - On an already-clean subset (e.g. actor train split where 0 declared names appear
           and ``len != total_clips``), returns ``set()`` instead of falling back to stale
           integer positions.
    """
    p = Path(path)
    raw = p.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256.strip().lower():
        raise ValueError(f"clip blacklist sha256 mismatch: {p}")
    text = raw.decode("utf-8").strip()
    if not text:
        return set(), actual_sha

    n_clips = len(manifest_clip_names) if manifest_clip_names is not None else (
        int(num_clips) if num_clips is not None else None
    )
    if manifest_clip_names is not None and num_clips is not None and len(manifest_clip_names) != int(num_clips):
        raise ValueError(
            f"manifest_clip_names length ({len(manifest_clip_names)}) != num_clips ({num_clips})"
        )
    name_to_pos: dict[str, int] | None = None
    if manifest_clip_names is not None:
        name_to_pos = {}
        for idx, nm in enumerate(manifest_clip_names):
            if not isinstance(nm, str) or not nm:
                raise ValueError(f"Blacklist {p}: missing or invalid manifest clip name at row {idx}: {nm!r}")
            if nm in name_to_pos:
                raise ValueError(f"Blacklist {p}: duplicate manifest clip name {nm!r}")
            name_to_pos[nm] = idx
    src_to_pos: dict[int, int] | None = None
    if manifest_source_ids is not None:
        src_to_pos = {int(sid): idx for idx, sid in enumerate(manifest_source_ids)}
        if len(src_to_pos) != len(manifest_source_ids):
            raise ValueError("Duplicate source IDs in manifest_source_ids")

    def _check_bounds(indices: set[int]) -> set[int]:
        if n_clips is not None:
            bad = [i for i in indices if i < 0 or i >= n_clips]
            if bad:
                raise ValueError(
                    f"Blacklist indices out of range [0, {n_clips}) for {p}: {bad[:8]}"
                )
        return indices

    _COLLECTION_POS_KEYS = ("excluded_clips", "clip_indices", "clips")
    _ROW_SCALAR_KEYS = ("clip_idx", "idx", "index", "source_clip_id", "id", "clip_id")
    parsed_doc: object = None
    is_jsonl_rows = False
    try:
        parsed_doc = json.loads(text)
    except json.JSONDecodeError:
        is_jsonl_rows = True
    if not is_jsonl_rows and isinstance(parsed_doc, dict):
        has_collection = any(k in parsed_doc for k in (*_COLLECTION_POS_KEYS, "clip_ids", "source_clip_ids"))
        if not has_collection and any(k in parsed_doc for k in _ROW_SCALAR_KEYS):
            is_jsonl_rows = True
    elif not is_jsonl_rows and isinstance(parsed_doc, int) and not isinstance(parsed_doc, bool):
        is_jsonl_rows = True

    if is_jsonl_rows:
        rows = (
            [parsed_doc]
            if parsed_doc is not None
            else [json.loads(line.strip()) for line in text.splitlines() if line.strip()]
        )
        pos_only: set[int] = set()
        src_only: set[int] = set()
        name_only: list[str] = []
        paired_entries: list[tuple[int, str]] = []
        for row in rows:
            if isinstance(row, int) and not isinstance(row, bool):
                pos_only.add(int(row))
                continue
            if not isinstance(row, dict):
                raise ValueError(f"Unsupported JSONL blacklist row in {p}: {row!r}")
            # Explicit packed row position keys (never reinterpreted as source_clip_id)
            row_pos: int | None = None
            for pkey in ("clip_idx", "idx", "index"):
                if pkey in row and row[pkey] is not None:
                    row_pos = _strict_int(row[pkey], label=f"blacklist {pkey}")
                    break
            row_name: str | None = None
            for nkey in ("id", "clip_id"):
                val = row.get(nkey)
                if isinstance(val, str) and val:
                    row_name = val
                    break
            if row_pos is not None and row_name is not None:
                paired_entries.append((row_pos, row_name))
            elif row_pos is not None:
                pos_only.add(row_pos)
            elif "source_clip_id" in row and row["source_clip_id"] is not None:
                src_only.add(_strict_int(row["source_clip_id"], label="blacklist source_clip_id"))
            elif row_name is not None:
                name_only.append(row_name)
            elif "id" in row and isinstance(row["id"], int) and not isinstance(row["id"], bool):
                pos_only.add(int(row["id"]))
            else:
                raise ValueError(f"blacklist entry missing strict integer clip_idx/idx/index or clip name: {row!r}")

        out: set[int] = set()
        if pos_only:
            out |= _check_bounds(pos_only)
        if src_only:
            if src_to_pos is None:
                raise ValueError(f"Blacklist {p} declares source_clip_id entries without manifest_source_ids")
            for sid in src_only:
                if sid in src_to_pos:
                    out.add(src_to_pos[sid])
        if name_only:
            if name_to_pos is None:
                raise ValueError(f"Blacklist {p} declares name-only entries without manifest_clip_names")
            for nm in name_only:
                if nm in name_to_pos:
                    out.add(name_to_pos[nm])
        if paired_entries:
            if manifest_clip_names is None or name_to_pos is None:
                if require_manifest_names:
                    raise ValueError(
                        f"Blacklist {p} declares positional clip names and requires manifest_clip_names"
                    )
                out |= _check_bounds({pos for pos, _ in paired_entries})
            else:
                any_name_present = any(nm in name_to_pos for _, nm in paired_entries)
                if any_name_present:
                    for pos, nm in paired_entries:
                        if pos < 0 or pos >= len(manifest_clip_names):
                            raise ValueError(
                                f"Blacklist {p} positional binding out of bounds: row {pos} ({nm!r}) "
                                f"for manifest with {len(manifest_clip_names)} clips"
                            )
                        actual_nm = str(manifest_clip_names[pos])
                        if actual_nm != nm:
                            raise ValueError(
                                f"Blacklist {p} positional/name mismatch at row {pos}: "
                                f"manifest has {actual_nm!r}, blacklist expects {nm!r} "
                                "(manifest order does not match pinned blacklist)"
                            )
                        out.add(pos)
                # Else: 0 declared names exist in this manifest (already-clean subset) -> 0 exclusions!
        return out, actual_sha

    doc = parsed_doc
    if isinstance(doc, list):
        if not doc:
            return set(), actual_sha
        if all(isinstance(x, str) for x in doc):
            if name_to_pos is None:
                raise ValueError(f"Name-only blacklist {p} requires manifest_clip_names")
            return {name_to_pos[x] for x in doc if x in name_to_pos}, actual_sha
        return _check_bounds({_strict_int(x, label="blacklist entry") for x in doc}), actual_sha

    if not isinstance(doc, dict):
        raise ValueError(f"Unsupported blacklist JSON payload in {p}")

    pos_key = next((k for k in _COLLECTION_POS_KEYS if k in doc), None)
    has_pos_list = pos_key is not None
    raw_pos_items = doc.get(pos_key) if pos_key is not None else None
    raw_names = doc.get("clip_ids")
    raw_src_ids = doc.get("source_clip_ids")
    declared_total = doc.get("total_clips", doc.get("total_packed_clips"))
    if not has_pos_list and raw_names is None and raw_src_ids is None:
        raise ValueError(f"Unrecognized blacklist JSON object keys in {p}: {sorted(doc.keys())}")

    has_names = isinstance(raw_names, list) and len(raw_names) > 0
    if has_names and any(not isinstance(x, str) or not x for x in raw_names):
        raise ValueError(f"Blacklist {p} 'clip_ids' must contain non-empty strings")

    if has_pos_list:
        if not isinstance(raw_pos_items, list):
            raise ValueError(f"Blacklist {p} {pos_key!r} must be a list")
        pos_list = [_strict_int(x, label="blacklist entry") for x in raw_pos_items]
    else:
        pos_list = []

    if has_pos_list and has_names:
        if len(pos_list) != len(raw_names):
            raise ValueError(
                f"Blacklist {p} length mismatch between {pos_key} ({len(pos_list)}) "
                f"and clip_ids ({len(raw_names)})"
            )
        if manifest_clip_names is None or name_to_pos is None:
            if require_manifest_names:
                raise ValueError(
                    f"Blacklist {p} declares positional clip_ids and requires manifest_clip_names"
                )
            return _check_bounds(set(pos_list)), actual_sha

        is_declared_full = (
            type(declared_total) is int and len(manifest_clip_names) == int(declared_total)
        )
        any_name_present = any(nm in name_to_pos for nm in raw_names)
        if not is_declared_full and not any_name_present:
            # Already-clean subset (e.g. 110,042-row actor train split): 0 name matches -> NEVER fall
            # back to stale full-corpus integer positions.
            return set(), actual_sha

        # Full corpus OR partial overlap with declared blacklisted names -> every (pos, name) MUST bind!
        excluded_out: set[int] = set()
        for pos, expected_name in zip(pos_list, raw_names, strict=True):
            if pos < 0 or pos >= len(manifest_clip_names):
                raise ValueError(
                    f"Blacklist {p} positional binding out of bounds: row {pos} ({expected_name!r}) "
                    f"for manifest with {len(manifest_clip_names)} clips"
                )
            actual_name = str(manifest_clip_names[pos])
            if actual_name != expected_name:
                raise ValueError(
                    f"Blacklist {p} positional/name binding mismatch at row {pos}: "
                    f"manifest has {actual_name!r}, blacklist expects {expected_name!r} "
                    "(manifest is reordered or does not match the pinned blacklist corpus)"
                )
            excluded_out.add(pos)
        return excluded_out, actual_sha

    if has_names and not has_pos_list:
        if name_to_pos is None:
            raise ValueError(f"Name-only blacklist {p} requires manifest_clip_names")
        return {name_to_pos[nm] for nm in raw_names if nm in name_to_pos}, actual_sha

    if not has_pos_list and isinstance(raw_src_ids, list):
        if src_to_pos is None:
            raise ValueError(f"Source-ID blacklist {p} requires manifest_source_ids")
        return {
            src_to_pos[_strict_int(sid, label="blacklist source_clip_id")]
            for sid in raw_src_ids
            if _strict_int(sid, label="blacklist source_clip_id") in src_to_pos
        }, actual_sha

    return _check_bounds(set(pos_list)), actual_sha


def load_clip_blacklist(
    path,
    *,
    expected_sha256: str | None = None,
    manifest_clip_names: Sequence[str] | None = None,
    manifest_source_ids: Sequence[int] | None = None,
    num_clips: int | None = None,
) -> set[int]:
    """Load training-only excluded clip indices from a JSONL or JSON blacklist file."""
    excluded, _ = resolve_clip_blacklist(
        path,
        expected_sha256=expected_sha256,
        manifest_clip_names=manifest_clip_names,
        manifest_source_ids=manifest_source_ids,
        num_clips=num_clips,
    )
    return excluded


_STORE_KEYS = (
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "joint_pos",
    "joint_vel",
)


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_sha256_hex(val: object) -> bool:
    return (
        isinstance(val, str)
        and len(val.strip()) == 64
        and all(c in "0123456789abcdef" for c in val.strip().lower())
    )


def _read_npy_header(path: Path) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Read shape, fortran_order, and dtype from an .npy header via pure file I/O (zero memmap)."""
    with path.open("rb") as fh:
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(fh)
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(fh)
        else:
            shape, fortran_order, dtype = np.lib.format._read_array_header(fh, version)
    return tuple(int(x) for x in shape), bool(fortran_order), np.dtype(dtype)


def _verify_sidecar_receipts(
    store: Path,
    *,
    manifest_sha: str,
    meta_sha: str,
    meta_fields: dict[str, dict],
    expected_clip_count: int | None = None,
    receipt_path: Path | str | None = None,
) -> None:
    """Bind trusted-receipt.json and verify_receipt.json (when present) to manifest.json and metadata.json."""
    trusted_path = store / "trusted-receipt.json"
    if trusted_path.is_file():
        tr = json.loads(trusted_path.read_text(encoding="utf-8"))
        if not isinstance(tr, dict):
            raise ValueError(f"Invalid trusted-receipt.json (expected object): {trusted_path}")
        if tr.get("schema") != "unilab.sonic.global_mmap_trusted_receipt" or type(tr.get("version")) is not int or tr.get("version") != 1:
            raise ValueError(f"Invalid trusted-receipt.json schema/version: {trusted_path}")
        tr_msha = tr.get("source_manifest_sha256")
        tr_meta_sha = tr.get("sidecar_metadata_sha256")
        if not _is_sha256_hex(tr_msha) or str(tr_msha).strip().lower() != manifest_sha:
            raise ValueError(
                f"trusted-receipt.json source_manifest_sha256 mismatch for {trusted_path}: "
                f"expected {manifest_sha}, got {tr_msha!r}"
            )
        if not _is_sha256_hex(tr_meta_sha) or str(tr_meta_sha).strip().lower() != meta_sha:
            raise ValueError(
                f"trusted-receipt.json sidecar_metadata_sha256 mismatch for {trusted_path}: "
                f"expected {meta_sha}, got {tr_meta_sha!r}"
            )
        tr_fields = tr.get("field_sha256")
        if not isinstance(tr_fields, dict):
            raise ValueError(f"trusted-receipt.json missing field_sha256 mapping: {trusted_path}")
        for k in _STORE_KEYS:
            fsha = tr_fields.get(k)
            msha = meta_fields[k]["sha256"].strip().lower()
            if not _is_sha256_hex(fsha) or str(fsha).strip().lower() != msha:
                raise ValueError(
                    f"trusted-receipt.json field_sha256[{k!r}] mismatch for {trusted_path}: "
                    f"receipt has {fsha!r}, metadata has {msha}"
                )
        tr_val = tr.get("validation")
        if expected_clip_count is not None and isinstance(tr_val, dict) and "clips" in tr_val and tr_val["clips"] is not None:
            tr_clips = tr_val["clips"]
            if type(tr_clips) is not int or tr_clips != expected_clip_count:
                raise ValueError(
                    f"trusted-receipt.json validation.clips ({tr_clips!r}) != manifest clip count ({expected_clip_count}): {trusted_path}"
                )

    receipt_candidates: list[Path] = []
    default_verify_receipt = store / "verify_receipt.json"
    if default_verify_receipt.is_file():
        receipt_candidates.append(default_verify_receipt)
    if receipt_path is not None:
        explicit_rp = Path(receipt_path).expanduser().resolve()
        if not explicit_rp.is_file():
            raise FileNotFoundError(f"Explicit verify_receipt.json not found: {explicit_rp}")
        if explicit_rp not in receipt_candidates:
            receipt_candidates.append(explicit_rp)

    for rp in receipt_candidates:
        rec = json.loads(rp.read_text(encoding="utf-8"))
        if not isinstance(rec, dict):
            raise ValueError(f"Invalid verify_receipt.json (expected object): {rp}")
        if rec.get("schema") != "sonic.official-store-readback.v1":
            raise ValueError(f"Invalid verify_receipt.json schema: {rp}")
        if "status" in rec and rec["status"] != "ok":
            raise ValueError(f"verify_receipt.json status is not 'ok' ({rec['status']!r}): {rp}")
        if (
            rec.get("all_clip_sha_verified") is not True
            or rec.get("all_fields_finite") is not True
            or rec.get("mmap_bitwise_equal_to_store") is not True
        ):
            raise ValueError(f"verify_receipt.json does not attest full bitwise verification: {rp}")

        rec_manifest = rec.get("manifest")
        rec_msha_nested = rec_manifest.get("sha256") if isinstance(rec_manifest, dict) else None
        rec_msha_top = rec.get("source_manifest_sha256")
        if rec_msha_nested is None and rec_msha_top is None:
            raise ValueError(f"verify_receipt.json missing manifest SHA-256: {rp}")
        for label, cand in (("manifest.sha256", rec_msha_nested), ("source_manifest_sha256", rec_msha_top)):
            if cand is not None and (not _is_sha256_hex(cand) or str(cand).strip().lower() != manifest_sha):
                raise ValueError(
                    f"verify_receipt.json {label} mismatch for {rp}: expected {manifest_sha}, got {cand!r}"
                )

        rec_meta = rec.get("mmap_metadata")
        rec_meta_nested = rec_meta.get("sha256") if isinstance(rec_meta, dict) else None
        rec_meta_top = rec.get("metadata_sha256")
        if rec_meta_nested is None and rec_meta_top is None:
            raise ValueError(f"verify_receipt.json missing metadata SHA-256: {rp}")
        for label, cand in (("mmap_metadata.sha256", rec_meta_nested), ("metadata_sha256", rec_meta_top)):
            if cand is not None and (not _is_sha256_hex(cand) or str(cand).strip().lower() != meta_sha):
                raise ValueError(
                    f"verify_receipt.json {label} mismatch for {rp}: expected {meta_sha}, got {cand!r}"
                )
        rec_val = rec.get("validation")
        if expected_clip_count is not None and isinstance(rec_val, dict) and "clips" in rec_val and rec_val["clips"] is not None:
            rv_clips = rec_val["clips"]
            if type(rv_clips) is not int or rv_clips != expected_clip_count:
                raise ValueError(
                    f"verify_receipt.json validation.clips ({rv_clips!r}) != manifest clip count ({expected_clip_count}): {rp}"
                )


def _validate_store_manifest_binding(
    store: Path,
    manifest: Path,
    spec: RobotSpec,
    *,
    receipt_path: Path | str | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Verify full mmap store metadata, receipts, canonical paths, headers, and SHA-256 BEFORE any memmap or allocation."""
    meta_path = store / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Motion store metadata.json not found: {meta_path}")
    if not manifest.is_file():
        raise FileNotFoundError(f"Motion manifest.json not found: {manifest}")

    manifest_raw = manifest.read_bytes()
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    manifest_doc = json.loads(manifest_raw.decode("utf-8"))
    meta_raw = meta_path.read_bytes()
    meta_sha_actual = hashlib.sha256(meta_raw).hexdigest()
    meta = json.loads(meta_raw.decode("utf-8"))

    if not isinstance(meta, dict):
        raise ValueError(f"Motion store metadata.json must be a JSON object: {meta_path}")
    if meta.get("schema") != "unilab.sonic.global_mmap_store":
        raise ValueError(
            f"Motion store metadata schema mismatch for {meta_path}: "
            f"expected 'unilab.sonic.global_mmap_store', got {meta.get('schema')!r}"
        )
    if type(meta.get("version")) is not int or meta.get("version") != 1:
        raise ValueError(
            f"Motion store metadata version mismatch for {meta_path}: expected 1, got {meta.get('version')!r}"
        )
    if "schema_version" in meta and (
        type(meta["schema_version"]) is not int or meta["schema_version"] != 1
    ):
        raise ValueError(
            f"Motion store metadata schema_version mismatch for {meta_path}: got {meta['schema_version']!r}"
        )

    if (
        tuple(meta.get("effective_body_order", ())) != spec.bodies
        or tuple(meta.get("effective_joint_order", ())) != spec.joints
    ):
        raise ValueError(f"store order mismatch for {spec.name}")

    src_manifest = meta.get("source_manifest")
    meta_sha = src_manifest.get("sha256") if isinstance(src_manifest, dict) else None
    if not _is_sha256_hex(meta_sha):
        raise ValueError(
            f"Motion store metadata missing valid source_manifest.sha256: {meta_path}"
        )
    if str(meta_sha).strip().lower() != manifest_sha:
        raise ValueError(
            f"Motion store source_manifest.sha256 mismatch for {store}: "
            f"store expects {str(meta_sha).strip().lower()}, manifest {manifest} has {manifest_sha}"
        )
    if isinstance(src_manifest, dict):
        if "schema" in src_manifest and "schema" in manifest_doc and src_manifest["schema"] != manifest_doc["schema"]:
            raise ValueError(
                f"Motion store source_manifest.schema ({src_manifest['schema']!r}) != "
                f"manifest schema ({manifest_doc['schema']!r})"
            )
        if "version" in src_manifest and "version" in manifest_doc and src_manifest["version"] != manifest_doc["version"]:
            raise ValueError(
                f"Motion store source_manifest.version ({src_manifest['version']!r}) != "
                f"manifest version ({manifest_doc['version']!r})"
            )

    clips = manifest_doc.get("clips") if isinstance(manifest_doc, dict) else None
    if not isinstance(clips, list) or not clips:
        raise ValueError(f"Motion manifest has no clips: {manifest}")
    clip_lengths = [int(c["num_frames"]) for c in clips]
    if any(length <= 0 for length in clip_lengths):
        raise ValueError(f"Motion manifest contains non-positive clip length: {manifest}")
    ends = np.cumsum(clip_lengths, dtype=np.int64)
    total = int(ends[-1])
    if total <= 0:
        raise ValueError(f"Motion manifest has non-positive total frames ({total}): {manifest}")

    if "clip_count" in meta and meta["clip_count"] is not None:
        meta_clip_count = meta["clip_count"]
        if type(meta_clip_count) is not int or meta_clip_count != len(clips):
            raise ValueError(
                f"Motion store clip_count ({meta_clip_count!r}) != manifest clip count ({len(clips)})"
            )

    meta_frames = meta.get("frame_count")
    if type(meta_frames) is not int or meta_frames != total:
        raise ValueError(
            f"Motion store frame_count ({meta_frames!r}) != manifest total frames ({total})"
        )
    if "total_frames" in meta and (type(meta["total_frames"]) is not int or meta["total_frames"] != total):
        raise ValueError(
            f"Motion store total_frames ({meta['total_frames']!r}) != manifest total frames ({total})"
        )
    if "clip_lengths" in meta:
        if not isinstance(meta["clip_lengths"], list) or meta["clip_lengths"] != clip_lengths:
            raise ValueError(f"Motion store clip_lengths disagrees with manifest: {meta_path}")
    if "clip_offsets" in meta:
        expected_offsets = [0, *(int(x) for x in ends[:-1])]
        if not isinstance(meta["clip_offsets"], list) or meta["clip_offsets"] != expected_offsets:
            raise ValueError(f"Motion store clip_offsets disagrees with manifest: {meta_path}")

    manifest_src_ids = extract_manifest_source_ids(clips, path_label=str(manifest))
    if "clip_source_ids" in meta:
        meta_src_ids = meta["clip_source_ids"]
        if (
            not isinstance(meta_src_ids, list)
            or any(type(x) is not int for x in meta_src_ids)
            or manifest_src_ids is None
            or meta_src_ids != manifest_src_ids
        ):
            raise ValueError(
                f"Motion store clip_source_ids ({meta_src_ids!r}) disagrees with manifest source ID sequence"
            )
    elif manifest_src_ids is not None:
        raise ValueError(
            f"Motion store metadata missing clip_source_ids required to match manifest source ID sequence: {meta_path}"
        )

    nb, dof = len(spec.bodies), spec.dof
    expected_shapes = {
        "body_pos_w": (total, nb, 3),
        "body_quat_w": (total, nb, 4),
        "body_lin_vel_w": (total, nb, 3),
        "body_ang_vel_w": (total, nb, 3),
        "joint_pos": (total, dof),
        "joint_vel": (total, dof),
    }
    meta_fields = meta.get("fields")
    if not isinstance(meta_fields, dict):
        raise ValueError(f"Motion store metadata missing required 'fields' mapping: {meta_path}")

    # Phase 1: Pure-I/O metadata, canonical path, receipt, header & SHA-256 verification across ALL 6 fields.
    # Zero np.load / np.memmap calls occur until EVERY check succeeds.
    verified_entries: dict[str, dict] = {}
    canonical_paths: dict[str, Path] = {}
    for k in _STORE_KEYS:
        entry = meta_fields.get(k)
        if not isinstance(entry, dict):
            raise ValueError(f"Motion store metadata missing field entry for {k!r}: {meta_path}")
        expected_rel = f"arrays/{k}.npy"
        raw_rel = entry.get("path")
        if not isinstance(raw_rel, str) or raw_rel != expected_rel:
            raise ValueError(
                f"Motion store metadata field {k!r} path must strictly equal {expected_rel!r}, got {raw_rel!r}"
            )
        expected_sha = entry.get("sha256")
        if not _is_sha256_hex(expected_sha):
            raise ValueError(
                f"Motion store metadata missing valid 64-hex sha256 for field {k!r}: {meta_path}"
            )
        if entry.get("dtype") != "float32":
            raise ValueError(
                f"Motion store metadata field {k!r} dtype must be 'float32', got {entry.get('dtype')!r}"
            )
        if entry.get("order") != "C":
            raise ValueError(
                f"Motion store metadata field {k!r} order must be 'C', got {entry.get('order')!r}"
            )
        if "shape" not in entry or not isinstance(entry["shape"], list) or tuple(entry["shape"]) != expected_shapes[k]:
            raise ValueError(
                f"Motion store metadata field {k!r} shape {entry.get('shape')!r} != expected {list(expected_shapes[k])}"
            )
        verified_entries[k] = entry
        canonical_paths[k] = store / expected_rel

    _verify_sidecar_receipts(
        store,
        manifest_sha=manifest_sha,
        meta_sha=meta_sha_actual,
        meta_fields=verified_entries,
        expected_clip_count=len(clips),
        receipt_path=receipt_path,
    )

    for k in _STORE_KEYS:
        arr_path = canonical_paths[k]
        if not arr_path.is_file():
            raise FileNotFoundError(f"Motion store array missing: {arr_path}")
        hdr_shape, fortran_order, hdr_dtype = _read_npy_header(arr_path)
        if hdr_dtype != np.float32:
            raise ValueError(f"Motion store array {k!r} dtype {hdr_dtype} != float32: {arr_path}")
        if fortran_order:
            raise ValueError(f"Motion store array {k!r} must be C-contiguous: {arr_path}")
        if hdr_shape != expected_shapes[k]:
            raise ValueError(
                f"Motion store array {k!r} shape {hdr_shape} != expected {expected_shapes[k]}"
            )
        expected_sha = verified_entries[k]["sha256"].strip().lower()
        actual_sha = _sha256_file_stream(arr_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Motion store array {k!r} SHA-256 mismatch for {arr_path}: "
                f"metadata expects {expected_sha}, got {actual_sha}"
            )

    # Phase 2: All metadata, receipts, headers, and SHA-256 digests verified; now open read-only memmaps.
    arrays: dict[str, np.ndarray] = {}
    for k in _STORE_KEYS:
        arr_path = canonical_paths[k]
        arr = np.load(arr_path, mmap_mode="r", allow_pickle=False)
        if arr.dtype != np.float32 or not arr.flags.c_contiguous or tuple(arr.shape) != expected_shapes[k]:
            raise ValueError(f"Motion store array {k!r} ABI mismatch on open: {arr_path}")
        arrays[k] = arr
    return ends, arrays


def load_store_tensor(
    store_dir,
    manifest_path,
    *,
    spec: RobotSpec = G1,
    device="cpu",
    chunk_frames: int = 262144,
    receipt_path: Path | str | None = None,
    exclude_clip_ids: Sequence[int] | None = None,
):
    """Stream a RobotSpec mmap store directly into a contiguous float32 tensor without writing an extra .npy copy."""
    import torch

    store, manifest = Path(store_dir), Path(manifest_path)
    ends, arrays = _validate_store_manifest_binding(store, manifest, spec, receipt_path=receipt_path)
    if exclude_clip_ids:
        lengths = np.diff(np.r_[0, ends]).astype(np.int64)
        for c in exclude_clip_ids:
            if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
                raise TypeError(f"exclude_clip_ids entries must be strict ints, got {c!r} ({type(c).__name__})")
        excl = sorted({int(c) for c in exclude_clip_ids})
        if any(c < 0 or c >= len(lengths) for c in excl):
            raise ValueError(f"exclude_clip_ids out of range [0, {len(lengths)}): {excl}")
        keep = np.delete(np.arange(len(lengths), dtype=np.int64), excl)
        if len(keep) == 0:
            raise ValueError("exclude_clip_ids removed every clip from motion store")
        ends = np.cumsum(lengths[keep], dtype=np.int64)
        shifts = (lengths.cumsum()[keep] - ends).astype(np.int64)
        total = int(ends[-1])
        out = torch.empty((total, spec.ref_width), dtype=torch.float32, device=device)
        start = 0
        for i in np.r_[np.flatnonzero(np.diff(shifts)), len(ends) - 1]:
            shift = int(shifts[i])
            end_i = int(ends[i])
            for a in range(start, end_i, int(chunk_frames)):
                b = min(a + int(chunk_frames), end_i)
                chunk = pack({k: v[a + shift : b + shift] for k, v in arrays.items()}, spec=spec).astype(
                    np.float32, copy=False
                )
                out[a:b].copy_(torch.from_numpy(np.ascontiguousarray(chunk)), non_blocking=False)
            start = end_i
        return out, ends
    total = int(ends[-1])
    out = torch.empty((total, spec.ref_width), dtype=torch.float32, device=device)
    for a in range(0, total, int(chunk_frames)):
        b = min(a + int(chunk_frames), total)
        chunk = pack({k: v[a:b] for k, v in arrays.items()}, spec=spec).astype(np.float32, copy=False)
        out[a:b].copy_(torch.from_numpy(np.ascontiguousarray(chunk)), non_blocking=False)
    return out, ends


def pack_store(path, store_dir, manifest_path, *, spec: RobotSpec = G1, create=False, receipt_path: Path | str | None = None):
    """Pack or load a flat float32 motion array from a RobotSpec mmap store + manifest."""
    store, manifest, path = Path(store_dir), Path(manifest_path), Path(path)
    ends, arrays = _validate_store_manifest_binding(store, manifest, spec, receipt_path=receipt_path)
    if create:
        tmp = path.with_suffix(".partial.npy")
        if path.exists() or tmp.exists():
            raise FileExistsError(path)
        out = np.lib.format.open_memmap(tmp, "w+", np.float32, (int(ends[-1]), spec.ref_width))
        for a in range(0, int(ends[-1]), 65536):
            b = min(a + 65536, int(ends[-1]))
            out[a:b] = pack({k: v[a:b] for k, v in arrays.items()}, spec=spec)
        out.flush()
        del out
        tmp.rename(path)
    data = np.load(path, mmap_mode="r")
    if data.shape != (int(ends[-1]), spec.ref_width) or data.dtype != np.float32:
        raise ValueError(f"packed layout {data.shape}")
    return data, ends


class Sampling:
    """50-frame failure bins, mixed 1:1 with inverse sqrt coverage, 24-step refresh."""

    def __init__(
        self,
        ref,
        ends,
        fail_mix=0.5,
        excluded_clips=None,
        clip_balance_weights=None,
        device=None,
    ):
        import torch

        self.fail_mix = float(fail_mix)
        if not (0.0 <= self.fail_mix <= 1.0):
            raise ValueError(f"invalid fail_mix: {fail_mix!r}")

        lengths = np.diff(np.r_[0, ends])
        count = (lengths + 49) // 50
        ids = np.repeat(np.arange(len(ends)), count)
        self.device = torch.device(ref.device if device is None else device)

        def tensor(x):
            return torch.as_tensor(x, device=self.device)

        self.base = tensor(np.r_[0, ends[:-1]])
        self.offset = tensor(count.cumsum() - count)
        self.ids = tensor(ids)
        self.begin = (torch.arange(len(ids), device=self.device) - self.offset[self.ids]) * 50
        self.sizes = (tensor(lengths)[self.ids] - self.begin).clamp_max(50)
        self.weights = self.sizes.double() / tensor(count[ids])
        self.fail = torch.ones(len(ids), device=self.device)
        self.visit = torch.ones_like(self.fail)
        if clip_balance_weights is not None:
            cbw = np.asarray(clip_balance_weights, dtype=np.float64)
            if cbw.shape != (len(ends),) or np.any(cbw < 0.0) or not np.isfinite(cbw).all():
                raise ValueError("invalid clip_balance_weights")
            weight = tensor(cbw)[self.ids] * self.weights
        else:
            height = self.fail.double().zero_()
            speed = self.fail.clone().zero_()
            for a in range(0, len(ref), 1 << 20):
                piece = ref[a : a + (1 << 20)]
                if piece.device != self.device:
                    piece = piece.to(self.device)
                f = torch.arange(a, a + len(piece), device=self.device)
                idx = self.bin(f)
                height.scatter_add_(0, idx, piece[:, 2].double())
                speed.scatter_reduce_(0, idx, piece[:, 7:9].norm(dim=1), "amax")
            z = (height / self.sizes).float()
            cell = (z / 0.1).floor().clamp(0, 10).long() * 11 + (speed / 0.5).floor().clamp(
                0, 10
            ).long()
            mass = height.new_zeros(121).scatter_add_(0, cell, self.sizes.double())
            weight = self.sizes / mass[cell].sqrt()
        self.num_total_clips = len(ends)
        self.excluded_clip_set: frozenset[int] = frozenset()
        self.num_excluded_clips = 0
        self.num_active_clips = len(ends)
        self._last_valid_bin: int | None = None
        if excluded_clips is not None:
            excl_set: set[int] = set()
            for c in excluded_clips:
                if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
                    raise TypeError(f"excluded_clips entries must be strict ints (not bool/float), got {c!r}")
                excl_set.add(int(c))
            if excl_set:
                if any(c < 0 or c >= len(ends) for c in excl_set):
                    raise ValueError(f"excluded_clips out of range [0, {len(ends)})")
                self.excluded_clip_set = frozenset(excl_set)
                self.num_excluded_clips = len(excl_set)
                self.num_active_clips = len(ends) - len(excl_set)
                excl_mask = torch.as_tensor(
                    np.isin(ids, list(excl_set)), dtype=torch.bool, device=self.device
                )
                self.weights = torch.where(excl_mask, torch.zeros_like(self.weights), self.weights)
                weight = torch.where(excl_mask, torch.zeros_like(weight), weight)
                valid_bins = torch.nonzero(~excl_mask, as_tuple=False).reshape(-1)
                if valid_bins.numel() == 0:
                    raise ValueError("all clips excluded from Sampling")
                self._last_valid_bin = int(valid_bins[-1].item())
        total_w = float(weight.sum().item())
        if total_w <= 0.0:
            raise ValueError("all clips excluded from Sampling")
        self.balance = weight / total_w
        self.cdf = torch.empty_like(self.fail)
        self.reset()

    def reset(self):
        self.steps = 0
        self.fail.fill_(1.0)
        self.visit.fill_(1.0)
        self.refresh()

    def advance(self):
        # Host-side graph selection counts environment steps, including replay prefill.
        self.steps += 1
        return self.steps % 24 == 0

    def bin(self, frame):
        import torch

        c = torch.searchsorted(self.base, frame.long(), right=True) - 1
        return self.offset[c] + (frame - self.base[c]) // 50

    def observe(self, frame, failed, mask=None):
        b = self.bin(frame)
        if mask is None:
            self.visit.scatter_add_(0, b, 1.0 / self.sizes[b])
            self.fail.scatter_add_(0, b, failed.float())
        else:
            m = mask.float()
            self.visit.scatter_add_(0, b, m / self.sizes[b])
            self.fail.scatter_add_(0, b, (failed & mask).float())

    def refresh(self):
        import torch

        rate = (self.fail / self.visit).double()
        rate = torch.minimum(rate, rate.mean() * 200.0)
        w = (0.9 * rate / rate.sum() + 0.1 / len(rate)) * self.weights
        fm = self.fail_mix
        self.cdf.copy_((fm * (w / w.sum()) + (1.0 - fm) * self.balance).cumsum(0))
        if self._last_valid_bin is not None:
            self.cdf[self._last_valid_bin :] = 1.0

    def sample(self, n):
        import torch

        def draw():
            return torch.rand(n, device=self.device)

        max_bin = self._last_valid_bin if self._last_valid_bin is not None else len(self.cdf) - 1
        b = torch.searchsorted(self.cdf, draw(), right=True).clamp_max(max_bin)
        clip = self.ids[b]
        local = (
            self.begin[b]
            + (draw() * self.sizes[b]).long()
            - torch.randint(200, (n,), device=self.device)
        )
        return clip.int(), (self.base[clip] + local.clamp_min(0)).int()


class PrototypeCriticalSampling(Sampling):
    """Annealed prototype warmup + failure-critical-point rewind layered on coverage-balanced bins.

    Robot-agnostic, zero reward/termination edits, static-shape CUDA-graph safe, C51-PER compatible.
    """

    def __init__(
        self,
        ref,
        ends,
        core_index,
        num_envs,
        *,
        core_sha256=None,
        rewind=(15, 75),
        schedule_mode="standard",
        excluded_clips=None,
        device=None,
    ):
        import torch

        self.num_envs = int(num_envs)
        self.schedule_mode = str(schedule_mode)
        if self.schedule_mode not in ("standard", "fast_decay", "hard_tail"):
            raise ValueError(f"invalid schedule_mode: {schedule_mode!r}")
        self.rewind_min, self.rewind_max = int(rewind[0]), int(rewind[1])
        if not (1 <= self.rewind_min <= self.rewind_max):
            raise ValueError("invalid rewind window")
        path = Path(core_index)
        raw_bytes = path.read_bytes()
        if core_sha256 is not None and hashlib.sha256(raw_bytes).hexdigest() != core_sha256:
            raise ValueError("core index sha256 mismatch")
        doc = json.loads(raw_bytes)
        eligible = doc["eligible"]
        core = doc["core"]
        excl_set: set[int] = set()
        for c in (excluded_clips or ()):
            if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
                raise TypeError(f"excluded_clips entries must be strict ints (not bool/float), got {c!r}")
            excl_set.add(int(c))
        tail_ok = len(ends) >= len(eligible) and all(c in excl_set for c in range(len(eligible), len(ends)))
        if not tail_ok or len(core) != len(set(core)) or len(core) == 0:
            raise ValueError("invalid prototype coreset")
        pos = {int(src_id): idx for idx, src_id in enumerate(eligible)}
        if len(pos) != len(eligible) or not all(int(c) in pos for c in core):
            raise ValueError("core clips outside eligible corpus")
        self._core_list = [pos[int(c)] for c in core if pos[int(c)] not in excl_set]
        if not self._core_list:
            raise ValueError("all core clips excluded")
        self._lengths_arr = np.diff(np.r_[0, ends])
        super().__init__(
            ref,
            ends,
            fail_mix=0.65 if self.schedule_mode == "hard_tail" else 0.5,
            excluded_clips=excl_set,
            device=device,
        )
        self.core_clips = torch.as_tensor(self._core_list, dtype=torch.long, device=self.device)
        self.clip_lengths = torch.as_tensor(self._lengths_arr, dtype=torch.long, device=self.device)
        self.critical = torch.full((self.num_envs,), -1, dtype=torch.int32, device=self.device)
        self.p_core = torch.ones((), dtype=torch.float32, device=self.device)
        self.p_crit = torch.zeros((), dtype=torch.float32, device=self.device)

    def reset(self):
        super().reset()
        if hasattr(self, "critical"):
            self.critical.fill_(-1)
            self.p_core.fill_(1.0)
            self.p_crit.fill_(0.0)

    def set_schedule(self, frac):
        f = min(1.0, max(0.0, float(frac)))
        if self.schedule_mode == "hard_tail":
            if f <= 0.06:
                pc, pr = 1.0, 0.0
            elif f <= 0.22:
                t = (f - 0.06) / 0.16
                pc, pr = 1.0 - t, 0.40 * t
            elif f <= 0.72:
                pc, pr = 0.0, 0.40 - 0.22 * (f - 0.22) / 0.50
            else:
                pc, pr = 0.0, 0.18
        elif self.schedule_mode == "fast_decay":
            if f <= 0.06:
                pc, pr = 1.0, 0.0
            elif f <= 0.22:
                t = (f - 0.06) / 0.16
                pc, pr = 1.0 - t, 0.40 * t
            elif f <= 0.70:
                pc, pr = 0.0, 0.40 - 0.32 * (f - 0.22) / 0.48
            else:
                pc, pr = 0.0, 0.08
        else:
            if f <= 0.10:
                pc, pr = 1.0, 0.0
            elif f <= 0.30:
                pc, pr = 1.0 - (f - 0.10) / 0.20, 0.50
            elif f <= 0.80:
                pc, pr = 0.0, 0.50 - 0.40 * (f - 0.30) / 0.50
            else:
                pc, pr = 0.0, 0.10
        self.p_core.fill_(pc)
        self.p_crit.fill_(pr)

    def observe(self, frame, failed, mask=None):
        import torch

        super().observe(frame, failed, mask=mask)
        hit = failed if mask is None else (failed & mask)
        self.critical.copy_(torch.where(hit, frame.int(), self.critical))

    def sample(self, n):
        import torch

        c_base, f_base = super().sample(n)
        idx = torch.randint(len(self.core_clips), (n,), device=self.device)
        c_core = self.core_clips[idx]
        span = (self.clip_lengths[c_core] - 1).clamp_min(1)
        f_core = self.base[c_core] + (torch.rand(n, device=self.device) * span).long()

        src_env = torch.randint(self.num_envs, (n,), device=self.device)
        last = self.critical[src_env].long()
        has_crit = last >= 0
        safe_last = last.clamp_min(0)
        c_crit = (torch.searchsorted(self.base, safe_last, right=True) - 1).clamp(
            0, len(self.base) - 1
        )
        rewind = torch.randint(self.rewind_min, self.rewind_max + 1, (n,), device=self.device)
        f_crit = torch.maximum(safe_last - rewind, self.base[c_crit])

        use_core = torch.rand(n, device=self.device) < self.p_core
        c_mix = torch.where(use_core, c_core, c_base.long())
        f_mix = torch.where(use_core, f_core, f_base.long())
        use_crit = (~use_core) & has_crit & (torch.rand(n, device=self.device) < self.p_crit)
        c_out = torch.where(use_crit, c_crit, c_mix)
        f_out = torch.where(use_crit, f_crit, f_mix)
        return c_out.int(), f_out.int()


class SourceBalancedCriticalSampling(Sampling):
    """Family-balanced failure + critical-point rewind sampler for paired terrain corpora."""

    def __init__(
        self,
        ref,
        ends,
        num_envs,
        *,
        family_ids=None,
        family_weights=None,
        fail_mix=0.65,
        rewind=(15, 75),
        p_crit=0.25,
        device=None,
    ):
        import torch

        self.num_envs = int(num_envs)
        self.rewind_min, self.rewind_max = int(rewind[0]), int(rewind[1])
        clip_bal = None
        if family_ids is not None:
            fids = np.asarray(family_ids, dtype=np.int64)
            if fids.shape != (len(ends),):
                raise ValueError("family_ids shape mismatch")
            lengths = np.diff(np.r_[0, ends]).astype(np.float64)
            unique_fams = sorted(int(x) for x in np.unique(fids))
            clip_bal = np.zeros(len(ends), dtype=np.float64)
            for fam in unique_fams:
                m = fids == fam
                target_mass = (
                    float(family_weights[fam])
                    if family_weights is not None and fam in family_weights
                    else 1.0 / len(unique_fams)
                )
                clip_bal[m] = target_mass / max(float(lengths[m].sum()), 1.0)
        super().__init__(ref, ends, fail_mix=fail_mix, clip_balance_weights=clip_bal, device=device)
        self.critical = torch.full((self.num_envs,), -1, dtype=torch.int32, device=self.device)
        self.p_crit_val = float(p_crit)
        self.p_crit = torch.tensor(self.p_crit_val, dtype=torch.float32, device=self.device)

    def reset(self):
        super().reset()
        if hasattr(self, "critical"):
            self.critical.fill_(-1)
            self.p_crit.fill_(self.p_crit_val)

    def observe(self, frame, failed, mask=None):
        import torch

        super().observe(frame, failed, mask=mask)
        hit = failed if mask is None else (failed & mask)
        self.critical.copy_(torch.where(hit, frame.int(), self.critical))

    def sample(self, n):
        import torch

        c_base, f_base = super().sample(n)
        src_env = torch.randint(self.num_envs, (n,), device=self.device)
        last = self.critical[src_env].long()
        has_crit = last >= 0
        safe_last = last.clamp_min(0)
        c_crit = (torch.searchsorted(self.base, safe_last, right=True) - 1).clamp(
            0, len(self.base) - 1
        )
        rewind = torch.randint(self.rewind_min, self.rewind_max + 1, (n,), device=self.device)
        f_crit = torch.maximum(safe_last - rewind, self.base[c_crit])
        use_crit = has_crit & (torch.rand(n, device=self.device) < self.p_crit)
        return (
            torch.where(use_crit, c_crit, c_base.long()).int(),
            torch.where(use_crit, f_crit, f_base.long()).int(),
        )


class FlatTerrainMixedSampling:
    """CUDA-graph-safe stratified mixer combining full flat and paired terrain samplers.

    Supports either a single-ramp interface (``terrain_prob_start``,
    ``terrain_prob_end``, ``terrain_ramp_frac``) or a general piecewise-linear
    knot schedule ``terrain_prob_knots`` of strictly increasing ``(frac, prob)``
    pairs (e.g., mid-training terrain plateau followed by tail flat-polishing
    anneal). All schedule updates mutate the scalar GPU tensor ``p_terrain``
    in-place to remain 100% static-shape CUDA-graph safe.
    """

    def __init__(
        self,
        flat_sampler,
        terrain_sampler,
        *,
        flat_clip_count: int,
        flat_total_frames: int,
        terrain_prob_start: float = 0.5,
        terrain_prob_end: float | None = None,
        terrain_ramp_frac: tuple[float, float] | None = None,
        terrain_prob_knots: Sequence[tuple[float, float]] | None = None,
    ):
        import torch

        self.flat_sampler = flat_sampler
        self.terrain_sampler = terrain_sampler
        self.flat_clip_count = int(flat_clip_count)
        self.flat_total_frames = int(flat_total_frames)
        self.device = flat_sampler.device

        if terrain_prob_knots is not None:
            if terrain_ramp_frac is not None:
                raise ValueError("specify either terrain_prob_knots or terrain_ramp_frac, not both")
            knots = tuple((float(f), float(p)) for f, p in terrain_prob_knots)
            if not knots:
                raise ValueError("terrain_prob_knots must be non-empty")
            prev_f = -1.0
            for f, p in knots:
                if not (math.isfinite(f) and 0.0 <= f <= 1.0):
                    raise ValueError(f"invalid knot frac: {f!r}")
                if not (math.isfinite(p) and 0.0 <= p <= 1.0):
                    raise ValueError(f"invalid knot prob: {p!r}")
                if f <= prev_f:
                    raise ValueError("terrain_prob_knots fractions must be strictly increasing")
                prev_f = f
            self.prob_knots: tuple[tuple[float, float], ...] | None = knots
            self.ramp_frac = None
            self.p_start = self.eval_terrain_prob(0.0)
            self.p_end = self.eval_terrain_prob(1.0)
        else:
            self.prob_knots = None
            self.p_start = float(terrain_prob_start)
            self.p_end = self.p_start if terrain_prob_end is None else float(terrain_prob_end)
            self.ramp_frac = None if terrain_ramp_frac is None else (
                float(terrain_ramp_frac[0]), float(terrain_ramp_frac[1])
            )
            if not (
                math.isfinite(self.p_start)
                and math.isfinite(self.p_end)
                and 0.0 <= self.p_start <= 1.0
                and 0.0 <= self.p_end <= 1.0
            ):
                raise ValueError("terrain_prob must be finite and in [0, 1]")
            if self.ramp_frac is not None:
                a, b = self.ramp_frac
                if not (math.isfinite(a) and math.isfinite(b) and 0.0 <= a <= b <= 1.0):
                    raise ValueError(f"invalid terrain_ramp_frac: {self.ramp_frac!r}")

        self.p_terrain = torch.tensor(self.p_start, dtype=torch.float32, device=self.device)
        self.steps = 0

    def eval_terrain_prob(self, frac: float) -> float:
        if not math.isfinite(frac):
            raise ValueError(f"non-finite schedule frac: {frac!r}")
        f = min(1.0, max(0.0, float(frac)))
        if self.prob_knots is not None:
            if f <= self.prob_knots[0][0]:
                return self.prob_knots[0][1]
            if f >= self.prob_knots[-1][0]:
                return self.prob_knots[-1][1]
            for (f0, p0), (f1, p1) in zip(self.prob_knots[:-1], self.prob_knots[1:]):
                if f <= f1:
                    return p0 + (p1 - p0) * (f - f0) / (f1 - f0)
            return self.prob_knots[-1][1]
        if self.ramp_frac is None:
            return self.p_end
        a, b = self.ramp_frac
        if f <= a:
            return self.p_start
        if f >= b:
            return self.p_end
        return self.p_start + (self.p_end - self.p_start) * (f - a) / max(b - a, 1e-9)

    def reset(self):
        self.steps = 0
        self.flat_sampler.reset()
        self.terrain_sampler.reset()
        self.p_terrain.fill_(self.p_start)

    def advance(self):
        self.steps += 1
        self.flat_sampler.steps = self.steps
        self.terrain_sampler.steps = self.steps
        return self.steps % 24 == 0

    def set_schedule(self, frac: float):
        if not math.isfinite(frac):
            raise ValueError(f"non-finite schedule frac: {frac!r}")
        f = min(1.0, max(0.0, float(frac)))
        if hasattr(self.flat_sampler, "set_schedule"):
            self.flat_sampler.set_schedule(f)
        self.p_terrain.fill_(self.eval_terrain_prob(f))

    def observe(self, frame, failed):
        is_terr = frame >= self.flat_total_frames
        flat_frame = frame.clamp_max(self.flat_total_frames - 1)
        terr_frame = (frame - self.flat_total_frames).clamp_min(0)
        self.flat_sampler.observe(flat_frame, failed, mask=~is_terr)
        self.terrain_sampler.observe(terr_frame, failed, mask=is_terr)

    def refresh(self):
        self.flat_sampler.refresh()
        self.terrain_sampler.refresh()

    def sample(self, n):
        import torch

        cf, ff = self.flat_sampler.sample(n)
        ct, ft = self.terrain_sampler.sample(n)
        ct = ct + self.flat_clip_count
        ft = ft + self.flat_total_frames
        use_terr = torch.rand(n, device=self.device) < self.p_terrain
        return torch.where(use_terr, ct, cf).int(), torch.where(use_terr, ft, ff).int()
