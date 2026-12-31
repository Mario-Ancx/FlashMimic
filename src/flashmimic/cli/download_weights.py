"""Download and SHA-256 verify pretrained FlashMimic weights from ``weights/manifest.json``."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path, PurePosixPath, PureWindowsPath

from flashmimic.utils import sha256_file


def _default_manifest() -> Path:
    # Prefer packaged bundled manifest FIRST so an ambient parent directory cannot hijack an installed package.
    candidates = (
        Path(__file__).resolve().parents[1] / "_bundled_weights" / "manifest.json",
        Path(__file__).resolve().parents[3] / "weights" / "manifest.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]


def _safe_artifact_dest(out_dir: Path, raw_filename: str) -> Path:
    if not isinstance(raw_filename, str) or not raw_filename.strip() or raw_filename != raw_filename.strip():
        raise ValueError(f"Invalid empty artifact filename: {raw_filename!r}")
    if (
        "\\" in raw_filename
        or raw_filename.startswith("/")
        or PurePosixPath(raw_filename).is_absolute()
        or PureWindowsPath(raw_filename).is_absolute()
        or PureWindowsPath(raw_filename).drive
    ):
        raise ValueError(f"Refusing unsafe absolute or Windows-style artifact path: {raw_filename!r}")
    parts = raw_filename.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Refusing unsafe artifact filename with path traversal: {raw_filename!r}")
    base = out_dir.resolve()
    dest = (base / PurePosixPath(*parts)).resolve()
    if dest == base or not dest.is_relative_to(base):
        raise ValueError(f"Refusing artifact path escaping output directory: {dest}")
    return dest


def _model_status(entry: dict, doc: dict) -> str:
    if entry.get("status"):
        return str(entry["status"])
    artifacts = entry.get("artifacts", [])
    if artifacts and all(a.get("status") == "published" for a in artifacts):
        return "published"
    if any(a.get("status") == "published" for a in artifacts):
        return "partial"
    return str(doc.get("status", "staged_pre_release"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="flashmimic-download-weights",
        description="Download and SHA-256 verify pretrained FlashMimic checkpoints & ONNX bundles.",
    )
    p.add_argument("--manifest", type=Path, default=_default_manifest(), help="Path to weights/manifest.json")
    p.add_argument("--output-dir", type=Path, default=Path("weights/downloaded"), help="Destination directory")
    p.add_argument("--model", type=str, default=None, help="Optional specific model ID (default: all)")
    p.add_argument("--list", action="store_true", help="List available models in manifest and exit")
    args = p.parse_args(argv)

    doc = json.loads(args.manifest.read_text(encoding="utf-8"))
    models = doc.get("models", [])
    if args.list:
        for entry in models:
            status = _model_status(entry, doc)
            print(f"{entry['id']:28s}  [{status}]  {entry.get('description', '')}")
        return 0

    selected = [m for m in models if args.model is None or m["id"] == args.model]
    if not selected:
        print(f"ERROR: Model {args.model!r} not found in {args.manifest}", file=sys.stderr)
        return 2

    out_dir = args.output_dir.expanduser().resolve()
    downloaded_or_cached = 0
    pending_count = 0
    for entry in selected:
        for artifact in entry.get("artifacts", []):
            url = str(artifact.get("url", "") or "")
            fname = artifact["filename"]
            expected_sha = str(artifact.get("sha256", "") or "")
            dest = _safe_artifact_dest(out_dir, fname)
            if dest.is_file() and expected_sha and "TBD" not in expected_sha and sha256_file(dest) == expected_sha:
                print(f"[OK cached] {dest}")
                downloaded_or_cached += 1
                continue
            if (
                not url
                or "TBD" in url
                or "TBD" in expected_sha
                or artifact.get("status") == "staged_pre_release"
            ):
                pending_count += 1
                print(
                    f"[INFO] {fname}: pretrained weights are not published yet; "
                    "train from scratch with `flashmimic-train` or check "
                    "https://huggingface.co/caozx1110/FlashMimic for future weight releases."
                )
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"[Downloading] {url} -> {dest}")
            urllib.request.urlretrieve(url, dest)
            actual_sha = sha256_file(dest)
            if actual_sha != expected_sha:
                dest.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
                )
            print(f"[Verified] {dest} (sha256={actual_sha[:16]}...)")
            downloaded_or_cached += 1
    if pending_count > 0:
        print(
            f"[INFO] {pending_count} unpublished checkpoint artifact(s) skipped; "
            "train from scratch with `flashmimic-train` or check https://huggingface.co/caozx1110/FlashMimic."
        )
    if args.model is not None and downloaded_or_cached == 0:
        print(
            f"ERROR: No published downloadable artifacts available for model {args.model!r}.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
