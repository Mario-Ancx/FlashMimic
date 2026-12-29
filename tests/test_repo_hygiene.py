"""Public repository hygiene, security, privacy, and artifact-size checks.

NOTE: Literal private repository names and internal codenames are NEVER stored
in this public test file; those are audited by an external release gate outside
the repository. Here we enforce public hygiene invariants (no machine paths,
personal emails, secrets, CJK text, binaries, oversized files, symlinks,
internal issue numbers, or MBA code on ``main``) and unit-test our pattern
scanner on purely synthetic dummy patterns.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_FILE_BYTES = 1_000_000

FORBIDDEN_BINARY_EXTENSIONS = frozenset(
    {".pt", ".pth", ".onnx", ".mp4", ".mov", ".avi", ".pdf", ".bin", ".npz", ".npy", ".ckpt"}
)

_IGNORED_PARTS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "__pycache__",
        "dist",
        "build",
    }
)
_IGNORED_NAMES = frozenset({"uv.lock"})

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("user_home_path", re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")),
    ("cluster_storage_path", re.compile(r"/(?:data/hdd|inspire)/", re.IGNORECASE)),
    ("local_proxy_url", re.compile(r"127\.0\.0\.1:789\d")),
    ("private_ipv4", re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

_ISSUE_REF_RE = re.compile(r"#[0-9]{3,}\b")
_PR_OR_ISSUE_REF_RE = re.compile(r"\b(?:Issue|PR)\s*#\d+\b", re.IGNORECASE)
_PUBLIC_SCAN_ROOTS = ("src", "tests", "deploy", "weights", "docs", ".agents", "configs", "README.md")
_ENGLISH_ONLY_SCAN_ROOTS = ("src", "deploy", "weights", "docs", ".agents", "configs", "README.md")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_README_88NM_RE = re.compile(r"\b88\s*N\s*[·.\-]?\s*m\b", re.IGNORECASE)
_README_HYPE_RE = re.compile(
    r"\b(?:beats?|crushes?|destroys?|outperforms?|wins?\s+against)\b[^.\n]*(?:world\s+model|differentiable)",
    re.IGNORECASE,
)


def _is_ignored_path(rel: Path) -> bool:
    if rel.name in _IGNORED_NAMES:
        return True
    return any(part in _IGNORED_PARTS or part.endswith(".egg-info") for part in rel.parts)


def _repo_files() -> list[Path]:
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return [
            REPO_ROOT / line
            for line in res.stdout.splitlines()
            if (REPO_ROOT / line).exists() or (REPO_ROOT / line).is_symlink()
        ]
    return [
        p
        for p in sorted(REPO_ROOT.rglob("*"))
        if (p.is_file() or p.is_symlink()) and not _is_ignored_path(p.relative_to(REPO_ROOT))
    ]


def scan_text_against_patterns(
    text: str,
    patterns: tuple[tuple[str, re.Pattern[str]], ...],
    *,
    source: str = "<text>",
) -> list[str]:
    """Scan ``text`` line by line against named regex rules and return all matches."""
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for label, pat in patterns:
            if pat.search(line):
                hits.append(f"{source}:{lineno} matched {label}")
    return hits


def test_no_forbidden_binaries_symlinks_or_oversized_files() -> None:
    violations: list[str] = []
    for path in _repo_files():
        rel = path.relative_to(REPO_ROOT)
        if path.is_symlink():
            violations.append(f"committed symlink forbidden: {rel}")
            continue
        if path.name == ".env":
            violations.append(f"committed .env file: {rel}")
        if path.suffix.lower() in FORBIDDEN_BINARY_EXTENSIONS:
            violations.append(f"forbidden binary extension: {rel}")
        size = path.stat().st_size
        if size > MAX_TRACKED_FILE_BYTES:
            violations.append(f"file exceeds 1MB ({size} bytes): {rel}")
    assert not violations, "\n".join(violations)


def test_no_leaked_machine_paths_proxies_emails_or_secrets() -> None:
    violations: list[str] = []
    for path in _repo_files():
        if path.is_symlink():
            continue
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8")
        violations.extend(scan_text_against_patterns(text, FORBIDDEN_PATTERNS, source=str(rel)))
    assert not violations, "Repository hygiene violation(s) detected:\n" + "\n".join(violations)


def test_no_internal_issue_numbers_and_synthetic_scanner_logic() -> None:
    violations: list[str] = []
    for path in _repo_files():
        if path.is_symlink():
            continue
        rel = path.relative_to(REPO_ROOT)
        if not (rel.parts[0] in _PUBLIC_SCAN_ROOTS or rel.as_posix() in _PUBLIC_SCAN_ROOTS):
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            scrubbed = re.sub(r"#[0-9a-fA-F]{6}\b", "", line)
            if _ISSUE_REF_RE.search(scrubbed) or _PR_OR_ISSUE_REF_RE.search(scrubbed):
                violations.append(f"{rel}:{lineno} matched internal issue/PR reference")
    assert not violations, "Hygiene violation(s) detected:\n" + "\n".join(violations)

    # Verify scanner logic on purely synthetic dummy patterns (zero real private strings).
    synthetic_rules = (
        ("synth_codename", re.compile(r"\bSYNTH_TAG_99\b", re.IGNORECASE)),
        ("synth_private_repo", re.compile(r"synthetic_internal_repo_xyz", re.IGNORECASE)),
    )
    assert scan_text_against_patterns("clean public release line\n", synthetic_rules) == []
    hits = scan_text_against_patterns(
        "line 1 ok\nref: SYNTH_TAG_99\nrepo: synthetic_internal_repo_xyz\n",
        synthetic_rules,
        source="dummy.py",
    )
    assert hits == [
        "dummy.py:2 matched synth_codename",
        "dummy.py:3 matched synth_private_repo",
    ]


def test_main_branch_contains_no_mba_code_or_imports() -> None:
    """When on Direct-only main (no unilab_mba package), assert zero MBA code or imports exist."""
    mba_dir = REPO_ROOT / "src/flashmimic/engine/unilab_mba"
    if mba_dir.exists():
        return
    mba_code_re = re.compile(r"\bunilab_mba\b")
    violations: list[str] = []
    for path in _repo_files():
        if path.is_symlink():
            continue
        rel = path.relative_to(REPO_ROOT)
        if rel.parts[0] not in ("src", "deploy", "configs"):
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if mba_code_re.search(line):
                violations.append(f"{rel}:{lineno} referenced unilab_mba code on Direct-only branch")
    assert not violations, "\n".join(violations)


def test_english_only_public_files_and_readme_policy() -> None:
    cjk_hits: list[str] = []
    for path in _repo_files():
        if path.is_symlink():
            continue
        rel = path.relative_to(REPO_ROOT)
        if not (rel.parts[0] in _ENGLISH_ONLY_SCAN_ROOTS or rel.as_posix() in _ENGLISH_ONLY_SCAN_ROOTS):
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if _CJK_RE.search(line):
                cjk_hits.append(f"{rel}:{lineno}")
    assert not cjk_hits, "Non-English CJK character(s) detected in public files:\n" + "\n".join(cjk_hits)

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert _README_88NM_RE.search(readme_text) is None, "README.md must not promote 88 Nm torque figures"
    assert _README_HYPE_RE.search(readme_text) is None, "README.md must not contain confrontational hype"
    assert "https://flashmimic.github.io" in readme_text
