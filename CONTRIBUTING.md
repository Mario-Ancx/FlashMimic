# Contributing to FlashMimic

Thank you for your interest in contributing to FlashMimic!

## Development Setup

```bash
git clone https://github.com/caozx1110/FlashMimic.git
cd FlashMimic
uv sync --group dev
```

## Local Checks Before Opening a Pull Request

Run the standard CPU verification suite via `Makefile` (no GPU required):

```bash
make lint        # ruff check across src/, deploy/, tests/, and .agents/skills/flashmimic/scripts/
make test-cpu    # pytest -q -m "not cuda"
make cpp-test    # C++17 unitree_rl_lab controller core & YAML adapter tests
```

## Guidelines

- Keep presets in `configs/` clean and DRY (G1 derivative recipes inherit from `configs/g1_default.yaml` via `base_config: g1_default.yaml`).
- Do not commit model weights (`.pt`, `.onnx`, `.mnn`), raw motion capture files (`.npz`, `.npy`, `.pkl`, `.csv`, `.bin`), mesh binaries, or machine-specific paths.
- Keep `main` free of Manager-Based Architecture (`unilab_mba`) code; MBA work belongs on the `mba` branch.
- Add concise unit tests under `tests/` for bug fixes and new features.
