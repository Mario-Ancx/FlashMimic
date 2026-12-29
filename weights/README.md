# Pretrained FlashMimic Weights Registry

> **Initial Release Policy (Zero Pretrained Weights)**: Pretrained model checkpoints (`.pt` portable actor packs and `.onnx` deployment bundles) are **not included in this initial release** and will be published separately in a future release. To reproduce FlashMimic today, follow the complete **From Scratch (Zero-to-One)** data preparation and training pipeline in [`docs/DATA_PREPARATION.md`](../docs/DATA_PREPARATION.md) and [`docs/TRAINING_AND_EVAL.md`](../docs/TRAINING_AND_EVAL.md).

[`weights/manifest.json`](manifest.json) reserves the canonical model identifiers and SHA-256 verification schema (`status: "staged_pre_release"`, no placeholder download URLs) for the future weights release.

## Current Deliverables (Semantic Presets)

| Model ID | Preset Config | Weight Type | Intended Use |
| :--- | :--- | :---: | :--- |
| `flashmimic-g1-default-ema` | [`configs/g1_default.yaml`](../configs/g1_default.yaml) | **EMA** *(default)* | Default Unitree G1 29-DoF tracking policy (`129,430`-clip 3-seed EMA mean: `99.97%` fall-free / `95.12%` strict, `8.34 mm` L, `56.0 mm` drift) |
| `flashmimic-g1-robust-swa` | [`configs/g1_robust.yaml`](../configs/g1_robust.yaml) | **SWA** | `FlashMimic +Strong-DR` stress-hardened Unitree G1 policy (5-node FP64 SWA with `UnitLinear` reprojection; `C7` combined stress `309.5 / 862`) |
| `flashmimic-g1-robust-ema` | [`configs/g1_robust.yaml`](../configs/g1_robust.yaml) | **EMA** | Companion EMA weights for `FlashMimic +Strong-DR` (`99.98%` fall-free / `94.65%` strict, `8.65 mm` L, `59.9 mm` drift; `C6` `519.0`, `C7` `305.5`) |

For interactive policy showcases and full benchmark tables, see the official project page at [https://flashmimic.github.io](https://flashmimic.github.io).

## Listing & Downloading Verified Weights

```bash
# List staged / released models
flashmimic-download-weights --list

# Download and SHA-256 verify a specific model once public release artifacts are published
flashmimic-download-weights --model flashmimic-g1-default-ema --output-dir weights/downloaded
```

Every downloaded file is verified against its recorded SHA-256 digest before use; mismatches are deleted immediately.

## Exporting Locally Trained Checkpoints

Training with `flashmimic-train` writes sanitized portable actor packs (`actor_ema.pt` and, when SWA is enabled, `actor_swa.pt`) plus `config.json` directly into `--output-dir`. Export to static ONNX + `deploy.yaml` with:

```bash
flashmimic-export --checkpoint runs/g1_default/actor_ema.pt --output-dir bundles/g1_default
```
