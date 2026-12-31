# Pretrained FlashMimic Weights Registry

The verified **Unitree G1 H200 `1.50 h` EMA** simulation checkpoint (`flashmimic-g1-default-ema`) is published on Hugging Face at [`caozx1110/FlashMimic`](https://huggingface.co/caozx1110/FlashMimic) (pinned to revision `3da313db0cf777fbff5eeea59fbd93b48788b9d6`) and can be downloaded directly with SHA-256 verification into a `flashmimic-sim2sim`-ready layout (`actor_ema.pt`, `exported/policy.onnx`, `exported/policy_with_decoder.onnx`, `params/deploy.yaml`, and `params/deploy_meta.yaml`).

> **Safety Note**: `flashmimic-g1-default-ema` is for **simulation only**. For physical Unitree G1 deployment, train with [`configs/g1_real.yaml`](../configs/g1_real.yaml) and follow [`docs/DEPLOYMENT_G1.md`](../docs/DEPLOYMENT_G1.md) under an overhead safety hoist. The `+Strong-DR` variants remain planned / train-from-scratch (`status: "staged_pre_release"`).

[`weights/manifest.json`](manifest.json) records the canonical model identifiers, pinned download URLs, and SHA-256 digests.

## Current Deliverables (Semantic Presets)

| Model ID | Status | Preset Config | Weight Type | Intended Use |
| :--- | :---: | :--- | :---: | :--- |
| `flashmimic-g1-default-ema` | **Published** *(HF)* | [`configs/g1_default.yaml`](../configs/g1_default.yaml) | **EMA** *(default)* | Default Unitree G1 29-DoF simulation tracking policy (`129,430`-clip 3-seed EMA mean: `99.97%` fall-free / `95.12%` strict, `8.34 mm` L, `56.0 mm` drift) |
| `flashmimic-g1-robust-swa` | Staged *(train from scratch)* | [`configs/g1_robust.yaml`](../configs/g1_robust.yaml) | **SWA** | `FlashMimic +Strong-DR` stress-hardened Unitree G1 policy (`C7` combined stress `309.5 / 862`) |
| `flashmimic-g1-robust-ema` | Staged *(train from scratch)* | [`configs/g1_robust.yaml`](../configs/g1_robust.yaml) | **EMA** | Companion EMA weights for `FlashMimic +Strong-DR` (`99.98%` fall-free / `94.65%` strict, `8.65 mm` L, `59.9 mm` drift; `C6` `519.0`, `C7` `305.5`) |

For interactive policy showcases and full benchmark tables, see the official project page at [https://flashmimic.github.io](https://flashmimic.github.io).

## Listing & Downloading Verified Weights

```bash
# List published and staged models
flashmimic-download-weights --list

# Download and SHA-256 verify the published G1 EMA bundle (ready for flashmimic-sim2sim)
flashmimic-download-weights --model flashmimic-g1-default-ema --output-dir weights/downloaded/g1_default_ema
```

Every downloaded file is verified against its recorded SHA-256 digest before use; mismatches are deleted immediately. Explicitly requesting an unpublished model ID (`--model flashmimic-g1-robust-swa` or `flashmimic-g1-robust-ema`) prints a notice and exits with status `2` without writing any files.

## Exporting Locally Trained Checkpoints

Training with `flashmimic-train` writes sanitized portable actor packs (`actor_ema.pt` and, when SWA is enabled, `actor_swa.pt`) plus `config.json` directly into `--output-dir`. Export to static ONNX + `deploy.yaml` with:

```bash
flashmimic-export --checkpoint runs/g1_default/actor_ema.pt --output-dir bundles/g1_default
```
