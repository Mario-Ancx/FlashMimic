# Training & Evaluation Guide

FlashMimic trains whole-body humanoid motion tracking policies on **UniLab `TorchEnv` (Direct mode)** or the standalone MJWarp `TrainingEngine` (`unilab==1.7.0`, `unisim-core==2.11.1`, `mujoco>=4.1.0,<4.3`, `mujoco-warp>=4.1.0,<4.3`).

## Available Presets

| Config | Robot | Role & Clock Contract | Key Settings |
| :--- | :--- | :--- | :--- |
| `configs/g1_default.yaml` | Unitree G1 (29-DoF) | Default **FlashMimic** (`1×H200`, `90 min` wall-clock / `230,850` schedule horizon, EMA) | Multi-horizon Vector-C51 (`[0.985, 0.96, 0.96, 0.96]`), exact reflection equivariance, tight acceleration gate, physics-feasible DR, 3D excitation-weighted sampling (`hard_tail`) |
| `configs/g1_robust.yaml` | Unitree G1 (29-DoF) | **FlashMimic `+Strong-DR`** (`1×H200`, `90 min` wall-clock / `230,850` schedule horizon, EMA) | Same stack + stronger low-friction stratification, wrist-load DR, late control-delay ramp `[0.30, 0.70]` |
| `configs/g1_real.yaml` | Unitree G1 (29-DoF) | **FlashMimic-Real** (`1×H200`, `180 min` wall-clock / `461,700` schedule horizon, EMA) | Hardware-deployment DR (`hardware_dr` substep delay, contact compliance, actuator/sensor noise), `foot_condim: 4`, `vff: 0.032`, `min_log_temp: -6.35` (pairs the hardware-DR & decoder contract with the finalized training stack; published `40/40` hardware trials used the predecessor hardware-DR recipe) |
| `configs/g1_terrain.yaml` | Unitree G1 (29-DoF) | **FlashMimic-Terrain** template (default OFF, `90 min` wall-clock / `218,700` schedule horizon, EMA `4,737`) | Aligned to settled annealed terrain schedule (`mjwarp_nconmax: 96`, `height_hidden_dim: 256`, `SourceBalancedCriticalSampling`), default OFF (`terrain_enabled: false`) until an external terrain pack is passed via `--terrain-pack` (GRAIL box assets are hosted externally) |
| `configs/g1_l40s_45gb.yaml` | Unitree G1 (29-DoF) | Unmeasured **NVIDIA L40S 45 GB** workstation template (`230,850`-update horizon, `~4–4.5 h` expected; no paper Table 1 row) | `motion_table_storage: cpu_pinned` (~42.49 GiB host mmap + `>= 96 GiB` host RAM recommended / `ulimit -l unlimited`), `num_envs: 6144`, `replay_buffer_n: 384` (~33.53 GiB ring), `updates_per_env_step: 2` *(archived Table VIII L40S 4.62 h row came from an earlier 267,840-update recipe, not this preset)* |
| `configs/g1_rtx5090_32gb.yaml` | Unitree G1 (29-DoF) | Single-GPU **RTX 5090 32 GB** (`180 min` wall-clock / `226,800` settled schedule, EMA `4,912`, SWA `[172, 174, 176, 178]` min, `27.1 GiB` peak) | `motion_table_storage: cpu_pinned` (`>= 64 GiB` minimum host RAM), `num_envs: 3072`, `replay_buffer_n: 448` (~19.56 GiB ring), `updates_per_env_step: 1`; matches paper `3.00 h` row (`206,691.5` mean upd, `94.71%` EMA / `94.75%` SWA) |
| `configs/g1_rtx4090_24gb.yaml` | Unitree G1 (29-DoF) | Single-GPU **RTX 4090 24 GB** (`90 min` wall-clock / `74,250` settled schedule, EMA `1,608`, SWA `[82, 84, 86, 88]` min, `19.24 GiB` peak) | `motion_table_storage: cpu_pinned` (`>= 64 GiB` minimum host RAM), `num_envs: 3072`, `replay_buffer_n: 256` (~11.18 GiB ring), `updates_per_env_step: 1`; matches paper `1.50 h` row (`61,241` upd, `99.89%` Uni / `92.99%` Strict / `9.70 mm` L / `76.6 mm` Drift / `90.10%` LAFAN pass / `54.29%` LAFAN Strict / `42/58` flips / `1.35 ms` mean, `1.57 ms` p99 CPU). Settled extended fixed-update run (`267,840` upd, EMA `5,801`, `6.11 h`, `19.21 GiB` peak): `99.98%` Uni / `94.72%` Strict / `8.43 mm` L / `56.4 mm` Drift / `93.35%` LAFAN pass / `61.91%` LAFAN Strict / `48/58` flips / `1.14 ms` CPU. |
| `configs/g1_rtx4090_48gb.yaml` | Unitree G1 (29-DoF) | Unmeasured **RTX 4090 48 GB** workstation template (`230,850`-update horizon, `~4–4.5 h` expected, EMA) | `motion_table_storage: cpu_pinned` (`>= 96 GiB` host RAM recommended / `ulimit -l unlimited`), `num_envs: 6144`, `replay_buffer_n: 384`, `updates_per_env_step: 2` *(archived Table VIII 4090-48 4.32 h row came from an earlier 267,840-update recipe, not this preset)* |
| `configs/t800_default.yaml` | EngineAI T800 (25-DoF) | Multi-robot preset (`RobotSpec`, `1×H200`, `90 min` wall-clock / `261,000` horizon, EMA) | 25-DoF ABI, per-joint VFF (`kd/kp`), per-DoF target entropy (`final_sigma: 0.12`), T800 foot-clearance gates, symmetric `J12_TORSO_YAW` mirror guard |

> **Corpus Identity, Zero-to-One Artifacts, Host RAM & Reproducibility**: Flat G1 presets pin the bundled 350-clip physical-feasibility blacklist (`configs/data/g1_flat_blacklist.json`, `clip_blacklist_sha256: 9e600d8208ffa70b42b0bec4c39d0e224a7879dda5755db04ca730bfcdc874c6`) and `expected_active_clips: 129430` (`129,780 - 350` active clips), while `configs/t800_default.yaml` pins the bundled 478-clip T800 blacklist (`configs/data/t800_blacklist.json`, `clip_blacklist_sha256: 50fbe11ecb59deca0f4c2cf5722dadbd45fc64f5f96531c092c790998c52c87f`). Build a deterministic `4,096`-prototype `core_index.json` for any G1 or T800 corpus via `flashmimic-prepare-data core-index` (passing `--core-index` and `--source-core-sha256` fail-closed), generate synthetic terrain packs via `flashmimic-prepare-data terrain-demo`, or pass `--allow-uniform-fallback` / `--expected-active-clips 0` for custom corpora. Pretrained checkpoints are not included in this initial release and will be published separately later. For fixed-update runs on timed presets, pass `--progress-clock updates --max-iterations <N>` (and supply explicit `flashmimic.swa_update_steps` if comparing SWA) and keep timed-budget and fixed-update rows strictly separate. Host RAM guidance for `cpu_pinned` UVA presets: **`>= 64 GiB` minimum** for 24–32 GB single-GPU presets (`RTX 4090 24 GB`, `RTX 5090 32 GB`) and **`>= 96 GiB` recommended** for 45–48 GB 6,144-env workstation templates (`L40S`, `RTX 4090 48 GB`), with `ulimit -l unlimited`.

## 0-GPU Validation & Preflight

All presets fail closed when `source_core_index` is unset unless `--core-index` (verified against `source_core_sha256`) or explicit `--allow-uniform-fallback` is supplied:

```bash
# Validate full merged runnable config, RobotSpec, curriculum schedule & core-index SHA-256
flashmimic-train \
  --config configs/g1_default.yaml \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --output-dir runs/g1_default \
  --validate-only

# Standalone 0-GPU contract check via the bundled Agent Skill
python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml \
  --base-config configs/base.yaml \
  --allow-uniform-fallback \
  --require-runnable
```

## Launching Training

```bash
# Default: UniLab TorchEnv Direct backend
flashmimic-train \
  --config configs/g1_default.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --progress-clock wall_clock \
  --seed 42 \
  --output-dir runs/g1_default

# Optional: cap update count or switch to standalone native MJWarp TrainingEngine
flashmimic-train \
  --config configs/g1_robust.yaml \
  --backend native \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --allow-uniform-fallback \
  --progress-clock updates \
  --max-updates 1000 \
  --output-dir runs/g1_robust_smoke
```

Key runtime CLI flags:
- `--backend {direct,native}` — Choose UniLab `TorchEnv` Direct (default) or native `TrainingEngine`.
- `--motion-store-dir <path>` / `--mmap-sidecar <path>` — Bind a contiguous `mmap` sidecar prepared by `flashmimic-prepare-data mmap`.
- `--progress-clock {wall_clock,updates}` — Declare a single authoritative clock for curriculum progression.
- `--core-index <path>` / `--source-core-sha256 <hex>` / `--expected-eligible-sha256 <hex>` / `--allow-uniform-fallback` — Bind a SHA-256-verified prototype core index (with corpus order proof) or explicitly opt into failure-bin + inverse-sqrt coverage sampling.
- `--clip-blacklist <path>` / `--expected-active-clips <int>` — Bind an external clip blacklist (verified against `clip_blacklist_sha256`) and/or override `expected_active_clips` (`0` disables the count check on custom corpora).
- `--terrain-pack <path>` — Supply an external analytical 12-box terrain `.npz` pack (`AnalyticalTerrainTable.load`) for `FlatTerrainMixedSampling` flat+terrain co-training (`SourceBalancedCriticalSampling` hydrated automatically for the terrain stream).
- `--max-updates <int>` / `--max-env-steps <int>` — Bound the timed training window for short probes or smoke runs.

## Programmatic Runner Entry Point

```python
from flashmimic.config import load_config
from flashmimic.engine.runner import AssetSpec, run_training

cfg = load_config("configs/g1_default.yaml", core_index="/path/to/core_index.json")
assets = AssetSpec(
    backend="direct",
    motion_store_dir="/path/to/motion_store",
    motion_manifest_path="/path/to/motion_store/manifest.json",
)
# result = run_training(cfg, assets=assets, output_dir="runs/g1_default")
```

## Evaluation Protocols & Audit

`flashmimic-eval` evaluates portable actor packs (`actor_ema.pt` / `actor_swa.pt`) or full learner checkpoints (Unitree G1 or EngineAI T800) using native CPU MuJoCo (`--device cpu`) or batched GPU MJWarp (`--device cuda:0`, default `--device auto`), measures actual compiled MuJoCo actuator PD/torque/armature/scale alignment against the canonical training contract, and writes `summary.json`, single-policy `eval_summary.json`, `per_clip.csv`, and `clips.npz`:

```bash
# Automatic device selection (cuda:0 on GPU hosts, native CPU MuJoCo on CPU-only hosts)
flashmimic-eval \
  --checkpoint runs/g1_default/actor_ema.pt \
  --manifest /path/to/eval_manifest.json \
  --protocol supermimic \
  --output-dir evals/g1_default

# Verify evaluation summary conservation, PD alignment, and single-weight-type integrity
python3 .agents/skills/flashmimic/scripts/check_eval.py evals/g1_default/eval_summary.json --require-pd-aligned
```

> **CPU vs GPU note**: Native CPU MuJoCo evaluation (`--device cpu`) executes exact deterministic single-clip rollouts on macOS/Linux without a GPU (supply `--mesh-dir` or `--xml-path` when external robot meshes are stored outside UniLab's asset hub); full 129k BONES-SEED sweeps require `--device cuda:0` with `mujoco-warp>=4.1.0`.

- **SuperMimic (`Uni`)**: Unified tracking success threshold, pelvis-local `MPJPE-L`, `PCK@50`, and mean pelvis `Drift`.
- **Strict (`Nat`)**: Adaptive height/orientation/foot thresholds matching the onboard deployment safety contract.
