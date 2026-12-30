# FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL

[![Project Page](https://img.shields.io/badge/Project_Page-flashmimic.github.io-0ea5e9.svg)](https://flashmimic.github.io)
[![arXiv](https://img.shields.io/badge/arXiv-2612.45543-b31b1b.svg)](https://arxiv.org/abs/2612.45543)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-G1_H200_1.5h_EMA-ffd21e.svg)](https://huggingface.co/caozx1110/FlashMimic)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-green.svg)](pyproject.toml)
[![UniLab](https://img.shields.io/badge/UniLab-1.7.0_TorchEnv_Direct-blueviolet.svg)](pyproject.toml)
[![Robots](https://img.shields.io/badge/Robots-G1_29DoF_%7C_T800_25DoF-orange.svg)](configs/)

**Official Project Page**: [https://flashmimic.github.io](https://flashmimic.github.io) &middot; **Paper**: [arXiv:2612.45543](https://arxiv.org/abs/2612.45543)

**Authors**: Zhanxiang Cao<sup>1,2,\*</sup>, Simiao Wang<sup>3,\*</sup>, Mingrui Yu<sup>4,\*</sup>, Jiaxi Huang<sup>5</sup>, Liangyu Qin<sup>6</sup>, Xiaofan Li<sup>7</sup>, Tianyue Zhan<sup>1,2</sup>, Haoyang Li<sup>1,2</sup>, Liyun Yan<sup>1,2</sup>, Yang Zhang<sup>1</sup>, Keqi Zhu<sup>5,2</sup>, Yizhi Chen<sup>8,2</sup>, Shengcheng Fu<sup>8,2</sup>, Chuxuan Huang<sup>9,2</sup>, Jiangwei Zhong<sup>10</sup>, Qiao Sun<sup>10</sup>, Chen Zhang<sup>10</sup>, Hanqing Cui<sup>11,&dagger;</sup>, Yufei Jia<sup>12,&dagger;</sup>, Yue Gao<sup>1,2,&dagger;,&ddagger;</sup>

<sup>1</sup>Shanghai Jiao Tong University &middot; <sup>2</sup>Shanghai Innovation Institute &middot; <sup>3</sup>Institute for AI Industry Research (AIR), Tsinghua University &middot; <sup>4</sup>University of California, Berkeley &middot; <sup>5</sup>Zhejiang University &middot; <sup>6</sup>Beihang University &middot; <sup>7</sup>Northeastern University &middot; <sup>8</sup>Tongji University &middot; <sup>9</sup>Fudan University &middot; <sup>10</sup>Lenovo Research &middot; <sup>11</sup>Motphys &middot; <sup>12</sup>Tsinghua University  
<sup>\*</sup>Core contributors &middot; <sup>&dagger;</sup>Project advising &middot; <sup>&ddagger;</sup>Corresponding author

**FlashMimic** is a single-GPU, off-policy model-free reinforcement learning (MFRL) framework for whole-body humanoid motion tracking, packaged as a unified single-package release for **UniLab `TorchEnv` (Direct mode)** (`unilab==1.7.0`, `unisim-core==2.11.1`, `mujoco>=4.1.0,<4.3`, `mujoco-warp>=4.1.0,<4.3`). Trained directly inside rigid-body physics for **1.50 hours on a single H200 GPU**, **FlashMimic (EMA, 3-seed mean)** tracks **129,430** whole-body clips at **99.97% fall-free survival**, **95.12% strict completion**, **8.34 mm local error**, and **56.0 mm global root drift** (**&minus;58.9%** lower root drift than equal-budget **PartyMimic** at `136.3 mm`). The same framework scales unsharded to consumer GPUs (`RTX 5090`, `RTX 4090 24 GB`), extends to elevation-aware terrain (`FlashMimic-Terrain`) and a second humanoid morphology (`EngineAI T800`), and deploys onto a physical Unitree G1 (`FlashMimic-Real`) without real-world fine-tuning.

---

## Four-in-One Package Overview

| Family | Primary Config / Entry Point | Role & Paper Result Summary |
| :--- | :--- | :--- |
| **`FlashMimic`** | [`configs/g1_default.yaml`](configs/g1_default.yaml) *(plus `g1_robust.yaml` for `+Strong-DR`, `g1_rtx5090_32gb.yaml`, `g1_rtx4090_{24,48}gb.yaml`, `g1_l40s_45gb.yaml`)* | Unitree G1 (29-DoF) flat-ground tracking on `1× H200` (`1.50 h`: `99.97%` fall-free / `95.12%` strict / `8.34 mm` L / `56.0 mm` drift) and single-GPU consumer/workstation presets via host-pinned UVA motion tables |
| **`FlashMimic-Real`** | [`configs/g1_real.yaml`](configs/g1_real.yaml), [`deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml`](deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml), & [`docs/DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) | Unitree G1 (29-DoF) hardware-deployment training DR preset + onboard 50 Hz deployment pipeline (`40 / 40` archived hardware trials with `0` falls, `2.65 ms` mean onboard CPU latency, `4.10°` joint RMSE / `1.18°` IMU tilt RMSE used the predecessor hardware-DR recipe; `configs/g1_real.yaml` pairs the same hardware-DR and decoder contract with the finalized training stack, validated in Sim2Sim and pending hardware update), ONNX export, offline & interactive Viser CPU Sim2Sim, and preflight checks |
| **`FlashMimic-Terrain`** | [`configs/g1_terrain.yaml`](configs/g1_terrain.yaml) | Optional 12-box analytical terrain template aligned to the settled annealed schedule (`218,700` updates, `mjwarp_nconmax=96`, `11×11` height scan, privileged Critic geometry, piecewise annealing; default OFF until an external terrain pack is supplied via `--terrain-pack`; GRAIL terrain box assets are hosted externally outside this code repo; `97.5%` GRAIL-20 / `95.8%` unseen assets / `94.79%` flat strict) |
| **`EngineAI T800`** | [`configs/t800_default.yaml`](configs/t800_default.yaml) | Declarative `RobotSpec` 25-DoF cross-morphology preset with per-joint VFF and row-wise asymmetric limit mirror guard (`99.68%` fall-free / `91.38%` strict / `11.34 mm` L / `3.43°` body orientation error) |

---

## Core Capabilities

- **Single-GPU Off-Policy MFRL (`1.50 h` on `1× H200`)**: Pairs a batch-independent `SimBaV2 ResRMS-1024×3` residual policy (with exact left-right reflection equivariance on Unitree G1) and multi-horizon 4-channel `Vector-C51` distributional critic (`channel_gammas: [0.985, 0.96, 0.96, 0.96]`, `channel_reward_scales: [0.48, 1.0, 1.0, 1.0]`) with contention-amortized `UTD=2` execution, powered-cosine actor/critic LR (`lr_scale: 1.25`, `lr_cosine_power: 1.25`) and standard cosine temperature LR schedules, `1.0 s` 10-frame multi-scale lookahead `[1,2,3,5,8,12,18,26,37,50]`, dual end-effector local refinement, tight acceleration smoothness gate, physics-feasible DR, 3D excitation-weighted prototype hard-tail sampling, prioritized replay (`alpha: 0.25 -> 0.60`), and fail-closed replay non-finite detection.
- **Consumer & Workstation Single-GPU Scaling (`24–48 GB` VRAM)**: Host-pinned UVA motion tables (`motion_table_storage: cpu_pinned` in `src/flashmimic/tasks/pinned_motion_table.py`) trim motion-store VRAM from `42.49` to `0.082 GiB`, running the full `129,430`-clip corpus unsharded on **RTX 5090 (32 GB)**, **RTX 4090 (24 GB / 48 GB)**, and **NVIDIA L40S (45 GiB)**.
- **UniLab `TorchEnv` Direct (`0.365%` Overhead)**: `src/flashmimic/engine/unilab_direct.py` subclasses `unilab.base.torch_env.TorchEnv` backed by `unisim` `MjwarpBackend`, capturing the full policy step into static-shape CUDA graphs with idempotent `unilab.tasks` registration (`FlashMimicDirectG1Tracking`, `FlashMimicDirectT800Tracking`).
- **Field-Validated Deployment Parity, Interactive Viewer & Safety Floor**: Static ONNX export (`--fold-post-norm` opt-in), shared-core zero-trust CPU MuJoCo Sim2Sim verifier (`deploy/sim2sim_mujoco.py`, `1.32 ms` H200 export latency, `< 2×10⁻⁶` export parity) and optional interactive Viser browser viewer (`deploy/sim2sim_viser.py`, `uv sync --extra viewer`), 50 Hz telemetry/FFT analyzer, offline `--verify-deploy-yaml` check with warn-not-block Mode 5 summaries, and real-G1-validated C++17 `unitree_rl_lab` FSM adapter (`0.5 s` closed-loop pre-roll, `1.5 s` FixStand settle, ORT `ORT_ENABLE_ALL` + CPU pinning, parallel 2-DoF roll damping compensation, prominent startup safety banner, flip/get-up orientation-guard toggle, and Passive zero-gain fault frames).

---

## Benchmark Summary

> **Pretrained Checkpoints**: A verified **Unitree G1 H200 `1.50 h` EMA Simulation / Sim2Sim checkpoint** (`configs/g1_default.yaml`, `seed=42`, containing `actor_ema.pt`, exported static `policy.onnx`, and `params/deploy.yaml`) is now available on Hugging Face at [`caozx1110/FlashMimic`](https://huggingface.co/caozx1110/FlashMimic), ready for `flashmimic-sim2sim` and the interactive Viser viewer (`deploy/sim2sim_viser.py`). *(Safety note: this is a simulation checkpoint only — for physical Unitree G1 deployment, train with [`configs/g1_real.yaml`](configs/g1_real.yaml) and follow [`docs/DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) with an overhead safety hoist.)* No weights are committed inside this git repository; see [`docs/DATA_PREPARATION.md`](docs/DATA_PREPARATION.md) for the complete from-scratch pipeline and corpus provenance details.

### 1. Unitree G1 29-DoF Main Comparison (`129,430` Clips & `LAFAN1-862`, Deterministic)

*Matched budget: `1 × H200`, `1.50 h`. Bold highlights the flagship `FlashMimic` row. Across all tables, `L (mm)` is `body_local_m × 1000` (pelvis-local mean body keypoint error, distinct from `gmt_metrics_macro.mpjpe_l_mm`); single-seed runs use training seed `42` and deterministic evaluation seed `7`.*

| Method | Compute (`HW · Wall`) | `n` | LAFAN Pass / Strict (`/862`) | LAFAN `L` (mm) / `Drift` (mm) / `Jerk` | Uni (%) | Strict (%) | `L` (mm) | `Drift` (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *SONIC* | `128 × L40 · 168 h` | 1 | `790.0` / `576.0` | `31.51` / `410.7` / `156.7` | `99.83` | `96.23` | `27.33` | `106.9` |
| *MimicNow (Official)* | `RTX 5090 · 0.25 h` | 1 | `827.0` / `411.0` | `28.00` / `271.6` / `164.9` | `99.98` | `93.49` | `20.82` | `76.7` |
| *MimicNow (Clean)* | `RTX 5090 · 0.25 h` | 3 | `810.0` / `390.7` | `29.61` / `295.0` / `166.1` | `99.98` | `91.99` | `21.52` | `81.0` |
| *SuperMimic-Speedrun* | `H200 · 1.00 h` | 2 | `711.5` / `327.0` | `32.72` / `245.1` / `189.8` | `99.62` | `89.06` | `21.38` | `81.1` |
| *Uni-SuperMimic (native gains)* | `H200 · 1.00 h` | 2 | `734.0` / `316.5` | `29.70` / `413.5` / `171.1` | `99.76` | `87.28` | `16.82` | `102.0` |
| *Same-MDP PPO (10 h)* | `H200 · 10.00 h` | 1 | `710.0` / `164.0` | `39.70` / `403.5` / `421.1` | `99.12` | `58.59` | `24.40` | `141.0` |
| *Same-MDP PPO (1.5 h)* | `H200 · 1.50 h` | 1 | `624.0` / `24.0` | `51.44` / `689.7` / `399.2` | `95.78` | `35.11` | `33.32` | `343.6` |
| *SuperMimic (Official, Proprio)\** | `H200 · 1.50 h` | 2 | `786.0` / `303.5` | `42.31` / `430.3` / `159.2` | `99.92` | `88.12` | `23.54` | `102.3` |
| *SuperMimic (Official, Priv.)\** | `H200 · 1.50 h` | 2 | `784.5` / `347.0` | `38.61` / `415.1` / `152.9` | `99.93` | `90.95` | `19.94` | `96.6` |
| *Uni-SuperMimic Full-DR* | `H200 · 1.50 h` | 3 | `750.3` / `311.7` | `30.28` / `441.8` / `171.6` | `99.77` | `86.58` | `17.99` | `110.9` |
| *PartyMimic* | `H200 · 1.50 h` | 3 | `815.3` / `487.3` | `17.14` / `435.4` / `182.6` | `99.98` | `95.00` | `9.91` | `136.3` |
| `FlashMimic +Strong-DR` | `H200 · 1.50 h` | 2 | `800.5` / `524.0` | `15.39` / `225.5` / `176.5` | `99.98` | `94.65` | `8.65` | `59.9` |
| **`FlashMimic` (EMA)** | **`H200 · 1.50 h`** | **3** | **`795.7` / `538.3`** | **`14.80` / `213.4` / `180.8`** | **`99.97`** | **`95.12`** | **`8.34`** | **`56.0`** |
| `FlashMimic · 15 min` | `H200 · 0.25 h` | 2 | `774.0` / `433.0` | `19.42` / `329.5` / `195.9` | `99.88` | `91.99` | `10.13` | `85.6` |
| `FlashMimic · 3 h` | `H200 · 3.00 h` | 2 | `811.0` / `536.0` | `14.56` / `211.3` / `181.1` | `99.99` | `95.08` | `8.22` | `55.6` |

- **Generalization highlights**: `52` held-out actors (`3`-seed EMA): `99.94%` fall-free / `94.13%` strict / `8.66 mm` L / `61.5 mm` drift; training-excluded `LAFAN1-862`: `62.45%` strict (`538.3 / 862`); unseen `MotionDecode-228`: lowest mean root drift among compared methods (`250.3 mm` EMA).
- **Dynamic acrobatics (`42` flips)**: `41.5 / 42` within `30 min`, `41.0 / 42` at `1.50 h` (3-seed mean), `42.0 / 42` across `+Strong-DR`, `3.00 h`, and unseen-actor policies; removing prototype hard-tail sampling collapses completion to `0.0 / 42`.
- **Disturbance stress (`LAFAN1-862` strict)**: Under a `0.5 m/s` lateral push (`C1a`), `FlashMimic` EMA sustains `545.0 / 862` (`557.3` nominal); under `60 ms` action delay (`C6`) and combined disturbances (`C7`), `FlashMimic +Strong-DR` reaches `519.0` (EMA) and `305.5` (EMA) / `309.5` (SWA), compared with SONIC (`381.0` and `240.0`).
- **Controlled same-engine dynamics comparison (`1× H200`, `20/20` runs, `n=2`)**: Relative to flat `0-DR` (`1.00×` 8-step world-model MSE), our learned world-model BPTT baseline reaches `2.73×` MSE on 121-D terrain, `3.77×` MSE on held-out ground contacts (`12.5%` vs `70.8%` pass), and `5.59×` MSE under unobservable strong-DR with latency (`7.8%` vs `53.1%` strict). World models retain higher survival on supine floor recovery.

### 2. Single-GPU Consumer & Workstation Scaling (`129,430`-Clip Library via Host-Pinned UVA)

| Run / Weight | Train Time | `n` | Peak VRAM | Uni (%) | Strict (%) | `L` (mm) | `Drift` (mm) | LAFAN Strict (%) | LAFAN `L` / `Drift` (mm) | CPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H200 · EMA`** | `1.50 h` | 3 | GPU-resident | `99.97` | `95.12` | `8.34` | `56.0` | `62.45` | `14.80` / `213.4` | `1.32` |
| **`L40S · 45 GB EMA`** | `4.87 h` | 1 | `40.19 GiB` | `99.988` | `95.064` | `8.36` | `56.2` | `64.97` | `14.66` / `203.5` | `1.32` |
| **`RTX 5090 · EMA`** | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.71` | `8.53` | `59.1` | `62.10` | `15.41` / `231.6` | `1.58 / 1.92` |
| `RTX 5090 · SWA` | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.75` | `8.58` | `59.0` | `61.72` | `15.46` / `232.5` | `1.38 / 1.28` |
| **`RTX 4090 · 24 GB EMA`** | `1.50 h` | 1 | `19.24 GiB` | `99.89` | `92.99` | `9.70` | `76.6` | `54.29` | `17.55` / `278.7` | `1.35` |

*Notes*: `L40S · 45 GB EMA` was trained directly with `configs/g1_l40s_45gb.yaml` (training `seed=42`, eval `seed=7`, `230,850` updates in `4.87 h`, `40.19 GiB` peak VRAM, `99.988%` Uni / `95.064%` Strict / `8.36 mm` L / `56.2 mm` Drift / `64.97%` LAFAN1 Strict / `1.32 ms` CPU latency). `RTX 4090 · 24 GB EMA` completed `61,241` updates in `1.50 h` (`19.24 GiB` peak VRAM, `99.89%` Uni / `92.99%` Strict / `9.70 mm` L / `76.6 mm` Drift / `90.10%` LAFAN1 pass / `54.29%` LAFAN1 Strict / `42/58` flips / `1.35 ms` mean, `1.57 ms` p99 CPU latency, export parity `1.49×10⁻⁶`). In a separate settled extended fixed-update run on RTX 4090 24 GB (`267,840` updates, EMA half-life `5,801`, `6.11 h`, `19.21 GiB` peak VRAM), full evaluation reached `99.98%` Uni / `94.72%` Strict / `8.43 mm` L / `56.4 mm` Drift / `93.35%` LAFAN1 pass / `61.91%` LAFAN1 Strict / `48/58` flips / `1.14 ms` CPU latency. Static CPU export parity is `< 2×10⁻⁶` on H200 and RTX 5090 SWA (`1.33 ms`). In the checked-in presets, `configs/g1_default.yaml` (`90 min`, `230,850` schedule), `configs/g1_rtx5090_32gb.yaml` (`180 min`, `226,800` settled schedule, EMA `4,912`, SWA `[172, 174, 176, 178]` min), and `configs/g1_rtx4090_24gb.yaml` (`90 min`, `74,250` settled schedule, EMA `1,608`, SWA `[82, 84, 86, 88]` min) default to `progress_clock: wall_clock` matching their settled timed recipes (keep timed-budget and fixed-update rows strictly separate). `configs/g1_rtx4090_48gb.yaml` remains an unmeasured 48 GB workstation template (`230,850`-update horizon; archived paper Table VIII rows `L40S 4.62 h` and `4090-48 4.32 h` came from an earlier `267,840`-update recipe).

### Fast 10-Minute Presets (`1× H200` & `1× RTX 4090 24 GB`, Strictly Opt-In)

For rapid iteration on the full `129,430`-clip Unitree G1 library, three opt-in fast presets combine compact deduplicated FP16 replay, single-batch BatchNorm critic updates, Hadamard block-diagonal `paired_1x` equivariant actor layers, wall-clock-indexed schedules, and a two-stage pure-physics aerial-inversion curriculum (all features remain off by default in existing presets):

| Preset | Hardware · Wall | `n` | Peak VRAM | Uni (%) | Strict (%) | `L` (mm) | `Drift` (mm) | LAFAN Strict (%) | Flips (`/58`) | CPU Sim2Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`configs/g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) | `1× H200 · 10 min` | 3 | `110.4 GiB` | `99.95` | `92.84` | `9.84` | `78.4` | `56.46` | `49.7` | `8/8` (`< 2×10⁻⁶`) |
| [`configs/g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml) | `1× RTX 4090 24 GB · 15 min` | 1 | `18.6 GiB` | `99.86` | `90.03` | `10.96` | `92.4` | `48.38` | `50` | `8/8` (`1.4×10⁻⁶`) |
| [`configs/g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml) | `1× RTX 4090 24 GB · 10 min` | 2 | `18.7 GiB` | `99.77` | `88.50` | `11.88` | `105.4` | `45.54` | `46.0` *(up to `50`)* | `8/8` (`1.3×10⁻⁶`) |

```bash
# 10-minute single-RTX-4090 (24 GB) training
uv run flashmimic-train --config configs/g1_rtx4090_10m.yaml --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" --core-index "$FLASHMIMIC_CORE_INDEX" --clip-blacklist configs/data/g1_flat_blacklist.json --output-dir runs/g1_rtx4090_10m

# 15-minute single-RTX-4090 (24 GB) Pareto preset
uv run flashmimic-train --config configs/g1_rtx4090_15m.yaml --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" --core-index "$FLASHMIMIC_CORE_INDEX" --clip-blacklist configs/data/g1_flat_blacklist.json --output-dir runs/g1_rtx4090_15m

# 10-minute single-H200 training
uv run flashmimic-train --config configs/g1_h200_10m.yaml --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" --core-index "$FLASHMIMIC_CORE_INDEX" --clip-blacklist configs/data/g1_flat_blacklist.json --output-dir runs/g1_h200_10m
```

### 3. Extensions & Physical Unitree G1 Deployment

- **`FlashMimic-Terrain` (121-D `11×11` elevation scan + terrain annealing, `n=2`)**: `19.50±0.50 / 20` GRAIL-20 (`97.5%`), `11.50±0.50 / 12` unseen terrain assets (`95.8%`), `10.00 / 10` platforms, and `8.00 / 8` flat clips (`37.50±0.50 / 38` total; zeroed scan `21.00±2.00 / 38`), retaining `99.94%` flat fall-free / `94.79%` flat strict (`−0.33 pp` flat tax vs `95.12%`, `10.01 mm` L, `61.7 mm` drift). Unannealed training (`n=2`) reaches `19.50±0.50 / 20` GRAIL-20, `12.00 / 12` unseen assets, `10.00 / 10` platforms, `7.50±0.50 / 8` flat (`37.00 / 38`; zeroed scan `18.00 / 38`), `99.93%` / `93.87%` flat strict (`−1.25 pp`). *(GRAIL terrain box assets are hosted externally outside this code repository; pass `--terrain-pack <path.npz>` to enable terrain training from the CLI.)*
- **`EngineAI T800` (25-DoF, `1× H200`, `1.50 h`, `n=2`, `129,778` retargeted clips)**: `99.68%` fall-free / `91.38%` strict / `11.34 mm` local error / `87.9 mm` drift / `3.43°` body orientation error (`779.0` LAFAN1 pass / `444.5` LAFAN1 strict; `15.61 mm` local error on the shared 509-clip subset vs `9.84 mm` for G1).
- **`FlashMimic-Real` (Unitree G1 29-DoF onboard deployment, pure onboard proprioception)**: The published `40 / 40` hardware trials (`0` falls across `10` motions, `490 s`, `24,500` closed-loop frames, `2.65 ms` mean onboard CPU latency at `50 Hz`, `p50 2.61` · `p99 3.29 ms`, `4.10°` 29-DoF joint RMSE SWA / `4.33°` EMA, and `1.18°` onboard IMU tilt RMSE, 40-trial mean `1.20°`) used the predecessor hardware-DR recipe; [`configs/g1_real.yaml`](configs/g1_real.yaml) pairs the same hardware-DR and decoder contract with the finalized training stack (validated in Sim2Sim, pending hardware update).

---

## Quickstart (4 Commands)

```bash
# 1. Install (official PyPI UniLab 1.7.0 + MJWarp >= 4.1.0, no external forks)
git clone https://github.com/caozx1110/FlashMimic.git && cd FlashMimic
uv sync --extra mjwarp

# 2. Prepare 50 Hz motion data (custom trajectories or full upstream BONES-SEED)
uv run flashmimic-prepare-data from-joints --robot g1 --input /path/to/trajectories --output data/my_g1

# 3. Train on a single GPU (small <=5,000-clip stores load .npz directly; omitting --core-index falls back to Sampling)
uv run flashmimic-train --config configs/g1_default.yaml --motion-manifest data/my_g1/manifest.json --output-dir runs/my_g1

# 4. Evaluate or export static ONNX + CPU MuJoCo Sim2Sim
uv run flashmimic-eval --checkpoint runs/my_g1/actor_ema.pt --manifest data/my_g1/manifest.json --output-dir evals/my_g1
uv run flashmimic-export --checkpoint runs/my_g1/actor_ema.pt --output-dir bundles/my_g1
```

> **Large Corpora & Optional Prototype Warmup**: For full `129k`-clip corpora (BONES-SEED / T800), build a contiguous mmap sidecar (`--mmap data/g1_mmap`) and optional 4,096-prototype `core_index.json` via `flashmimic-prepare-data core-index`, then pass `--mmap-sidecar`, `--core-index`, and `--clip-blacklist configs/data/g1_flat_blacklist.json` to `flashmimic-train`. See [`docs/DATA_PREPARATION.md`](docs/DATA_PREPARATION.md) for the complete zero-to-one BONES-SEED, LAFAN1, T800 EMR, and GRAIL/demo terrain pipelines.

### From-Scratch Data Pipeline Summary

| Pipeline | Command | Output |
| :--- | :--- | :--- |
| **G1 BONES-SEED** | `uv run flashmimic-prepare-data build --csv-root <bones/g1/csv> --output data/g1_store --mmap data/g1_mmap` | 50 Hz G1 `.npz` store + `mmap` (40-keyword filter, canonical stem order, official 50 Hz grid, 5 `>pi` jump drops; pair with `configs/data/g1_flat_blacklist.json`) |
| **Custom G1 / T800** | `uv run flashmimic-prepare-data from-joints --robot g1\|t800 --input <dir> --output data/custom` | Schema-valid 50 Hz `.npz` store via bundled mesh-free MuJoCo FK (add `--mmap` for >5,000 clips) |
| **4,096 Prototypes** | `uv run flashmimic-prepare-data core-index --manifest data/g1_store/manifest.json --mmap data/g1_mmap --blacklist configs/data/g1_flat_blacklist.json --output data/core_index.json` | Deterministic prototype `core_index.json` for `PrototypeCriticalSampling` |
| **LAFAN1 Eval & Pack** | `uv run flashmimic-prepare-data lafan1 --input-dir <lafan1/g1_csvs> --mode both --strict-canonical --mmap --output data/lafan1_g1` | 50 Hz `full-40` (441,120 frames) & `windows-862` (862 × 500 frames) for `flashmimic-eval` & `deploy/export_motion_pack.py` |
| **EngineAI T800 EMR** | `uv run flashmimic-prepare-data retarget-t800 --manifest data/bones_paired_for_t800/manifest.json --config configs/retarget/smplx_to_t800_emr.json --mmap --output data/t800_store` | 50 Hz T800 25-DoF store via unmodified upstream `Beat-in-our-hearts/EMR` (`>=0.2.7`) + `merge-t800-shards` + `configs/data/t800_blacklist.json` |
| **Synthetic Terrain** | `uv run flashmimic-prepare-data terrain-demo --output data/demo_terrain.npz --num-scenes 16` | Verified `<=12-box` `TerrainPack` `.npz` (`configs/g1_terrain.yaml --terrain-pack data/demo_terrain.npz` auto-enables terrain training) |

### Available Presets

All G1 derivative presets inherit from [`configs/g1_default.yaml`](configs/g1_default.yaml) via `base_config: g1_default.yaml`:
- [`configs/g1_default.yaml`](configs/g1_default.yaml) — Default **Unitree G1 (29-DoF)** (`1× H200`, `90 min` / `230,850` schedule, EMA)
- [`configs/g1_robust.yaml`](configs/g1_robust.yaml) — **`+Strong-DR`** (`1× H200`, `90 min` / `230,850`, EMA)
- [`configs/g1_real.yaml`](configs/g1_real.yaml) — **`FlashMimic-Real`** hardware-deployment DR preset (`1× H200`, `180 min` / `461,700`, EMA)
- [`configs/g1_terrain.yaml`](configs/g1_terrain.yaml) — **`FlashMimic-Terrain`** (`90 min` / `218,700`, `mjwarp_nconmax=96`; defaults OFF, auto-activates when `--terrain-pack <path.npz>` is passed)
- [`configs/g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml) & [`configs/g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml) — Single-GPU consumer presets (`cpu_pinned` UVA, `>= 64 GiB` host RAM)
- [`configs/g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml), [`configs/g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml), & [`configs/g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) — Opt-in fast 10-minute / 15-minute presets (`compact_replay`, `critic_single_batch_bn`, `paired_1x` Hadamard equivariant actor, `wall_clock_schedules`)
- [`configs/g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) & [`configs/g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) — Workstation presets (`cpu_pinned` UVA, `>= 96 GiB` host RAM, `230,850` updates; L40S verified at `4.87 h` / `40.19 GiB` / `95.064%` Strict)
- [`configs/t800_default.yaml`](configs/t800_default.yaml) — **EngineAI T800 (25-DoF)** default recipe (`1× H200`, `90 min` / `261,000`, EMA)

0-GPU config validation examples:

```bash
uv run flashmimic-train --config configs/g1_default.yaml --output-dir runs/g1_default --validate-only
uv run flashmimic-train --config configs/g1_terrain.yaml --terrain-pack data/demo_terrain.npz --output-dir runs/g1_terrain --validate-only
uv run flashmimic-train --config configs/t800_default.yaml --output-dir runs/t800_default --validate-only
```

### `FlashMimic-Real`: Export ONNX, CPU Sim2Sim & Interactive Viser Viewer

```bash
uv run flashmimic-export --checkpoint runs/g1_default/actor_ema.pt --output-dir bundles/g1_default
uv run python deploy/export_motion_pack.py \
  --source-manifest data/lafan1_g1/windows862/manifest.json \
  --run-config runs/g1_default/config.json \
  --output-dir bundles/g1_default/motions
uv run flashmimic-sim2sim \
  --policy-dir bundles/g1_default \
  --motion-dir bundles/g1_default/motions \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --output-dir bundles/g1_default/sim2sim_report

# Optional pure-CPU interactive Viser browser viewer (reuses deploy/sim2sim_core.py)
uv sync --extra viewer
uv run python deploy/sim2sim_viser.py \
  --onnx bundles/g1_default/exported/policy.onnx \
  --deploy-yaml bundles/g1_default/params/deploy.yaml \
  --motion bundles/g1_default/motions/manifest.json \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --host 127.0.0.1 --port 8080

# Offline deploy.yaml safety check & C++17 unit tests
uv run python deploy/flashmimic_contract.py --verify-deploy-yaml bundles/g1_default/params/deploy.yaml
make cpp-test
```

See [docs/DEPLOYMENT_G1.md](docs/DEPLOYMENT_G1.md) and [deploy/unitree_rl_lab/INTEGRATION.md](deploy/unitree_rl_lab/INTEGRATION.md) for C++17 deployment and preflight details.

### Advanced Verification & Agent Skill (`.agents/skills/flashmimic/`)

For 0-GPU MJCF contact audits, mirror-symmetry checks, and optional paper-evaluation integrity checks, see [`.agents/skills/flashmimic/SKILL.md`](.agents/skills/flashmimic/SKILL.md):

```bash
python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml --require-runnable
python3 .agents/skills/flashmimic/scripts/check_contract.py mjcf src/flashmimic/assets/g1/scene_flashmimic.xml \
  --foot-bodies left_ankle_roll_link,right_ankle_roll_link \
  --support-bodies pelvis,left_ankle_roll_link,torso_link
python3 .agents/skills/flashmimic/scripts/check_eval.py /path/to/eval_summary.json --require-pd-aligned
```

---

## Repository Structure

```text
FlashMimic/
├── .agents/skills/flashmimic/  # Open-source Agent Skill & 0-GPU contract/eval verifiers
├── configs/                    # base.yaml + G1 (default/robust/real/terrain/24G/32G/45G/48G) + T800 presets
├── deploy/                     # ONNX export, shared-core CPU Sim2Sim + Viser viewer, C++17 unitree_rl_lab adapter
├── docs/                       # Installation, data preparation, training/eval, and G1 deployment guides
├── src/
│   └── flashmimic/
│       ├── algorithms/         # FlashSAC, SimBaV2 ResRMS (+height gate), Vector-C51, SIR-PER, mirror, FastLearner
│       ├── assets/             # Unitree G1 29-DoF & EngineAI T800 25-DoF MJCF templates (meshes external)
│       ├── cli/                # CLIs (train, eval, export, sim2sim, prepare-data, download-weights)
│       ├── data/               # Motion manifest & mmap sidecar utilities
│       ├── engine/             # MJWarp >=4.1.0 engine, UniLab TorchEnv Direct wrapper, curriculum scheduler & runner
│       ├── evaluation/         # Evaluation harness, Strict/SuperMimic protocols, GMT metrics
│       ├── robots/             # Unified RobotSpec definitions (Unitree G1 & EngineAI T800)
│       └── tasks/              # Shared constants, analytical 12-box terrain, and CPU-pinned UVA motion table
├── tests/                      # Contract, runner/schedule, skill, RobotSpec, terrain, C++17 parity, and hygiene tests
└── weights/                    # Pretrained weights registry (SHA-256 manifest, staged_pre_release)
```

---

## UniLab Ecosystem Compatibility

- **`main` (Default)**: Packaged for **UniLab `TorchEnv` (Direct mode)** on official PyPI `unilab==1.7.0` and `unisim-core==2.11.1` (`mujoco>=4.1.0,<4.3`, `mujoco-warp>=4.1.0,<4.3`), with idempotent `unilab.tasks` registration (`FlashMimicDirectG1Tracking`, `FlashMimicDirectT800Tracking`).
- **`mba` (Separate Branch)**: Standard **UniLab Manager-Based Architecture (MBA)** reference implementation lives exclusively on the standalone `mba` branch so `main` stays minimal and free of manager-based wrapper code.

## Documentation

- [Project Page](https://flashmimic.github.io)
- [Paper (arXiv:2612.45543)](https://arxiv.org/abs/2612.45543)
- [Pretrained Checkpoint (Hugging Face — G1 H200 1.5h EMA Sim2Sim)](https://huggingface.co/caozx1110/FlashMimic)
- [Installation Guide](docs/INSTALLATION.md)
- [Data Preparation Guide](docs/DATA_PREPARATION.md)
- [Training & Evaluation Guide](docs/TRAINING_AND_EVAL.md)
- [Unitree G1 Deployment Guide](docs/DEPLOYMENT_G1.md)
- [Agent Skill Reference](.agents/skills/flashmimic/SKILL.md)
- [Pretrained Weights Registry](weights/README.md)

## Acknowledgements

FlashMimic builds upon and interfaces with the following open-source projects, research codebases, robot descriptions, and public datasets (see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for license terms and attribution notices):

- **Frameworks & Simulation**: [UniLab](https://github.com/Motphys/UniLab) and [unisim](https://github.com/unilabsim/unisim) (`TorchEnv` Direct interface and `MjwarpBackend`), [MuJoCo](https://github.com/google-deepmind/mujoco) (native CPU Sim2Sim verification), and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (GPU-accelerated batched physics simulation).
- **Algorithmic Foundations & Tracking References**: [FlashSAC](https://github.com/Holiday-Robot/FlashSAC) and [SimBaV2](https://github.com/DAVIAN-Robotics/SimbaV2) (off-policy RL and hyperspherical residual network foundations), alongside [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl), [BeyondMimic (`whole_body_tracking`)](https://github.com/HybridRobotics/whole_body_tracking), and [SuperMimic](https://github.com/HybridRobotics/supermimic) (whole-body tracking conventions, future lookahead formulation, and evaluation protocols).
- **Robot Descriptions, Retargeting & Deployment**: [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) (Unitree G1 29-DoF C++17 FSM deployment scaffold), [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) (low-level robot communication interface), [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (Unitree G1 description and mesh source), and [EMR](https://github.com/Beat-in-our-hearts/EMR) (optional EngineAI T800 25-DoF SMPL-X retargeting; T800 MJCF template is BSD 3-Clause, see [`src/flashmimic/assets/t800/LICENSE.txt`](src/flashmimic/assets/t800/LICENSE.txt)).
- **Inference & Visualization**: [ONNX Runtime](https://github.com/microsoft/onnxruntime) (static CPU and onboard G1 policy inference) and [Viser](https://github.com/viser-project/viser) (optional interactive 3D browser Sim2Sim viewer).
- **Public Motion & Terrain Datasets** *(not redistributed)*: [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Unitree G1 CSVs via [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)), and [GRAIL](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL).

## Citation

If you find FlashMimic useful in your research, please cite our paper:

```bibtex
@article{cao2026flashmimic,
  title         = {FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL},
  author        = {Cao, Zhanxiang and Wang, Simiao and Yu, Mingrui and Huang, Jiaxi and Qin, Liangyu and Li, Xiaofan and Zhan, Tianyue and Li, Haoyang and Yan, Liyun and Zhang, Yang and Zhu, Keqi and Chen, Yizhi and Fu, Shengcheng and Huang, Chuxuan and Zhong, Jiangwei and Sun, Qiao and Zhang, Chen and Cui, Hanqing and Jia, Yufei and Gao, Yue},
  journal       = {arXiv preprint arXiv:2612.45543},
  year          = {2026},
  eprint        = {2612.45543},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.45543}
}
```

FlashMimic is built on the [UniLab](https://github.com/Motphys/UniLab) ecosystem; please also consider citing UniLab:

```bibtex
@article{jia2026unilab,
  title         = {UniLab: A Heterogeneous Architecture for Robot RL Beyond GPU-Dominant Paradigms},
  author        = {Jia, Yufei and Cao, Zhanxiang and Yu, Mingrui and Zhang, Heng and Chen, Shenyu and Jiang, Dixuan and Li, Meng and Li, Xiaofan and Liu, Yiyang and Wu, Junzhe and Li, Zheng and Fang, XiLin and Tsui, Ting-Yu and Fu, Shengcheng and Li, Haoyang and Wang, Anqi and Wang, Zifan and Zhu, Dongjie and Cao, Chenyu and Huang, Zhenbiao and Zheng, Ziang and Lu, Jie and Ma, Xin and Wei, Zhengyang and Zhao, Xiang and Zhan, Tianyue and He, Ye and Chen, Yuxiang and Jiang, Yizhou and Li, Yue and Ge, Haizhou and Dong, Yuhang and Jia, Fan and Zhang, Ziheng and Zhang, Meng and Deng, Xiwa and Chen, Zhixing and Shao, Hanyang and Dong, Chenxin and Li, Yixuan and Chen, Yizhi and Chen, Bokui and Zhang, Kaifeng and Cui, Hanqing and Qin, Yusen and Huang, Ruqi and Han, Lei and Wang, Tiancai and Li, Xiang and Gao, Yue and Zhou, Guyue},
  journal       = {arXiv preprint arXiv:2605.30313},
  year          = {2026},
  url           = {https://arxiv.org/abs/2605.30313}
}
```

## License

FlashMimic is released under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party attributions.
