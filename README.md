# FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL

[![Project Page](https://img.shields.io/badge/Project_Page-flashmimic.github.io-0ea5e9.svg)](https://flashmimic.github.io)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-green.svg)](pyproject.toml)
[![UniLab](https://img.shields.io/badge/UniLab-1.7.0_TorchEnv_Direct-blueviolet.svg)](pyproject.toml)
[![Robots](https://img.shields.io/badge/Robots-G1_29DoF_%7C_T800_25DoF-orange.svg)](configs/)

**Official Project Page**: [https://flashmimic.github.io](https://flashmimic.github.io)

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

> **Scope, Zero-Weights Release & Provenance Notes**: **Pretrained model checkpoints are not included in this initial release and will be published separately in a future release.** This repository provides the complete **From Scratch (Zero-to-One)** pipeline — from upstream public datasets (BONES-SEED, LAFAN1, GRAIL) and bundled pure-ID blacklists/splits/EMR configs through 50 Hz motion-store preparation, deterministic 4,096-prototype `core_index.json` generation, training, evaluation, ONNX export, CPU MuJoCo Sim2Sim, interactive Viser playback, and C++17 G1 deployment. All paper metrics in Tables 1–3 were measured on the research training engine under the frozen evaluation protocol (not re-run end-to-end on this packaged release tree). The checked-in H200 presets (`g1_default.yaml`, `g1_robust.yaml`, `g1_real.yaml`, `t800_default.yaml`) and timed consumer presets (`g1_rtx4090_24gb.yaml`, `g1_rtx5090_32gb.yaml`) match their settled training recipes key-for-key under public semantic names; `g1_terrain.yaml` aligns to the settled annealed schedule (`218,700` updates, `mjwarp_nconmax=96`, default OFF) with `terrain-demo` synthetic pack generation and GRAIL terrain schema support; and `g1_l40s_45gb.yaml` / `g1_rtx4090_48gb.yaml` are unmeasured workstation hardware templates (the archived paper Table VIII workstation rows came from an earlier `267,840`-update recipe, not these new presets). Pure-ID corpus blacklists (`configs/data/g1_flat_blacklist.json`, SHA `9e600d82...`; `configs/data/t800_blacklist.json`, SHA `50fbe11e...`), the 517-actor `85/5/10` zero-leakage split (`configs/data/g1_actor_split_85_5_10.json`), and the T800 EMR config (`configs/retarget/smplx_to_t800_emr.json`) are bundled directly in this repository; raw third-party motion capture datasets, external robot meshes, and GRAIL USD assets are obtained separately from their upstream sources.

### 1. Unitree G1 29-DoF Main Comparison (`129,430` Clips & `LAFAN1-862`, Deterministic)

*Matched budget: `1 × H200`, `1.50 h`. Bold highlights the flagship `FlashMimic` row.*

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
| **`RTX 5090 · EMA`** | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.71` | `8.53` | `59.1` | `62.10` | `15.41` / `231.6` | `1.58 / 1.92` |
| `RTX 5090 · SWA` | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.75` | `8.58` | `59.0` | `61.72` | `15.46` / `232.5` | `1.38 / 1.28` |
| **`RTX 4090 · 24 GB EMA`** | `1.50 h` | 1 | `19.24 GiB` | `99.89` | `92.99` | `9.70` | `76.6` | `54.29` | `17.55` / `278.7` | `1.35` |

*Notes*: `RTX 4090 · 24 GB EMA` completed `61,241` updates in `1.50 h` (`19.24 GiB` peak VRAM, `99.89%` Uni / `92.99%` Strict / `9.70 mm` L / `76.6 mm` Drift / `90.10%` LAFAN1 pass / `54.29%` LAFAN1 Strict / `42/58` flips / `1.35 ms` mean, `1.57 ms` p99 CPU latency, export parity `1.49×10⁻⁶`). In a separate settled extended fixed-update run on RTX 4090 24 GB (`267,840` updates, EMA half-life `5,801`, `6.11 h`, `19.21 GiB` peak VRAM), full evaluation reached `99.98%` Uni / `94.72%` Strict / `8.43 mm` L / `56.4 mm` Drift / `93.35%` LAFAN1 pass / `61.91%` LAFAN1 Strict / `48/58` flips / `1.14 ms` CPU latency. Static CPU export parity is `< 2×10⁻⁶` on H200 and RTX 5090 SWA (`1.33 ms`). In the checked-in presets, `configs/g1_default.yaml` (`90 min`, `230,850` schedule), `configs/g1_rtx5090_32gb.yaml` (`180 min`, `226,800` settled schedule, EMA `4,912`, SWA `[172, 174, 176, 178]` min), and `configs/g1_rtx4090_24gb.yaml` (`90 min`, `74,250` settled schedule, EMA `1,608`, SWA `[82, 84, 86, 88]` min) default to `progress_clock: wall_clock` matching their settled timed recipes (keep timed-budget and fixed-update rows strictly separate). `configs/g1_l40s_45gb.yaml` and `configs/g1_rtx4090_48gb.yaml` are unmeasured 45–48 GB workstation hardware templates (`230,850`-update horizon, `~4–4.5 h` expected; archived paper Table VIII rows `L40S 4.62 h` and `4090-48 4.32 h` came from an earlier `267,840`-update recipe, not these new presets).

### 3. Extensions & Physical Unitree G1 Deployment

- **`FlashMimic-Terrain` (121-D `11×11` elevation scan + terrain annealing, `n=2`)**: `19.50±0.50 / 20` GRAIL-20 (`97.5%`), `11.50±0.50 / 12` unseen terrain assets (`95.8%`), `10.00 / 10` platforms, and `8.00 / 8` flat clips (`37.50±0.50 / 38` total; zeroed scan `21.00±2.00 / 38`), retaining `99.94%` flat fall-free / `94.79%` flat strict (`−0.33 pp` flat tax vs `95.12%`, `10.01 mm` L, `61.7 mm` drift). Unannealed training (`n=2`) reaches `19.50±0.50 / 20` GRAIL-20, `12.00 / 12` unseen assets, `10.00 / 10` platforms, `7.50±0.50 / 8` flat (`37.00 / 38`; zeroed scan `18.00 / 38`), `99.93%` / `93.87%` flat strict (`−1.25 pp`). *(GRAIL terrain box assets are hosted externally outside this code repository; pass `--terrain-pack <path.npz>` to enable terrain training from the CLI.)*
- **`EngineAI T800` (25-DoF, `1× H200`, `1.50 h`, `n=2`, `129,778` retargeted clips)**: `99.68%` fall-free / `91.38%` strict / `11.34 mm` local error / `87.9 mm` drift / `3.43°` body orientation error (`779.0` LAFAN1 pass / `444.5` LAFAN1 strict; `15.61 mm` local error on the shared 509-clip subset vs `9.84 mm` for G1).
- **`FlashMimic-Real` (Unitree G1 29-DoF onboard deployment, pure onboard proprioception)**: The published `40 / 40` hardware trials (`0` falls across `10` motions, `490 s`, `24,500` closed-loop frames, `2.65 ms` mean onboard CPU latency at `50 Hz`, `p50 2.61` · `p99 3.29 ms`, `4.10°` 29-DoF joint RMSE SWA / `4.33°` EMA, and `1.18°` onboard IMU tilt RMSE, 40-trial mean `1.20°`) used the predecessor hardware-DR recipe; [`configs/g1_real.yaml`](configs/g1_real.yaml) pairs the same hardware-DR and decoder contract with the finalized training stack (validated in Sim2Sim, pending hardware update).

---

## Quickstart

### 1. Installation

Official PyPI `unilab==1.7.0` and `unisim-core==2.11.1` with compatible `mujoco>=4.1.0,<4.3` and `mujoco-warp>=4.1.0,<4.3` (no external git forks):

```bash
git clone https://github.com/caozx1110/FlashMimic.git
cd FlashMimic
uv sync --extra mjwarp
```

### 1.5 From Scratch (Zero-to-One) Data Pipeline

Because pretrained checkpoints are deferred to a future release, every step from upstream public datasets to verified training/eval/deployment stores runs directly via `flashmimic-prepare-data` (see [`docs/DATA_PREPARATION.md`](docs/DATA_PREPARATION.md)):

| Step | Command | Output |
| :--- | :--- | :--- |
| **G1 BONES-SEED** | `uv run flashmimic-prepare-data build --csv-root <bones/g1/csv> --output data/g1_store --mmap data/g1_mmap` | 50 Hz G1 `.npz` store + `mmap` (applies the 40-keyword filter, canonical stem order, official 50 Hz grid, and drops the 5 `>pi` jump clips; pair with bundled `configs/data/g1_flat_blacklist.json` & `configs/data/g1_actor_split_85_5_10.json`) |
| **Custom G1 / T800** | `uv run flashmimic-prepare-data from-joints --robot g1\|t800 --input <dir> --output data/custom --mmap data/custom_mmap` | Schema-valid 50 Hz `.npz` store + `mmap` using bundled mesh-free MuJoCo FK |
| **4,096 Prototypes** | `uv run flashmimic-prepare-data core-index --manifest data/g1_store/manifest.json --mmap data/g1_mmap --blacklist configs/data/g1_flat_blacklist.json --output data/core_index.json` | Deterministic corpus-bound `core_index.json` (with array SHA verification & bound `blacklist_sha256`) ready for fail-closed `--core-index` + `--source-core-sha256` |
| **LAFAN1 Eval & Pack** | `uv run flashmimic-prepare-data lafan1 --input-dir <lafan1/g1_csvs> --mode both --strict-canonical --mmap --output data/lafan1_g1` | 50 Hz `full-40` (441,120 frames) & `windows-862` (862 × 500 frames) stores for `flashmimic-eval` and `deploy/export_motion_pack.py` (`.bin` for `flashmimic-sim2sim` & Viser) |
| **EngineAI T800 EMR** | `uv run flashmimic-prepare-data retarget-t800 --manifest data/bones_paired_for_t800/manifest.json --config configs/retarget/smplx_to_t800_emr.json --mmap --output data/t800_store` | 50 Hz T800 25-DoF store in `(num_frames, id)` order via unmodified upstream `Beat-in-our-hearts/EMR` (`>=0.2.7`, incl. `0.2.10+`) + isolated sharding (`merge-t800-shards`) + bundled `configs/data/t800_blacklist.json` |
| **Synthetic Terrain** | `uv run flashmimic-prepare-data terrain-demo --output data/demo_terrain.npz --num-scenes 16` | Verified `<=12-box` `TerrainPack` `.npz` (stairs, platforms, stepping blocks, flat pads) for `configs/g1_terrain.yaml --terrain-pack` |

Configure external meshes and prepared motion stores (bundled pure-ID blacklists ship in `configs/data/g1_flat_blacklist.json` [`9e600d82...`] and `configs/data/t800_blacklist.json` [`50fbe11e...`]; use `--allow-uniform-fallback` if training without a prototype core index):

```bash
export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes          # contains pelvis.STL and *.STL
export FLASHMIMIC_T800_MESH_DIR=/path/to/t800/meshes              # optional: *.obj (with sibling /path/to/t800/texture/*.png)
export FLASHMIMIC_MOTION_MANIFEST=/path/to/motions/manifest.json
export FLASHMIMIC_GLOBAL_MMAP_SIDECAR=/path/to/motion_mmap_sidecar
export FLASHMIMIC_CORE_INDEX=/path/to/core_index.json             # JSON: {"eligible": [...], "core": [...]}
export FLASHMIMIC_SOURCE_CORE_SHA256="$(shasum -a 256 "$FLASHMIMIC_CORE_INDEX" | awk '{print $1}')"
```

### 2. Validate, Train & Evaluate (`uv run` or activated `.venv`)

```bash
# 0-GPU runnable config validation (strict fail-closed unless --core-index or --allow-uniform-fallback is passed)
uv run flashmimic-train \
  --config configs/g1_default.yaml \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --source-core-sha256 "$FLASHMIMIC_SOURCE_CORE_SHA256" \
  --output-dir runs/g1_default \
  --validate-only

# Launch single-GPU training on UniLab TorchEnv Direct (use --backend native for standalone TrainingEngine)
uv run flashmimic-train \
  --config configs/g1_default.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --source-core-sha256 "$FLASHMIMIC_SOURCE_CORE_SHA256" \
  --output-dir runs/g1_default

# Single-GPU consumer training (e.g., 32 GB RTX 5090 with host-pinned UVA; >= 64 GiB host RAM minimum)
uv run flashmimic-train \
  --config configs/g1_rtx5090_32gb.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --source-core-sha256 "$FLASHMIMIC_SOURCE_CORE_SHA256" \
  --output-dir runs/g1_rtx5090_32gb

# Explicitly opt into failure-bin + coverage sampling on custom corpora without a prototype core index
unset FLASHMIMIC_CORE_INDEX FLASHMIMIC_SOURCE_CORE_SHA256
uv run flashmimic-train \
  --config configs/g1_default.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --allow-uniform-fallback \
  --output-dir runs/g1_default_uniform

# Evaluate a trained actor checkpoint (auto-selects CUDA MJWarp or native CPU MuJoCo)
uv run flashmimic-eval --checkpoint runs/g1_default/actor_ema.pt --manifest "$FLASHMIMIC_MOTION_MANIFEST" --protocol supermimic --output-dir evals/g1_default
```

Available presets:
- [`configs/g1_default.yaml`](configs/g1_default.yaml) — Default **Unitree G1 (29-DoF)** **FlashMimic** preset (`1× H200`, `90 min` wall-clock / `230,850` schedule horizon, EMA)
- [`configs/g1_robust.yaml`](configs/g1_robust.yaml) — **Unitree G1 (29-DoF)** **`+Strong-DR`** preset (`1× H200`, `90 min` wall-clock / `230,850` schedule horizon, EMA)
- [`configs/g1_real.yaml`](configs/g1_real.yaml) — **Unitree G1 (29-DoF)** **`FlashMimic-Real`** hardware-deployment DR preset (`1× H200`, `180 min` wall-clock / `461,700` schedule horizon, EMA; pairs the hardware-DR & decoder contract with the finalized training stack)
- [`configs/g1_terrain.yaml`](configs/g1_terrain.yaml) — **Unitree G1 (29-DoF)** **FlashMimic-Terrain** 12-box template (`90 min` wall-clock / `218,700` schedule horizon, `mjwarp_nconmax=96`, default OFF; pass external terrain pack via `--terrain-pack`)
- [`configs/g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) — Unmeasured **NVIDIA L40S (45 GiB)** workstation template (`cpu_pinned` UVA, `>= 96 GiB` host RAM recommended, `230,850`-update horizon, `~4–4.5 h` expected; no paper Table 1 row)
- [`configs/g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml) — Single-GPU **RTX 5090 (32 GB)** preset (`cpu_pinned` UVA, `>= 64 GiB` host RAM minimum, `180 min` wall-clock / `226,800` settled schedule horizon, EMA `4,912`)
- [`configs/g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml) — Single-GPU **RTX 4090 (24 GB)** preset (`cpu_pinned` UVA, `>= 64 GiB` host RAM minimum, `90 min` wall-clock / `74,250` settled schedule horizon, EMA `1,608`, `1.35 ms` CPU; settled extended `267,840`-update run `6.11 h`, `94.72%` Strict, `1.14 ms` CPU)
- [`configs/g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) — Unmeasured **RTX 4090 (48 GB)** workstation template (`cpu_pinned` UVA, `>= 96 GiB` host RAM recommended, `230,850`-update horizon, `~4–4.5 h` expected)
- [`configs/t800_default.yaml`](configs/t800_default.yaml) — **EngineAI T800 (25-DoF)** default recipe via `RobotSpec` (`1× H200`, `90 min` wall-clock / `261,000` schedule horizon, EMA)

Minimal 0-GPU validation commands for **`FlashMimic-Real`**, **`FlashMimic-Terrain`**, and **`EngineAI T800`**:

```bash
uv run flashmimic-train --config configs/g1_real.yaml --allow-uniform-fallback --output-dir runs/g1_real --validate-only
uv run flashmimic-train --config configs/g1_terrain.yaml --allow-uniform-fallback --output-dir runs/g1_terrain --validate-only
uv run flashmimic-train --config configs/t800_default.yaml --allow-uniform-fallback --output-dir runs/t800_default --validate-only
```

### 3. Agent Skill (`.agents/skills/flashmimic/`)

FlashMimic ships a self-contained agent skill in [`.agents/skills/flashmimic/`](.agents/skills/flashmimic/SKILL.md) covering 0-GPU preflight checks, multi-robot porting, terrain co-training, single-GPU consumer scaling, off-policy tuning, negative results, and evaluation integrity.

```bash
python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml \
  --base-config configs/base.yaml \
  --allow-uniform-fallback \
  --require-runnable

python3 .agents/skills/flashmimic/scripts/check_contract.py mjcf src/flashmimic/assets/g1/scene_flashmimic.xml \
  --foot-bodies left_ankle_roll_link,right_ankle_roll_link \
  --support-bodies pelvis,left_ankle_roll_link,torso_link

python3 .agents/skills/flashmimic/scripts/check_eval.py /path/to/eval_summary.json --require-pd-aligned
```

### 4. `FlashMimic-Real`: Export ONNX, Verify Sim2Sim & Pre-Deployment Checks

```bash
uv run flashmimic-export --checkpoint runs/g1_default/actor_ema.pt --output-dir bundles/g1_default
uv run python deploy/export_motion_pack.py \
  --source-manifest /path/to/lafan_manifest.json \
  --run-config runs/g1_default/config.json \
  --output-dir bundles/g1_default/motions
uv run flashmimic-sim2sim \
  --policy-dir bundles/g1_default \
  --motion-dir bundles/g1_default/motions \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --output-dir bundles/g1_default/sim2sim_report

# Optional pure-CPU interactive Viser browser viewer (reuses the exact Sim2Sim stepping core)
uv sync --extra viewer
uv run python deploy/sim2sim_viser.py \
  --onnx bundles/g1_default/exported/policy.onnx \
  --deploy-yaml bundles/g1_default/params/deploy.yaml \
  --motion bundles/g1_default/motions/manifest.json \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --host 127.0.0.1 --port 8080

# Offline deploy.yaml sanity & Mode 5 safety summary check (warn-not-block; mirrors State_FlashMimic.cpp)
uv run python deploy/flashmimic_contract.py --verify-deploy-yaml deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml
uv run python deploy/flashmimic_contract.py --verify-deploy-yaml bundles/g1_default/params/deploy.yaml
make cpp-test
```

See [docs/DEPLOYMENT_G1.md](docs/DEPLOYMENT_G1.md) and [deploy/unitree_rl_lab/INTEGRATION.md](deploy/unitree_rl_lab/INTEGRATION.md) for C++17 deployment and preflight details.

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
- [Installation Guide](docs/INSTALLATION.md)
- [Data Preparation Guide](docs/DATA_PREPARATION.md)
- [Training & Evaluation Guide](docs/TRAINING_AND_EVAL.md)
- [Unitree G1 Deployment Guide](docs/DEPLOYMENT_G1.md)
- [Agent Skill Reference](.agents/skills/flashmimic/SKILL.md)
- [Pretrained Weights Registry](weights/README.md)

## Citation

If you find FlashMimic useful in your research, please cite our preprint (arXiv identifier to be assigned upon publication):

```bibtex
@article{cao2026flashmimic,
  title   = {FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL},
  author  = {Cao, Zhanxiang and Wang, Simiao and Yu, Mingrui and Huang, Jiaxi and Qin, Liangyu and Li, Xiaofan and Zhan, Tianyue and Li, Haoyang and Yan, Liyun and Zhang, Yang and Zhu, Keqi and Chen, Yizhi and Fu, Shengcheng and Huang, Chuxuan and Zhong, Jiangwei and Sun, Qiao and Zhang, Chen and Cui, Hanqing and Jia, Yufei and Gao, Yue},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://flashmimic.github.io},
  note    = {arXiv ID pending assignment.}
}
```

## License

FlashMimic is released under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party attributions.
