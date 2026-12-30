# FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL

[![Project Page](https://img.shields.io/badge/Project_Page-flashmimic.github.io-0ea5e9.svg)](https://flashmimic.github.io)
[![arXiv](https://img.shields.io/badge/arXiv-2612.45543-b31b1b.svg)](https://arxiv.org/abs/2612.45543)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-G1_H200_1.5h_EMA-ffd21e.svg)](https://huggingface.co/caozx1110/FlashMimic)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-green.svg)](pyproject.toml)
[![UniLab](https://img.shields.io/badge/UniLab-1.7.0_TorchEnv_Direct-blueviolet.svg)](pyproject.toml)
[![Robots](https://img.shields.io/badge/Robots-G1_29DoF_%7C_T800_25DoF-orange.svg)](configs/)

[**English**](README.md) | [**简体中文**](README_ZH.md)

**Official Project Page**: [https://flashmimic.github.io](https://flashmimic.github.io) &middot; **Paper**: [arXiv:2612.45543](https://arxiv.org/abs/2612.45543)

**FlashMimic** is a single-GPU, off-policy model-free reinforcement learning (MFRL) framework for whole-body humanoid motion tracking, packaged as a unified single-package release for **UniLab `TorchEnv` (Direct mode)** (`unilab==1.7.0`, `unisim-core==2.11.1`, `mujoco>=4.1.0,<4.3`, `mujoco-warp>=4.1.0,<4.3`). Trained directly inside rigid-body physics for **1.50 hours on a single H200 GPU**, **FlashMimic (EMA, 3-seed mean)** tracks **129,430** whole-body clips at **99.97% fall-free survival**, **95.12% strict completion**, **8.34 mm local error**, and **56.0 mm global root drift** (**&minus;58.9%** lower root drift than equal-budget **PartyMimic** at `136.3 mm`). The same framework scales unsharded to consumer GPUs (`RTX 5090`, `RTX 4090 24 GB`), extends to elevation-aware terrain (`FlashMimic-Terrain`) and a second humanoid morphology (`EngineAI T800`), and deploys onto a physical Unitree G1 (`FlashMimic-Real`) without real-world fine-tuning.

> [!TIP]
> **Using an AI coding agent (Claude Code, Codex, Antigravity, etc.)? Start with the bundled Agent Skill** — [`.agents/skills/flashmimic/SKILL.md`](.agents/skills/flashmimic/SKILL.md). Beyond CLI automation, it distills our battle-tested empirical know-how so agents avoid wasting GPU hours:
>
> - **Empirical Off-Policy RL & Throughput Tuning** ([`tuning.md`](.agents/skills/flashmimic/references/tuning.md)): FlashSAC / Vector-C51 / PER stability, four-clock accounting, `γ` horizon & root-drift diagnosis, and single-GPU 24–48 GB VRAM/throughput tradeoffs.
> - **Negative-Results & Dead-End Registry** ([`negative-results.md`](.agents/skills/flashmimic/references/negative-results.md)): Controlled stopped/negative findings across architecture, algorithms, rewards/curricula, and systems so you do not repeat known dead ends.
> - **Symptom-Driven Debugging Decision Tree** ([`SKILL.md`](.agents/skills/flashmimic/SKILL.md)): Fast diagnosis for silent baseline lag, entropy/value blowups (`±π` wraparound, velocity spikes, reward-normalizer blowup), friction/delay fragility, and ONNX / Sim2Sim parity mismatches.
> - **Porting & Anti-Goodhart Verification** ([`new-robot.md`](.agents/skills/flashmimic/references/new-robot.md), [`new-task.md`](.agents/skills/flashmimic/references/new-task.md), [`preflight.md`](.agents/skills/flashmimic/references/preflight.md), [`evaluation.md`](.agents/skills/flashmimic/references/evaluation.md)): Morphology/terrain porting rules (mirror equivariance, MJCF sole collision bitmasks, actuator PD alignment, `mode 5` hardware vs `mode 12` sim semantics) plus 0-GPU `check_contract.py` & `check_eval.py`.
>
> **Copy-paste prompt:** *"Read `.agents/skills/flashmimic/SKILL.md` first, run the 0-GPU contract check on my target config/MJCF, check `negative-results.md` before proposing any change, and guide me through setup, data prep, training, and Sim2Sim verification."*
>
> ```bash
> # 0-GPU preflight & evaluation sanity scripts shipped with the skill
> python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml --require-runnable
> python3 .agents/skills/flashmimic/scripts/check_contract.py mjcf src/flashmimic/assets/g1/scene_flashmimic.xml \
>   --foot-bodies left_ankle_roll_link,right_ankle_roll_link \
>   --support-bodies pelvis,left_ankle_roll_link,torso_link
> python3 .agents/skills/flashmimic/scripts/check_eval.py /path/to/eval_summary.json --require-pd-aligned
> ```

---

## Four-in-One Package Overview

| Family | Config / Guide | Role | Paper Result (EMA) |
| :--- | :--- | :--- | :--- |
| **`FlashMimic`** | [`g1_default.yaml`](configs/g1_default.yaml) | G1 29-DoF flat tracking (`1× H200`, `1.50 h`) | `99.97%` Uni / `95.12%` Strict / `8.34 mm` L / `56.0 mm` Drift |
| **`FlashMimic-Real`** | [`g1_real.yaml`](configs/g1_real.yaml) · [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) | Hardware DR, ONNX, Sim2Sim & C++17 FSM | `40/40` trials (`0` falls), `2.65 ms` CPU, `4.10°` RMSE |
| **`FlashMimic-Terrain`** | [`g1_terrain.yaml`](configs/g1_terrain.yaml) | Optional 12-box terrain (`11×11` scan) | `97.5%` GRAIL-20 / `95.8%` unseen / `94.79%` flat Strict |
| **`EngineAI T800`** | [`t800_default.yaml`](configs/t800_default.yaml) | T800 25-DoF declarative `RobotSpec` | `99.68%` Uni / `91.38%` Strict / `11.34 mm` L / `3.43°` Ori |

<details>
<summary><b>Additional presets, hardware-trial provenance &amp; terrain notes</b></summary>

- **`FlashMimic` sibling presets**: [`g1_robust.yaml`](configs/g1_robust.yaml) (`+Strong-DR`), [`g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml), [`g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml), [`g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml), [`g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml), and opt-in fast 10–15 min presets ([`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml), [`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml), [`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml)).
- **`FlashMimic-Real` provenance**: The published `40/40` hardware trials (`0` falls, `2.65 ms` mean onboard CPU latency, `4.10°` joint RMSE / `1.18°` IMU tilt RMSE) used the predecessor hardware-DR recipe. [`g1_real.yaml`](configs/g1_real.yaml) pairs the same hardware-DR and decoder contract with the finalized training stack (validated in Sim2Sim, pending hardware update). See [`deploy_flashmimic_template.yaml`](deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml) and [`INTEGRATION.md`](deploy/unitree_rl_lab/INTEGRATION.md) for the C++17 `unitree_rl_lab` adapter, offline and interactive Viser CPU Sim2Sim, and preflight checks.
- **`FlashMimic-Terrain` defaults**: Aligned to the settled annealed schedule (`218,700` updates, `mjwarp_nconmax=96`, privileged Critic geometry, piecewise annealing). Default is **OFF** until an external terrain pack is supplied via `--terrain-pack` (GRAIL terrain box assets are hosted externally outside this repo).
- **`EngineAI T800`**: Uses per-joint VFF and a row-wise asymmetric limit mirror guard.

</details>

---

## Core Capabilities

- **Single-GPU Off-Policy MFRL (`1.50 h` on `1× H200`)**: Pairs a batch-independent `SimBaV2 ResRMS-1024×3` residual policy (exact left-right reflection equivariance on Unitree G1) and multi-horizon 4-channel `Vector-C51` distributional critic (`channel_gammas: [0.985, 0.96, 0.96, 0.96]`, `channel_reward_scales: [0.48, 1.0, 1.0, 1.0]`) with contention-amortized `UTD=2`, powered-cosine actor/critic LR (`lr_scale: 1.25`, `lr_cosine_power: 1.25`), `1.0 s` 10-frame multi-scale lookahead `[1,2,3,5,8,12,18,26,37,50]`, dual end-effector local refinement, tight acceleration smoothness gate, physics-feasible DR, 3D excitation-weighted prototype hard-tail sampling, prioritized replay (`alpha: 0.25 -> 0.60`), and fail-closed replay non-finite detection.
- **Consumer & Workstation Single-GPU Scaling (`24–48 GB` VRAM)**: Host-pinned UVA motion tables (`motion_table_storage: cpu_pinned` in [`pinned_motion_table.py`](src/flashmimic/tasks/pinned_motion_table.py)) trim motion-store VRAM from `42.49` to `0.082 GiB`, running the full `129,430`-clip corpus unsharded on **RTX 5090 (32 GB)**, **RTX 4090 (24 GB / 48 GB)**, and **NVIDIA L40S (45 GiB)**.
- **UniLab `TorchEnv` Direct (`0.365%` Overhead)**: [`unilab_direct.py`](src/flashmimic/engine/unilab_direct.py) subclasses `unilab.base.torch_env.TorchEnv` backed by `unisim` `MjwarpBackend`, capturing the full policy step into static-shape CUDA graphs with idempotent `unilab.tasks` registration (`FlashMimicDirectG1Tracking`, `FlashMimicDirectT800Tracking`).
- **Deployment Parity, Interactive Viewer & Safety Floor**: Static ONNX export (`--fold-post-norm` opt-in), shared-core zero-trust CPU MuJoCo Sim2Sim verifier ([`sim2sim_mujoco.py`](deploy/sim2sim_mujoco.py), `1.32 ms` H200 export latency, `< 2×10⁻⁶` parity), optional interactive Viser browser viewer ([`sim2sim_viser.py`](deploy/sim2sim_viser.py), `uv sync --extra mjwarp --extra viewer`), 50 Hz telemetry/FFT analyzer, offline `--verify-deploy-yaml` check with warn-not-block Mode 5 summaries, and real-G1-validated C++17 `unitree_rl_lab` FSM adapter (`0.5 s` closed-loop pre-roll, `1.5 s` FixStand settle, ORT `ORT_ENABLE_ALL` + CPU pinning, parallel 2-DoF roll damping compensation, startup safety banner, flip/get-up orientation-guard toggle, and Passive zero-gain fault frames).

---

## Benchmark Summary

> **Pretrained Checkpoints**: A verified **Unitree G1 H200 `1.50 h` EMA Simulation / Sim2Sim checkpoint** (`g1_default.yaml`, `seed=42`, with `actor_ema.pt`, static `policy.onnx`, and `params/deploy.yaml`) is live on Hugging Face at [`caozx1110/FlashMimic`](https://huggingface.co/caozx1110/FlashMimic), ready for `flashmimic-sim2sim` and the interactive Viser viewer. *(Safety note: simulation checkpoint only — for physical Unitree G1 deployment, train with [`g1_real.yaml`](configs/g1_real.yaml) and follow [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) with an overhead safety hoist.)* No weights are committed inside this git repository; see [`DATA_PREPARATION.md`](docs/DATA_PREPARATION.md) for the from-scratch pipeline.

### 1. Unitree G1 29-DoF Main Comparison (`129,430` Clips & `LAFAN1-862`)

*Matched budget: `1× H200`, `1.50 h`, deterministic eval (`seed=7`; single-seed train `seed=42`). `L` is `body_local_m × 1000` (see [`TRAINING_AND_EVAL.md`](docs/TRAINING_AND_EVAL.md) for `L` vs `gmt_metrics_macro.mpjpe_l_mm`).*

| Method | HW · Wall | `n` | LAFAN Pass / Str. | LAFAN L / Drift / Jerk | Uni (%) | Strict (%) | L (mm) | Drift (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *SONIC* | `128×L40 · 168 h` | 1 | `790.0 / 576.0` | `31.51 / 410.7 / 156.7` | `99.83` | `96.23` | `27.33` | `106.9` |
| *MimicNow (Official)* | `5090 · 0.25 h` | 1 | `827.0 / 411.0` | `28.00 / 271.6 / 164.9` | `99.98` | `93.49` | `20.82` | `76.7` |
| *MimicNow (Clean)* | `5090 · 0.25 h` | 3 | `810.0 / 390.7` | `29.61 / 295.0 / 166.1` | `99.98` | `91.99` | `21.52` | `81.0` |
| *SuperMimic-Speedrun* | `H200 · 1.00 h` | 2 | `711.5 / 327.0` | `32.72 / 245.1 / 189.8` | `99.62` | `89.06` | `21.38` | `81.1` |
| *Uni-SuperMimic (native)* | `H200 · 1.00 h` | 2 | `734.0 / 316.5` | `29.70 / 413.5 / 171.1` | `99.76` | `87.28` | `16.82` | `102.0` |
| *Same-MDP PPO (10 h)* | `H200 · 10.0 h` | 1 | `710.0 / 164.0` | `39.70 / 403.5 / 421.1` | `99.12` | `58.59` | `24.40` | `141.0` |
| *Same-MDP PPO (1.5 h)* | `H200 · 1.50 h` | 1 | `624.0 / 24.0` | `51.44 / 689.7 / 399.2` | `95.78` | `35.11` | `33.32` | `343.6` |
| *SuperMimic (Proprio)\** | `H200 · 1.50 h` | 2 | `786.0 / 303.5` | `42.31 / 430.3 / 159.2` | `99.92` | `88.12` | `23.54` | `102.3` |
| *SuperMimic (Priv.)\** | `H200 · 1.50 h` | 2 | `784.5 / 347.0` | `38.61 / 415.1 / 152.9` | `99.93` | `90.95` | `19.94` | `96.6` |
| *Uni-SuperMimic Full-DR* | `H200 · 1.50 h` | 3 | `750.3 / 311.7` | `30.28 / 441.8 / 171.6` | `99.77` | `86.58` | `17.99` | `110.9` |
| *PartyMimic* | `H200 · 1.50 h` | 3 | `815.3 / 487.3` | `17.14 / 435.4 / 182.6` | `99.98` | `95.00` | `9.91` | `136.3` |
| `FlashMimic +Strong-DR` | `H200 · 1.50 h` | 2 | `800.5 / 524.0` | `15.39 / 225.5 / 176.5` | `99.98` | `94.65` | `8.65` | `59.9` |
| **`FlashMimic` (EMA)** | **`H200 · 1.50 h`** | **3** | **`795.7 / 538.3`** | **`14.80 / 213.4 / 180.8`** | **`99.97`** | **`95.12`** | **`8.34`** | **`56.0`** |
| `FlashMimic · 15 min` | `H200 · 0.25 h` | 2 | `774.0 / 433.0` | `19.42 / 329.5 / 195.9` | `99.88` | `91.99` | `10.13` | `85.6` |
| `FlashMimic · 3 h` | `H200 · 3.00 h` | 2 | `811.0 / 536.0` | `14.56 / 211.3 / 181.1` | `99.99` | `95.08` | `8.22` | `55.6` |

- **Generalization**: `52` held-out actors (`3`-seed EMA): `99.94%` fall-free / `94.13%` strict / `8.66 mm` L / `61.5 mm` drift; `LAFAN1-862`: `62.45%` strict (`538.3 / 862`); unseen `MotionDecode-228`: lowest mean root drift (`250.3 mm` EMA).
- **Acrobatics (`42` flips)**: `41.5/42` in `30 min`, `41.0/42` at `1.50 h` (3-seed mean), `42.0/42` across `+Strong-DR`, `3.00 h`, and unseen-actor policies; removing prototype hard-tail sampling collapses to `0.0/42`.
- **Disturbance stress (`LAFAN1-862` strict)**: Under a `0.5 m/s` lateral push (`C1a`), `FlashMimic` EMA sustains `545.0/862` (`557.3` nominal); under `60 ms` delay (`C6`) and combined disturbances (`C7`), `+Strong-DR` reaches `519.0` (EMA) and `305.5` (EMA) / `309.5` (SWA), vs. SONIC (`381.0` and `240.0`).
- **Same-engine dynamics comparison (`1× H200`, `20/20` runs, `n=2`)**: Relative to flat `0-DR` (`1.00×` 8-step world-model MSE), our learned world-model BPTT baseline reaches `2.73×` MSE on 121-D terrain, `3.77×` MSE on held-out ground contacts (`12.5%` vs `70.8%` pass), and `5.59×` MSE under unobservable strong-DR with latency (`7.8%` vs `53.1%` strict). World models retain higher survival on supine floor recovery.

### 2. Single-GPU Consumer & Workstation Scaling (`129,430` Clips, Host-Pinned UVA)

| Run | Time | `n` | VRAM | Uni (%) | Strict (%) | L (mm) | Drift | LAFAN Str. | LAFAN L / Drift | CPU ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H200 · EMA`** | `1.50 h` | 3 | Resident | `99.97` | `95.12` | `8.34` | `56.0` | `62.45%` | `14.80 / 213.4` | `1.32` |
| **`L40S · 45 GB EMA`** | `4.87 h` | 1 | `40.19 GiB` | `99.988` | `95.064` | `8.36` | `56.2` | `64.97%` | `14.66 / 203.5` | `1.32` |
| **`RTX 5090 · EMA`** | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.71` | `8.53` | `59.1` | `62.10%` | `15.41 / 231.6` | `1.58/1.92` |
| `RTX 5090 · SWA` | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.75` | `8.58` | `59.0` | `61.72%` | `15.46 / 232.5` | `1.38/1.28` |
| **`RTX 4090 · 24 GB EMA`** | `1.50 h` | 1 | `19.24 GiB` | `99.89` | `92.99` | `9.70` | `76.6` | `54.29%` | `17.55 / 278.7` | `1.35` |

<details>
<summary><b>Scaling run notes, extended fixed-update run &amp; preset clocks</b></summary>

- **`L40S · 45 GB EMA`**: Trained directly with [`g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) (`seed=42`, eval `seed=7`, `230,850` updates in `4.87 h`, `40.19 GiB` peak VRAM, `99.988%` Uni / `95.064%` Strict / `8.36 mm` L / `56.2 mm` Drift / `64.97%` LAFAN1 Strict / `1.32 ms` CPU).
- **`RTX 4090 · 24 GB EMA`**: Completed `61,241` updates in `1.50 h` (`19.24 GiB` peak VRAM, `90.10%` LAFAN1 pass / `54.29%` Strict / `42/58` flips / `1.35 ms` mean, `1.57 ms` p99 CPU, export parity `1.49×10⁻⁶`). In a separate extended fixed-update run (`267,840` updates, EMA half-life `5,801`, `6.11 h`, `19.21 GiB`), full evaluation reached `99.98%` Uni / `94.72%` Strict / `8.43 mm` L / `56.4 mm` Drift / `93.35%` LAFAN1 pass / `61.91%` Strict / `48/58` flips / `1.14 ms` CPU.
- **Export parity**: Static CPU export parity is `< 2×10⁻⁶` on H200 and RTX 5090 SWA (`1.33 ms`).
- **Preset clocks**: [`g1_default.yaml`](configs/g1_default.yaml) (`90 min`, `230,850`), [`g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml) (`180 min`, `226,800`, EMA `4,912`, SWA `[172, 174, 176, 178]` min), and [`g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml) (`90 min`, `74,250`, EMA `1,608`, SWA `[82, 84, 86, 88]` min) default to `progress_clock: wall_clock`. [`g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) remains an unmeasured 48 GB template (`230,850`-update horizon; archived paper Table VIII rows `L40S 4.62 h` and `4090-48 4.32 h` used an earlier `267,840`-update recipe).

</details>

### Fast 10-Minute Presets (`1× H200` & `1× RTX 4090 24 GB`, Opt-In)

Three opt-in presets combine compact deduplicated FP16 replay, single-batch BatchNorm critic updates, Hadamard block-diagonal `paired_1x` equivariant actor layers, wall-clock-indexed schedules, and a two-stage pure-physics aerial-inversion curriculum (all features remain off by default in existing presets):

| Preset | HW · Wall | `n` | VRAM | Uni (%) | Strict (%) | L | Drift | LAFAN Str. | Flips | Sim2Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) | `H200 · 10 m` | 3 | `110.4G` | `99.95` | `92.84` | `9.84` | `78.4` | `56.46%` | `49.7/58` | `8/8` (`<2e-6`) |
| [`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml) | `4090 · 15 m` | 1 | `18.6G` | `99.86` | `90.03` | `10.96` | `92.4` | `48.38%` | `50/58` | `8/8` (`1.4e-6`) |
| [`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml) | `4090 · 10 m` | 2 | `18.7G` | `99.77` | `88.50` | `11.88` | `105.4` | `45.54%` | `46.0/58`* | `8/8` (`1.3e-6`) |

*\*`g1_rtx4090_10m.yaml` reaches up to `50/58` flips (`28/28` backflips on both seeds). Swap `--config` below to run `g1_rtx4090_15m.yaml` or `g1_h200_10m.yaml`.*

```bash
uv run flashmimic-train --config configs/g1_rtx4090_10m.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --clip-blacklist configs/data/g1_flat_blacklist.json \
  --output-dir runs/g1_rtx4090_10m
```

### 3. Extensions & Physical Unitree G1 Deployment

- **`FlashMimic-Terrain` (`11×11` elevation scan + annealing, `n=2`)**: `19.50±0.50/20` GRAIL-20 (`97.5%`), `11.50±0.50/12` unseen terrain assets (`95.8%`), `10.00/10` platforms, `8.00/8` flat (`37.50±0.50/38` total; zeroed scan `21.00±2.00/38`), retaining `99.94%` flat fall-free / `94.79%` flat strict (`−0.33 pp` vs `95.12%`, `10.01 mm` L, `61.7 mm` drift). Unannealed (`n=2`): `19.50±0.50/20` GRAIL-20, `12.00/12` unseen, `10.00/10` platforms, `7.50±0.50/8` flat (`37.00/38`; zeroed scan `18.00/38`), `99.93%` / `93.87%` flat strict (`−1.25 pp`). Pass `--terrain-pack <path.npz>` to enable terrain training.
- **`EngineAI T800` (25-DoF, `1× H200`, `1.50 h`, `n=2`, `129,778` clips)**: `99.68%` fall-free / `91.38%` strict / `11.34 mm` L / `87.9 mm` drift / `3.43°` body orientation error (`779.0` LAFAN1 pass / `444.5` strict; `15.61 mm` L on the shared 509-clip subset vs `9.84 mm` for G1).
- **`FlashMimic-Real` (Unitree G1 29-DoF, pure onboard proprioception)**: Published `40/40` hardware trials (`0` falls across `10` motions, `490 s`, `24,500` frames, `2.65 ms` mean CPU latency at `50 Hz`, `p50 2.61` · `p99 3.29 ms`, `4.10°` joint RMSE SWA / `4.33°` EMA, `1.18°` IMU tilt RMSE, mean `1.20°`) used the predecessor hardware-DR recipe; [`g1_real.yaml`](configs/g1_real.yaml) pairs the same contract with the finalized training stack (Sim2Sim-validated, pending hardware update).

---

## Quickstart (4 Commands)

```bash
# 1. Install (official PyPI UniLab 1.7.0 + MJWarp >= 4.1.0, no external forks)
git clone https://github.com/caozx1110/FlashMimic.git && cd FlashMimic
uv sync --extra mjwarp

# 2. Prepare 50 Hz motion data (custom trajectories or full upstream BONES-SEED)
uv run flashmimic-prepare-data from-joints --robot g1 --input /path/to/trajectories --output data/my_g1

# 3. Train on a single GPU (<=5,000 clips load .npz directly; omitting --core-index uses Sampling)
uv run flashmimic-train --config configs/g1_default.yaml --motion-manifest data/my_g1/manifest.json --output-dir runs/my_g1

# 4. Evaluate or export static ONNX + CPU MuJoCo Sim2Sim
uv run flashmimic-eval --checkpoint runs/my_g1/actor_ema.pt --manifest data/my_g1/manifest.json --output-dir evals/my_g1
uv run flashmimic-export --checkpoint runs/my_g1/actor_ema.pt --output-dir bundles/my_g1
```

> **Large Corpora**: For full `129k`-clip corpora (BONES-SEED / T800), build an `mmap` sidecar and optional 4,096-prototype `core_index.json` via `flashmimic-prepare-data core-index`, then pass `--mmap-sidecar`, `--core-index`, and `--clip-blacklist configs/data/g1_flat_blacklist.json` to `flashmimic-train`.

### From-Scratch Data Pipeline Summary

| Pipeline | Subcommand | Output |
| :--- | :--- | :--- |
| **G1 BONES-SEED** | `build` | 50 Hz `.npz` + `mmap` (`g1_flat_blacklist.json`) |
| **Custom G1 / T800** | `from-joints` | 50 Hz `.npz` via mesh-free MuJoCo FK |
| **4,096 Prototypes** | `core-index` | Deterministic `core_index.json` |
| **LAFAN1 Eval & Pack** | `lafan1 --mode both` | `full-40` & `windows-862` eval stores |
| **EngineAI T800 EMR** | `retarget-t800` | 25-DoF store via upstream `EMR >= 0.2.7` |
| **Synthetic Terrain** | `terrain-demo` | Verified `<=12-box` `TerrainPack` `.npz` |

See [`DATA_PREPARATION.md`](docs/DATA_PREPARATION.md) for copy-paste commands covering BONES-SEED, LAFAN1, T800 EMR sharded merging, and GRAIL/demo terrain packs.

### Available Presets

All G1 derivative presets inherit from [`g1_default.yaml`](configs/g1_default.yaml) via `base_config: g1_default.yaml`:
- [`g1_default.yaml`](configs/g1_default.yaml) — Default **Unitree G1 (29-DoF)** (`1× H200`, `90 min` / `230,850` schedule, EMA)
- [`g1_robust.yaml`](configs/g1_robust.yaml) — **`+Strong-DR`** (`1× H200`, `90 min` / `230,850`, EMA)
- [`g1_real.yaml`](configs/g1_real.yaml) — **`FlashMimic-Real`** hardware-deployment DR preset (`1× H200`, `180 min` / `461,700`, EMA)
- [`g1_terrain.yaml`](configs/g1_terrain.yaml) — **`FlashMimic-Terrain`** (`90 min` / `218,700`, `mjwarp_nconmax=96`; auto-activates on `--terrain-pack`)
- [`g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml) & [`g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml) — Single-GPU consumer presets (`cpu_pinned` UVA, `>= 64 GiB` RAM)
- [`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml), [`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml), & [`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) — Opt-in fast 10–15 min presets (`compact_replay`, `paired_1x`, `wall_clock_schedules`)
- [`g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) & [`g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) — Workstation presets (`cpu_pinned` UVA, `>= 96 GiB` RAM, `230,850` updates)
- [`t800_default.yaml`](configs/t800_default.yaml) — **EngineAI T800 (25-DoF)** default recipe (`1× H200`, `90 min` / `261,000`, EMA)

```bash
# 0-GPU config validation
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

# Optional pure-CPU interactive Viser browser viewer (keeps MJWarp installed)
uv sync --extra mjwarp --extra viewer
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

See [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) and [`INTEGRATION.md`](deploy/unitree_rl_lab/INTEGRATION.md) for C++17 deployment and preflight details.

---

## Repository Structure

```text
FlashMimic/
├── .agents/skills/flashmimic/  # Open-source Agent Skill & 0-GPU contract/eval verifiers
├── configs/                    # base.yaml + G1 (default/robust/real/terrain/10m/15m/24G/32G/45G/48G) + T800
├── deploy/                     # ONNX export, shared-core CPU Sim2Sim + Viser viewer, C++17 unitree_rl_lab adapter
├── docs/                       # Installation, data preparation, training/eval, and G1 deployment guides
├── src/flashmimic/
│   ├── algorithms/             # FlashSAC, SimBaV2 ResRMS, Vector-C51, SIR-PER, mirror, compact replay
│   ├── assets/                 # Unitree G1 29-DoF & EngineAI T800 25-DoF MJCF templates (meshes external)
│   ├── cli/                    # CLIs (train, eval, export, sim2sim, prepare-data, download-weights)
│   ├── data/                   # Motion manifest & mmap sidecar utilities
│   ├── engine/                 # MJWarp >=4.1.0 engine, UniLab TorchEnv Direct wrapper, scheduler & runner
│   ├── evaluation/             # Evaluation harness, Strict/SuperMimic protocols, GMT metrics
│   ├── robots/                 # Unified RobotSpec definitions (Unitree G1 & EngineAI T800)
│   └── tasks/                  # Shared constants, analytical 12-box terrain, CPU-pinned UVA motion table
├── tests/                      # Contract, runner/schedule, skill, RobotSpec, terrain, C++17 parity, fast presets
└── weights/                    # Pretrained weights registry (SHA-256 manifest)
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
