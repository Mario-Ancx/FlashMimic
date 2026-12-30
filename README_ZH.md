# FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL

[![Project Page](https://img.shields.io/badge/Project_Page-flashmimic.github.io-0ea5e9.svg)](https://flashmimic.github.io)
[![arXiv](https://img.shields.io/badge/arXiv-2612.45543-b31b1b.svg)](https://arxiv.org/abs/2612.45543)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-G1_H200_1.5h_EMA-ffd21e.svg)](https://huggingface.co/caozx1110/FlashMimic)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-green.svg)](pyproject.toml)
[![UniLab](https://img.shields.io/badge/UniLab-1.7.0_TorchEnv_Direct-blueviolet.svg)](pyproject.toml)
[![Robots](https://img.shields.io/badge/Robots-G1_29DoF_%7C_T800_25DoF-orange.svg)](configs/)

[**English**](README.md) | [**简体中文**](README_ZH.md)

**官方主页**：[https://flashmimic.github.io](https://flashmimic.github.io) &middot; **论文**：[arXiv:2612.45543](https://arxiv.org/abs/2612.45543)

**FlashMimic** 是一个面向人形机器人全身动作跟踪的单卡离策略无模型强化学习（MFRL）框架，基于官方 PyPI **UniLab `TorchEnv`（Direct 模式）**（`unilab==1.7.0`、`unisim-core==2.11.1`、`mujoco>=4.1.0,<4.3`、`mujoco-warp>=4.1.0,<4.3`）以统一单包形式发布。在刚体物理引擎中直接训练 **1.50 小时（单张 H200）** 后，**FlashMimic（EMA，3 种子均值）** 在 **129,430** 条全身动作上取得 **99.97% 无摔倒存活率**、**95.12% 严格完成率**、**8.34 mm 局部误差** 和 **56.0 mm 全局根部漂移**（较等预算 **PartyMimic** 的 `136.3 mm` 降低 **58.9%**）。同一套框架可不分片扩展至消费级单卡（`RTX 5090`、`RTX 4090 24 GB`），支持高程感知地形（`FlashMimic-Terrain`）与第二款人形本体（`EngineAI T800`），并可在无需真机微调的情况下部署到 **Unitree G1** 实体机器人（`FlashMimic-Real`）。

> [!TIP]
> **正在使用 AI 编程助手（Claude Code、Codex、Antigravity 等）？请优先加载内置 Agent Skill** —— [`.agents/skills/flashmimic/SKILL.md`](.agents/skills/flashmimic/SKILL.md)。除了命令行引导外，它还沉淀了经过实证检验的一手研究经验，帮助您与助手少走弯路、节省算力：
>
> - **离策略 RL 调参和吞吐经验**（[`tuning.md`](.agents/skills/flashmimic/references/tuning.md)）：FlashSAC / Vector-C51 / PER 稳定性、四时钟对齐、`γ` 视野与根漂移诊断，以及单卡 24–48 GB 显存与吞吐权衡。
> - **负结果与死胡同档案**（[`negative-results.md`](.agents/skills/flashmimic/references/negative-results.md)）：记录架构、算法、奖励/课程与系统层的受控负结果与止损项，避免重复试错浪费 GPU 时长。
> - **按症状定位的排障决策树**（[`SKILL.md`](.agents/skills/flashmimic/SKILL.md)）：针对静默掉点、熵/值函数爆炸（`±π` 跳变、速度尖峰、奖励归一化爆炸）、低摩擦/延迟脆弱以及 ONNX / Sim2Sim 不一致的直达排查路径。
> - **新本体 / 新任务迁移与防 Goodhart 校验**（[`new-robot.md`](.agents/skills/flashmimic/references/new-robot.md)、[`new-task.md`](.agents/skills/flashmimic/references/new-task.md)、[`preflight.md`](.agents/skills/flashmimic/references/preflight.md)、[`evaluation.md`](.agents/skills/flashmimic/references/evaluation.md)）：涵盖镜像等变、MJCF 足底碰撞位掩码、PD 参数对齐、`mode 5` 真机 vs `mode 12` 仿真力矩语义，并附带 0-GPU `check_contract.py` 与 `check_eval.py`。
>
> **可直接复制的提示词：** *“请先阅读 `.agents/skills/flashmimic/SKILL.md`，用 0-GPU 脚本检查我的配置和 MJCF，提出任何改动前先核对 `negative-results.md`，再带我完成安装、数据准备、训练与 Sim2Sim 验证。”*
>
> ```bash
> # 运行 Skill 自带的 0-GPU 契约、MJCF 与评测审计脚本
> python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml --require-runnable
> python3 .agents/skills/flashmimic/scripts/check_contract.py mjcf src/flashmimic/assets/g1/scene_flashmimic.xml \
>   --foot-bodies left_ankle_roll_link,right_ankle_roll_link \
>   --support-bodies pelvis,left_ankle_roll_link,torso_link
> python3 .agents/skills/flashmimic/scripts/check_eval.py /path/to/eval_summary.json --require-pd-aligned
> ```

---

## 四合一套件总览

| 模块 | 配置 / 文档 | 定位 | 论文结果（EMA） |
| :--- | :--- | :--- | :--- |
| **`FlashMimic`** | [`g1_default.yaml`](configs/g1_default.yaml) | G1 29-DoF 平地跟踪（`1× H200`，`1.50 h`） | `99.97%` Uni / `95.12%` Strict / `8.34 mm` L / `56.0 mm` Drift |
| **`FlashMimic-Real`** | [`g1_real.yaml`](configs/g1_real.yaml) · [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) | 硬件 DR、ONNX、Sim2Sim 与 C++17 FSM | `40/40` 真机试验（`0` 摔倒），`2.65 ms` CPU，`4.10°` RMSE |
| **`FlashMimic-Terrain`** | [`g1_terrain.yaml`](configs/g1_terrain.yaml) | 可选 12 盒地形模板（`11×11` 高程） | `97.5%` GRAIL-20 / `95.8%` 未见地形 / `94.79%` 平地 Strict |
| **`EngineAI T800`** | [`t800_default.yaml`](configs/t800_default.yaml) | T800 25-DoF 声明式 `RobotSpec` | `99.68%` Uni / `91.38%` Strict / `11.34 mm` L / `3.43°` 姿态 |

<details>
<summary><b>更多预设、真机试验来源与地形说明</b></summary>

- **`FlashMimic` 衍生预设**：[`g1_robust.yaml`](configs/g1_robust.yaml)（`+Strong-DR`）、[`g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml)、[`g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml)、[`g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml)、[`g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml)，以及可选的 10–15 分钟极速预设（[`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml)、[`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml)、[`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml)）。
- **`FlashMimic-Real` 来源说明**：论文已发表的 `40/40` 真机试验（`0` 摔倒、`2.65 ms` 板载 CPU 推理、`4.10°` 关节 RMSE / `1.18°` IMU 倾角 RMSE）基于前代硬件 DR 配方。[`g1_real.yaml`](configs/g1_real.yaml) 将同一套硬件 DR 与解码契约接入终版训练栈（已通过 Sim2Sim 验证，待真机复测）。C++17 `unitree_rl_lab` 适配、离线与交互式 Viser CPU Sim2Sim 及上机预检见 [`deploy_flashmimic_template.yaml`](deploy/unitree_rl_lab/config/deploy_flashmimic_template.yaml) 与 [`INTEGRATION.md`](deploy/unitree_rl_lab/INTEGRATION.md)。
- **`FlashMimic-Terrain` 默认状态**：对齐已定稿的分段退火调度（`218,700` 更新，`mjwarp_nconmax=96`，特权 Critic 地形几何）。默认 **关闭**，传入 `--terrain-pack <path.npz>` 后自动启用（GRAIL 地形盒资产托管于本仓库之外）。
- **`EngineAI T800`**：采用逐关节 VFF 与行向非对称限位镜像保护。

</details>

---

## 核心特性

- **单卡离策略 MFRL（`1× H200` `1.50 h`）**：结合批无关 `SimBaV2 ResRMS-1024×3` 残差策略（Unitree G1 精确左右镜像等变）与多视野 4 通道 `Vector-C51` 分布式评论家（`channel_gammas: [0.985, 0.96, 0.96, 0.96]`、`channel_reward_scales: [0.48, 1.0, 1.0, 1.0]`），配套 `UTD=2`、幂余弦 LR（`lr_scale: 1.25`、`lr_cosine_power: 1.25`）、`1.0 s` 10 帧多尺度前瞻 `[1,2,3,5,8,12,18,26,37,50]`、双末端局部细化、加速度平滑门控、物理可行域随机化（DR）、3D 激励加权原型难尾采样、优先经验回放（`alpha: 0.25 -> 0.60`）以及非有限值故障关闭检测。
- **消费级 / 工作站单卡扩展（`24–48 GB` 显存）**：主机锁页 UVA 动作表（[`pinned_motion_table.py`](src/flashmimic/tasks/pinned_motion_table.py) 中 `motion_table_storage: cpu_pinned`）将动作库显存从 `42.49` 降至 `0.082 GiB`，可在 **RTX 5090（32 GB）**、**RTX 4090（24 GB / 48 GB）** 和 **NVIDIA L40S（45 GiB）** 上不分片训练完整 `129,430` 条动作库。
- **UniLab `TorchEnv` Direct（壳损耗 `0.365%`）**：[`unilab_direct.py`](src/flashmimic/engine/unilab_direct.py) 继承 `unilab.base.torch_env.TorchEnv` 并对接 `unisim` `MjwarpBackend`，将完整策略步捕获为静态形状 CUDA Graph，并幂等注册至 `unilab.tasks`（`FlashMimicDirectG1Tracking`、`FlashMimicDirectT800Tracking`）。
- **部署一致性、交互可视化与安全底线**：静态 ONNX 导出（可选 `--fold-post-norm`）、零信任共享核心 CPU MuJoCo Sim2Sim 验证器（[`sim2sim_mujoco.py`](deploy/sim2sim_mujoco.py)，H200 导出延迟 `1.32 ms`、误差 `< 2×10⁻⁶`）、可选交互式 Viser 浏览器可视化（[`sim2sim_viser.py`](deploy/sim2sim_viser.py)，`uv sync --extra mjwarp --extra viewer`）、50 Hz 遥测与 FFT 分析器、离线 `--verify-deploy-yaml` 校验（Mode 5 告警不阻断），以及经真机验证的 C++17 `unitree_rl_lab` FSM 适配器（`0.5 s` 闭环预滚入、`1.5 s` FixStand 稳定、`ORT_ENABLE_ALL` + CPU 绑核、并联 2-DoF 横滚阻尼补偿、启动安全横幅、空翻/起身倾角保护开关与 Passive 零增益故障帧）。

---

## 基准评测总览

> **预训练权重**：已在 Hugging Face [`caozx1110/FlashMimic`](https://huggingface.co/caozx1110/FlashMimic) 发布经校验的 **Unitree G1 H200 `1.50 h` EMA 仿真 / Sim2Sim 权重**（`g1_default.yaml`、`seed=42`，含 `actor_ema.pt`、静态 `policy.onnx` 与 `params/deploy.yaml`），可直接用于 `flashmimic-sim2sim` 与 Viser 浏览器回放。*（安全提示：该权重仅用于仿真验证——实体 Unitree G1 部署前请使用 [`g1_real.yaml`](configs/g1_real.yaml) 重新训练，并在安全吊装条件下按 [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) 完成全部检查。）* 本 Git 仓库不提交任何权重；从零准备数据见 [`DATA_PREPARATION.md`](docs/DATA_PREPARATION.md)。

### 1. Unitree G1 29-DoF 主对比（`129,430` 条与 `LAFAN1-862`）

*同预算基准：`1× H200`、`1.50 h`，确定性评测（评测 `seed=7`，单种子训练 `seed=42`）。`L` 定义为 `body_local_m × 1000`（与 `gmt_metrics_macro.mpjpe_l_mm` 的区别见 [`TRAINING_AND_EVAL.md`](docs/TRAINING_AND_EVAL.md)）。*

| 方法 | 算力 · 时长 | `n` | LAFAN Pass / Str. | LAFAN L / Drift / Jerk | Uni (%) | Strict (%) | L (mm) | Drift (mm) |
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

- **泛化能力**：`52` 位未见演员（3 种子 EMA）达到 `99.94%` 无摔倒 / `94.13%` 严格 / `8.66 mm` L / `61.5 mm` 漂移；训练排除的 `LAFAN1-862` 达到 `62.45%` 严格（`538.3/862`）；外部未见 `MotionDecode-228` 取得对比方法中最低的平均根漂移（`250.3 mm` EMA）。
- **高难度空翻（`42` 段）**：`30 min` 内达成 `41.5/42`，`1.50 h`（3 种子均值）`41.0/42`，`+Strong-DR`、`3.00 h` 与未见演员策略均达 `42.0/42`；移除原型难尾采样则跌至 `0.0/42`。
- **抗扰测试（`LAFAN1-862` Strict）**：`0.5 m/s` 侧向推扰（`C1a`）下 `FlashMimic` EMA 维持 `545.0/862`（标称 `557.3`）；`60 ms` 延迟（`C6`）与复合扰动（`C7`）下 `+Strong-DR` 达到 `519.0`（EMA）和 `305.5`（EMA）/ `309.5`（SWA），高于 SONIC（`381.0` 与 `240.0`）。
- **同引擎动力学对照（`1× H200`，`20/20` 运行，`n=2`）**：相对平地 `0-DR`（8 步世界模型 MSE `1.00×`），世界模型 BPTT 基线在 121 维地形上达 `2.73×` MSE，在未见地面接触上达 `3.77×` MSE（通过率 `12.5%` vs `70.8%`），在不可观测强 DR + 延迟下达 `5.59×` MSE（严格率 `7.8%` vs `53.1%`）；仰卧起身场景世界模型仍具存活优势。

### 2. 单卡消费级 / 工作站扩展（`129,430` 条动作，主机锁页 UVA）

| 运行项 | 时长 | `n` | 显存峰值 | Uni (%) | Strict (%) | L (mm) | Drift | LAFAN Str. | LAFAN L / Drift | CPU ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H200 · EMA`** | `1.50 h` | 3 | 显存常驻 | `99.97` | `95.12` | `8.34` | `56.0` | `62.45%` | `14.80 / 213.4` | `1.32` |
| **`L40S · 45 GB EMA`** | `4.87 h` | 1 | `40.19 GiB` | `99.988` | `95.064` | `8.36` | `56.2` | `64.97%` | `14.66 / 203.5` | `1.32` |
| **`RTX 5090 · EMA`** | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.71` | `8.53` | `59.1` | `62.10%` | `15.41 / 231.6` | `1.58/1.92` |
| `RTX 5090 · SWA` | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.75` | `8.58` | `59.0` | `61.72%` | `15.46 / 232.5` | `1.38/1.28` |
| **`RTX 4090 · 24 GB EMA`** | `1.50 h` | 1 | `19.24 GiB` | `99.89` | `92.99` | `9.70` | `76.6` | `54.29%` | `17.55 / 278.7` | `1.35` |

<details>
<summary><b>扩展运行说明、长程固定步数结果与预设时钟</b></summary>

- **`L40S · 45 GB EMA`**：直接基于 [`g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) 训练（`seed=42`，评测 `seed=7`，`4.87 h` 完成 `230,850` 更新，`40.19 GiB` 峰值显存，`99.988%` Uni / `95.064%` Strict / `8.36 mm` L / `56.2 mm` Drift / `64.97%` LAFAN1 Strict / `1.32 ms` CPU）。
- **`RTX 4090 · 24 GB EMA`**：`1.50 h` 完成 `61,241` 更新（`19.24 GiB` 峰值显存，`90.10%` LAFAN1 pass / `54.29%` Strict / `42/58` 空翻 / `1.35 ms` 均值、`1.57 ms` p99 CPU，导出误差 `1.49×10⁻⁶`）。另一组扩展固定步数运行（`267,840` 更新，EMA 半衰期 `5,801`，`6.11 h`，`19.21 GiB`）达 `99.98%` Uni / `94.72%` Strict / `8.43 mm` L / `56.4 mm` Drift / `93.35%` LAFAN1 pass / `61.91%` Strict / `48/58` 空翻 / `1.14 ms` CPU。
- **导出一致性**：H200 与 RTX 5090 SWA 静态 CPU 导出误差均 `< 2×10⁻⁶`（`1.33 ms`）。
- **预设时钟**：[`g1_default.yaml`](configs/g1_default.yaml)（`90 min`、`230,850`）、[`g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml)（`180 min`、`226,800`，EMA `4,912`、SWA `[172, 174, 176, 178]` min）与 [`g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml)（`90 min`、`74,250`，EMA `1,608`、SWA `[82, 84, 86, 88]` min）默认采用 `progress_clock: wall_clock`。[`g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) 为未实测的 48 GB 模板（`230,850` 步视野；论文表 VIII 归档行 `L40S 4.62 h` 与 `4090-48 4.32 h` 来自更早的 `267,840` 步配方）。

</details>

### 10 分钟极速预设（`1× H200` 与 `1× RTX 4090 24 GB`，默认关闭）

三套可选极速预设结合了紧凑去重 FP16 回放、单批 BatchNorm 评论家、Hadamard 分块对角 `paired_1x` 等变策略、墙钟索引调度以及两阶段纯物理空中倒置课程（现有预设中默认保持关闭）：

| 预设 | 硬件 · 时长 | `n` | 显存 | Uni (%) | Strict (%) | L | Drift | LAFAN Str. | 空翻 | Sim2Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) | `H200 · 10 m` | 3 | `110.4G` | `99.95` | `92.84` | `9.84` | `78.4` | `56.46%` | `49.7/58` | `8/8` (`<2e-6`) |
| [`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml) | `4090 · 15 m` | 1 | `18.6G` | `99.86` | `90.03` | `10.96` | `92.4` | `48.38%` | `50/58` | `8/8` (`1.4e-6`) |
| [`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml) | `4090 · 10 m` | 2 | `18.7G` | `99.77` | `88.50` | `11.88` | `105.4` | `45.54%` | `46.0/58`* | `8/8` (`1.3e-6`) |

*\*`g1_rtx4090_10m.yaml` 最高达 `50/58` 空翻（双种子均达 `28/28` 后空翻）。替换 `--config` 即可运行 `g1_rtx4090_15m.yaml` 或 `g1_h200_10m.yaml`。*

```bash
uv run flashmimic-train --config configs/g1_rtx4090_10m.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --clip-blacklist configs/data/g1_flat_blacklist.json \
  --output-dir runs/g1_rtx4090_10m
```

### 3. 扩展能力与 Unitree G1 真机部署

- **`FlashMimic-Terrain`（`11×11` 高程扫描 + 退火，`n=2`）**：GRAIL-20 达 `19.50±0.50/20`（`97.5%`）、未见地形资产 `11.50±0.50/12`（`95.8%`）、平台 `10.00/10`、平地 `8.00/8`（总计 `37.50±0.50/38`；置零扫描 `21.00±2.00/38`），保留 `99.94%` 平地无摔倒 / `94.79%` 平地严格（较 `95.12%` 仅 `−0.33 pp`，`10.01 mm` L，`61.7 mm` 漂移）。无退火基线（`n=2`）：`19.50±0.50/20`、`12.00/12`、`10.00/10`、`7.50±0.50/8`（`37.00/38`；置零 `18.00/38`），平地 `99.93%` / `93.87%`（`−1.25 pp`）。传入 `--terrain-pack <path.npz>` 自动启用地形训练。
- **`EngineAI T800`（25-DoF，`1× H200`，`1.50 h`，`n=2`，`129,778` 条）**：`99.68%` 无摔倒 / `91.38%` 严格 / `11.34 mm` L / `87.9 mm` 漂移 / `3.43°` 躯体姿态误差（`LAFAN1` `779.0` pass / `444.5` strict；共享 509 条子集上 `15.61 mm` L vs G1 的 `9.84 mm`）。
- **`FlashMimic-Real`（Unitree G1 29-DoF，纯板载本体感知）**：论文发表的 `40/40` 真机试验（`10` 个动作 `0` 摔倒、`490 s`、`24,500` 帧、`50 Hz` 下板载 CPU 推理均值 `2.65 ms`、`p50 2.61` · `p99 3.29 ms`、`4.10°` 关节 RMSE SWA / `4.33°` EMA、`1.18°` IMU 倾角 RMSE，40 次均值 `1.20°`）基于前代硬件 DR 配方；[`g1_real.yaml`](configs/g1_real.yaml) 将相同契约接入终版训练栈（已通过 Sim2Sim，待真机复测）。

---

## 快速开始（4 条命令）

```bash
# 1. 安装（官方 PyPI UniLab 1.7.0 + MJWarp >= 4.1.0，无外部 Fork）
git clone https://github.com/caozx1110/FlashMimic.git && cd FlashMimic
uv sync --extra mjwarp

# 2. 准备 50 Hz 动作数据（自定义轨迹或上游 BONES-SEED）
uv run flashmimic-prepare-data from-joints --robot g1 --input /path/to/trajectories --output data/my_g1

# 3. 单卡训练（<=5,000 条直接读取 .npz；省略 --core-index 时回退至 Sampling）
uv run flashmimic-train --config configs/g1_default.yaml --motion-manifest data/my_g1/manifest.json --output-dir runs/my_g1

# 4. 评测或导出静态 ONNX + CPU MuJoCo Sim2Sim
uv run flashmimic-eval --checkpoint runs/my_g1/actor_ema.pt --manifest data/my_g1/manifest.json --output-dir evals/my_g1
uv run flashmimic-export --checkpoint runs/my_g1/actor_ema.pt --output-dir bundles/my_g1
```

> **大规模动作库**：对于完整 `129k` 动作库（BONES-SEED / T800），请先构建 `mmap` 旁路文件并通过 `flashmimic-prepare-data core-index` 生成 4,096 原型 `core_index.json`，再向 `flashmimic-train` 传入 `--mmap-sidecar`、`--core-index` 与 `--clip-blacklist configs/data/g1_flat_blacklist.json`。

### 从零数据准备管线

| 管线 | 子命令 | 输出 |
| :--- | :--- | :--- |
| **G1 BONES-SEED** | `build` | 50 Hz `.npz` + `mmap`（配合 `g1_flat_blacklist.json`） |
| **自定义 G1 / T800** | `from-joints` | 基于无网格 MuJoCo FK 的 50 Hz `.npz` |
| **4,096 原型索引** | `core-index` | 确定性 `core_index.json` |
| **LAFAN1 评测包** | `lafan1 --mode both` | `full-40` 与 `windows-862` 评测集 |
| **EngineAI T800 EMR** | `retarget-t800` | 基于上游 `EMR >= 0.2.7` 的 25-DoF 动作库 |
| **合成地形包** | `terrain-demo` | 校验通过的 `<=12` 盒 `TerrainPack` `.npz` |

涵盖 BONES-SEED、LAFAN1、T800 EMR 分片合并及 GRAIL/合成地形包的完整命令见 [`DATA_PREPARATION.md`](docs/DATA_PREPARATION.md)。

### 可用预设

所有 G1 衍生预设均通过 `base_config: g1_default.yaml` 继承自 [`g1_default.yaml`](configs/g1_default.yaml)：
- [`g1_default.yaml`](configs/g1_default.yaml) — 默认 **Unitree G1 (29-DoF)**（`1× H200`，`90 min` / `230,850` 调度，EMA）
- [`g1_robust.yaml`](configs/g1_robust.yaml) — **`+Strong-DR`**（`1× H200`，`90 min` / `230,850`，EMA）
- [`g1_real.yaml`](configs/g1_real.yaml) — **`FlashMimic-Real`** 硬件部署 DR 预设（`1× H200`，`180 min` / `461,700`，EMA）
- [`g1_terrain.yaml`](configs/g1_terrain.yaml) — **`FlashMimic-Terrain`**（`90 min` / `218,700`，`mjwarp_nconmax=96`；传入 `--terrain-pack` 自动启用）
- [`g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml) 与 [`g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml) — 消费级单卡预设（`cpu_pinned` UVA，`>= 64 GiB` 内存）
- [`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml)、[`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml) 与 [`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) — 可选 10–15 分钟极速预设（`compact_replay`、`paired_1x`、`wall_clock_schedules`）
- [`g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) 与 [`g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) — 工作站预设（`cpu_pinned` UVA，`>= 96 GiB` 内存，`230,850` 更新）
- [`t800_default.yaml`](configs/t800_default.yaml) — **EngineAI T800 (25-DoF)** 默认配方（`1× H200`，`90 min` / `261,000`，EMA）

```bash
# 0-GPU 配置校验
uv run flashmimic-train --config configs/g1_default.yaml --output-dir runs/g1_default --validate-only
uv run flashmimic-train --config configs/g1_terrain.yaml --terrain-pack data/demo_terrain.npz --output-dir runs/g1_terrain --validate-only
uv run flashmimic-train --config configs/t800_default.yaml --output-dir runs/t800_default --validate-only
```

### `FlashMimic-Real`：导出 ONNX、CPU Sim2Sim 与 Viser 可视化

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

# 可选纯 CPU 交互式 Viser 浏览器可视化（保留 MJWarp 安装）
uv sync --extra mjwarp --extra viewer
uv run python deploy/sim2sim_viser.py \
  --onnx bundles/g1_default/exported/policy.onnx \
  --deploy-yaml bundles/g1_default/params/deploy.yaml \
  --motion bundles/g1_default/motions/manifest.json \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --host 127.0.0.1 --port 8080

# 离线 deploy.yaml 安全检查与 C++17 单元测试
uv run python deploy/flashmimic_contract.py --verify-deploy-yaml bundles/g1_default/params/deploy.yaml
make cpp-test
```

默认导出将 `enable_joint_limit_clamp` 与 `enable_torque_guard` 设为 `false`（保留 `bad_orientation_limit_rad: 1.0`）；如需开启保守 Mode 5 保护请显式传入 `--enable-joint-limit-clamp --enable-torque-guard`。C++17 部署与预检细节见 [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) 与 [`INTEGRATION.md`](deploy/unitree_rl_lab/INTEGRATION.md)。

---

## 仓库结构

```text
FlashMimic/
├── .agents/skills/flashmimic/  # 开源 Agent Skill 与 0-GPU 契约/评测校验脚本
├── configs/                    # base.yaml + G1 (default/robust/real/terrain/10m/15m/24G/32G/45G/48G) + T800
├── deploy/                     # ONNX 导出、共享核心 CPU Sim2Sim + Viser、C++17 unitree_rl_lab 适配器
├── docs/                       # 安装、数据准备、训练评测与 G1 部署指南
├── src/flashmimic/
│   ├── algorithms/             # FlashSAC、SimBaV2 ResRMS、Vector-C51、SIR-PER、镜像与紧凑回放
│   ├── assets/                 # Unitree G1 29-DoF 与 EngineAI T800 25-DoF MJCF 模板（网格外置）
│   ├── cli/                    # 命令行入口（train、eval、export、sim2sim、prepare-data、download-weights）
│   ├── data/                   # 动作清单与 mmap 旁路工具
│   ├── engine/                 # MJWarp >=4.1.0 引擎、UniLab TorchEnv Direct 封装、调度与运行器
│   ├── evaluation/             # 评测框架、Strict/SuperMimic 协议与 GMT 指标
│   ├── robots/                 # 统一 RobotSpec 定义（Unitree G1 与 EngineAI T800）
│   └── tasks/                  # 共享常量、解析 12 盒地形与主机锁页 UVA 动作表
├── tests/                      # 契约、调度、Skill、RobotSpec、地形、C++17 一致性与极速预设测试
└── weights/                    # 预训练权重注册表（SHA-256 清单）
```

---

## UniLab 生态兼容

- **`main`（默认）**：基于官方 PyPI `unilab==1.7.0` 与 `unisim-core==2.11.1`（`mujoco>=4.1.0,<4.3`、`mujoco-warp>=4.1.0,<4.3`）封装为 **UniLab `TorchEnv`（Direct 模式）**，幂等注册至 `unilab.tasks`（`FlashMimicDirectG1Tracking`、`FlashMimicDirectT800Tracking`）。
- **`mba`（独立分支）**：标准 **UniLab Manager-Based Architecture（MBA）** 参考实现独立维护于 `mba` 分支，保持 `main` 精简。

## 文档索引

- [项目主页](https://flashmimic.github.io)
- [论文（arXiv:2612.45543）](https://arxiv.org/abs/2612.45543)
- [预训练权重（Hugging Face — G1 H200 1.5h EMA Sim2Sim）](https://huggingface.co/caozx1110/FlashMimic)
- [安装指南](docs/INSTALLATION.md)
- [数据准备指南](docs/DATA_PREPARATION.md)
- [训练与评测指南](docs/TRAINING_AND_EVAL.md)
- [Unitree G1 部署指南](docs/DEPLOYMENT_G1.md)
- [Agent Skill 参考](.agents/skills/flashmimic/SKILL.md)
- [预训练权重注册表](weights/README.md)

## 致谢

FlashMimic 构建并对接于以下开源项目、研究代码库、机器人描述文件与公开数据集（许可条款详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)）：

- **框架与仿真**：[UniLab](https://github.com/Motphys/UniLab) 与 [unisim](https://github.com/unilabsim/unisim)（`TorchEnv` Direct 接口与 `MjwarpBackend`）、[MuJoCo](https://github.com/google-deepmind/mujoco)（原生 CPU Sim2Sim 校验）以及 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)（GPU 并行物理仿真）。
- **算法基础与跟踪参考**：[FlashSAC](https://github.com/Holiday-Robot/FlashSAC) 与 [SimBaV2](https://github.com/DAVIAN-Robotics/SimbaV2)（离策略强化学习与超球面残差网络），以及 [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)、[BeyondMimic (`whole_body_tracking`)](https://github.com/HybridRobotics/whole_body_tracking) 与 [SuperMimic](https://github.com/HybridRobotics/supermimic)（全身跟踪约定、未来前瞻表示与评测协议）。
- **机器人描述、重定向与部署**：[Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab)（Unitree G1 29-DoF C++17 FSM 部署脚手架）、[unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2)（底层通信接口）、[unitree_ros](https://github.com/unitreerobotics/unitree_ros)（Unitree G1 描述与网格来源）以及 [EMR](https://github.com/Beat-in-our-hearts/EMR)（可选 EngineAI T800 25-DoF SMPL-X 重定向；T800 MJCF 模板采用 BSD 3-Clause 许可，见 [`LICENSE.txt`](src/flashmimic/assets/t800/LICENSE.txt)）。
- **推理与可视化**：[ONNX Runtime](https://github.com/microsoft/onnxruntime)（静态 CPU 与板载 G1 推理）和 [Viser](https://github.com/viser-project/viser)（可选交互式 3D 浏览器 Sim2Sim 查看器）。
- **公开动作与地形数据集** *（本仓库不重新分发）*：[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed)、[LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)（Unitree G1 CSV 见 [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)）以及 [GRAIL](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL)。

## 引用

如果 FlashMimic 对您的研究有所帮助，请引用我们的论文：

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

FlashMimic 构建于 [UniLab](https://github.com/Motphys/UniLab) 生态之上，也欢迎引用 UniLab：

```bibtex
@article{jia2026unilab,
  title         = {UniLab: A Heterogeneous Architecture for Robot RL Beyond GPU-Dominant Paradigms},
  author        = {Jia, Yufei and Cao, Zhanxiang and Yu, Mingrui and Zhang, Heng and Chen, Shenyu and Jiang, Dixuan and Li, Meng and Li, Xiaofan and Liu, Yiyang and Wu, Junzhe and Li, Zheng and Fang, XiLin and Tsui, Ting-Yu and Fu, Shengcheng and Li, Haoyang and Wang, Anqi and Wang, Zifan and Zhu, Dongjie and Cao, Chenyu and Huang, Zhenbiao and Zheng, Ziang and Lu, Jie and Ma, Xin and Wei, Zhengyang and Zhao, Xiang and Zhan, Tianyue and He, Ye and Chen, Yuxiang and Jiang, Yizhou and Li, Yue and Ge, Haizhou and Dong, Yuhang and Jia, Fan and Zhang, Ziheng and Zhang, Meng and Deng, Xiwa and Chen, Zhixing and Shao, Hanyang and Dong, Chenxin and Li, Yixuan and Chen, Yizhi and Chen, Bokui and Zhang, Kaifeng and Cui, Hanqing and Qin, Yusen and Huang, Ruqi and Han, Lei and Wang, Tiancai and Li, Xiang and Gao, Yue and Zhou, Guyue},
  journal       = {arXiv preprint arXiv:2605.30313},
  year          = {2026},
  url           = {https://arxiv.org/abs/2605.30313}
}
```

## 许可证

FlashMimic 基于 [Apache License 2.0](LICENSE) 开源。第三方归属声明见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
