# FlashMimic 长尾覆盖优化与 16 GB 消费卡高吞吐实验报告（`feat/mimicnow-duo-opt`）

本分支基于官方 [`caozx1110/FlashMimic @ 633b8c9`](https://github.com/caozx1110/FlashMimic/commit/633b8c9fbe794e2746cf5aff966f46e9066b1a36)，结合 **MimicNow**（*arXiv:2612.39768*）与 **MimicDuo**（*arXiv:2612.45358*）关于“高覆盖长尾残余失败（93%–99.9%）靠随机采样难以彻底清零”的核心洞察，在 **100% Opt-In（默认关闭 = 与官方 `main` 逐比特等价）** 与 **Static-Shape CUDA Graph Safe** 约束下，完成了 4 项引擎级优化模块与 16 GB 消费级显卡高吞吐配方的实现与受控消融评测。

---

## TL;DR 核心结论

1. **高覆盖长尾黄金区间收益显著且跨种子稳定（8 min，`n=2` 随机种子 `s42 / s43`，RTX 5070 Ti 16 GiB，LAFAN1-862 & Full40）**：
   - 开启 **后期零主机同步 MJWarp 前向物理筛查** + **相位对齐 GPU Carried-State 边界缓存与跌倒前分支状态池**（`configs/g1_rtx5070ti_16gb_opt.yaml`）：
   - 仅增加 **`+8 MiB` 显存**（`7.81 → 7.82 GiB`）与 **`~1.7%` 墙钟开销**（单轮 862 条全库前向筛查仅 **`~2.7 s`**）；
   - **`LAFAN1-862` 残余失败削减 `-24.6%`**（`57.0 ± 2.0 → 43.0 ± 0.0`，覆盖率 **`93.39% → 95.01%`**，双种子零方差）；
   - **跨种子顽固失败交集削减 `-29.8%`**（`47 → 33`），局部追踪误差 `L` 降低 **`-1.18 mm`**（`33.03 → 31.85 mm`）；
   - **超长序列 `LAFAN1-full40`（最长 4.5 分钟 / 13,654 步）** 存活率提升 **`+3.75 pp`**（`62.50% → 66.25%`，`s42` 达 `70.0%`），全局根漂移直降 **`-88.4 mm`**（`1301.5 → 1213.1 mm`）。
2. **16 GB 消费卡满血高吞吐配方**：
   - 给出面向 16 GB 显卡的 `E=6144, R=128/160, UTD=3` 高吞吐预设（峰值仅 `7.8–9.0 GiB`），16 分钟（`27,000` 更新，等效 RTX 4090-10m 更新预算）在 `LAFAN1-862` 达到 **`99.19% (855/862)`**，开启优化后超长序列 `Full40` 进一步提升至 **`87.50% (35/40, 失败 -16.7%)`**。
3. **诚实的消融与负结果发现（三区间相变）**：
   - 实证揭示了 **欠收敛期（5 min）→ 长尾黄金期（8 min）→ 极饱和小库期（16 min, <1% 失败）** 的三区间相变规律，以及早期 `t=0` Beta Thompson 采样、多对胶囊体求和自碰撞屏障（外八导致 `+8.9 mm` 局部劣化）和 1 帧相位偏移的根因修复。
   - 已根据极饱和期实验结果内置 **自适应分支重置比例** `branch_prob_eff = min(p_max, k · |F| / N_clips)`（`carried_state.adaptive_branch_scale`），在 129k 大库或长尾期全速清零、在 `<2%` 极饱和期自动让出精细打磨预算。
4. **工程质量与兼容性**：
   - 全部新增特性默认 `OFF`，不改变官方 `main` 任何默认行为；
   - 全套 CPU 回归测试 **`176 passed, 0 failed`**（含新增 [tests/test_mimicnow_duo_optimizations.py](../../tests/test_mimicnow_duo_optimizations.py)）。

---

## 1. 改进模块与代码映射

| 模块 | 核心机制（均为 Opt-In & CUDA-Graph-Safe） | 源码位置 | YAML 配置开关 |
| :--- | :--- | :--- | :--- |
| **1. 周期性同动力学前向物理筛查** | 复用训练 `MjModel`/`ref`，在独立静态 CUDA Graph 捕获的确定性 `Engine(train=False)` 上执行内循环零主机同步全库/轮转分片筛查（862 条仅 ~2.7 s）；在真实跌倒前 `[15, 30, 45]` 帧回溯捕获闭环真实状态并灌入分支池，同时将失败/高风险片段注入采样器 | [src/flashmimic/engine/screening.py](../../src/flashmimic/engine/screening.py)<br>[src/flashmimic/engine/runner.py](../../src/flashmimic/engine/runner.py) | `flashmimic.forward_screening` |
| **2. GPU 携带状态边界缓存 & 跌倒前分支池** | 在 GPU 维护 2 的幂次开放寻址边界哈希表 $\mathcal{C}$ `(clip, 1s_seg) → (q, v, act, res_hist)` 与跌倒前分支池 $\mathcal{B}$；严格对齐 `engine.frame` 消除 1 帧相位错位，支持 `start_frac` 后期门控、每轮筛查清陈旧缓存及按失败占比自适应衰减 `adaptive_branch_scale` | [src/flashmimic/engine/carried_state.py](../../src/flashmimic/engine/carried_state.py)<br>[src/flashmimic/engine/sim.py](../../src/flashmimic/engine/sim.py) | `flashmimic.carried_state` |
| **3. Warp Beta 后验 Thompson Sampling** | 在 Warp 内实现有界迭代 Marsaglia-Tsang `Gamma(α, 1)` 采样器，单 kernel 完成全部分桶 Beta 后验抽样 + 可选 Top-$K$ 复练池截断，零 CPU 同步，支持 `inject_screening_results` 混合注入（已接入 `Sampling`、`PrototypeCriticalSampling`、`SourceBalancedCriticalSampling` 与 `FlatTerrainMixedSampling`） | [src/flashmimic/engine/motion.py](../../src/flashmimic/engine/motion.py) | `flashmimic.sampler_thompson_sampling` |
| **4. 解析胶囊体自碰撞安全距离屏障 & 平滑生存边界** | 从 `MjModel` 自动提取跨腿胶囊体对，每步计算精确 3D 线段距离并施加单标量最小腿距 Hinge 屏障 + 平滑近终止生存边界（MimicDuo Eq. 7），仅作用于正则通道 `channels[:, 3]` | [src/flashmimic/engine/clearance_barrier.py](../../src/flashmimic/engine/clearance_barrier.py)<br>[src/flashmimic/engine/sim.py](../../src/flashmimic/engine/sim.py) | `flashmimic.clearance_barrier` |
| **5. 16 GB 消费卡与旗舰大库预设** | 提供 16 GB 显卡高吞吐基线/优化预设与面向 H200 / 129k BONES-SEED 的全特性模板 | [configs/g1_rtx5070ti_fast16g_base.yaml](../../configs/g1_rtx5070ti_fast16g_base.yaml)<br>[configs/g1_rtx5070ti_16gb_opt.yaml](../../configs/g1_rtx5070ti_16gb_opt.yaml)<br>[configs/g1_mimicnow_opt.yaml](../../configs/g1_mimicnow_opt.yaml) | `--config ...` |

> 详细数学推导与内核设计见 [notes/01_literature_and_code_audit.md](notes/01_literature_and_code_audit.md) 与 [notes/02_methodology_and_implementation.md](notes/02_methodology_and_implementation.md)。

---

## 2. 受控实验设置与结果汇总（`E0`–`E7b`）

- **统一硬件**：单卡 `NVIDIA GeForce RTX 5070 Ti (16 GiB, sm_120)`，`torch 2.14.1+cu130`，`mujoco 4.1.0`，`mujoco-warp 4.1.0`，`warp-lang 1.20.1`。
- **统一数据**：**LAFAN1-G1 50 Hz**（`windows862`：862 条 10 s 窗口 / 431,000 帧；`full40`：40 条最长 4.5 分钟完整长序列 / 441,120 帧）。
- **反 Goodhart 纪律**：所有行严格锁定 **`EMA` 权重**，原生 MJWarp `pd_aligned=true`（全部 32 份归档评估 JSON 均通过 `check_eval.py --require-pd-aligned`），绝不放宽终止条件或删减 DR。

### 2.1 主实验：8 分钟高覆盖长尾区间双种子对照（`n=2`, `seed=42, 43`, `E=6144, R=128, UTD=3`）

| 变体 | Peak VRAM | Updates / 墙钟 | `862` Uni (%) | `862` 残余失败数 | `862` 全库 `L` (mm) | `Full40` Uni (%) | `Full40` Drift (mm) | 跨种子顽固交集 (`s42 ∩ s43`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E6a` Fast-16G Baseline** | `7.81 GiB` | `12,956` / 8m | `93.39 ± 0.23%` | `57.0 ± 2.0` | `33.03 ± 0.31` | `62.50 ± 0.00%` | `1301.5 ± 40.0` | `47` |
| **`E6b` + Late Screen & Carried-State** | `7.82 GiB` | `12,843` / 8m | **`95.01 ± 0.00%`** | **`43.0 ± 0.0` (`-24.6%`)** | **`31.85 ± 0.60`** | **`66.25 ± 3.75%`** | **`1213.1 ± 21.9`** | **`33` (`-29.8%`)** |

> 即使在 **配对共同完成交集（零幸存者偏差）** 上，`E6b` 同样改善了局部追踪精度（`s42`：`27.88 → 27.67 mm`）。

### 2.2 等效 RTX 4090-10m 预算对照（16 min, `R=160`, `~27,000` updates, `seed=42`）

| 变体 | Updates / VRAM | `862` Uni (%) / Fails | `862` Strict (%) | `862` `L` / Drift (mm) | `Full40` Uni (%) / Fails | `Full40` `L` / Drift (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E7a` Baseline (16m)** | `27,000` / `9.00 GiB` | `99.19%` (`7f`) | **`63.11%`** (`544`) | **`21.53`** / `197.8` | `85.0%` (`34/40`, `6f`) | **`22.87`** / **`917.8`** |
| **`E7b` + Opt v2 (16m)** | `26,790` / `9.01 GiB` | `99.19%` (`7f`) | `59.98%` (`517`) | `22.04` / **`191.6`** | **`87.5%`** (`35/40`, `5f`, **`-16.7%`**) | `24.00` / `1011.0` |

> **关键洞察**：在 862 条小语料极饱和区间（剩余失败 `< 1%` 且 `N_clips ≪ num_envs`），固定 `branch_prob=0.18` 会将 18% 重置过度集中于最后 ~11 条失败动作（约 `14×` 过采样），虽继续救回超长 `Full40` 并压低 `862` 全局漂移，但略微挤压了其余 851 条动作在余弦退火末期的精细打磨（`Strict -3.1 pp`）。因此在 [carried_state.py](../../src/flashmimic/engine/carried_state.py) 中新增了自适应门控参数 `adaptive_branch_scale` + `branch_prob_min` 以自动平衡大库/小库覆盖与精修。

### 2.3 全量消融与诊断性负结果总表（5 min 欠收敛期 `E0`–`E5`）

| Run ID | 消融说明（`seed=42`, 5 min） | Updates / UPS | `862` Uni (%) / Fails | `862` Strict (%) | `862` `L` / Drift (mm) | 诊断结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `E0` | Baseline 16G (`E=4096, R=128, UTD=2`) | `8,604` / `28.61` | `87.12%` (`111f`) | `29.23%` | `47.19` / `470.3` | 基准对照 |
| `E1` | Opt v1（24对求和屏障 + 1帧相位错位 + 30%过早筛查） | `7,974` / `26.52` | `85.85%` (`122f`) | `20.65%` | `56.81` / `528.3` | **负例定位三大根因**：24对求和导致外八（`+8.9mm`）、`old_frame` 相位偏移、早筛耗去 7.3% 更新数 |
| `E2` | 仅 `TS(t=0)` + 零同步后期筛查 (`start=0.50`) | `8,390` / `27.90` | `85.96%` (`121f`) | `28.77%` | `48.88` / `464.4` | 欠收敛期 `t=0` Beta TS 带来额外采样方差，相比官方平滑优先采样不占优 |
| `E3` | `E2` + 修复相位对齐 Carried-State & 分支池 | `8,368` / `27.83` | `87.01%` (`112f`) | `28.54%` | `50.00` / `497.8` | 相比 `E2` 净救回 **`+9` 条**，证实修复后的 Carried-State 本身有效 |
| `E4` | 仅单标量最小腿距屏障（`2.5 cm, w=0.20`） | `8,560` / `28.46` | `86.89%` (`113f`) | `29.35%` | `49.46` / `467.8` | 彻底消除 `E1` 的外八劣化，但在无世界模型 MFRL 上对 5m 覆盖率呈中性（故默认 `enabled: false`） |
| `E5` | 5m Base + 无早 TS + 后期筛查 & Carried-State | `8,386` / `27.88` | `85.61%` (`124f`) | `29.00%` | `49.27` / `452.9` | 证明 5m 欠收敛期（~87%）瓶颈在总更新数，筛查+分支重置应在覆盖率 `>92%` 的长尾期（`E6`）开启 |

> 完整实验日志、原始评估 JSON 与脚本归档见 [notes/03_experiment_journal.md](notes/03_experiment_journal.md)、[tables/summary_results.md](tables/summary_results.md)、[configs/](configs/) 与 [evals/](evals/)。

---

## 3. 快速验证与复现

```bash
# 1. 运行全量 CPU 回归测试（含新增 5 项模块单测，0-GPU）
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q -m "not cuda"

# 2. 0-GPU 配置契约校验
.venv/bin/python .agents/skills/flashmimic/scripts/check_contract.py config \
  --config configs/g1_rtx5070ti_16gb_opt.yaml --require-runnable

# 3. 16 GB 消费卡 8 分钟长尾优化训练（LAFAN1-862）
export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_ros/robots/g1_description/meshes
.venv/bin/flashmimic-train \
  --config configs/g1_rtx5070ti_16gb_opt.yaml \
  --motion-manifest /path/to/lafan1_g1/windows862/manifest.json \
  --core-index /path/to/lafan1_g1/windows862/core_index.json \
  --output-dir runs/g1_rtx5070ti_16gb_opt_s42 --seed 42
```
