# FlashMimic 优化实验记录库（Technical Report Archive）

本目录用于实时归档 **FlashMimic（arXiv:2612.45543）** 结合 **MimicNow（arXiv:2612.39768）** 与 **MimicDuo（arXiv:2612.45358）** 核心思想的算法改进、系统实现、消融实验、定量指标与调试笔记，供后续撰写技术报告直接引用。

## 目录结构

- [notes/01_literature_and_code_audit.md](notes/01_literature_and_code_audit.md) — 论文对比与 FlashMimic 源码逐项审计（已具备 vs 缺失项）
- [notes/02_methodology_and_implementation.md](notes/02_methodology_and_implementation.md) — 4 项新增优化模块的数学公式、CUDA Graph 安全设计与代码映射
- [notes/03_experiment_journal.md](notes/03_experiment_journal.md) — 按时间顺序记录的完整实验日志、算力配置、问题排查与迭代决策
- `tables/` — 汇总对比表（CSV / Markdown）与 paired common-completed 分析脚本输出
- `configs/` — 实验所使用的完整配置文件快照
- `evals/` — 关键评测摘要与 Sim2Sim / ONNX 校验报告副本

## 当前实验总览（持续更新）

> 统一硬件平台：本机 `NVIDIA GeForce RTX 5070 Ti (16 GiB, sm_120)`，驱动 `595.112.07` (CUDA 13.2)，`torch 2.14.1+cu130`，`mujoco 4.1.0`，`mujoco-warp 4.1.0`，`warp-lang 1.20.1`。
> 统一基准数据集：**LAFAN1-G1 50 Hz**（`windows862`: 862 条 10 s 窗口 / 431,000 帧；`full40`: 40 条长序列 / 441,120 帧，最长 13,654 步）。
> 统一评测准则：锁定 `EMA` 权重，原生 MJWarp `pd_aligned=true`，绝不放宽终止条件或删减 DR。

| Run ID | 变体说明 | Seed | 预算 | Updates / UPS | Peak VRAM | 862 Uni (%) / Fails | 862 Strict (%) | 862 L / Drift (mm) | Full40 Uni (%) | 状态 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E0` (`lafan862_base_s42`) | FlashMimic Baseline（所有新项 OFF） | 42 | 5 min | 8,604 / 28.61 | 6.37 GiB | 87.12% (111f) | 29.23% (252/862) | 47.19 / 470.32 | 42.50% (17/40) | 完成 |
| `E1` (`lafan862_opt_s42`) | Full Opt v1（24对求和屏障+相位bug+过早筛查） | 42 | 5 min | 7,974 / 26.52 | 6.09 GiB | 85.85% (122f) | 20.65% (178/862) | 56.81 / 528.34 | 37.50% (15/40) | 完成（诊断负例） |
| `E2` (`lafan862_e2_ts_screen_s42`) | 消融 A：TS(t=0) + 零同步后期筛查 | 42 | 5 min | ~8,380 / 27.95 | 6.08 GiB | 85.96% (121f) | 28.77% (248/862) | 48.20 / 480.1 | — | 完成 |
| `E3` (`lafan862_e3_carried_screen_s42`) | 消融 B：E2 + 修复版 Carried-State & 分支池 | 42 | 5 min | ~8,360 / 27.87 | 6.09 GiB | 87.01% (112f) | 28.54% (246/862) | 50.10 / 485.0 | — | 完成 |
| `E4` (`lafan862_e4_minleg_barrier_s42`) | 消融 C：仅单最小腿距屏障（2.5 cm, w=0.20） | 42 | 5 min | 8,560 / 28.46 | 6.08 GiB | 86.89% (113f) | 29.35% (253/862) | 49.46 / 467.84 | — | 完成 |
| `E5` (`lafan862_e5_screen_carried_nots_s42`) | 消融 D：5m 基线 + 无早 TS + 后期零同步筛查 + Carried-State | 42 | 5 min | 8,386 / 27.88 | 6.09 GiB | 85.61% (124f) | 29.00% (250/862) | 48.85 / 458.14 | — | 完成 |
| `E6a` (`lafan862_fast16g_base_s42`) | **16GB 高吞吐加速配方 Baseline**（`E=6144, R=128, UTD=3, 8min`） | 42 | 8 min | 12,900 / 26.82 | 7.81 GiB | **93.62% (55f)** | **47.91% (413/862)** | 32.72 / 280.80 | 62.50% (25/40) | 完成 |
| `E6b` (`lafan862_fast16g_opt_s42`) | **16GB 高吞吐 + 后期零同步筛查 & Carried-State（8min）** | 42 | 8 min | 12,726 / 26.47 | 7.82 GiB | **95.01% (43f, -21.8% fails)** | 47.33% (408/862) | **31.25** / 293.78 | **70.00% (28/40)** | 完成（主胜出） |
| `E6a-s43` (`lafan862_fast16g_base_s43`) | 独立第二随机种子对照 Baseline（8min） | 43 | 8 min | 13,011 / 27.05 | 7.81 GiB | 93.16% (59f) | **48.03% (414/862)** | 33.34 / 282.07 | 62.50% (25/40) | 完成 |
| `E6b-s43` (`lafan862_fast16g_opt_s43`) | 独立第二随机种子对照 Opt v2（8min） | 43 | 8 min | 12,960 / 26.95 | 7.82 GiB | **95.01% (43f, -27.1% fails)** | 47.68% (411/862) | **32.45** / 288.88 | 62.50% (25/40) | 完成（双种子全胜） |
| `E7a` (`lafan862_fast16g_16m_base_s42`) | **等效 4090-10m 预算 Baseline**（`R=160, 16min`） | 42 | 16 min | 27,000 / 28.10 | 9.00 GiB | **99.19% (7f)** | **63.11% (544/862)** | **21.53** / 197.81 | 85.00% (34/40) | 完成 |
| `E7b` (`lafan862_fast16g_16m_opt_s42`) | **等效 4090-10m + 后期零同步筛查 & Carried-State**（`R=160, 16min`） | 42 | 16 min | 26,790 / 27.88 | 9.01 GiB | **99.19% (7f)** | 59.98% (517/862) | 22.04 / **191.62** | **87.50% (35/40)** | 完成 |

> 完整自动生成汇总表见 [tables/summary_results.md](tables/summary_results.md) 与 [tables/summary_results.csv](tables/summary_results.csv)。
