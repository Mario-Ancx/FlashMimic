# 01. 文献对比与 FlashMimic 源码逐项审计

## 1. 三篇核心工作的定位对比

| 维度 | **FlashMimic** (arXiv:2612.45543) | **MimicNow** (arXiv:2612.39768) | **MimicDuo** (arXiv:2612.45358) |
| :--- | :--- | :--- | :--- |
| **核心范式** | 纯无模型离策略 RL（FlashSAC + Vector-C51 + PER），直接跑在刚体物理 MJWarp 中 | 学习型世界模型 + BPTT + 世界模型引导课程 | 专用可微物理引擎 MotrixGrad + 双视界（长程前向物理筛查 + 短窗可微反传 SAPO） |
| **长尾覆盖瓶颈** | 129,430 动作 1.5h H200 达 `99.97%`（残留 ~39 条失败）；10min 4090 为 `99.77%` | 单卡 5090 15 min 10/10 种子达 `0 / 129,514` 失败（含 305 条初始姿态调整） | 单卡 5090 ~15.3 min 3/3 种子在 scON 独立 MJWarp 下达 `0 / 129,514` 失败 |
| **主要优势** | 无代理动力学误差、全局根漂移极低、原生强 DR / 地形 / 跨机型泛化极强 | 10× 速全库筛查、Thompson 去假阳性、携带状态重置、自碰撞可靠区域屏障 | 同动力学无世界模型误差、直接采集真实跌倒前状态分支、块对角对称加速 |
| **待补齐短板** | 随机采样/静态 `fail/visit` 难以彻底清零残余长尾失败；中段重置回参考帧擦除累积漂移；缺乏碰撞前自碰撞安全距离屏障与主动全库/分片确定性物理筛查 | 依赖世界模型（强 DR/地形/仰卧多接触退化，全局根漂移高于 FlashMimic） | 依赖固定拓扑专用求解器，对通用地形/复杂 DR 扩展成本较高 |

---

## 2. FlashMimic 源码逐项核查结果

对 `caozx1110/FlashMimic`（commit `633b8c9f`）全仓库代码进行审计后，对照 MimicNow 与 MimicDuo 的技术要素梳理如下：

### 2.1 FlashMimic 已经具备的机制

1. **精确左右镜像等变（Exact Reflection Equivariance）**
   - 位置：`src/flashmimic/algorithms/actors.py`（`build_actor_reflection_tables`, `symmetrize_obs_normalizer_`, `PairedEquivInputLinear`, `PairedEquivUnitLinear`, `PairedEquivRMSNorm`）
   - 不仅实现了 MimicNow Eq. (3) 的精确反射对称化，还在 10-min fast presets（`configs/g1_h200_10m.yaml` 等）中进一步实现了类似 MimicDuo Eq. (8) 的 **Hadamard 块对角等变线性层（`paired_1x`）**，在不损失数学精确性的前提下将前向/反向 GEMM FLOPs 减半，同时对称化 `EmpiricalNormalization`。
2. **多通道分布式价值学习（4-Channel Vector-C51）与优先级回放（SIR-PER）**
   - 位置：`src/flashmimic/algorithms/vector_c51.py`, `c51_per.py`, `flashsac_learner.py`
   - 相比 MimicDuo 的标量 HL-Gauss 分类价值，FlashMimic 的 4 通道多视界 Vector-C51（`channel_gammas=[0.985, 0.96, 0.96, 0.96]`）本身具备更细粒度的价值分解。
3. **离线运动学先验与原形冷启动**
   - 位置：`src/flashmimic/engine/motion.py`（`PrototypeCriticalSampling`）, `dynamic_physics.py`（3D `excitation_sampling`）
   - 已包含 4,096 原形热启动、基于角速度/倾角/腾空高度的 3D 激发覆盖加权、以及基础的 50 帧分桶失败率统计与 `15–75` 帧关键点回退。
4. **物理可行域随机化与紧凑显存系统优化**
   - 位置：`dynamic_physics.py`（`PhysicsFeasibleDRController`）, `tasks/pinned_motion_table.py`（UVA）, `algorithms/replay.py`（`compact_replay`）。

### 2.2 FlashMimic 尚未具备、可从 MimicNow & MimicDuo 迁移的关键机制

1. **Beta 后验 Thompson Sampling 失败课程（MimicNow Sec. IV-A Eq. 5 / MimicDuo Sec. 4.4）**
   - **现状**：`Sampling.refresh()` 仅用确定性比值 `rate = min(fail / visit, 200 * mean)`，没有贝叶斯不确定性探索，容易对早期偶然失败过度锁定或对低访问量残余失败关注不足；缺乏 Top-K 活跃复练池。
   - **改进方向**：在 CUDA Graph 内部实现零主机同步的 Warp `Marsaglia-Tsang` Gamma/Beta 采样核函数，计算每个 1s 分桶的后验抽样 `p_tilde_b ~ Beta(F_b + p_bar, max(N_b + 1 - F_b, 0) + 1 - p_bar)`，并支持 Top-K 活跃复练池混合 10% 全库防退化底噪。
2. **携带状态重置（Carried-State Resets）与跌倒前分支状态池（Pre-Failure Branch Pool）（MimicNow Eq. 6 / MimicDuo Sec. 4.4）**
   - **现状**：`mdp.py` 中所有中段重置（包括 `PrototypeCriticalSampling` 回退 `15–75` 帧）均将机器人重置到**参考轨迹帧 + 随机扰动**，直接抹掉了真实闭环 rollout 中经过数秒累积的偏航/相位漂移（accumulated drift），导致策略在训练中难以复现长尾真摔倒状态。
   - **改进方向**：构建静态显存、CUDA-Graph 安全的 GPU 2 幂哈希表 `C`（记录具有干净血统的 1s 边界真实状态 `(q, v, act, residual_history)`）+ 跌倒前分支池 `B`（由前向筛查捕获真实跌倒前 `15/30/45` 帧状态），并在 reset 阶段按比例抽样恢复，同时保留少量 `frame0` 刷新持续为 `C` 供血。
3. **周期性同动力学前向物理筛查（Periodic Forward Physics Screening）（MimicDuo Sec. 4.4 / MimicNow Eq. 2）**
   - **现状**：FlashMimic 训练全程仅依赖并行环境的随机/失败分桶在线统计，从不主动用确定性策略对全库/分片做闭环扫描，导致进入 99%+ 存活率后，残余 0.03%–1% 的失败片段按随机采样极难被命中。
   - **改进方向**：周期性暂停训练（CUDA Graph 外），直接复用同动力学 MJWarp 引擎运行确定性策略的前向筛查（小中型库扫全库、十万级大库采用轮转分片 + 常驻历史失败/高风险片段），用 `psi_w = term_prox + body_risk` 同时抓出**真实失败**与**近失败临界片段**，将跌倒前状态灌入 `B`、将失败/高风险分桶注入 Thompson 采样器。
4. **解析式碰撞前自碰撞安全距离屏障 + 平滑生存边界（MimicNow Sec. IV-B Eq. 4 / MimicDuo Sec. 4.5 Eq. 7）**
   - **现状**：FlashMimic 在 MJCF 中启用了刚体自碰撞（仅剔除 8 对不可达刚体对），但奖励函数中**没有任何碰撞前安全距离屏障**，也没有接近高度/倾角终止边界前的平滑警告梯度（仅在跨过硬阈值时直接终止）。
   - **改进方向**：直接从编译好的 `MjModel` 解析提取碰撞胶囊体/球体局部端点与半径，在单次 Warp kernel 中用精确三维线段距离计算左腿 vs 右腿胶囊对的有符号间隙 `d_ij(q)`（无需离线训练神经 SDF），在 `d_ij < 4 cm` 时施加平滑截断的 Hinge 惩罚；并可选叠加 MimicDuo Eq. (7) 的平滑生存边界代价 `beta * (1 - psi_z * psi_g)`。严格仅作用于训练正则通道（`channels[:, 3]`），**绝不修改评测指标与终止阈值**。

### 2.3 遵守的负结果与反 Goodhart 铁律（来自 `negative-results.md`）

- 不改用学习型世界模型做 BPTT（`H=32` 在强 DR / 复杂接触下已知劣化）。
- 不删减 `PER`、不修改 Actor `min` Q 聚合、不放松终止阈值、不去掉 DR/push。
- 严格锁定同一权重类型（EMA）和同预算（equal wall-clock & same seed）做受控消融对比。
