# 02. 方法设计与系统实现细节

所有新增优化均采用 **严格可选（Opt-In，默认关闭）** 设计：关闭时与原版 FlashMimic 保持 100% 行为等价；开启时 100% 兼容静形 CUDA Graph（Static-Shape CUDA Graph Safe）与零主机同步（Zero Host-Sync in Hot Loop）。

---

## 模块 1：CUDA-Graph 安全的 Beta 后验 Thompson Sampling 课程

- **代码文件**：`src/flashmimic/engine/motion.py`（`_sample_gamma_mt`, `_sample_beta_thompson_kernel`, `Sampling.refresh`, `Sampling.inject_screening_results`, `PrototypeCriticalSampling.inject_screening_results`）
- **配置入口**：`flashmimic.sampler_thompson_sampling`（bool）、`sampler_thompson_pool_k`（int）、`sampler_thompson_pseudo_success`（float）、`sampler_fail_decay`（float）
- **数学定义**：
  对每个 50 帧（1 s）分桶 $b$，维护指数衰减的失败次数 $F_b$、访问次数 $N_b$ 与周期筛查风险注入项 $S_b$：
  $$F_b^{\text{eff}} = \max(F_b - F_0, 0) + S_b, \quad N_b^{\text{eff}} = \max(N_b - N_0, 0)$$
  $$\bar{p} = \text{clip}\!\left(\frac{\sum_b F_b^{\text{eff}}}{\max(\sum_b N_b^{\text{eff}}, 10^{-6})},\, 10^{-4},\, 1 - 10^{-4}\right)$$
  $$\tilde{p}_b \sim \text{Beta}\!\left(\max(F_b^{\text{eff}} + \bar{p}, 10^{-3}),\; \max(\max(N_b^{\text{eff}} + \kappa - F_b^{\text{eff}}, 0) + 1 - \bar{p}, 10^{-3})\right)$$
  其中 $\kappa = \text{pseudo\_success} = 1.0$。当设置 `thompson_pool_k = K > 0` 时，取 $\tilde{p}_b$ 最大的 Top-$K$ 有效分桶组成活跃复练池，并以 `0.9 * pool_uniform + 0.1 * all_bins_uniform` 与基础覆盖分布 `balance` 按 `fail_mix` 混合。
- **GPU 实现**：在 Warp 中实现了有界迭代的 Marsaglia-Tsang `Gamma(alpha, 1)` 采样器（含 $\alpha < 1$ 变换），每次 `refresh()` 在单次 GPU kernel 内并行完成所有分桶的 Beta 抽样，不触发任何 CPU 同步，完整录制进 `TrainingGraphs.refresh`。

---

## 模块 2：GPU 携带状态边界缓存与跌倒前分支状态池

- **代码文件**：`src/flashmimic/engine/carried_state.py`（`CarriedStateConfig`, `CarriedStateCache`, `record_carried_boundaries_kernel`, `apply_carried_resets_kernel`），接入点：`src/flashmimic/engine/sim.py`
- **配置入口**：`flashmimic.carried_state`
- **数据结构**：
  1. **边界缓存表 $\mathcal{C}$**：大小为 2 的幂次（如 16,384 / 131,072）的开放寻址 GPU 哈希表，键为 `(clip_id, segment_idx)`（每 50 帧即 1 s 一个段边界），值为 `(qpos, qvel, act, residual_history, frame, clip, seg, valid)`。仅当环境具有干净的闭环血统（`lineage == 1`，即从 `frame 0`、缓存命中或筛查分支状态出发）且在段边界处存活时写入。
  2. **跌倒前分支状态池 $\mathcal{B}$**：定长 GPU 池（如 2,048 / 8,192 槽位），由模块 3 的确定性前向物理筛查在每次真实跌倒前的 `[15, 30, 45]` 帧处直接捕获 `(q, v, act, residual_history, frame, clip)` 并写入。
- **Reset 优先级逻辑（CUDA Graph 内执行）**：
  对于 `done[i] == True` 的环境：
  1. 若 $|\mathcal{B}| > 0$ 且随机数 $u_0 < p_{\text{branch}}$（默认 0.30）：直接从 $\mathcal{B}$ 均匀采样一个真实跌倒前状态恢复（无额外噪声，`lineage=1`）；
  2. 否则若 $u_0 < p_{\text{branch}} + p_{\text{frame0}}$（默认 0.15）：从当前采样动作的 `frame 0` 干净启动（`lineage=1`），持续为长动作后半段边界表 $\mathcal{C}$ 供血；
  3. 否则若当前采样帧位于段 1 及之后且 $u_1 < p_{\text{carried}}$（默认 0.75），查表 $\mathcal{C}[(\text{clip}, \text{seg})]$：命中则恢复该段边界的闭环真实状态与上一帧动作（零噪声，`lineage=1`）；
  4. 未命中则退回原版带噪参考姿态重置。
- **关键工程细节**：
  - 在 `sim.py` 的 `_fast_transition(2)` 中，先执行 `transition(2, skip_obs=1)` 完成基础重置，再执行 `carried_state_cache.apply_resets(self)` 覆盖命中环境的 `(clip, frame, q, v, act, residual_history, stats)`，如启用 `physics_dr_ctrl` 则立刻同步刷新新 `clip` 对应的物理可行 DR 参数，最后才运行 `refresh_gpu_ref_window` 和 `build_obs_2d`，确保观测历史与目标帧与新状态 100% 一致。

---

## 模块 3：周期性同动力学 MJWarp 前向物理筛查

- **代码文件**：`src/flashmimic/engine/screening.py`（`ForwardScreeningConfig`, `ForwardPhysicsScreener`），接入点：`src/flashmimic/engine/runner.py`
- **配置入口**：`flashmimic.forward_screening`
- **流程**：
  1. 训练进度达到 `start_frac` 后，每隔 `interval_frac` 在 CUDA Graph 外暂停一次（不影响步内并行流）。
  2. 复用训练引擎的 CPU `MjModel`、`drive` 与共享的 `ref` 动作表，在独立的 `Engine(train=False)` 上执行静态 CUDA Graph 捕获的确定性 `tanh(mean)` rollout。
  3. 支持**全库筛查**（`shard_size: 0`，适用于 LAFAN1-862 等中小型库）与**轮转分片 + 常驻失败/高风险复检**（`shard_size: 4096`，适用于 129k BONES-SEED 大库）。超过 `max_steps_per_clip` 的长动作自动切分为带 100 帧重叠的滑动窗口。
  4. 滚动维护深度为 `branch_lookback=60` 帧的 GPU 环形状态缓冲：
     - 一旦检测到真实物理终止（`flags[:, 0] != 0`），立即回溯提取 `step - 15 / 30 / 45` 帧的真实闭环状态写入 `CarriedStateCache.B`；
     - 每 4 步计算近终止风险得分 $\psi_t = \max(|z - \hat{z}|/z_{\max},\, |g_z - \hat{g}_z|/0.8) + \max(1 - s_{\text{body}}, 0)$，对未摔倒但 $\max_t \psi_t \ge \tau_{\text{risk}}$ 的临界片段同样标记风险峰帧；
     - 同时可将 `frame 0` 存活至 1 s 边界的干净状态回灌至 $\mathcal{C}$；
     - 将失败帧与高风险帧分别以 `fail_boost` / `risk_boost` 注入 `Sampling` / `PrototypeCriticalSampling`（含前驱 1 s 段加权与 `critical` 缓冲区注入）。

---

## 模块 4：解析式自碰撞安全距离屏障与平滑生存边界

- **代码文件**：`src/flashmimic/engine/clearance_barrier.py`（`ClearanceBarrierConfig`, `extract_collision_capsule_pairs`, `clearance_and_survival_kernel`, `ClearanceBarrier`），接入点：`src/flashmimic/engine/sim.py`
- **配置入口**：`flashmimic.clearance_barrier`
- **数学定义**：
  1. **碰撞几何自动提取**：从 `MjModel` 自动遍历非排除、非父子邻接的碰撞胶囊体/球体，按身体命名分类为 `left_leg`, `right_leg`, `left_arm`, `right_arm`, `torso`（对足底多胶囊仅保留主中轴胶囊避免冗余），提取局部端点 `(p_a, p_b)` 与半径和 $r_i + r_j$。Unitree G1 上共提取 24 对左右腿胶囊组合。
  2. **精确线段距离与安全屏障**：每步在 Warp kernel 内将端点变换至世界坐标，计算精确 3D 线段距离 $d_{ij} = \text{dist}(\overline{a_i b_i}, \overline{a_j b_j}) - (r_i + r_j)$，并计算截断 Hinge 惩罚：
     $$c_{\text{clr}} = \sum_{(i,j)} w_{ij} \cdot \text{clip}\!\left(1 - \frac{d_{ij}}{\epsilon_{ij}},\, 0,\, c_{\max}\right)$$
  3. **平滑近终止生存边界**（MimicDuo Eq. 7）：
     $$\psi_z = \frac{\sigma((z_{\max} - d_z)/\kappa_z)}{\sigma(z_{\max}/\kappa_z)}, \quad \psi_g = \frac{\sigma((0.8 - d_g)/\kappa_g)}{\sigma(0.8/\kappa_g)}, \quad c_{\text{surv}} = \beta (1 - \psi_z \psi_g)$$
  4. 将 $-0.02 \cdot (c_{\text{clr}} + c_{\text{surv}})$ 仅累加到训练正则通道 `channels[:, 3]`，完全保持评测协议、奖励与终止条件不变。
