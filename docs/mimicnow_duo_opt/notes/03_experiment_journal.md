# 03. 实验过程日志（Experiment Journal）

## 2026-12-30

### 阶段 1：代码拉取、环境核查与数据集准备

1. **仓库克隆**：拉取 `https://github.com/caozx1110/FlashMimic`（commit `633b8c9fbe794e2746cf5aff966f46e9066b1a36`）至 `/home/ancx/mimic/FlashMimic`。
2. **算力与驱动核查**：
   - **A800 服务器（`172.29.17.45`）**：8× NVIDIA A800-SXM4-80GB（GPU 2/3/4/7 空闲）、128 核 Xeon 8358P、1 TB RAM；但主机 NVIDIA 驱动为 `550.54.14`（CUDA 12.4）。由于 `flashmimic==0.2.0` 依赖 `mujoco-warp>=4.1.0` -> `warp-lang==1.20.1`（要求 CUDA Driver >= 13.0）及 `torch==2.14.1+cu130`，A800 上无法初始化 CUDA 13 设备，因此将 A800 用作 128 核 CPU 数据预处理与全量 CPU 回归测试节点。
   - **本机工作站**：`NVIDIA GeForce RTX 5070 Ti (16 GiB, sm_120)`，驱动 `595.112.07`（CUDA 13.2），原生完全支持 `torch 2.14.1+cu130` + `mujoco 4.1.0` + `mujoco-warp 4.1.0` + `warp-lang 1.20.1`。
3. **数据集与网格资产**：
   - **BONES-SEED**（`bones-studio/seed`）为 HuggingFace Gated 数据集，当前无已授权 HF token，暂无法直接拉取原始归档。
   - **LAFAN1-G1**（`lvhaidong/LAFAN1_Retargeting_Dataset`）：公开可拉取全部 40 条 30 Hz G1 动作 CSV。在 128 核服务器上通过 `flashmimic-prepare-data lafan1 --mode both --strict-canonical --mmap` 构建标准 50 Hz 动作库并生成 `core_index.json`：
     - `windows862`：862 条 10 s 窗口（431,000 帧），128 个原形；
     - `full40`：40 条完整长序列（441,120 帧，单条最长 13,654 步 ≈ 4.5 分钟），16 个原形。
   - **Unitree G1 STL 网格**：从 `unitreerobotics/unitree_ros`（`robots/g1_description/meshes`，171 个 STL）稀疏拉取至 `/home/ancx/mimic/assets/unitree_ros/robots/g1_description/meshes`，通过 `FLASHMIMIC_G1_MESH_DIR` 传入。

### 阶段 2：代码实现与 0-GPU 回归验证

- 新增模块：
  - `src/flashmimic/engine/carried_state.py`
  - `src/flashmimic/engine/clearance_barrier.py`
  - `src/flashmimic/engine/screening.py`
- 扩展模块：
  - `src/flashmimic/engine/motion.py`（Warp Marsaglia-Tsang Beta Thompson Sampling + `inject_screening_results`）
  - `src/flashmimic/engine/sim.py`（无缝接入 `CarriedStateCache` & `ClearanceBarrier`）
  - `src/flashmimic/engine/runner.py` & `cli/train.py`（周期性 `ForwardPhysicsScreener` 调度与实时监控日志）
  - `src/flashmimic/config_schema.py`（允许新 opt-in 字段通过 schema 校验）
- 新增配置：
  - `configs/g1_rtx5070ti_16gb_base.yaml`（16 GB 消费卡 5 min 基线）
  - `configs/g1_rtx5070ti_16gb_opt.yaml`（等预算、等显存完整优化版）
  - `configs/g1_mimicnow_opt.yaml`（面向 H200 / 129k BONES-SEED 的完整优化旗舰模板）
- 回归验证：
  - 新增 `tests/test_mimicnow_duo_optimizations.py`（5/5 通过）
  - 全量 CPU 测试套件 `pytest -q -m "not cuda"`：**176 passed, 1 skipped, 0 failed**
  - 三份新配置均通过 `.agents/skills/flashmimic/scripts/check_contract.py config ... --require-runnable` 校验。

### 阶段 3：本机 RTX 5070 Ti 受控对比实验

#### 实验 `E0`：Baseline (`configs/g1_rtx5070ti_16gb_base.yaml`, `seed=42`, 5 min)
- **训练统计**：`pure_train_elapsed_s = 300.73 s`，`env_steps = 4,302`，`updates = 8,604`，`FPS = 58,593.5`，`UPS = 28.61`，Peak VRAM = `6.37 GiB`，`actor_skips = 0`。
- **评测结果（EMA 权重，`pd_aligned=true`）**：
  - `LAFAN1-862` SuperMimic：**751 / 862 (87.123%)**，失败 `111` 条，`mpjpe_l = 47.19 mm`，`drift = 470.32 mm`
  - `LAFAN1-862` Strict：**252 / 862 (29.234%)**，失败 `610` 条，`mpjpe_l = 47.16 mm`，`drift = 469.11 mm`
  - `LAFAN1-full40` SuperMimic：**17 / 40 (42.50%)**，失败 `23` 条，`body_local_m = 28.96 mm`，`drift = 1544.43 mm`

#### 实验 `E1`：Full Opt v1 (`configs/g1_rtx5070ti_16gb_opt.yaml`, `seed=42`, 5 min) —— 重要诊断性负结果！
- **首次启动调试发现**：`Sampling.__init__` 早于 `Engine.__init__` 执行，首次开启 GPU Warp Thompson Sampling 时需在 `Sampling.__init__` 中按需触发 `wp.init()`，已修复（`motion.py`）。
- **训练统计**：`pure_train_elapsed_s = 300.71 s`，`env_steps = 3,987`，`updates = 7,974`（比基线少 `630` 次更新，`-7.3%`），`FPS = 54,307.9`，`UPS = 26.52`，Peak VRAM = `6.09 GiB`，`actor_skips = 0`。4 轮筛查（`t=34%, 50%, 70%, 86%`）耗时 `~5.0 s/轮`（共 `~20.3 s`），活体策略筛查失败数从 `695 -> 285 -> 176 -> 128`。
- **评测结果（EMA 权重，`pd_aligned=true`）**：
  - `LAFAN1-862` SuperMimic：**740 / 862 (85.85%)**，vs 基线 `751 / 862 (87.12%)`（`-11` 条 / `-1.28 pp`）；共通过 730 条上 `L = 44.52 mm` vs 基线 `35.61 mm`（`+8.91 mm` 明显劣化！），`Drift = 559.7 mm` vs `488.4 mm`。
  - `LAFAN1-862` Strict：**178 / 862 (20.65%)**，vs 基线 `252 / 862 (29.23%)`（`-74` 条 / `-8.58 pp`）。
- **根因深度诊断（非常关键的技术报告发现！）**：
  1. **24 对胶囊体求和导致的屏障过惩罚**：`clearance_barrier` v1 对左右腿 24 对胶囊体在 4 cm 裕度内逐对求和（`leg_weight=0.35`），导致正常窄站距步态/舞蹈时多对胶囊同时触发、在正则通道 `channels[:, 3]` 注入过强惩罚，迫使机器人外八/张腿行走，直接抬高局部误差 `+8.9 mm`！（对照 MimicNow Eq. 4：其是对两腿**最小距离**取单标量惩罚，而非 24 对求和；且在 MFRL 中直接加在 reward 里会影响 critic 值函数分布，必须控制幅度和裕度。）
  2. **1 帧相位偏移 Bug + 早期陈旧状态污染**：`CarriedStateCache.record_boundaries` v1 错误绑定了 `engine.old_frame`（step 前帧）配对 `engine.q/v`（step 后状态），造成 1 帧相位错位；同时缓存 `C` 从 `t=0` 即开始写入早期未收敛策略的劣质漂移状态，从未清库，导致后期 `75%` 的中段重置反复恢复陈旧劣质状态（日志中可见 `ep_len` 在 150s 后从 `196.8` 倒退回 `173.1`）。
  3. **过早启动筛查与 Top-K 过度截断**：在 `30%` 进度（策略尚未学会基础跟踪，695/862 条失败）即启动全库筛查并灌入 `30%` 分支重置 + `thompson_pool_k=512` 截断，干扰了前中期通用表征学习；且筛查内循环每步存在 `.any()` / `torch.nonzero()` 主机同步，导致 862 条筛查耗时 `5.0 s/轮`。
- **针对性修复（v2）**：
  1. 修复 `carried_state.py` 绑定 `engine.frame` 消除 1 帧相位错位；增加 CUDA-Graph 安全的 `start_frac` 门控（稳定后才启用，默认 `0.50`）以及每次筛查前清空陈旧边界缓存 `clear_boundary_cache()`。
  2. 将 `clearance_barrier.py` 改为严格遵循 MimicNow 的**单标量最小腿距**（`max_k (w_k * h_k)`），裕度收紧至 `2.5 cm`、权重降至 `0.20`、默认 `survival_beta=0.0`。
  3. 将 `screening.py` 重构为**内循环零主机同步**（GPU 静态 `harv_*` 缓冲向量化捕获，每 50 步才检查早停）+ 单批次 `batch_size=1024`，大幅压低筛查时间开销。
  4. 启动严格单因素消融矩阵 `E2`（仅 Thompson + 后期零同步筛查）、`E3`（`E2` + 修复版 Carried-State）、`E4`（仅修复版单最小腿距屏障）定位每项的净贡献。

#### 实验 `E2` / `E3` / `E4`：5 分钟严格单因素消融（`seed=42`，EMA，`LAFAN1-862`）

| 实验 | 变体 | Updates / UPS | 筛查耗时/轮 | 862 Uni (%) / Fails | 862 Strict (%) | 共通过 `L` (mm) vs `E0` | 结论与机制定位 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`E0`** | Baseline | `8,604 / 28.61` | — | `87.12%` (`111f`) | `29.23%` (`252`) | `35.61` (基准) | 基准线 |
| **`E2`** | `TS(t=0)` + 零同步后期筛查 (`0.50`) | `~8,380 / 27.95` | **`2.65 s`** | `85.96%` (`121f`, `-10`) | `28.77%` (`248`, `-4`) | `37.19` (`+1.11`) | 零同步筛查提速 ~2×；但 `t=0` 启用 Beta TS 在欠收敛早期引入额外抽样方差（`-10` 条） |
| **`E3`** | `E2` + 修复版 Carried-State & 分支池 | `~8,360 / 27.87` | **`2.66 s`** | **`87.01%` (`112f`, `-1`)** | `28.54%` (`246`, `-6`) | `38.71` (`+2.10`) | **Carried-State 在 `E2` 基础上净救回 +9 条动作**，少 ~250 次更新几乎追平 `E0` |
| **`E4`** | 仅单最小腿距屏障（`2.5cm, w=0.20`） | `8,560 / 28.46` | — | `86.89%` (`113f`, `-2`) | **`29.35%` (`253`, `+1`)** | `37.41` (`+1.37`) | 彻底消除 `E1` 的 `+8.91 mm` 退化；但因 MJWarp 已具精确自碰撞力，额外软屏障在纯 MFRL 中近中性 |

- **关键科学洞察（可直接写入技术报告核心章节）**：
  1. **为什么 MimicNow 的可靠区域屏障在纯 MFRL 中近中性？** MimicNow 依赖学习型世界模型做 BPTT，自碰撞时代理梯度余弦相似度从 `0.600` 骤降至 `0.272`，故必须用几何屏障把 rollout 挡在碰撞外；而 FlashMimic 直接在刚体物理 MJWarp 内执行 model-free RL，真实接触冲量无代理失真，若对 24 对胶囊求和会严重干扰窄站距跟踪（`E1` `+8.91 mm`），改用单最小腿距后影响收敛到近中性（`E4` Strict `+1`、Drift `-2.5 mm`、Uni `-2`）。
  2. **为什么早期全库筛查/TS 在欠收敛期不占优？** 5 分钟 `E0` 仅完成 8,604 次更新、仍有 111 条（13%）失败，尚未进入 MimicNow/MimicDuo 瞄准的 **96–99%+ 稀疏残余长尾区间**；同时 `t=0` 启用 Beta TS 带来了 `-10` 条早期方差税，而被修复后的 `Carried-State + Pre-Failure Branch Pool` 净拉回 `+9` 条。

#### 实验 `E5` 与 `E6a vs E6b`：机制区间验证与 16 GB 高吞吐稀疏长尾清零（`seed=42`，EMA，`LAFAN1-862`）

1. **实验 `E5`（5 min `E0` 骨干 + 去早 TS 噪声 + 后期零同步筛查 & Carried-State）**：
   - 训练统计：`pure_train_elapsed_s = 300.75 s`，`updates = 8,386`（`UPS = 27.88`），`Peak VRAM = 6.09 GiB`，3 轮筛查平均 `2.67 s/轮`。
   - 评测结果：`862 Uni = 738/862 (85.61%, 124f)`，`862 Strict = 250/862 (29.00%)`，全库漂移降至 `458.14 mm`（较 `E0` `470.32 mm` 降 `-12.2 mm`）。
   - **机制定位**：确认在 `5 min` 欠收敛区间（`E0` 仅 8,604 updates、111 条 / 13% 失败），制约上限的是**总梯度更新数与全局探索预算**；将 18% 重置集中在仍占 13% 的失败分支上会略微挤压尚未学熟样本的更新频次。
2. **实验 `E6a`（Fast-16G Baseline, 8 min, `E=6144, B=4096, UTD=3, lr=7.5e-4, critic_lr_scale=1.28, tau=0.045, per_channel_weights=[1.35, 1, 1, 1]`）**：
   - 训练统计：`pure_train_elapsed_s = 480.90 s`，`updates = 12,900`（`UPS = 26.82`，`FPS = 54,937`），`Peak VRAM = 7.81 GiB`，`actor_skips = 0`。
   - 评测结果：`862 Uni = 807/862 (93.62%, 55f)`，`862 Strict = 413/862 (47.91%)`，全库 `L = 32.72 mm`，`Drift = 280.80 mm`，`bodyori = 11.42°`，`PCK@50 = 83.94%`。
   - **作用**：仅占用 `7.81 GiB`（< 16 GB 卡一半显存），将 5 min 原版基线从 `87.12% / 29.23%` 大幅推进至 **`93.62% / 47.91%`**，成功跨入 MimicNow / MimicDuo 所针对的**高覆盖稀疏残余长尾区间（失败率 ~6%）**！
3. **实验 `E6b`（Fast-16G + 后期零同步筛查 `start_frac=0.55` + 相位对齐 Carried-State & 分支池，严格同 8 min 预算）**：
   - 训练统计：`pure_train_elapsed_s = 480.84 s`，`updates = 12,726`（仅比 `E6a` 少 1.35% 更新），`Peak VRAM = 7.82 GiB`（**仅多 `0.008 GiB` = 8 MiB**！），3 轮全库 862 条零同步前向物理筛查耗时仅 **`2.76 s/轮`**（总计 `~8.3 s`，占 8 min 的 `1.7%`）；第 3 轮活体筛查失败已压至 `65` 条，捕获 `191` 个失败前分支态、缓存 `5,126` 个 1 秒边界态、累计触发 `5,559` 次携带态边界重置与 `8,178` 次失败前分支重置。
   - **头对头评测胜出（`E6b` vs `E6a`，同 `seed=42`，EMA，`pd_aligned=true`）**：
     - **`LAFAN1-862` SuperMimic**：**`819 / 862 (95.01%, 43 fails)` vs `807 / 862 (93.62%, 55 fails)`** -> **净减少 `-21.82%` 残余失败（`+12` 条 / `+1.39 pp`，净修复 `16` 条 vs 仅 `4` 条回退）**！
     - **全库及配对局部追踪精度同步提升**：全库 `L = 31.25 mm` vs `32.72 mm`（`-1.47 mm`）；共同通过的 803 条配对子集上 `L = 27.67 mm` vs `27.88 mm`（`-0.21 mm`），身体朝向误差 `11.01°` vs `11.42°`（`-0.41°`），`PCK@50 = 83.97%` vs `83.94%`。
     - **相比原版 `E0` 综合收益**：`87.12% (111f) -> 95.01% (43f)`（**`-61.26%` 失败，修复 `68` 条 / `0` 条回退**），共通过 751 条 `L`: `36.92 -> 24.87 mm`（`-12.05 mm`），`Drift`: `493.4 -> 285.3 mm`（`-208.1 mm`），`Strict`: `29.23% -> 47.33%`（`+18.10 pp`）。

- **核心机制结论（Phase-Transition / Regime Dependence 发现）**：
  - 全库物理筛查 + 携带状态分支重练具有清晰的**区间相变特性**：在早期欠收敛（`~87%` 覆盖、`>10%` 失败）阶段它受限于总更新数而不占优（`E2/E5`）；一旦主干策略迈入高覆盖稀疏长尾区间（`>93%` 覆盖），在后半程（`start_frac=0.55`）开启零同步前向物理筛查与相位对齐的 Carried-State 分支池，仅需 `1.7%` 时间与 `8 MiB` 显存开销，即可将残余失败削减 **`-21.82%`**，同时不损甚至改善局部追踪精度。

#### 阶段 4：长程泛化（`LAFAN1-full40`）与独立双随机种子验证（`seed=42, 43`，EMA，`pd_aligned=true`）

1. **独立双随机种子稳健复现（`LAFAN1-862` SuperMimic）**：
   - **`seed=42`**：`E6a = 807/862 (93.62%, 55f)` vs **`E6b = 819/862 (95.01%, 43f)`**（**`-21.82%` 失败**，修复 `16` / 回退 `4`，共通过 803 条 `L`: `27.88 -> 27.67 mm`，`bodyori`: `11.42° -> 11.01°`）。
   - **`seed=43`**：`E6a = 803/862 (93.16%, 59f)` vs **`E6b = 819/862 (95.01%, 43f)`**（**`-27.12%` 失败**，修复 `21` / 回退 `5`，共通过 798 条 `L`: `28.03 -> 27.91 mm`，共通过漂移 `284.7 -> 283.2 mm`，`bodyori`: `11.46° -> 11.33°`，`PCK@50`: `83.51% -> 83.77%`）。
   - **2-Seed 汇总（`mean ± std`）**：
     - **`E6a` Baseline**：`93.39% ± 0.23%`（`57.0 ± 2.0` fails），全库 `L = 33.03 ± 0.31 mm`
     - **`E6b` Opt v2**：**`95.01% ± 0.00%`**（**`43.0 ± 0.0` fails**，**平均削减 `-24.56%` 残余失败 / `+1.62 pp`**），全库 `L = 31.85 ± 0.60 mm`（`-1.18 mm`）
     - 两颗种子峰值显存均仅增 **`+0.008 GiB`（`7.812 -> 7.820 GiB`）**，单轮全库筛查稳定在 **`2.76–2.78 s`**。
2. **超长序列抗漂移泛化（`LAFAN1-full40`，最长 13,654 步 ≈ 4.5 分钟）**：
   - **`seed=42`**：`E6a = 25/40 (62.50%)` vs **`E6b = 28/40 (70.00%)`**（**`+7.50 pp` / `-20.0%` 失败，修复 `3` / 回退 `0`**；共通过 25 条全局漂移大幅降低 **`-126.2 mm`**：`1467.5 -> 1341.3 mm`）。
   - **`seed=43`**：`E6a = 25/40 (62.50%)` vs **`E6b = 25/40 (62.50%)`**（持平；全库全局漂移降低 **`-106.5 mm`**：`1341.5 -> 1235.0 mm`）。
   - **2-Seed `full40` 汇总**：`E6a = 62.50% ± 0.00%`（漂移 `1301.5 mm`）vs **`E6b = 66.25% ± 3.75%`**（**`+3.75 pp`**，漂移 **`1213.1 mm` / `-88.4 mm`**）。
3. **跨种子失败重叠分析（对应 MimicNow Table II）**：
   - **`E6a` (`s42` ∩ `s43`)**：`s42 = 55f`、`s43 = 59f`，**跨种子交集（顽固共同失败）= `47` 条**，并集 `67` 条，单种子随机漏学 `20` 条（占并集 `29.9%`）。
   - **`E6b` (`s42` ∩ `s43`)**：`s42 = 43f`、`s43 = 43f`，**跨种子交集从 `47 -> 33` 条（`-29.8%`！）**，并集从 `67 -> 53` 条（`-20.9%`），同时跨种子存活率方差压到 `0.00%`。说明后期全库物理筛查 + 失败前 Carried-State 分支重练不仅清除了随机漏学，还直接攻克了 `14` 条双基线种子都会稳定摔倒的顽固高难动作。

#### 阶段 5：16 分钟等效 RTX 4090-10m 预算冲刺对照（`E7a` vs `E7b`，`replay_buffer_n=160`，`seed=42`）
- **显存边界实测**：本机 16 GB 桌面卡实测 `15.44 GiB` 总可用显存中，桌面占 `~2.0 GiB` + Warp MJWarp（`E=6144`）占 `~1.93 GiB`；`R=256` 在 PyTorch 回放池分配时差 `16 MiB` 触发 OOM，`R=192` 仅剩 `544 MiB` 自由显存（不足以安全容纳 `E7b` 1024-env 临时筛查引擎）。最终定为 `replay_buffer_n=160`（回放容量提升 `+25%` 至 `983k` transitions，且保留 `~1.9 GiB` 显存安全余量）。
- **`E7a` Baseline（16 min, `R=160`, `seed=42`）**：
  - 训练统计：`pure_train_elapsed_s = 960.8 s`，`updates = 27,000`（`UPS = 28.10`，`FPS = 57,551`，已超过官方 RTX 4090 10 分钟的 `24,900` 次更新），`Peak VRAM = 9.002 GiB`。
  - 评测结果（EMA，`pd_aligned=true`）：`862 Uni = 855/862 (99.19%, 7f)`，`862 Strict = 544/862 (63.11%)`，`L = 21.53 mm`，`Drift = 197.81 mm`；`full40 Uni = 34/40 (85.00%, 6f)`，`L = 22.87 mm`，`Drift = 917.8 mm`。
- **`E7b` Opt v2（16 min, `R=160`, `start_frac=0.50`, `interval_frac=0.12`, `seed=42`）**：
  - 训练统计：`pure_train_elapsed_s = 960.8 s`，`updates = 26,790`（`UPS = 27.88`），`Peak VRAM = 9.013 GiB`（仅 `+11 MiB`）；5 轮全库 862 条零同步前向物理筛查耗时 `2.68–2.85 s/轮`（总计 `13.67 s` = `1.42%` 墙钟），活体筛查失败单调递减：`81 → 53 → 23 → 13 → 11`。
  - 评测结果（EMA，`pd_aligned=true`）：
    - `862 Uni = 855/862 (99.19%, 7f)`（与 `E7a` 持平，互有 3 条修复/回退），**全库全局漂移优于基线（`191.62` vs `197.81 mm`，`-6.19 mm`；配对 852 条 `191.76` vs `197.18 mm`）**；
    - **`full40` 超长序列继续胜出**：**`35/40 (87.50%, 5f)` vs `34/40 (85.00%, 6f)`（`+2.50 pp` / `-16.7%` 失败）**；
    - `862 Strict = 517/862 (59.98%)` vs `544/862 (63.11%)`（`-3.13 pp`）。
- **深度根因诊断（固定 `branch_prob` 在极饱和小语料下的过采样效应）**：
  - 第 4–5 轮筛查时失败片段已降至仅 `11–13` 条（占全库 `1.3%`），但固定 `branch_prob = 0.18` 仍将 18% 的所有训练重置集中投入到这 11 条片段（相当于 `~14×` 过采样），挤占了其余 851 条动作在余弦 LR 末期的精细打磨预算（导致 `Strict -3.13 pp` / 共通过 `L +0.42 mm`）；同时在小语料 `N_clips (862) ≪ num_envs (6,144)` 下，基线已高频覆盖全部片段。
  - **工程改进结论**：下一代大规模（`129k` BONES-SEED）及长预算部署应采用**失败率自适应分支比例 `branch_prob_eff = min(p_max, k · |F| / N_clips)`**（当失败率 `> 5%` 时保持 `0.18` 全速清零，当失败率 `< 2%` 时自动衰减至 `0.02–0.05` 以兼顾 `Strict` 精细打磨）。

#### 阶段 6：最终数据归档与验证
- 自动脚本 [tables/generate_summary_tables.py](../tables/generate_summary_tables.py) 已从原始 `eval_summary.json` / `clock.json` / `progress.json` / `per_clip.csv` 生成 [tables/summary_results.csv](../tables/summary_results.csv) 与 [tables/summary_results.md](../tables/summary_results.md)。
- 全部 32 份归档评测 JSON 均通过 `check_eval.py --require-pd-aligned`；全部新/改配置均通过 `check_contract.py --require-runnable`；全量 CPU 测试套件 `176 passed, 1 skipped, 0 failed`。
