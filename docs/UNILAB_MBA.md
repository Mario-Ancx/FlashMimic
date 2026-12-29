# UniLab 1.7.0 Manager-Based Architecture (MBA) Reference Guide

The **`mba`** branch is the standalone **UniLab 1.7.0 Manager-Based Architecture (`ManagerBasedRLEnv` / `ManagerBasedRLEnvCfg`)** reference implementation (replacing legacy naming; strictly UniLab's six-manager environment API — purely model-free with no learned world model) built directly on top of the latest `main` `flashmimic` core (`FlashSAC`, 4-channel `Vector-C51`, `SimBaV2 ResRMS`, `SIR-PER`, `ReplayMirrorTransform`, `PrototypeCriticalSampling`, 1.0 s 10-frame multiscale lookahead, `RobotSpec` for Unitree G1 29-DoF & EngineAI T800 25-DoF, `flashmimic-eval`, and the Unitree G1 ONNX / Sim2Sim / C++17 deployment pipeline).

---

## 1. Branch Scope: `mba` vs `main`

| Aspect | `main` (Production Engine) | `mba` (MBA Reference Branch) |
| :--- | :--- | :--- |
| **UniLab Base Class** | `unilab.base.torch_env.TorchEnv` (Direct) | `unilab.envs.ManagerBasedRLEnv` / `ManagerBasedRLEnvCfg` |
| **Physics Execution** | Fused Warp kernels + static step CUDA Graphs (`mjwarp`) | Standard six-manager UniLab lifecycle (`mjwarp` GPU or `mujoco` CPU) |
| **Registered UniLab Tasks** | `FlashMimicDirectG1Tracking`, `FlashMimicDirectT800Tracking` | Adds `FlashMimicMBAG1Tracking`, `FlashMimicMBAT800Tracking` |
| **Config Presets** | `configs/g1_*.yaml`, `configs/t800_default.yaml` | Adds `configs/g1_unilab_mba.yaml`, `configs/t800_unilab_mba.yaml` |
| **Observation / Action / Checkpoint ABI** | 1,749-D / 2,043-D (G1), 1,545-D / 1,879-D (T800), 4-ch rewards | **Layout-identical (`<= 1e-5` / `1e-6` numerical parity)** — G1 supports `flashmimic-eval`, `flashmimic-export`, `flashmimic-sim2sim`, and C++17 deploy; T800 supports MBA training, checkpoint restore, and `flashmimic-eval` CPU/GPU evaluation |
| **Published Wall-Clock Benchmarks** | **Research `TrainingEngine` ref.** (`1.50 h` `1× H200`, `3.00 h` RTX 5090, `1.50 h` RTX 4090 24 GB) | **Not measured** — see Honest Scope Note below |

> **Honest Scope Note**: All published GPU throughput, peak VRAM, wall-clock training times (`1.50 h` on `1× H200`, `3.00 h` train / `3.06 h` wall on RTX 5090, `1.50 h` / `19.24 GiB` peak on RTX 4090 24 GB), and full `129,430`-clip / `LAFAN1-862` benchmark numbers in `README.md` were measured on the research `TrainingEngine` with the frozen evaluation protocol (not re-run end-to-end on the public UniLab `1.7.0` Direct or MBA packaging trees). The `mba` branch provides `unilab==1.7.0` `ManagerBasedRLEnv` + `MuJoCoBackend` integration, exact term dimensions, strict preflight validation, and checkpoint/eval/G1-ONNX compatibility (note: executing real CPU physics tests inside `tests/test_unilab_mba.py` additionally requires `mjbatch-uni`; hosts without `mjbatch-uni` skip those 14 CPU physics tests automatically) and uses `progress_clock: updates` (`267,840` updates) without claiming unmeasured MBA GPU FPS or wall-clock figures. Default `FlashSAC` training (`flashmimic-train` / `TrainingRunner.run()`) requires an NVIDIA CUDA GPU and fails fast before constructing the MBA world when CUDA is unavailable; for CPU-only execution, use `flashmimic-eval --device cpu` for policy evaluation or construct `ManagerBasedRLEnv` with `sim_backend="mujoco"` directly for CPU physics and component checks.

---

## 2. Exact Architecture Mapping: MBA Managers ↔ Direct Core

Every FlashMimic MDP component from `main` (`src/flashmimic/engine/mdp.py`, `src/flashmimic/engine/sim.py`) is decomposed into standard UniLab 1.7.0 managers under `src/flashmimic/engine/unilab_mba/`:

| UniLab 1.7.0 Manager | MBA Implementation (`flashmimic.engine.unilab_mba`) | Direct Equivalent (`flashmimic.engine`) |
| :--- | :--- | :--- |
| **`CommandManager`** | `command.FlashMimicMotionCommand` / `FlashMimicMotionCommandCfg` | `TrainingEngine` clip/frame state, `Sampling` / `PrototypeCriticalSampling`, 10-frame lookahead, 25-step anchor window, 4-substep `<contact>` peak forces |
| **`ActionManager`** | `actions.ReferenceResidualJointPositionAction` / `ReferenceResidualJointPositionActionCfg` | `mdp.decode` cubic residual (`2.25u + 2.25u^3`), per-joint VFF (`kd/kp`), `±20` physical clip, optional T800 yaw clamp, optional 1-step delay DR |
| **`ObservationManager`** | `observations.*` under `actor` (8 terms, `history_length=10` + `UniformNoiseCfg`) and `critic` (13 terms, CSH `body_support` `history_length=4`) | `mdp.transition` Actor history + `TrainingEngine.critic_state` (1,749-D / 2,043-D G1; 1,545-D / 1,879-D T800) |
| **`RewardManager`** | `rewards.*` (`scale_rewards_by_dt=True`) aggregated via `REWARD_CHANNEL_INDEX` into `state.info["vec_rewards"]` `(N, 4)` | `TrainingEngine.rewards()` 4-channel Vector-C51 `(root, body, foot, reg) * 0.02` including `dual` / `dual_ee` fine terms and curriculum `acc_weight` |
| **`TerminationManager`** | `terminations.{motion_clip_end,supermimic_root_z,supermimic_gravity_z}` | `mdp.transition` unified height (`spec.root_z_error`), tilt (`> 0.8`), and clip-end horizon (matching Direct `TrainingEngine` training horizon; failure takes precedence over clip-end truncation in replay bootstrap masks) |
| **`EventManager`** | `events.{StratifiedGeomFriction,MassInertiaWristLoadAndComDR,randomize_startup_default_joint_bias,push_robot_root_velocity}` | `Engine.__init__` startup DR (64-bucket stratified friction, mass/inertia/wrist-load, torso CoM, `±0.01` rad default bias) + 4–6 s velocity push |

### Direct-Only Optimizations Intentionally Disabled in MBA Mode

To keep MBA behavior explicit and fail-closed (zero silent ignores), `config_schema.py`, `runner.py`, and `.agents/skills/flashmimic/scripts/check_contract.py` enforce that MBA configs (`flashmimic.engine: flashmimic.engine.unilab_mba` or `FlashMimicMBA*` tasks) set:
- `fast_env: false`, `fused_add_step: false`, `fast_pipeline: false`, `overlap_streams: false`
- `terrain_enabled: false` (analytical 12-box terrain co-training remains Direct-only)
- `motion_table_storage: cuda` (host-pinned UVA streaming remains Direct-only)
- Direct-only engine hooks (`hardware_dr`, `acceleration_gate`, `physics_feasible_dr`, `excitation_sampling`) unset or `enabled: false` across both `flashmimic.*` and `env.*` (use Direct mode `flashmimic.engine` for those hooks)

---

## 3. Installation, Validation & Usage

### Install

```bash
# GPU training (MJWarp + UniLab 1.7.0)
uv sync --extra mjwarp

# CPU MuJoCo MBA execution & local testing (includes mjbatch-uni via unilab[mujoco])
uv sync --extra mjwarp --extra mujoco
```

### 0-GPU Preflight Validation

```bash
# Validate G1 or T800 MBA preset via flashmimic-train (auto-selects --backend mba)
flashmimic-train \
  --config configs/g1_unilab_mba.yaml \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --source-core-sha256 "$FLASHMIMIC_SOURCE_CORE_SHA256" \
  --output-dir runs/g1_unilab_mba \
  --validate-only

# Or validate via the bundled Agent Skill contract verifier
python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_unilab_mba.yaml \
  --base-config configs/base.yaml \
  --allow-uniform-fallback \
  --require-runnable
```

### Launch MBA Training

```bash
# Unitree G1 29-DoF on UniLab ManagerBasedRLEnv (GPU MJWarp)
flashmimic-train \
  --config configs/g1_unilab_mba.yaml \
  --backend mba \
  --sim-backend mjwarp \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --source-core-sha256 "$FLASHMIMIC_SOURCE_CORE_SHA256" \
  --output-dir runs/g1_unilab_mba

# EngineAI T800 25-DoF on UniLab ManagerBasedRLEnv
flashmimic-train \
  --config configs/t800_unilab_mba.yaml \
  --backend mba \
  --sim-backend mjwarp \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --source-core-sha256 "$FLASHMIMIC_SOURCE_CORE_SHA256" \
  --output-dir runs/t800_unilab_mba
```

### Programmatic UniLab Registry Usage

```python
from unilab.base import registry
import flashmimic.registration  # registers Direct & MBA tasks

env = registry.make(
    "FlashMimicMBAG1Tracking",
    sim_backend="mujoco",  # or "mjwarp" on CUDA GPU
    num_envs=4,
    env_cfg_override={
        "motion_ref": motion_ref,
        "motion_ends": motion_ends,
        # Either bind a verified core_index + corpus order proof, pass an explicit sampler,
        # or opt explicitly into uniform fallback for smoke/component tests:
        "allow_uniform_fallback": True,
        "seed": 42,
    },
)
obs, info = env.reset()
state = env.step(actions)
vec_rewards = state.info["vec_rewards"]  # (num_envs, 4)
env.close()
```

### Evaluation & Deployment Scope

Checkpoints produced by MBA runs (`actor_ema.pt`, `actor_swa.pt`, `final.pt`) share the exact same observation/action schema as `main`:
- **Unitree G1 (29-DoF)**: supports full `flashmimic-eval` (CPU/GPU), `flashmimic-export` (static ONNX + Gate 1 parity), `flashmimic-sim2sim`, and the C++17 `unitree_rl_lab` controller.
- **EngineAI T800 (25-DoF)**: supports MBA training, checkpoint restoration, and `flashmimic-eval` CPU/GPU evaluation (`deploy/export_onnx.py`, `deploy/sim2sim_mujoco.py`, and the C++17 adapter remain strictly guarded for Unitree G1).
