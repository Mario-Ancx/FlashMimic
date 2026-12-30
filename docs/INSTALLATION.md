# Installation Guide

## Requirements

- **OS**: Linux (x86_64) for CUDA GPU training/evaluation (`MJWarp` + Triton); macOS/Linux supported for CPU unit tests, 0-GPU contract verification, native CPU MuJoCo evaluation, ONNX export, and native CPU MuJoCo Sim2Sim verification.
- **Python**: `>= 3.11, < 3.14`
- **GPU**: NVIDIA GPU with a CUDA 13.x-compatible driver (`24–141 GB` VRAM):
  - `>= 96 GB` (e.g., H200 141 GB / RTX PRO 6000 96 GB): full GPU-resident BONES-SEED training (`configs/g1_default.yaml`: `~94.45 GiB` archived config VRAM estimate covering the `42.49 GiB` motion table, FP16 replay ring, and simulation/learner buffers; `1.50 h` on 1×H200; optional fast `10 min` / `15 min` presets `configs/g1_h200_10m.yaml` at `110.4 GiB` and `configs/g1_h200_15m.yaml` at `124.6 GiB` peak VRAM on H200 141 GB).
  - `45–95 GB` (e.g., NVIDIA L40S 45 GiB / RTX 4090 48 GB / A100-80GB / H100-80GB): host-pinned UVA workstation presets (`>= 96 GiB` host RAM recommended + `ulimit -l unlimited` for 6,144-env UVA staging). `configs/g1_l40s_45gb.yaml` is verified on L40S 45 GiB (`230,850` updates in `4.87 h`, `40.19 GiB` peak VRAM, `99.988%` Uni / `95.064%` Strict / `8.36 mm` L / `56.2 mm` Drift / `64.97%` LAFAN1 Strict / `1.32 ms` CPU); `configs/g1_rtx4090_48gb.yaml` remains an unmeasured 48 GB template (`230,850`-update horizon, `~4–4.5 h` expected; archived earlier-recipe envelopes measured `41.18–41.29 GiB` VRAM on 45–48 GB GPUs).
  - `32–44 GB` (e.g., RTX 5090 32 GB): host-pinned UVA preset (`configs/g1_rtx5090_32gb.yaml`, `27.1 GiB` peak VRAM, settled `180 min` / `226,800`-update schedule, EMA `4,912`; requires `>= 64 GiB` minimum host RAM + `ulimit -l unlimited`).
  - `24–31 GB` (e.g., RTX 4090 24 GB / RTX 3090 24 GB / A10 24 GB): host-pinned UVA presets (`configs/g1_rtx4090_24gb.yaml`, settled `90 min` / `74,250`-update schedule, EMA `1,608`; final `1.50 h` iso-wall-clock paper run reached `19.24 GiB` peak VRAM, `1.35 ms` CPU; settled extended `267,840`-update run reached `19.21 GiB` peak VRAM in `6.11 h`, `94.72%` Strict, `1.14 ms` CPU; optional fast `10 min` / `15 min` presets `configs/g1_rtx4090_10m.yaml` & `configs/g1_rtx4090_15m.yaml` fit inside `< 20 GiB` peak VRAM via `compact_replay` and `gpu_ref_cache_frames: 64`; single-copy host-pinned UVA table requires `>= 64 GiB` minimum host RAM + `ulimit -l unlimited`).
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (`>= 0.5`) recommended.

---

## 1. Standard Installation (100% Official PyPI — Zero Git Forks)

FlashMimic depends exclusively on official PyPI releases pinned in [`pyproject.toml`](../pyproject.toml) — no external git forks or custom patches are required:

- `unilab==1.7.0` (official PyPI)
- `unisim-core==2.11.1` (official PyPI)
- `mujoco>=4.1.0,<4.3` and `mujoco-warp>=4.1.0,<4.3` (via `uv sync --extra mjwarp`)

Install with full MJWarp + UniLab Direct support:

```bash
git clone https://github.com/caozx1110/FlashMimic.git
cd FlashMimic
uv sync --extra mjwarp
```

For CPU-only development, 0-GPU preflight checks, ONNX export, and native CPU MuJoCo Sim2Sim verification (without `mujoco-warp` / `warp`):

```bash
uv sync
```

To also install the optional pure-CPU interactive Viser browser viewer (`deploy/sim2sim_viser.py`):

```bash
# Keep MJWarp + Warp installed alongside Viser (recommended on GPU hosts)
uv sync --extra mjwarp --extra viewer

# Or CPU-only viewer environment (omitting --extra mjwarp removes MJWarp/Warp)
uv sync --extra viewer
```

Minimal container / bare-OS prerequisites:
- **GPU training (Triton JIT)**: install a C compiler and Python development headers matching your active Python ABI (e.g., `build-essential` and `python3.12-dev` on Ubuntu 24.04) to avoid `fatal error: Python.h: No such file or directory` on the first Triton compile.
- **C++17 deployment unit tests (`make cpp-test`)**: install `make`, `g++`, `pkg-config`, and `libyaml-cpp-dev`. Run Python helper scripts inside the project virtual environment (`uv run ...`).

Verify installation (with `mjwarp` extra to cover the full CPU test suite):

```bash
uv run --extra mjwarp pytest -q -m "not cuda"
```

(On a minimal CPU-only `uv sync` install without `--extra mjwarp`, `uv run pytest -q -m "not cuda"` skips Warp/MJWarp-specific unit tests automatically via `pytest.importorskip`.)

> **CUDA 13 toolkit note**: When `flashmimic-train` or `flashmimic-eval` runs with CUDA 13 PyTorch wheels on hosts without a system-wide CUDA 13 toolkit, `flashmimic.runtime.ensure_cuda_home_for_torch()` automatically points `CUDA_HOME` at the environment's pip-installed `nvidia/cu13` package so Triton/NVRTC compilation succeeds out of the box. Set `FLASHMIMIC_PRESERVE_CUDA_HOME=1` to keep a custom host `CUDA_HOME`.

---

## 2. External Robot Meshes, Optional EMR Retargeting & Textures

Robot MJCF kinematic/collision templates for **Unitree G1 (29-DoF)** (`src/flashmimic/assets/g1/`) and **EngineAI T800 (25-DoF)** (`src/flashmimic/assets/t800/`) are bundled directly in this repository, and all CPU data-preparation FK commands (`flashmimic-prepare-data build|from-joints|lafan1|retarget-t800`) run mesh-free without external mesh files.

Binary 3D visual meshes and textures (used for GPU training scenes, interactive Viser visualization, and offline rendering) are **not** redistributed in this repository. Provide local asset directories via environment variables or `--mesh-dir`:

- **Unitree G1 (29-DoF)**: `export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes` (directory directly containing `pelvis.STL` and G1 `*.STL` visual meshes from official Unitree G1 URDF/MJCF releases such as `unitreerobotics/unitree_ros` / `unitree_rl_lab`). If unset, FlashMimic automatically queries UniLab's built-in robot asset hub (`robots/g1/assets`).
- **EngineAI T800 (25-DoF)**: `export FLASHMIMIC_T800_MESH_DIR=/path/to/t800/meshes` (directory directly containing `*.obj` meshes, with textures in the sibling directory `/path/to/t800/texture/*.png` from the official EngineAI T800 SDK matching `src/flashmimic/assets/t800/assets.xml` and `t800_sonic.xml`).
- **Optional EngineAI T800 SMPL-X Retargeting**: Only required if running `flashmimic-prepare-data retarget-t800` from scratch — install unmodified upstream `Beat-in-our-hearts/EMR` (`>=0.2.7`, including `0.2.10+`) and CPU `jax` into a dedicated retargeting environment (`emr`/`jax` are imported lazily and are not required for base `flashmimic` installs). Standard Python `.pkl` SMPL files load with stdlib `pickle`; install optional `joblib` only when reading joblib-compressed upstream SMPL archives.
