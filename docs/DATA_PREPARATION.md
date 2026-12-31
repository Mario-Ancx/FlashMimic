# Data Preparation Guide (From Scratch / Zero-to-One)

This guide covers the complete **Zero-to-One** path from **upstream public datasets & robot assets** to verified **50 Hz `.npz` motion stores**, contiguous **global `mmap` sidecars**, **zero-leakage actor splits**, **4,096-prototype `core_index.json`**, **EngineAI T800 EMR retargeting**, **analytical 12-box terrain packs**, and **50 Hz binary deployment packs (`.bin`)**.

> **Licenses & Redistribution Policy**: No raw third-party motion capture frames, robot mesh binaries, or pretrained checkpoints are committed to this repository. Obtain upstream datasets (BONES-SEED, LAFAN1, GRAIL) and optional 3D visual meshes separately under their respective licenses (see [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md)). Bundled JSON manifests under `configs/data/` contain **pure clip/actor IDs and metadata only**.

---

## 0. Bundled Robot MJCFs & Optional 3D Visual Meshes

| Robot | Bundled MJCF XML (kinematics + collisions) | Optional 3D Visual Meshes (for Viser / rendering / GPU training scenes) |
| :--- | :--- | :--- |
| **Unitree G1 (29-DoF)** | `src/flashmimic/assets/g1/g1_flashmimic.xml` & `scene_flashmimic.xml` | Auto-resolved via `unilab` asset hub (`robots/g1/assets`), or set `FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes` (official Unitree G1 `pelvis.STL` + `*.STL` meshes from `unitreerobotics/unitree_ros` / `unitree_rl_lab`) |
| **EngineAI T800 (25-DoF)** | `src/flashmimic/assets/t800/t800_sonic.xml` & `assets.xml` | Set `FLASHMIMIC_T800_MESH_DIR=/path/to/t800/meshes` (`*.obj` meshes + sibling `../texture/*.png` from official EngineAI T800 URDF/MJCF SDK) |

> **Zero-Mesh Data Preparation**: `flashmimic-prepare-data build`, `from-joints`, `lafan1`, and `retarget-t800` strip visual mesh tags in memory from the bundled MJCFs so forward kinematics runs cleanly on CPU without downloading external `.STL`/`.obj` files.

---

## 1. Canonical Motion Clip & Manifest Schema

Every clip `.npz` validated by `flashmimic-prepare-data mmap` / `verify` contains scalar `int32` `fps = 50` plus all **14** `float32` arrays (`robot_field_shapes_for_spec(spec)` + `SMPL_SHAPES`), with `T >= 3` frames aligned to any registered `RobotSpec`:
- **Unitree G1 (29-DoF)**: `spec = G1` (`D = 29`, 14 tracked bodies `pelvis` .. `right_wrist_yaw_link`).
- **EngineAI T800 (25-DoF)**: `spec = T800` (`D = 25`, 14 tracked bodies `LINK_BASE` .. `LINK_WRIST_END_R`).

| Array Key | Shape | Dtype | Description |
| :--- | :---: | :---: | :--- |
| `fps` | `()` (scalar) | `int32` | Control frame rate (must equal `50`) |
| `root_pos` | `(T, 3)` | `float32` | Root world position (m) |
| `root_quat` | `(T, 4)` | `float32` | Root world quaternion (`wxyz`, unit norm) |
| `root_lin_vel_w` | `(T, 3)` | `float32` | Root world linear velocity (m/s) |
| `root_ang_vel_w` | `(T, 3)` | `float32` | Root world angular velocity (rad/s) |
| `joint_pos` | `(T, D)` | `float32` | Reference joint angles (rad, canonical SDK order; `D=29` G1 / `D=25` T800) |
| `joint_vel` | `(T, D)` | `float32` | Reference joint velocities (rad/s; `D=29` G1 / `D=25` T800) |
| `body_pos_w` | `(T, 14, 3)` | `float32` | Tracked body world positions (m) |
| `body_quat_w` | `(T, 14, 4)` | `float32` | Tracked body world quaternions (`wxyz`, unit norm) |
| `body_lin_vel_w` | `(T, 14, 3)` | `float32` | Tracked body world linear velocities (m/s) |
| `body_ang_vel_w` | `(T, 14, 3)` | `float32` | Tracked body world angular velocities (rad/s) |
| `smpl_joints` | `(T, 24, 3)` | `float32` | Paired SMPL 24-joint positions (zeros if `has_smpl: false`) |
| `smpl_pose` | `(T, 72)` | `float32` | Paired SMPL pose vector (zeros if `has_smpl: false`) |
| `smpl_transl` | `(T, 3)` | `float32` | Paired SMPL translation (zeros if `has_smpl: false`) |
| `smpl_root_quat_w` | `(T, 4)` | `float32` | Paired SMPL root quaternion (`wxyz`; identity `[1,0,0,0]` if `has_smpl: false`) |

---

## 2. Bundled Pure-ID Blacklists & Zero-Leakage Actor Splits (`configs/data/`)

FlashMimic bundles clean, pure-ID manifests (zero motion frames) directly inside `configs/data/`:

| File | Robot | Count | SHA-256 | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| [`configs/data/g1_flat_blacklist.json`](../configs/data/g1_flat_blacklist.json) | G1 (29-DoF) | `350` excluded (`+ 5` `>pi` jump drops) | `b86bb4ec9d72a77c451b2217922edee7208ceec179f34389a2c31a27dc72f567` | Excludes physically infeasible / elevated / penetrating clips from the `129,780`-clip packed store (`129,430` active flat clips); carries both packed indices (`excluded_clips`) and source manifest rows (`source_clip_ids`) bound via `clip_ids` / `core.eligible` when the packed mmap omits the 5 dropped-jump rows |
| [`configs/data/g1_actor_split_85_5_10.json`](../configs/data/g1_actor_split_85_5_10.json) | G1 (29-DoF) | `517` actors (`439 / 26 / 52`) | `4bd2d43c95aaf03f034cb037d2895e7ca3476ac95efcae701f094cf44653adf3` | Zero-leakage `85/5/10` actor split (`110,042 / 6,510 / 12,878` clips; 0 actor, clip-ID, or `_M` mirror-family overlap) |
| [`configs/data/t800_blacklist.json`](../configs/data/t800_blacklist.json) | T800 (25-DoF) | `478` excluded | `73607b30f506f2bc7a929da62eec353faebce773730e33fc45bebe8b8c57d6fd` | Excludes SMPL source-corrupted and `>30 deg/frame` root-jump clips from the `129,778`-clip T800 corpus (`129,300` active) |

> **Canonical Reference Checksums (Optional Opt-In Verification)**: Presets under `configs/` do **not** hardcode corpus SHA-256 locks so custom datasets train out-of-the-box. When reproducing the canonical paper corpora, you may optionally pass `--clip-blacklist-sha256` (from the table above), `--expected-active-clips 129430` (G1) or `129300` (T800), and `--source-core-sha256` (`4e8f77d856ec9d938d8de17ad374d9dec072cebac02ffaa5293af33c837f159c` for the reference G1 `core-v1` index, or `50241538a276624ddaa9d1f06da1d41b5bb221df98b1a62acef2d139e8be26fd` for the reference T800 `core-v1` index). Note that `core_index.json` embeds `manifest_sha256`, so user-built indices will legitimately produce a different SHA-256 unless built from the byte-identical `manifest.json`. For full-corpus evaluation exclusion on the `129,780`-clip packed store, exclude the packed indices in **`excluded_clips`** (not `source_clip_ids`).

---

## 3. Unitree G1 From-Scratch Pipeline (BONES-SEED -> Store -> Split -> `mmap` -> `core_index.json`)

### 3.1 Build from Unmodified Upstream BONES-SEED (`bones-studio/seed`)

Download the public BONES-SEED G1 120 Hz CSV archive (and optional `smpl_filtered` archive for T800 retargeting) from HuggingFace (`bones-studio/seed`; gated dataset — accept the upstream terms and authenticate with HuggingFace before downloading, as anonymous requests return HTTP 401), then run `flashmimic-prepare-data build` directly — no private selection files are required. Plan roughly `~72 GiB` for the extracted 50 Hz `.npz` store plus `~72 GiB` for the contiguous `mmap` sidecar, in addition to the raw archive and temporary extraction space. By default `build` applies the exact 40-keyword parent/filename filter (`142,220 -> 129,785`), sorts strictly by case-sensitive motion ID (stem), uses the exact upstream `arange(0, (N_30 - 1) / 30, 1 / 50)` time grid and Gaussian `sigma=2` body velocity smoothing, and drops the 5 known `>pi` jump clips (`129,785 -> 129,780`):

```bash
# Pure Unitree G1 CSV build (120 Hz -> stride-4 30 Hz -> 50 Hz MuJoCo FK),
# applying the 40-keyword filter and dropping the 5 known >pi joint-jump clips (129,780 clips)
uv run flashmimic-prepare-data build \
  --csv-root /path/to/bones_seed/g1/csv \
  --output data/g1_bones_store \
  --mmap data/g1_bones_mmap

# Optional: SMPL-paired build (add --smpl-root when pairing SMPL or preparing EngineAI T800 retargeting)
uv run flashmimic-prepare-data build \
  --csv-root /path/to/bones_seed/g1/csv \
  --smpl-root /path/to/bones_seed/smpl_filtered \
  --output data/g1_bones_store \
  --mmap data/g1_bones_mmap

# Optional: full offline SHA-256 + bitwise mmap parity verification (--receipt is optional)
uv run flashmimic-prepare-data verify \
  --manifest data/g1_bones_store/manifest.json \
  --mmap data/g1_bones_mmap \
  --robot g1
```

> **Building the complete 129,778-clip paired source for EngineAI T800**: pass `--for-t800` (alias for `--keep-known-jumps`) when building the paired SMPL store so the 5 G1-only jump clips are retained (all 129,778 paired clips out of the 129,785 filtered corpus) before running `retarget-t800`. Standard Python `.pkl` files load with stdlib `pickle`; install optional `joblib` only if your upstream SMPL `.pkl` files are joblib-compressed.
>
> **Small Custom Datasets (`<= 5,000` clips)**: When `--mmap-sidecar` is omitted, `flashmimic-train` loads `.npz` clips directly from `--motion-manifest`, so small custom stores work without building an `mmap` sidecar first.

### 3.2 Optional: Apply Zero-Leakage 517-Actor `85/5/10` Split

```bash
for SPLIT in train val test; do
  uv run flashmimic-prepare-data split \
    --manifest data/g1_bones_store/manifest.json \
    --split-manifest configs/data/g1_actor_split_85_5_10.json \
    --blacklist configs/data/g1_flat_blacklist.json \
    --split "$SPLIT" \
    --output "data/g1_actor517_${SPLIT}"
done
```

### 3.3 Custom Trajectories for Any Robot (`from-joints`, G1 or T800)

Convert any directory or single file of joint trajectories (`.npz` with `root_pos`, `root_quat`, `joint_pos` or `qpos`; or headerless `(T, 7+D)` `.csv`) into a schema-valid 50 Hz motion store using the bundled MuJoCo XMLs:

```bash
# Unitree G1 (29-DoF)
uv run flashmimic-prepare-data from-joints \
  --robot g1 \
  --input /path/to/custom_g1_trajectories \
  --fps 50 \
  --output data/custom_g1_store \
  --mmap data/custom_g1_mmap

# EngineAI T800 (25-DoF)
uv run flashmimic-prepare-data from-joints \
  --robot t800 \
  --input /path/to/custom_t800_trajectories \
  --fps 50 \
  --output data/custom_t800_store \
  --mmap data/custom_t800_mmap

# Independent verification (works for both g1 and t800)
uv run flashmimic-prepare-data verify \
  --manifest data/custom_t800_store/manifest.json \
  --mmap data/custom_t800_mmap \
  --robot t800 \
  --receipt data/custom_t800_mmap/verify_receipt.json
```

### 3.4 Build Deterministic `4,096`-Prototype `core_index.json`

`PrototypeCriticalSampling` uses a deterministic balanced-bisecting PCA coreset (`4,096` prototypes on full corpora, or `--num-prototypes K` on custom corpora). Build it directly on CPU with corpus-bound proofs (`manifest_sha256`, `eligible`, and `clip_ids`):

```bash
uv run flashmimic-prepare-data core-index \
  --manifest data/g1_bones_store/manifest.json \
  --mmap data/g1_bones_mmap \
  --blacklist configs/data/g1_flat_blacklist.json \
  --num-prototypes 4096 \
  --seed 42 \
  --output data/g1_core_index.json

# Pass --core-index directly to flashmimic-train (--source-core-sha256 is optional)
uv run flashmimic-train \
  --config configs/g1_default.yaml \
  --motion-manifest data/g1_bones_store/manifest.json \
  --mmap-sidecar data/g1_bones_mmap \
  --clip-blacklist configs/data/g1_flat_blacklist.json \
  --core-index data/g1_core_index.json \
  --output-dir runs/g1_default \
  --validate-only
```

---

## 4. LAFAN1 G1 Upstream Evaluation & Deployment Packs (`lafan1`)

Download the public 30 Hz Unitree G1 LAFAN1 CSVs (`LAFAN1_Retargeting_Dataset` `g1/*.csv` — 40 clips totaling 264,705 30 Hz frames, 36 columns `[root_pos(3), root_quat_xyzw(4), joint_pos(29)]`), then convert onto the exact `arange(0, (N_30 - 1) / 30, 1 / 50)` grid (`--mode full-40|windows-862|both`; `--mode both` writes subdirectories `full40/` with 441,120 50 Hz frames and `windows862/` with 862 non-overlapping 10 s / 500-frame windows sliced directly from the full 50 Hz arrays with bit-exact endpoint velocities). Passing `--strict-canonical` verifies all 40 canonical clip names and frame counts; `order_verified` in the output metadata becomes `true` only when an optional `--order-file` digest list is also provided (otherwise `false`):

```bash
# Convert upstream 30 Hz LAFAN1 G1 CSVs -> 50 Hz full-40 + windows-862 stores (+ optional mmap)
# Pass --strict-canonical (and optional --order-file sha40.txt) to verify all 40 canonical clips and lengths
uv run flashmimic-prepare-data lafan1 \
  --input-dir /path/to/LAFAN1_Retargeting_Dataset/g1 \
  --mode both \
  --strict-canonical \
  --mmap \
  --output data/lafan1_g1

# Verify windows-862 store
uv run flashmimic-prepare-data verify \
  --manifest data/lafan1_g1/windows862/manifest.json \
  --mmap data/lafan1_g1/windows862/mmap \
  --robot g1 \
  --receipt data/lafan1_g1/windows862/verify_receipt.json

# Export 50 Hz FBM1 binary motion packs (.bin + .npz) for flashmimic-sim2sim & sim2sim_viser.py
# Always pass --run-config runs/<run>/config.json (or configs/g1_default.yaml) so 1.0 s multi-scale
# lookahead offsets [1,2,3,5,8,12,18,26,37,50] match trained policies!
uv run python deploy/export_motion_pack.py \
  --source-manifest data/lafan1_g1/windows862/manifest.json \
  --run-config configs/g1_default.yaml \
  --output-dir bundles/motions

# Custom or subset manifests can export specific clip IDs directly:
uv run python deploy/export_motion_pack.py \
  --source-manifest data/lafan1_g1/windows862/manifest.json \
  --run-config configs/g1_default.yaml \
  --clip-ids walk1_subject5_seg00 walk1_subject5_seg01 \
  --output-dir bundles/motions_custom
```

---

## 5. EngineAI T800 From-Scratch Retargeting (`retarget-t800` via Upstream EMR)

Retarget the complete 129,778-clip 50 Hz SMPL-paired BONES-SEED source (built with `flashmimic-prepare-data build --for-t800 --smpl-root ...`) onto **EngineAI T800 (25-DoF)** in canonical `(num_frames, id)` order using unmodified upstream [`Beat-in-our-hearts/EMR`](https://github.com/Beat-in-our-hearts/EMR) (`>=0.2.7`, including `0.2.10+`) and the bundled configuration [`configs/retarget/smplx_to_t800_emr.json`](../configs/retarget/smplx_to_t800_emr.json):

- **Unmodified upstream compatibility**: `src/flashmimic/data/retarget_t800_emr.py` works cleanly on both legacy `EMR 0.2.7–0.2.9` (which silently dropped `frames[].local_offset`) and strict `EMR 0.2.10+` (which raises `ValueError` on non-zero `frames[].local_offset`) by sanitizing and stashing validated 3-float `local_offset` tuples and allowlisting upstream `self_collision` keys before delegating to upstream `LocomotionConfig.from_dict`, then injecting them back onto `FrameSpec` for the subclassed packed JAX QP solver (`_frame_tfs_with_offset`, decoupled arm-only Jacobian, glitch-free 3D arm orientation, 150-iter deep-crouch init + reversed-prefix recovery, arm-torso/arm-hip capsule margins, and `self_collision.max_rows` support).
- **Isolated parallel sharding + coverage-checked merge**: Running `--shard i/N` with `N > 1` writes each shard strictly into `<output>/shards/shard_<i>_of_<N>/` without overwriting the global manifest; after all `N` shards complete, `flashmimic-prepare-data merge-t800-shards` verifies disjoint `0..N-1` coverage and source/output SHA-256 digests before publishing `<output>/motion-store/manifest.json` in exact `(num_frames, id)` order (matching `configs/data/t800_blacklist.json` and `expected_active_clips: 129300`).
- **Optional dependency**: `emr` and `jax` are imported strictly lazily when `retarget-t800` is invoked; base `flashmimic` installs stay lightweight.

```bash
# 1. Build complete 129,778-clip paired SMPL source (keep the 5 G1-only jump clips)
uv run flashmimic-prepare-data build \
  --csv-root /path/to/bones_seed/g1/csv \
  --smpl-root /path/to/bones_seed/smpl_filtered \
  --for-t800 \
  --output data/bones_paired_for_t800

# 2. Single-shard retargeting (or run shards 0/N .. (N-1)/N in parallel + merge-t800-shards)
uv run flashmimic-prepare-data retarget-t800 \
  --manifest data/bones_paired_for_t800/manifest.json \
  --config configs/retarget/smplx_to_t800_emr.json \
  --shard 0/1 \
  --mmap \
  --output data/t800_bones

# Multi-shard finalization (when --shard i/N with N > 1 was used):
uv run flashmimic-prepare-data merge-t800-shards \
  --manifest data/bones_paired_for_t800/manifest.json \
  --output data/t800_bones \
  --mmap

# 3. Build T800 4,096-prototype core_index.json excluding the bundled 478-clip T800 source blacklist
uv run flashmimic-prepare-data core-index \
  --manifest data/t800_bones/motion-store/manifest.json \
  --mmap data/t800_bones/mmap \
  --blacklist configs/data/t800_blacklist.json \
  --num-prototypes 4096 \
  --output data/t800_core_index.json
```

---

## 6. Synthetic Terrain Packs (`terrain-demo`) & GRAIL Format Specification

### 6.1 Generate a Synthetic `<=12-box` Demo Terrain Pack

Verify and prototype `FlashMimic-Terrain` without external terrain downloads:

```bash
uv run flashmimic-prepare-data terrain-demo \
  --output data/demo_terrain_pack.npz \
  --num-scenes 16 \
  --seed 42

# Validate configs/g1_terrain.yaml + terrain pack on CPU (0 GPU; --terrain-pack auto-enables terrain)
uv run flashmimic-train \
  --config configs/g1_terrain.yaml \
  --terrain-pack data/demo_terrain_pack.npz \
  --output-dir runs/g1_terrain_demo \
  --validate-only
```

### 6.2 Analytical `TerrainPack` / GRAIL `.npz` Schema

Both `terrain-demo` and converted **NVIDIA GRAIL** terrain packs (`nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL`, HuggingFace, CC BY-NC 4.0: `curb`, `slope`, `stair_p1..p4`) use the exact `AnalyticalTerrainTable.load` / `TerrainPack.load` `.npz` schema (`allow_pickle=False`):

| Array Key | Shape | Dtype | Requirement / Convention |
| :--- | :---: | :---: | :--- |
| `clip_box_pos` | `(N, K, 3)` | `float32` | World center of each OBB (`K <= 12`); unused slots parked at `[0.0, 0.0, -10.0]` |
| `clip_box_quat` | `(N, K, 4)` | `float32` | Unit `wxyz` orientation quaternion (`w >= 0`); unused slots set to `[1.0, 0.0, 0.0, 0.0]` |
| `clip_box_half` | `(N, K, 3)` | `float32` | Strictly positive OBB half-extents `(hx, hy, hz) > 0`; unused slots set to `[0.01, 0.01, 0.01]` |
| `clip_box_active` | `(N, K)` | `float32` | `1.0` for active terrain boxes, `0.0` for parked unused slots |
| `floor_z` *(optional)* | `()` (scalar) | `float32` | Infinite horizontal floor height in meters (defaults to `0.0`) |
| `family_ids` *(optional)* | `(N,)` | `int32` | Integer terrain family ID per scene for `SourceBalancedCriticalSampling` |
| `scene_names` / `scene_families` *(optional)* | `(N,)` | `<U*` | Fixed-width Unicode labels (zero pickle objects) |

To convert upstream GRAIL USD meshes (`curb`, `slope`, `stair_p3`, `stair_p4`) into `<=12` analytical OBBs, decompose planar prisms/ramps via `flashmimic.tasks.analytical_terrain.mesh_prism_to_obb` and `pack_obbs_for_clip(..., num_slots=12)`, resample the 25 Hz G1 robot trajectories to 50 Hz via `flashmimic-prepare-data from-joints`, and pass the resulting `.npz` to `flashmimic-train --config configs/g1_terrain.yaml --terrain-pack <path.npz>`.

---

## 7. Binding `mmap` Sidecars & Corpus Order Proofs

At startup, `flashmimic-train` performs fast O(1) structural validation on `metadata.json` (`schema`, `version`, `source_manifest.sha256`, `clip_count`, `frame_count`, `clip_source_ids`, `RobotSpec` joint/body order) and the `.npy` array headers (`arrays/<field>.npy` shape, `float32` dtype, C-contiguity) without streaming SHA-256 digests over the 45 GB `.npy` files (`integrity_mode=header_only`). Run `flashmimic-prepare-data verify` offline whenever you want full streaming SHA-256 and bitwise readback verification across all clips and `.npy` arrays.

When training with `PrototypeCriticalSampling`, `flashmimic-prepare-data core-index` embeds corpus-bound order proofs (`manifest_sha256`, integer `eligible`, string `clip_ids`, and optional `blacklist_sha256`), and positional + clip-ID blacklist verification runs identically across clustering and training. Pass `--core-index <path>` (plus optional `--clip-blacklist <path>`) directly to `flashmimic-train`; `--source-core-sha256`, `--clip-blacklist-sha256`, and `--expected-active-clips` are optional opt-in checks enforced whenever explicitly supplied.
