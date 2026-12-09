# Pipeline Acceleration Overview (`v0.2.1` – `v0.5.5`)

This document summarizes how DexEngine was accelerated across all four pipeline stages while preserving physical
fidelity and clip-acceptance quality. All sizing rules branch on live GPU VRAM, host RAM, and CPU topology rather than
hardware model names.

## End-to-End Throughput Evolution

| Version | Key Acceleration Milestone | Single-Bundle RL (`32 GiB` GPU, `W=4`) | Cluster RL Throughput (`48 GiB` GPU, `>= 66 GiB` RAM) | Stage 2 Placement | Stage 4 Record (batch) |
|---|---|---|---|---|---|
| `v0.1` / `v0.2` | Single-process RL (`W=1`, `NE=4096`), FP64 Stage 2, serial Stage 4 | `6.57 s/iter` (`W=1`, 60-clip TACO) | `1×W=1` baseline | `976.2 s` (15 clips), `10.1 GiB` VRAM | baseline |
| `v0.2.1` | Intra-GPU CUDA MPS (`W=2/4`), BF16 + `torch.compile`, Warp IK & nearest-surface, Inductor thread cap, adaptive `object_pin`, Stage 2 FP32 Warp, Stage 4 early abort & `--cpu-tail` | `3.80 s/iter` (**1.73×** vs `v0.1` on 60-clip TACO; ~**2.0×** on 32 GiB) | `2×W=2` (**2.51×** vs `1×W=1`, ideal plant; `-53%` host RAM) | `793.6 s` (**−18.7%**), `7.09 GiB` VRAM (**−30.0%**, 45/45 exact rows) | **2.3×–2.7×** (`--cpu-tail on`, persistent Kit, early abort) |
| `v0.4` | **Fused FP32 Warp `arm_plant` + kinematic IK**, realistic 4-hand plants + flat `μ=1.0`, `arm_plant_obs=1` + cosine LR, local `SLOT_SCRATCH`, NUMA CPU affinity, Stage 1 IK **18.3×**, Step 2e **203.7×**, Stage 2 Judge **1.85×** (+30.6% ADOPTED) | **`3.65–3.68 s/iter`** (only **+2.2%** vs ideal plant; 2-GPU desktop wall **−7.5%**) | **`2×W=2` Warp: `6,616 s/bundle`** (**1.48×** over `1×W=4` Warp; 8-GPU workstation `0.47` vs `0.29` bundles/GPU-h) | **1.85×** faster full-corpus Judge GPU-h (`2.05×` / clip) | parity with `v0.2.1` + single-clip collision groups |
| `v0.5.5` | **Stage-4 turbo + floating hand**: warm-start v3 + Auto-MI, grouped Look-D & RAM caches, eager BF16 SDPA/packed-bmm (**2.3–4.3×**, 0 s compile), **400×** less pinned RAM, `TiledCameraCfg` (**1.48×** single / **3.10×** `K=4` batched), cached `OCC.gate`, batched `LOOK_REDRAW`, decoupled CPU/GPU StageQueue | parity with `v0.4` + warm-start & Auto-MI early stop | parity with `v0.4` | parity with `v0.4` + `_dls_fast` & resident `coll_pool` | **1.48×** single-env tiled (**3.10×** at `K=4` envs @ `15.4 GiB` VRAM); **2.3–4.3×** frozen rollout inference; **400×** less pinned RAM |

---

## Stage-by-Stage Engineering Breakdown

### Stage 1: Retargeting
- **GPU Frame-0 Repair (`dexengine/retarget/f0/gpu_specs.py`)**: Enabled FMA contraction in Warp f0 point/nearest-sample
  kernels (`DEXENGINE_F0_STRICT_FP=1` restores strict IEEE order) and batched wrist rotation row evaluation.
- **Stage 1 IK Speedup (`dexengine/retarget/ik/`)**: Stripped object meshes in `load_fast_models`, skipped unused
  `qpos_rollout` by default, vectorized `PosturePrior.forces`, added direct frame-0 palm-slide initialization, smart
  multistart/early-stop settle, and an opt-in in-process batch pool (**18.3×** faster HOT3D IK).

### Stage 2: IK Grounding & Placement
- **Fused FP32 Warp Torso Filter (`dexengine/placement/collision/torso_warp.py`, `torso_torch.py`)**: Replaced FP64
  Python loops, 8-corner SDF gathers, and per-body `torch.nonzero` host syncs with a zero-sync FP32 Warp kernel
  widened by a conservative `10 µm` margin (`DEXENGINE_TORSO_FP64=1` fallback).
- **FP32 CUDA SDF Interpolation & GJK Cross-Repair (`sdf_grid.py`, `xr_kernels.py`, `xr_gpu.py`)**: Replaced FP64
  trilinear corner reads with CUDA `grid_sample` (`DEXENGINE_SDF_FP64=1` fallback) and certified collision-free pairs on
  GPU via GJK before CPU fallback.
- **Fast DLS IK, CUDA-Graph Search & Step 2e (`coarse_path/`, `reach_map/batch_ik.py`, `repair/wrist_desk*.py`)**:
  Fused `_dls_fast` solver + O(T) DP backtrack + CUDA-graph replay, BLAS sphere-pruned Step 2e (**203.7×** faster),
  batched nullspace IK rescue, progressive flush (`32/128/512`), and batched `gate_multi_g` (**1.85×** faster
  full-corpus Stage 2 Judge GPU-h).
- **Multi-Lane MPS Placement (`dexengine/placement/judge/mps_lane.py`)**: Packs parallel placement workers per GPU bounded
  by a `13,056 MiB` VRAM floor (`24 GiB`: 1 lane, `32 GiB`: 2 lanes, `48 GiB`: 3 lanes, `80+ GiB`: up to 6 lanes).

### Stage 3: Residual RL in Isaac Lab
1. **Intra-GPU CUDA MPS Split-and-Merge (`dexengine/rl/launch/mps.py`)**:
   - Splitting `NE=4096` into `W` synchronized ranks (`NE // W` envs each, identical global minibatch & step count)
     under a private per-GPU CUDA MPS daemon removes single-process PhysX/Python serialization bottlenecks.
   - Across `>= 32 GiB` GPUs, `1×W=4` (`4×1024`) is the single-bundle wall-time minimum.
   - For multi-bundle campaigns on `>= 48 GiB` GPUs with `>= 66 GiB` host RAM (`--gpu-mode throughput`), packing
     **`2×W=2`** under a shared per-GPU pinned MPS daemon (`DEXENGINE_MPS_PINNED_GPU`) delivers **1.48×–1.6×** more
     bundles per GPU-hour than `1×W=4` Warp (and **2.51×** vs `1×W=1` baseline).
2. **Host RAM & GPU VRAM Hardening (`process.py`, `object_pin.py`, `float_lower.py`, `physx_buffers.py`)**:
   - `TORCHINDUCTOR_COMPILE_THREADS=1` eliminated Inductor's 32× `SubprocPool` worker forks, cutting `2×W=2` peak host
     RAM by **−53%** (`107.3 → 50.3 GiB`), making `2×W=2` safe on `90 GiB` pods.
   - Adaptive chunking in `object_pin.py` + `float_lower.py` removed a `1.9–3.7 GiB/worker` startup cache spike
     (**−4.66 GiB** VRAM), fitting `1×W=4` on `32 GiB` GPUs across all datasets.
   - `DEXENGINE_LOOK_TRAIN_LITE=1` strips visual-only look-D geometry and desk meshes during plain-Kit train/judge, and
     `strip_redundant_hand_contact` drops the redundant multi-body hand contact sensor when the 5 fingertip sensors
     cover it.
   - `collision_obj_off.py` / `collision_split_off.py` / `collision_groups.py` replace O(N²) FilteredPairs with
     per-environment USD collision groups.
3. **Policy, Optimizer & Plant Kernel Fusion (`token_policies.py`, `ik_warp.py`, `ik_kinematic_warp.py`, `tip_surface_gpu.py`, `arm_plant_kernels.py`)**:
   - **BF16 AMP + `torch.compile` + Fused Adam + Rank-0 PPO (`DEXENGINE_MPS_RANK0_PPO=1`)**: Runs training rollout,
     deferred value pass, and PPO updates in BF16 under `torch.compile` (judge/frozen-replay stays FP32 eager by default,
     with zero-compile eager BF16 opt-in via `DEXENGINE_TOKEN_FROZEN_BF16=1`), with GPU-side KL early-stop checked every
     4 mini-batches.
   - **Warp 7-DoF DLS Arm IK (`ik_warp.py`, `ik_kinematic_warp.py`)** and **Warp 5-tip inverse-rotation nearest-surface
     (`tip_surface_gpu.py`)** replace Isaac Lab controller calls and world-frame `torch.cdist`.
   - **Fused Float32 Warp `arm_plant` (`arm_plant_kernels.py`)**: Fuses the 30 Hz command bridge, posture-dependent
     damping `D(q)`, gravity, friction, distal mass, and subset resets into register-resident Warp kernels, keeping
     real-impedance plant overhead to **+2.2%–2.6%** on single-GPU tiers.
   - Single-thread asynchronous atomic checkpointing (`async_ckpt.py`), warm-start v3 (`DEXENGINE_WARM_START_CKPT`),
     and online plateau early-stop (`DEXENGINE_AUTO_MI`) cut redundant training iterations.
4. **Multi-GPU Scaling & Cluster Stability (`cpu_affinity.py`, `cluster/runner.py`, `mps.py`)**:
   - **Local `SLOT_SCRATCH`**: Routes per-slot `TMPDIR` and Triton/Inductor/Warp caches to node-local scratch off
     NFS/shared PVCs, eliminating cache rename races.
   - **GPU-Local NUMA CPU Affinity & Thread Caps (`cpu_affinity.py`)**: Partitions homogeneous multi-socket bare-metal
     cores into disjoint per-GPU NUMA slices and caps RL worker BLAS/OpenMP (`<= 2`) and USD TBB (`<= 8`) threads
     (`DEXENGINE_CPU_AFFINITY=0` and `DEXENGINE_RL_THREADS=0` opt out cleanly).
   - **Clean `SIGTERM` Teardown (`mps.py`)**: Converts `SIGTERM` to `SystemExit(143)` so worker process groups and
     private MPS daemons release GPU memory cleanly on preemption.

### Stage 4: Photorealistic Recording
- **Persistent Kit Sessions + `--cpu-tail on` (`dexengine/record/driver/`)**: Overlaps GPU rendering of clip `k+1`
  with CPU video encoding, depth compression, and LeRobot parquet writing of clip `k`.
- **Brightness Early Abort & Grouped Look-D (`looks/rev.py`, `render/{clip,episode}.py`)**: Stops out-of-range exposure
  probes after the probe frame (`DEXENGINE_BRIGHTNESS_EARLY_ABORT=0` disables), groups Look-D variants into a single
  session (`V05_GROUP_LOOK_D=1`), and reuses `dryrun`, `orig_camera`, `IDLE.measure`, `EXV.apply`, and `allow.json`
  caches across episodes.
- **Kinematic Calibration Sync (`render/rig.py`)**: Replaces 4 dummy `render(2)` refreshes with direct articulation
  kinematics syncs and zero-allocation GPU head buffers.
- **Streaming `zstd` Depth & Fast Preview Encoding (`render/writer.py`, `store/preview.py`)**: Streams depth through
  `zstd -12 --stream-size` with `zstd -t` integrity checks (−500 MB peak RSS), caches self-penetration metrics in
  SQLite (`self_pen_v2.sqlite`), shares augment bake pools per bundle, and encodes preview MP4s with `-preset veryfast`
  (**~2.7×** faster).
- **Zero-Compile Eager BF16 Frozen Inference & Active-Env Masking (`token_policies.py`, `rollouts_batch.py`, `traj_record.py`, `v0.5.5`)**:
  - `DEXENGINE_TOKEN_FROZEN_BF16=1` runs eager BF16 + packed-`bmm` + Flash/CuDNN SDPA (**2.26×–4.26×** trunk speedup,
    `0.0 s` compile time); `V05_ACTIVE_ENV_POLICY=1` slices policy forward passes to bucketed active envs when `PARK`
    is enabled.
  - Double-buffered pinned DMA staging cuts CUDA pinned RAM by **~400×** (`20.56 GiB → ~50 MiB` at `NE=4096`), and
    `V05_COMPACT_WARMUP_BUF=1` shrinks warmup pass buffers by **~800×** with bit-exact rankings.
- **Tiled Single/Multi-Env Rendering & CPU/GPU Decoupling (`cameras.py`, `batched.py`, `decoupled.py`, `extras_rules.py`, `v0.5.5`)**:
  - `V05_TILED_CAMERA=1` achieves **1.10×–1.48×** single-env speedup at **41.0–41.4 dB RGB PSNR / ≤1 mm depth max**;
    `V05_FAST_OCC=1` cuts `OCC.gate` / sightline checks from `~25–50 s → 0.02 s`; `V05_BATCH_REDRAW=1` batches random
    spare-card redraws; `V05_FIRST_WARMUP` makes initial renderer warmup configurable.
  - `dexengine/record/render/batched.py` (`V05_BATCH_ENVS=4`) packs 4 isolated Look-D rooms (`>= 12 m` spacing) into
    one `sim.render()` for **3.10×** env-FPS (`15.4 GiB` VRAM on a `48 GiB` GPU).
  - `dexengine/record/pipeline/decoupled.py` decouples CPU prep/augmentation from GPU rendering via an atomic
    `O_CREAT|O_EXCL` `StageQueue`, eliminating GPU idle wait on host-bound prep stages.

---

## Fastest Generation Recipe by GPU VRAM Tier

Inspect live recommendations on any host with `python -m dexengine.rl.launch.gpu_recipe --table`.

| VRAM Tier | Workload Mode | Stage 2 Placement | Stage 3 RL (`NE=4096`) | Stage 3 Judge | Stage 4 Record |
|---|---|---|---|---|---|
| `24 GiB` | `single` / `throughput` | 1 MPS lane | `1×W=2` | 1× serial | 1w persist (`--cpu-tail on`) |
| `32 GiB` | `single` / `throughput` | 2 MPS lanes | `1×W=4` | 1× serial | 1w persist (`--cpu-tail on`) |
| `48 GiB` | `single` (min latency) | 3 MPS lanes | `1×W=4` | `it1400 \|\| it1600` (2× parallel) | 1w persist (`V05_TILED_CAMERA=1`) |
| `48 GiB` | `throughput` (max cluster rate, `>= 66 GiB` RAM/GPU) | 3 MPS lanes | **`2×W=2`** (`--gpu-mode throughput --slots-per-gpu auto`) | 1× per sidecar | 1–2w persist or `V05_BATCH_ENVS=4` (`--cpu-tail on`) |
| `80 / 96+ GiB` | `single` | up to 6 MPS lanes | `1×W=4` | `it1400 \|\| it1600` (2× parallel) | 1w persist (`V05_TILED_CAMERA=1`) |
| `80 / 96+ GiB` | `throughput` | up to 6 MPS lanes | `2×W=2` (safe default; override via `--slots-per-gpu`) | 1× per sidecar | 2–3w persist or `V05_BATCH_ENVS=4` (`--cpu-tail on`) |

Key flags for peak multi-node / multi-GPU throughput:
- Always point `DEXENGINE_SLOT_SCRATCH` (and container `/tmp`) at **node-local NVMe/SSD**, never shared NFS/PVC.
- Under Slurm/Singularity on shared multi-GPU nodes, bind a job-private `/tmp` (`-B "$LOCAL_TMP:/tmp"`), request
  `>= 8` vCPU and `>= 64 GiB` RAM per `1×W=4` GPU (or `>= 90 GiB` RAM for `2×W=2`), and let `cpu_affinity.py` respect
  the scheduler's cgroup cpuset automatically.
