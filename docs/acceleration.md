# Pipeline Acceleration Overview (`v0.2.1` – `v0.6`)

This document summarizes how DexEngine was accelerated across all four pipeline stages while preserving physical
fidelity and clip-acceptance quality. All sizing rules branch on live GPU VRAM, host RAM, and CPU topology rather than
hardware model names.

## End-to-End Throughput Evolution

| Version | Key Acceleration Milestone | Single-Bundle RL (`32 GiB` GPU, `W=4`) | Cluster RL Throughput (`48 GiB` GPU, `>= 66 GiB` RAM) | Stage 2 Placement (15 clips) | Stage 4 Record (batch) |
|---|---|---|---|---|---|
| `v0.1` / `v0.2` | Single-process RL (`W=1`, `NE=4096`), FP64 Stage 2, serial Stage 4 | `6.57 s/iter` (`W=1`, 60-clip TACO) | `1×W=1` baseline | `976.2 s`, `10.1 GiB` VRAM | baseline |
| `v0.2.1` | Intra-GPU CUDA MPS (`W=2/4`), BF16 + `torch.compile`, Warp IK & nearest-surface, Inductor thread cap, adaptive `object_pin`, Stage 2 FP32 Warp, Stage 4 early abort & `--cpu-tail` | `3.80 s/iter` (**1.73×** vs `v0.1` on 60-clip TACO; ~**2.0×** on 32 GiB) | `2×W=2` (**2.51×** vs `1×W=1`, plants OFF; `-53%` host RAM) | `793.6 s` (**−18.7%**), `7.09 GiB` VRAM (**−30.0%**, 45/45 exact rows) | **2.3×–2.7×** (`--cpu-tail on`, persistent Kit, early abort) |
| `v0.3` | Identified RB-Y1 arm + Wuji2 finger plants ON (PyTorch per-substep) | `4.285 s/iter` (+19.0% plant tax vs `3.600` off) | `12,542 s` (`1×W=4` dedicated pod, +31.6% plant tax) | same as `v0.2.1` | same as `v0.2.1` |
| `v0.3.1` | **Fused float32 Warp `arm_plant`**, local `SLOT_SCRATCH`, GPU-local NUMA CPU affinity & worker thread caps | **`3.680 s/iter`** (**+2.2%** vs off; **−88%** of plant tax removed); 2-GPU desktop wall **−7.5%** | **`2×W=2` Warp: `6,616 s/bundle`** (**1.48×** over `1×W=4` Warp `9,779 s`; **1.90×** over `v0.3` `1×W=4`); 8-GPU workstation `0.47` vs `0.29` bundles/GPU-h (**1.6×**) | same as `v0.2.1` | same as `v0.2.1` |
| `v0.3.2` | Realistic flat friction (`μ=1.0`, decay OFF) + GPU-native DR hooks (0% `s/iter` overhead) | `3.65 s/iter` (`5,835 s` full 63-clip TACO, `0` overflows) | parity with `v0.3.1` | parity with `v0.3.1` | parity with `v0.3.1` |
| `v0.4` | **Stage-1/2 GPU & solver rewrite**: batched Warp IK + Stage-2e GPU f0 + fast Judge | parity with `v0.3.2` | parity with `v0.3.2` | **18.3×** Stage-1 IK, **203.7×** Step 2e, **1.85×** Stage-2 Judge | parity with `v0.3.2` |
| `v0.5.5` | **Stage-4 turbo + floating hand**: eager BF16 SDPA/packed-bmm (**2.3–4.3×**, 0 s compile), 400× less pinned RAM, `TiledCameraCfg` (**1.48×** single), cached `OCC.gate`, batched `LOOK_REDRAW` | parity with `v0.3.2` | parity with `v0.3.2` | parity with `v0.4` | **1.48×** single-env tiled; **2.3–4.3×** frozen rollout inference; **400×** less pinned RAM |
| `v0.6` | **End-to-end `K=4` batched render, NVENC, `zstd-6`, decoupled pipeline, reliability & PBR beautify**: `V05_BATCH_ENVS=4` (`24.0 m` spacing), `V05_NVENC=1`, `V05_DEPTH_ZSTD_LEVEL=6` (**1.83×** lossless), `stage4_record.py decoupled/preflight`, `ResourceGate`, `ProgressWatchdog`, `V06_BEAUTIFY=1` | parity with `v0.3.2` (+ contact-gated finger smoothness) | parity with `v0.3.2` | parity with `v0.4` | **2.34×–2.45×** end-to-end `K=4` render @ `13.9 GiB` VRAM (`0.009 mm` depth MAE); **1.83×** lossless depth zstd; 0 CPU-idle GPU slots |

---

## Stage-by-Stage Engineering Breakdown

### Stage 1: Retargeting
- **GPU Frame-0 Repair (`dexengine/retarget/f0/gpu_specs.py`)**: Enabled FMA contraction in Warp f0 point/nearest-sample
  kernels (`DEXENGINE_F0_STRICT_FP=1` restores strict IEEE order) and batched wrist rotation row evaluation.

### Stage 2: IK Grounding & Placement
- **Fused FP32 Warp Torso Filter (`dexengine/placement/collision/torso_warp.py`, `torso_torch.py`)**: Replaced FP64
  Python loops, 8-corner SDF gathers, and per-body `torch.nonzero` host syncs with a zero-sync FP32 Warp kernel
  widened by a conservative `10 µm` margin (`DEXENGINE_TORSO_FP64=1` fallback).
- **FP32 CUDA SDF Interpolation & GJK Cross-Repair (`sdf_grid.py`, `xr_kernels.py`, `xr_gpu.py`)**: Replaced FP64
  trilinear corner reads with CUDA `grid_sample` (`DEXENGINE_SDF_FP64=1` fallback) and certified collision-free pairs on
  GPU via GJK before CPU fallback.
- **Fast DLS IK & CUDA-Graph Search (`coarse_path/`, `reach_map/build.py`)**: Fused `_dls_fast` solver + O(T) DP
  backtrack + CUDA-graph replay (`105` captures / `327k` replays over 15 clips).
- **Multi-Lane MPS Placement (`dexengine/placement/judge/mps_lane.py`)**: Packs parallel placement workers per GPU bounded by
  a `13,056 MiB` VRAM floor (`24 GiB`: 1 lane, `32 GiB`: 2 lanes, `48 GiB`: 3 lanes, `80+ GiB`: up to 6 lanes).

### Stage 3: Residual RL in Isaac Lab (Biggest Bottleneck)
1. **Intra-GPU CUDA MPS Split-and-Merge (`dexengine/rl/launch/mps.py`)**:
   - Splitting `NE=4096` into `W` synchronized ranks (`NE // W` envs each, identical global minibatch & step count)
     under a private per-GPU CUDA MPS daemon removes single-process PhysX/Python serialization bottlenecks.
   - Across `>= 32 GiB` GPUs, `1×W=4` (`4×1024`) is the single-bundle wall-time minimum (`W=8/16` degrade from smaller
     PhysX grids and MPS context switching).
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
   - `collision_obj_off.py` / `collision_split_off.py` replace O(N²) FilteredPairs with per-environment USD collision
     groups.
3. **Policy, Optimizer & Env Kernel Fusion (`token_policies.py`, `ik_warp.py`, `tip_surface_gpu.py`, `arm_plant_kernels.py`)**:
   - **BF16 AMP + `torch.compile` + Fused Adam + Rank-0 PPO (`DEXENGINE_MPS_RANK0_PPO=1`)**: Runs training rollout,
     deferred value pass, and PPO updates in BF16 under `torch.compile` (judge/frozen-replay stays FP32 eager), with
     GPU-side KL early-stop checked every 4 mini-batches.
   - **Warp 7-DoF DLS Arm IK (`ik_warp.py`)** and **Warp 5-tip inverse-rotation nearest-surface (`tip_surface_gpu.py`)**
     replace Isaac Lab controller calls and world-frame `torch.cdist`.
   - **Fused Float32 Warp `arm_plant` (`arm_plant_kernels.py`, `v0.3.1`)**: Fuses the 30 Hz command bridge,
     posture-dependent damping `D(q)`, fitted gravity, friction, distal mass, and subset resets into register-resident
     Warp kernels, removing **75–92%** of the `v0.3` real-impedance plant overhead (+19–32% → +2.2–2.6% on single-GPU
     tiers; −17–22% s/iter on 8-GPU workstations) with 86-clip Gate A quality parity (`+0.06 pp` vs `v0.3`).
   - Single-thread asynchronous atomic checkpointing (`async_ckpt.py`) eliminates checkpoint save stalls.
4. **Multi-GPU Scaling & Cluster Stability (`cpu_affinity.py`, `cluster/runner.py`)**:
   - **Local `SLOT_SCRATCH`**: Routes per-slot `TMPDIR` and Triton/Inductor/Warp caches to node-local scratch off
     NFS/shared PVCs, eliminating `os.replace FileNotFoundError` races.
   - **GPU-Local NUMA CPU Affinity & Thread Caps (`cpu_affinity.py`)**: Partitions homogeneous multi-socket bare-metal
     cores into disjoint per-GPU NUMA slices and caps RL worker BLAS/OpenMP (`<= 2`) and USD TBB (`<= 8`) threads
     (measured **−7.5%** 2-GPU desktop wall time, **−5.5%** default launch on an 8-GPU dual-socket workstation;
     `DEXENGINE_CPU_AFFINITY=0` and `DEXENGINE_RL_THREADS=0` opt out cleanly).
   - **Clean `SIGTERM` Teardown (`mps.py`)**: Converts `SIGTERM` to `SystemExit(143)` so worker process groups and
     private MPS daemons release GPU memory cleanly on preemption.

### Stage 4: Photorealistic Recording
- **Persistent Kit Sessions + `--cpu-tail on` (`dexengine/record/driver.py`)**: Overlaps GPU rendering of clip `k+1`
  with CPU video encoding, depth compression, and LeRobot parquet writing of clip `k`.
- **Brightness Early Abort (`looks/rev.py`, `render/episode.py`)**: Stops out-of-range exposure probes after the probe
  frame instead of rendering the full clip (`DEXENGINE_BRIGHTNESS_EARLY_ABORT=0` disables).
- **Kinematic Calibration Sync (`render/rig.py`)**: Replaces 4 dummy `render(2)` refreshes with direct articulation
  kinematics syncs.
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
- **Tiled Multi-Env Rendering, Hardware Encoding & Decoupled Fleet Pipeline (`cameras.py`, `batched.py`, `writer.py`, `pipeline/`, `v0.5.5`–`v0.6`)**:
  - `V05_TILED_CAMERA=1` achieves **1.10×–1.48×** single-env speedup at **41.0–41.4 dB RGB PSNR / ≤1 mm depth max**;
    `V05_FAST_OCC=1` cuts `OCC.gate` / sightline checks from `~25–50 s → 0.02 s`; `V05_BATCH_REDRAW=1` batches random
    spare-card redraws; `V05_FIRST_WARMUP` makes initial renderer warmup configurable.
  - `dexengine/record/render/batched.py` (`V05_BATCH_ENVS=4`, `24.0 m` zero-overlap/UV-aligned spacing) renders 4
    temporal chunks per `sim.render()` across Look-D and augvis looks for **2.34×–2.45×** end-to-end frame-render
    speedup (`13.9 GiB` VRAM on a `48 GiB` GPU, `0.009 mm` depth MAE), paired with `V05_NVENC=1` hardware H.264
    encoding and `V05_DEPTH_ZSTD_LEVEL=6` (**1.83×** faster lossless depth compression).
  - `dexengine/record/pipeline/{decoupled,gate,watchdog,preflight}.py` (`scripts/stage4_record.py decoupled|preflight`)
    decouples CPU prep/augmentation from GPU rendering via an atomic `O_CREAT|O_EXCL` `StageQueue`, flock-serialized
    `ResourceGate`, outcome-based `ProgressWatchdog`, and pre-launch integrity `preflight`.

---

## Fastest Generation Recipe by GPU VRAM Tier

Inspect live recommendations on any host with `python -m dexengine.rl.launch.gpu_recipe --table` (full per-VRAM-tier
table maintained in [Cluster](cluster.md)).

Key flags for peak multi-node / multi-GPU throughput:
- Always point `DEXENGINE_SLOT_SCRATCH` (and container `/tmp`) at **node-local NVMe/SSD**, never shared NFS/PVC.
- Under Slurm/Singularity on shared multi-GPU nodes, bind a job-private `/tmp` (`-B "$LOCAL_TMP:/tmp"`), request
  `>= 8` vCPU and `>= 64 GiB` RAM per `1×W=4` GPU (or `>= 90 GiB` RAM for `2×W=2`), and let `cpu_affinity.py` respect
  the scheduler's cgroup cpuset automatically.
