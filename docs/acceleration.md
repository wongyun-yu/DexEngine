# Pipeline Acceleration Overview (`v0.2.1` – `v0.8`)

This document summarizes how DexEngine was accelerated across all four pipeline stages while preserving physical
fidelity and clip-acceptance quality. All sizing rules branch on live GPU VRAM, host RAM, and CPU topology rather than
hardware model names.

## End-to-End Throughput Evolution

| Version | Key Acceleration Milestone | Single-Bundle RL (`32 GiB` GPU, `W=4`) | Cluster RL Throughput (`48 GiB` GPU, `>= 66 GiB` RAM) | Stage 2 Placement (15 clips) | Stage 4 Record (batch) |
|---|---|---|---|---|---|
| `v0.1` / `v0.2` | Single-process RL (`W=1`, `NE=4096`), FP64 Stage 2, serial Stage 4 | `6.57 s/iter` (`W=1`, 60-clip TACO) | `1×W=1` baseline | `976.2 s`, `10.1 GiB` VRAM | baseline |
| `v0.2.1` | Intra-GPU CUDA MPS (`W=2/4`), BF16 + `torch.compile`, Warp IK & nearest-surface, Inductor thread cap, adaptive `object_pin`, Stage 2 FP32 Warp, Stage 4 early abort & `--cpu-tail` | `3.80 s/iter` (**1.73×** vs `v0.1` on 60-clip TACO; ~**2.0×** on 32 GiB) | `2×W=2` (**2.51×** vs `1×W=1`, plants OFF; `-53%` host RAM) | `793.6 s` (**−18.7%**), `7.09 GiB` VRAM (**−30.0%**, 45/45 exact rows) | **2.3×–2.7×** (`--cpu-tail on`, persistent Kit, early abort) |
| `v0.4` | **Fused FP32 Warp `arm_plant` + kinematic IK**, realistic 4-hand plants + flat `μ=1.0`, `arm_plant_obs=1` + cosine LR, local `SLOT_SCRATCH`, NUMA CPU affinity, Stage-1/2 GPU & solver rewrite | **`3.65–3.68 s/iter`** (only **+2.2%** vs ideal plant; 2-GPU desktop wall **−7.5%**) | **`2×W=2` Warp: `6,616 s/bundle`** (**1.48×** over `1×W=4` Warp; 8-GPU workstation `0.47` vs `0.29` bundles/GPU-h) | **18.3×** Stage-1 IK, **203.7×** Step 2e, **1.85×** Stage-2 Judge | parity with `v0.2.1` |
| `v0.5.5` | **Stage-4 turbo + floating hand**: eager BF16 SDPA/packed-bmm (**2.3–4.3×**, 0 s compile), 400× less pinned RAM, `TiledCameraCfg` (**1.48×** single), cached `OCC.gate`, batched `LOOK_REDRAW` | parity with `v0.4` | parity with `v0.4` | parity with `v0.4` | **1.48×** single-env tiled; **2.3–4.3×** frozen rollout inference; **400×** less pinned RAM |
| `v0.6` | **End-to-end `K=4` batched render, NVENC, `zstd-6`, decoupled pipeline, reliability & PBR beautify**: `V05_BATCH_ENVS=4` (`24.0 m` spacing), `V05_NVENC=1`, `V05_DEPTH_ZSTD_LEVEL=6` (**1.83×** lossless), `stage4_record.py decoupled/preflight`, `ResourceGate`, `ProgressWatchdog`, `V06_BEAUTIFY=1` | parity with `v0.4` (+ contact-gated finger smoothness) | parity with `v0.4` | parity with `v0.4` | **2.34×–2.45×** end-to-end `K=4` render @ `13.9 GiB` VRAM (`0.009 mm` depth MAE); **1.83×** lossless depth zstd; 0 CPU-idle GPU slots |
| `v0.8` | **Two-lane `K=4` render, CPU preflight (`slots check`, `warm-pose`), ordered frame checks, 40-scene visual aug & AGIBOT G2**: `--render-lanes 2` with `--kit-cache-seed`, pipelined RGB grading, 4-worker `slots check` & frame checks, bounded concurrent shadow links | parity with `v0.6` (+ AGIBOT G2 & vendor finger plants) | parity with `v0.6` | parity with `v0.4` | **1.30×** paired 2-lane vs 1-lane `K=4` render (`10.20 → 13.26` video steps/s on HOT3D); **7.6×** `slots check`, **94×** cached geometry grid reuse, **3.7×** frame verify |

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
   - **Fused Float32 Warp `arm_plant` (`arm_plant_kernels.py`)**: Fuses the 30 Hz command bridge,
     posture-dependent damping `D(q)`, gravity, friction, distal mass, and subset resets into register-resident
     Warp kernels, keeping real-impedance plant overhead to **+2.2%–2.6%** on single-GPU tiers.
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
- **Streaming `zstd` Depth & Fast Preview Encoding (`render/depth.py`, `store/preview.py`)**: Streams depth through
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

## Stage 4 CPU preflight

Before allocating GPUs, run the following once for each hand, arm and dataset with the same code, Python
environment, input tree paths and immutable input snapshot as the recorders. Export the same cache
directory to the CPU check and each recorder. It needs atomic rename and shared file locks.

```bash
export DEXENGINE_STMT_CACHE_DIR="$RUN_ROOT/statement-cache"
python -m dexengine.record.store.slots check --hand dg5f_s --arm rby1 --dataset hot3d
```

The check reads the existing K and J statement and counts every job tree. Four CPU workers at most classify
the objects and apply the normal slot limit. The cache holds counts only. A stale statement still fails
before rollout. In a cold launch the first reader does this work while others wait on the same lock.
A warm launch logs `[STMT_CACHE] hit`. Without this setting the cache lives next to the statement.
The default fast fingerprint only tracks directory and statement changes. For mutable trees set
`V05_STMT_CACHE_FAST=0` on both sides to check per-file metadata, or use a new cache directory for each
snapshot. Keep the input stable throughout the check and recording.

For pose augmentation, build the collision grids once on a CPU host with the judge's Isaac Python,
robot assets and search settings. Export the same writable `HH_MESH_CACHE` to every pose judge and
bake process for that snapshot. Run this independently of the dataset check above.

```bash
export HH_MESH_CACHE="$RUN_ROOT/geometry-cache"
"$PYI" scripts/stage4_record.py warm-pose --arm rby1 --hand dg5f_s
```

This prepares both arms for search and the final mesh guard, including the idle arm. The existing
geometry keys control reuse. Look for `[TORSO_RULER] grid cache hit` in the judge log on robots
with torso guards. Wait for the CPU command to finish before launching the GPU jobs.

For the collision checks after simulation, start with `V05_COLL_POOL_MAX_WORKERS=4` on an
11.5 CPU / 90 GiB host. The code already defaults to this cap. Check the launcher for an override
that sets it to two. Keep fewer workers on smaller hosts. The simulation and the validity thresholds
stay the same. Compare post-check results on identical rollout files because independent simulations
can change the scores.

## Stage 4 render workers

Use the existing record runner for collection. It reuses Kit across consecutive plans with a compatible app
key. Keep matching hand, robot, sequence directory and render settings together. Each job still gets a new
USD stage. An app-key change or the memory guard starts a fresh worker.

For a full `scripts/stage4_record.py bundle` call, append `--render-lanes 2 --lane-root "$LANE_ROOT"`
to the usual GPU command, with `V05_BATCH_ENVS=4`. Each lane runs a complete clip, including the
original visibility check, default look, random looks and redraws. The caller keeps plan order and
writes one dataset after all clips finish. Placement, simulation and the CPU store remain single
bundle stages. Omit these options for the default runner or a CPU-only cache replay. For a one-worker
comparison, use `--render-lanes 1 --lane-root "$LANE_ROOT"`. Both profiles accept the optional
`--kit-cache-seed` below. The lane lock is held until both queues close.

For generated pose variants, choose a writable `--out` inside the data root. Mount a separate
work volume at that subdirectory when the inputs are read-only. The renderer records tree paths
relative to the data root, including the registered `aug/shadow` directories. A separate sibling
volume outside the root cannot represent those paths. Keep `--lane-root` and caches off the input
volume. Each bundle needs an independent work directory.

The split queue can run two independent render commands on one dedicated GPU. Start with one worker.
Use two when independent plans are ready and the GPU spends time waiting for setup. The two lanes share
the card, the item limit and the ready queue. Each owns a temporary directory, persistent Kit queue and
writable caches. Keep the lane root stable within one allocation. Simultaneously running launchers must
have separate roots. Kit still needs the offline extension mirror in `HOME`.

The following commands assume the Isaac interpreter is active, assets have passed preflight, and the
trusted JSON manifest contains one object per independent render. Each object needs `bundle_id`, `dump`,
`seq_dir` and `plan`. Set `hand` and `app_key` for queue affinity. Include the sequence directory in the
key when original and augmented plans use different trees. The first successful claim sets the worker's
preferred group. A worker that loses a race can start on the next available group. Every plan must
own a distinct output directory.
Set `QUEUE`, `MANIFEST` and `LANE_ROOT` to the corresponding paths in the allocation.

```bash
python -m dexengine.record.pipeline.decoupled --root "$QUEUE" --role enqueue \
  --stage gpu_ready --manifest "$MANIFEST"
python -m dexengine.record.pipeline.decoupled --root "$QUEUE" --role gpu-worker \
  --gpu 0 --render-lanes 2 --lane-root "$LANE_ROOT" --batch-envs 4 \
  --persistent-render
python -m dexengine.record.pipeline.decoupled --root "$QUEUE" --role status
```

The persistent executor keeps one Kit per lane, uses the normal session checks and saves per-attempt logs
under `$QUEUE/render_logs`. Give each plan its own output directory and use absolute paths on the worker.
The queue controls retries. A failed worker closes before its next claim. The log stall timeout is
`V05_PERSIST_STALL_S` (360 seconds by default). A resource gate reservation lasts for the worker lifetime.
For arbitrary commands or a process watchdog, replace `--persistent-render` with `--cmd '...'`.
Keep CPU preparation, simulation and storage outside this profile. One worker remains the default.
Use `--render-lanes 1` to run a single persistent session.

For a cold allocation, optionally add `--kit-cache-seed "$COMPLETED_KIT_ROOT/cache"` to the GPU worker
command. Use a trusted, inactive cache from a compatible Kit build, GPU and driver. Point `--lane-root`
at a separate, writable directory. The seed is read only. The worker copies missing `nv_shadercache`,
`shadercache` and `DerivedDataCache` directories concurrently across lanes. It skips locks and symbolic
links, publishes each complete directory by rename and waits for both lanes before claiming work.
Budget space for one copy per lane. A seed does not overwrite an existing directory. Use a fresh lane
root when the Kit build or device changes. Keep the seed available while using the flag.

Look for `[KIT_CACHE] copied=0` on subsequent starts. For an isolated comparison, start a worker on
an empty queue with the same flags to time cache preparation, then enqueue the same plans into separate
queues for each profile. Record this one-time cost and the worker wall time separately. On a shared
filesystem the last open file may briefly outlive a stopped Kit process. A `cleanup pending` warning
names a private queue that could not yet be removed. Check the durable queue before scheduling more work.

The profile checks for 10 CPU threads across both lanes. Each lane needs a budget of 30 GiB available
RAM and 18 GiB free VRAM. The shared headroom is 5 GiB of RAM by default and 2,500 MiB of VRAM.
A missing GPU probe, insufficient budget, a batch above four, or a single-item
limit selects one worker. For shared reservations, use `--gate-dir` and specify the measured memory floors.
Admission checks are estimates. Monitor peaks for each new robot and dataset.

Compare the same dumps, episodes, looks, warmup, cameras, codec, cache state and GPU allocation. Include
cache preparation in the first-run wall time. Report completed episodes and output frames per elapsed
second across both lanes. The per-episode `capture_wall` time includes visibility checks, writer backpressure
and any wait for photometric processing. The `grade_wait` value measures the exposed part of CPU grading.
For the actual codec, inspect `write.video_codec` in the render summary. An unusable NVENC runtime falls back
to software encoding during the probe.

Verify that all expected bundles reached `done`, inspect `failed` and any remaining claims, and compare
decoded frame counts, frame indices, head-view arrays, depth in millimetres and look parameters. Establish
RGB variability with repeated baseline renders using the same settings. Check the brightness and collision
decisions before adopting a profile for a new dataset.

### 48 GiB GPU measurements on HOT3D

One dedicated 48 GiB GPU with 11.5 CPU cores and 90 GiB of host RAM replayed the same four
right-hand clips for `rby1` and `dg5f_s`. Each run used four tiled environments, the same
rollouts, three cameras, room and photometric settings, and five looks per trajectory.
The two clips outside the original field of view entered the augmentation pass.

| Frozen replay | One lane | Two lanes | Mean GPU utilization, one → two | Peak VRAM, one → two |
| --- | ---: | ---: | ---: | ---: |
| Original, 10 episodes | 294.7 s | 227.1 s | 41.7% → 59.7% | 15.2 → 29.9 GiB |
| Augmented, 35 episodes | 568.9 s | 436.9 s | 48.8% → 68.0% | 14.8 → 29.3 GiB |
| Both, 8,805 video timesteps | 863.6 s | 664.0 s | 46.4% → 65.2% | 15.2 → 29.9 GiB |

This is one paired comparison per pass on `57e10f7ed`. The original pass ran one lane first,
the augmented pass ran two lanes first. Each run launched fresh Kit workers with reusable caches.
Seeding both lanes took another 101.6 s once. Across both passes, throughput rose from 10.20 to
13.26 video timesteps per second. GPU samples below 5% utilization fell from 35.0% to 17.1%.
CPU diagnostics overlapped parts of these runs. The times exclude simulation, pose preparation,
dataset packaging and validation. Measure the full bundle on each target workload before sizing a fleet.

The two profiles matched on every decoded frame count, camera and look field, head-view array and
all 8,114,688,000 depth pixels. Decoded RGB varied. The median across 135 videos was 41.79 dB
PSNR and 0.9888 SSIM, with minima of 34.50 dB and 0.9813. Repeating the two-lane original pass
took 214.8 s and gave medians of 45.98 dB and 0.9910 against the first two-lane pass on those
30 videos. Keep this repeat separate from the 135-video comparison.

The merged LeRobot v2.1 dataset passed the episode, frame, statistics and sidecar checks for nine
trajectories and 45 episodes. All three repeated depth files shared the original inode. Two independent
pose simulations differed in numeric state and scores. They agreed on all 34 post-check decisions
and selected the same seven trajectories for the augmented pass.

Separate measurements on the same inputs show where CPU time goes.

| Task | Baseline | Change | Observed check |
| --- | ---: | ---: | --- |
| Classify 2,932 job trees | 6,434.5 s serial | 846.9 s with four workers | Identical counts, K=5 and J=0. A cached CLI invocation took 8.8 s. |
| Prepare four geometry grids | 632.5 s to build | 6.7 s to reuse | All four grid hashes matched. Prebuilding shifts the cost to a CPU host. |
| Check 34 fixed rollouts for collisions | 196.4 s with two workers | 127.0 s with four | All results matched. The baseline sums per-clip checks and the trial includes pool startup. |
| Verify frames in 135 videos | 105.7 s serial | 28.6 s with four workers | All frame counts, dimensions, frame rates, codecs and depth lengths matched. |

With the later CPU and pose changes in `0c715e450`, the four clips needed 44 input links across the
wrist, arm IK and placement directories, down from 14,684. Rebuilding from the same judged cells
matched all 900 variant decisions, 18 accepted candidates and 1,264 arrays. This check stopped before
simulation. The frame verification above used the same revision on the already rendered videos.
These measurements cover the individual changes. They do not establish a full production speedup.

### Where to change Stage 4

The following modules live under `dexengine/record/`. The worker CLI and previous public imports
remain available. For new code, import the module that owns the operation.

| Task | Module |
| --- | --- |
| Check slot and joint counts and size the CPU scan | `store/slots.py` and `store/slot_scan.py` |
| Parse worker options, execute a command or start a worker loop | `pipeline/decoupled.py` |
| Choose the next plan, publish a result, retry or recover an interrupted handoff | `pipeline/stage_queue.py` |
| Acquire a bundle, renew its heartbeat or protect active scratch directories | `pipeline/claims.py` |
| Reserve host and GPU memory, admit lanes or reuse Kit sessions | `pipeline/gate.py` for memory, `pipeline/render_lanes.py` for lanes |
| Prepare private shader caches or retire a stopped worker | `pipeline/kit_cache.py` and `session/persist.py` |
| Parse and preserve room, lighting and colour settings | `looks/augvis/settings.py` |
| Sample and apply colour transforms | `looks/augvis/photometric.py` |
| Configure rooms, materials and per-environment USD copies | `render/batch_scene.py` |
| Schedule tiled frame capture and submit ordered frames to writers | `render/batched.py` |
| Encode RGB and stream lossless millimetre depth | `render/writer.py` and `render/depth.py` |
| Check the decoded RGB frame counts and depth length in episode order | `driver_check.py` and `store/merge_check.py` |
| Map an episode to a dataset chunk and publish identical depth by hard link | `store/layout.py` and `store/depth_links.py` |
| Apply or verify rigid and articulated placement transforms | `augment/scene.py` |
| Build or relocate a writable placement tree and preserve local overrides | `augment/shadow.py` |
| Schedule complete clips and keep their output order | `render/bundle_lanes.py` and `render/clip_all.py` |
| Locate packaged textures for props without changing source USD files | `looks/augvis/model_paths.py` |

Publish the successor state before releasing a claim. If a write fails, the original claim must remain
available for recovery. If only the release fails, recovery keeps the published result. Use
`dexengine/core/atomic.py` to replace a complete text file. Callers still provide any lock needed to
read, modify and write shared state. Creating a claim requires exclusive creation.

Use `store.layout.episode_path` for new datasets and `episode_file` with the dataset metadata for reads.
Episode numbers stay global across chunks. At the default chunk size, episode 1000 is stored as
`episode_001000` in `chunk-001`. Depth files with different sizes never need a hash comparison.
For equal sizes the writer checks SHA-256 and the identity of the file before reusing a sibling.
Each store releases trajectory data after its last look and bounds the cache for interleaved plans.

Keep the render inputs in `cache.RENDER_CODE_FILES` and the placement inputs in
`augment.stage.AUG_CODE_FILES` up to date when moving code. The scene, settings, layout and depth
modules change the affected cache keys. Budget for a first run that rebuilds those entries.

## Fastest Generation Recipe by GPU VRAM Tier

Inspect live recommendations on any host with `python -m dexengine.rl.launch.gpu_recipe --table` (full per-VRAM-tier
table maintained in [Cluster](cluster.md)).

Key flags for peak multi-node / multi-GPU throughput:
- Always point `DEXENGINE_SLOT_SCRATCH` (and container `/tmp`) at **node-local NVMe/SSD**, never shared NFS/PVC.
- Under Slurm/Singularity on shared multi-GPU nodes, bind a job-private `/tmp` (`-B "$LOCAL_TMP:/tmp"`), request
  `>= 8` vCPU and `>= 64 GiB` RAM per `1×W=4` GPU (or `>= 90 GiB` RAM for `2×W=2`), and let `cpu_affinity.py` respect
  the scheduler's cgroup cpuset automatically.
