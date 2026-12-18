# Changelog

Every version lists its changes in behaviour or output against the version before it, newest first. A change is
written here in the same commit as the code that makes it. Changes that leave every output unchanged are listed last
in their version.

## v0.8 (from v0.6)

`v0.8` upgrades DexEngine from `v0.6` with **Stage-4 two-lane batched rendering, CPU preflight caches, ordered
verification, and zero-silent-drop production safeguards**, **AGIBOT Genie G2 CRS-B multi-robot embodiment support**
(`sharpa_wave` & `wuji2` with deterministic wrist adapters and vendor-calibrated drive configs), and **40 real-world
deployment environments with configurable RTX lighting & fast post-render photometric color jitter**.
See the [48 GiB GPU measurements on HOT3D](docs/acceleration.md#48-gib-gpu-measurements-on-hot3d) for the paired
one-lane vs. two-lane comparison, independent CPU checks, and their limits.

### PhysX runtime and throughput

- Run Stages 3 and 4 on the original Isaac Lab 2.3 environment or a separate
  [Lab 3.1 and Isaac Sim 6.2 environment](docs/installation.md#stage-3-and-stage-4-on-isaac-lab-31).
  Normalize body poses, contact reads and applied forces at the simulator boundary.
- Batch trajectory tracking in Stage 1 and vectorize ordered placement scoring in Stage 2.
- Reuse fixed-seed wrist IK within a policy action, read contact data once per step and
  classify each scene once for slot assignment and checkpoint checks in Stage 3.
- Reuse calibrated render sessions when camera and asset fingerprints match. Refresh cameras
  without advancing physics and submit the active views together. The launchers retain the
  Warp cache across workers. Replayed poses and visual variants still require their own observations.

### Stage 4 throughput, two-lane rendering & reliability

- **Two-lane `K=4` rendering & cache seeding (`dexengine/record/render/{bundle_lanes,clip_all,batched,batch_scene}.py`, `dexengine/record/pipeline/{decoupled,render_lanes,kit_cache,stage_queue,claims}.py`):**
  - Added opt-in two-lane rendering (`--render-lanes 2 --lane-root <dir>`) for both full `scripts/stage4_record.py bundle`
    runs and the split `decoupled` GPU worker, keeping episode order, visibility, redraw, and merge rules unchanged while
    lifting paired HOT3D `K=4` throughput from `10.20 → 13.26` video timesteps/s (`863.6 → 664.0 s`, `1.30×`) on a
    dedicated 48 GiB GPU.
  - Added `--kit-cache-seed` to copy shader caches in parallel before claiming render work, affinity-grouped queue scans,
    persistent render plans directly from the shared queue, and race-free Kit worker affinity selection after claim.
  - Pipelined RGB photometric grading with the next tiled capture, separated shared-trajectory look caches, and
    restricted tiled room copies strictly to rendering (physics-only rollout/judging keeps its own spacing).
- **CPU preflight caches & bounded parallel verification (`dexengine/record/store/{slots,slot_scan,merge_check,depth_links,layout}.py`, `dexengine/record/augment/{warm_pose,shadow,rollout_archive,place_gen,bake}.py`, `dexengine/record/driver_check.py`):**
  - Added `python -m dexengine.record.store.slots check` with writable `DEXENGINE_STMT_CACHE_DIR` and 4-worker concurrent
    tree classification (`6,434.5 → 846.9 s`, cached check `8.8 s`).
  - Added `scripts/stage4_record.py warm-pose` with shared `HH_MESH_CACHE` (`632.5 → 6.7 s` grid reuse) and bounded
    concurrent shadow-tree linking (`14,684 → 44` links on the 4-clip HOT3D check) with relocation-safe link retargeting.
  - Shared ordered frame checks between recording and merge (up to 4 single-threaded decoders, `105.7 → 28.6 s`),
    hard-linked identical depth files across visual looks, and validated generated tree paths before starting Kit.
- **Zero-silent-drop production safeguards & memory isolation (`dexengine/record/{chain,driver_check,store/lerobot,session/persist,session/persist_guard,session/persist_kit,looks/augvis/model_paths}.py`, `dexengine/core/atomic.py`, `scripts/_isaac_env.sh`):**
  - Retried `ffprobe` on transient metadata failures and raised immediately on null/zero video dimensions; verified
    `episodes_stats.jsonl` row counts and video/depth frame counts against planned episodes; failed fast on excessive
    augmentation holds (`region dump missing > 2` or `> 25%` held).
  - Enforced a `24 GiB` absolute RSS cap on persistent render workers, measured relative growth from first actual
    capture, separated lifetime child RSS from new pool peaks, detached watchdogs from shared-storage logs, resolved
    mirrored prop textures via worker-local anonymous USD layers without modifying verified USDs, raised
    `bake.VARIANT_S` default to `2400 s`, and shared atomic text writes (`dexengine/core/atomic.py`).

### Multi-robot embodiment: AGIBOT Genie G2 CRS-B (`g2_crsb`) & vendor drive plants

- **G2 CRS-B embodiment & deterministic wrist adapters (`configs/robots/arms/g2_crsb.yaml`, `configs/robots/mounts/g2_crsb+{sharpa_wave,wuji2}.yaml`, `assets/robots/g2_crsb/`, `assets/robots/mounts/g2_crsb+*/`, `dexengine/core/{arms,embodiment}.py`, `dexengine/robots/{mount_parts,urdf/truncate,usd/hand_look,usd/render_body,usd/split_arm,vendor}.py`):**
  - Integrated AgiBot's Apache-2.0 Genie G2 CRS-B (ROKAE 7-DoF dual arms, 37 links, 36 joints, 52 meshes, `LICENSE` and
    `THIRD_PARTY_NOTICES`) with canonical fixed working posture (`base=[-0.68, 0, 0]`, `+8.02°` chest lean, PD-held G2
    head camera) and G2 OmniPBR body materials.
  - Added deterministic solid-of-revolution wrist adapters for `g2_crsb + sharpa_wave` (`16.0 mm`) and `g2_crsb + wuji2`
    (`5.6 mm` collar matching the `34.1 mm` offset and `1.880°` flange tilt) with `0.000 mm` gap.
- **Vendor-calibrated arm & finger plants (`configs/rl/{arm_plant_g2_crsb,finger_plant_sharpa_wave}.yaml`, `configs/rl/vendor_plants/`, `dexengine/rl/tasks/scene/{finger_plant,robot}.py`, `dexengine/rl/tasks/mdp/actions/arm_command_path.py`):**
  - **AGIBOT G2 CRS-B (`arm_plant_g2_crsb.yaml`)**: combines AgiBot's official passive drive sysid
    (`g2_crsB_drive_params.sysid.yaml`: per-joint L/R `armature`, `dof_damping`, `dof_frictionloss`), ROKAE 7-link
    kinematics/caps (`110/70/19 Nm`, `3.3/5.0 rad/s`), and the 30 Hz impedance controller (`[80]*6+[40]`).
  - **Sharpa Wave (`finger_plant_sharpa_wave.yaml`)**: exact 22-joint official MIT-mode `kp`, `kd`, `armature`, and
    `friction_nm` from `sharpa-robotics/sharpa-urdf-usd-xml` (`MITmode.usda`) via new `override_kp` and per-joint
    `kd`/`armature` support.
  - **Wuji Hand 2 (`configs/rl/vendor_plants/finger_plant_wuji2.yaml`, `--set plant_profile=vendor`)**: keeps the realistic default finger drive in `configs/rl/finger_plant_wuji2.yaml` and adds Wuji Technology's official `wuji-isaaclab` `HAND2_DRIVE` 20-joint calibration as an opt-in vendor profile.

### Stage-4 40-scene deployment library, RTX lighting & photometric jitter

- **40 real-world deployment scenes (`dexengine/record/looks/augvis/{rooms,room_builders,room_primitives,room_textures,settings,scene,render}.py`):**
  - Added 40 parametric architectural scenes across 6 domains (kitchens, dining/cafes, workspaces/labs, living rooms,
    commercial/retail/medical/outdoor, workshops/reference studios) with deterministic procedural textures (`room_textures.py`,
    zero external downloads) and per-environment `K`-batched USD room cloning.
- **Configurable RTX lighting & fast post-render photometric color jitter (`dexengine/record/looks/augvis/photometric.py`):**
  - Added deterministic exposure, temperature, saturation, brightness, contrast, gamma, and RGB channel jitter
    preserving brightness retry keys and exact depth/head-view parity.
- **Retargeting & geometry hygiene (`dexengine/data/{artic/fk,contact/geom}.py`, `dexengine/retarget/`):**
  - Shared hinge rotations across data preparation and contact geometry and unified floating-hand translation limits.

## v0.6 (from v0.5.5)

`v0.6` upgrades DexEngine from `v0.5.5` with **end-to-end mass-scale Stage-4 rendering acceleration** (auto
VRAM-tiered `K`-batched `TiledCameraCfg`, hardware NVENC H.264, lossless `zstd-6` depth, streaming `144×`-lower-RAM
LeRobot stats, and a production CLI for CPU/GPU decoupled workers), **full robot body + 4-hand 3-channel PBR visual
beautification with a zero-untextured-objects guarantee (`V06_BEAUTIFY=1`)**, **zero-leak production reliability**
(`ClaimLease`, `fcntl.flock` FIFO `ResourceGate`, `scratch_guard`, progress/GPU watchdog, preflight validator, and
SIGPIPE/zombie-safe worker reapers), and **Post-Grasp Contact-Gated Finger Smoothness** resolving the post-grasp finger
tremor noted in `v0.5.5`. All opt-in switches preserve legacy defaults cleanly unless enabled.

### Stage-4 mass-scale rendering, encoding & CPU/GPU decoupling

- **End-to-end auto VRAM-tiered `K`-batched `TiledCameraCfg` rendering (`V05_BATCH_ENVS=auto|4`, `dexengine/record/render/{batched,episode,clip_session,markers_scene,cameras,clip_all}.py`, `dexengine/record/looks/augvis/{scene,render}.py`, `dexengine/record/scene/supports.py`, `dexengine/record/session/{entry,persist_kit}.py`, `dexengine/rl/{cli,env_setup/scene_look}.py`):**
  - Completes end-to-end temporal-batched rendering over `v0.5.5`'s `BatchedRig` foundation: anchors `GridCloner` `env_0`
    at `(0, 0, 0)` with `24.0 m` zero-overlap/UV-aligned room spacing (`BATCH_ENV_SPACING_M`), cloning Look-D rooms,
    walls, floors, ceilings, baseboards, ceiling panels, props, distractors, and per-trajectory supports/extras/place
    markers onto `env_1..K-1`.
  - Adds automatic VRAM-tiered batch sizing (`auto_batch_envs` / `V05_BATCH_ENVS=auto` scaling across 16–80 GiB GPUs)
    and sub-windowed temporal `K`-chunking (`capture_frames_batched`, bounded `<= 40` frames/env host buffer) across
    both Look-D and every random augvis look with exact sequential `EpisodeWriter` order and 1 batched async D2H sync
    per step.
  - Empirically verified on a 48 GiB GPU (197 frames × 5 looks, Ego L/R 720p + Exo 1920p + Ego Depth): **2.34×–2.45×**
    faster frame rendering (`13.1 s → 5.3–5.6 s`, `25.5 ms/frame` vs `61.1 ms/frame`) at **13.9 GiB VRAM** (`K=4`
    sweet spot), with **0.009 mm depth MAE (0.000 mm p99)** across all 5 looks and **40.0 dB RGB PSNR** on `env_0`
    (`K=1` `TiledCameraCfg` remains available at `41.0–41.4 dB` RGB PSNR and `0.00000 mm` depth MAE).
- **Hardware NVENC encoding, lossless `zstd-6` depth & `144×` streaming LeRobot stats (`dexengine/record/render/writer.py`, `dexengine/record/store/{lerobot,store}.py`):**
  - Added `V05_NVENC=1` (`h264_nvenc`, auto-probing system `/usr/bin/ffmpeg` with automatic first-frame fallback to
    `libx264`), removing the CPU `libx264` write bottleneck (`2.7–4.1 s/ep`) exposed by `K=4` rendering.
  - Added configurable `V05_DEPTH_ZSTD_LEVEL` (default `12`; `6` measured **`6.6 s → 3.6 s` = `1.83×` faster** at exact
    **0.00000 mm / max 0 mm** lossless depth parity).
  - Replaced full-episode in-memory stats accumulation in `lerobot.py` with streaming Welford/min-max statistics
    (`~144×` lower peak RAM during large-bundle dataset finalization).
- **Production CLI for CPU/GPU decoupled Stage-4 pipeline (`dexengine/record/pipeline/decoupled.py`, `scripts/stage4_record.py`):**
  - Added `scripts/stage4_record.py decoupled` CLI (`enqueue`, `cpu-worker`, `gpu-worker`, `reclaim`, `requeue-failed`,
    `status`) with `v0.6` `gpu_env_defaults` (`V05_TILED_CAMERA=1`, `V05_BATCH_ENVS=auto`, `V05_FIRST_WARMUP=8`,
    `V05_NVENC=1`, `V05_DEPTH_ZSTD_LEVEL=6`).
- **Render-hang watchdog & look-settle optimization (`dexengine/record/session/launch.py`, `dexengine/record/looks/look_settle.py`):**
  - Lowered per-job `persist_kit` stall timeout (`V05_PERSIST_STALL_S`) to `360 s` (6 min) and enabled flat-settle early
    exit (`flat_on=True`) in `look_settle.py`.

### Visual beautification, full robot/4-hand 3-channel PBR textures & zero-untextured-objects (`V06_BEAUTIFY=1`)

- **Procedural 3-channel tileable PBR texture engine (`dexengine/record/looks/pbr_tex.py`):**
  - Pure NumPy+PIL seamlessly periodic `256×256` generator producing correlated `albedo` (sRGB), `roughness` (raw L),
    and tangent-space `normal` (RGB) maps across 8 physically grounded surface archetypes (`brushed`, `beadblast`,
    `silicone`, `fabric`, `wood`, `ceramic`, `organic`, `leather`) bound via object-space triplanar `OmniPBR.mdl`.
- **Full RB-Y1 robot body + ALL 4 hands textured & wrist-adapter default (`dexengine/core/hand_looks.py`, `dexengine/robots/usd/{hand_look,render_body}.py`):**
  - **RB-Y1 body (`render_body.py`)**: upgrades flat CAD arm & torso materials to 3-channel brushed satin aluminum,
    satin bead-blasted silver, and dark-anodized graphite, with arm-hand wrist adapters (`render_parts.add()`) baked by
    default.
  - **Sharpa Wave W01 (4-tone, 60/60 visual units)**: dark anodized wrist (`flange_B`/`wrist_B`), CNC brushed silver
    knuckles (`*_VL`, symmetric L/R), cool anodized slate-silver outer shell, and vendor-matched slate-grey
    micro-stippled tactile silicone fingertips (`elastomer_HB1_*`).
  - **Wuji2 (56/56 visual units)**: woven matte-black technical twill/knit fabric glove (`pattern="fabric"`).
  - **Tesollo DG-5F-S (50/50 painted units)**: brushed titanium-aluminum finger links + off-white micro-stippled
    silicone fingertips while preserving the white/green logo cover.
  - **XHand Pro (150/150 visual units — newly declared in `HAND_LOOKS`)**: satin pearl-white dorsal shells, velvety dark
    silicone tactile sensors, anodized dark-slate finger/palm frames, and brushed silver wrist coupler while preserving
    cyan LEDs.
  - `hand_look.problems()` verifies all 3 texture channels (`diffuse_texture`, `reflectionroughness_texture`,
    `normalmap_texture`), and `beautify.upgrade_robot_materials_on_stage()` upgrades cached robot USDs at render time
    with zero physics mutations.
- **Zero-Untextured-Objects Guarantee & Balanced Scene Beautify (`dexengine/record/looks/beautify.py`, `look_d.py`, `rev.py`, `augvis/{sources,allow,scene,render}.py`):**
  - Enabled by default in `decoupled.gpu_env_defaults()` (`V06_BEAUTIFY=1`; `V06_BEAUTIFY=0` stays bit-exact Look-D).
  - Every visible object mesh lacking an image texture (`UsdUVTexture` / `diffuse_texture`) receives a semantic
    3-channel PBR texture set preserving non-clay authored hues while leaving scanned textured objects and all physics
    colliders untouched (`beautify.untextured_object_meshes() == []`).
  - Enables RTX AO (`0.35 m`, `0.65`), 1-bounce RTX Reflections (`maxRoughness=0.50`), 4000K-calibrated ambient fill,
    natural Iray Reinhard tonemapping, warm medium-oak 3-channel PBR for `SM_Cupboard`, and expanded GSO distractor
    exclusion.

### Production fleet reliability & zero-leak pipeline engineering

- **Built-in process-level THP compaction-storm guard (`dexengine/core/thp_guard.py`, `dexengine/__init__.py`, `scripts/stage4_record.py`):**
  - Automatically exports `NUMPY_MADVISE_HUGEPAGE=0`, clears `THP_MEM_ALLOC_ENABLE`, and invokes unprivileged Linux
    `prctl(PR_SET_THP_DISABLE, 1)` on startup (before NumPy import), inherited across `fork`/`exec` by all child
    workers (Isaac Sim, renderer, ffmpeg) to prevent multi-worker direct memory compaction storms on `defrag=madvise`
    hosts. Opt out via `DEXENGINE_ALLOW_THP=1`.

- **Orphan-zero `ClaimLease`, `LeaseHeartbeat` & `reap_stale_claims` (`dexengine/record/pipeline/decoupled.py`):**
  - Replaces static lock directories with TTL-leased claims renewed by a background `LeaseHeartbeat` thread and
    automatically reclaimed on crash, OOMKill, or host disconnect so claims can never leak as permanent orphans.
- **FIFO `fcntl.flock` Python `ResourceGate` & `scratch_guard` (`dexengine/record/pipeline/gate.py`, `dexengine/core/capacity.py`):**
  - Atomic `fcntl.flock` + live-PID JSON reservations (`os.kill(pid, 0)` auto-reaps dead reservations), strict FIFO
    wait queue, cgroup v2/v1 + host `/proc/meminfo` RAM guards, per-stage concurrency limits (`max_concurrent_by_stage`),
    co-tenancy `cap_vram_mib`, lifetime `max(measured_vram, stage_floor_mib)` per-GPU accounting, and `scratch_guard`
    local disk-space protection.
- **Outcome-based progress & GPU-utilization watchdog (`dexengine/record/pipeline/watchdog.py`, `--role watchdog`):**
  - Supervises live artifact progress (`NO_PROGRESS_STALL`, default 30 min) and GPU utilization (`GPU_IDLE_STALL`,
    `<5%` for 15 min with 0 new artifacts), emitting structured JSON alerts under `<queue>/alerts/` and cleanly
    terminating the process group (`SIGTERM` -> `SIGKILL`).
- **Pre-launch Stage-4 Preflight Validator (`dexengine/record/pipeline/preflight.py`, `scripts/stage4_record.py preflight`):**
  - Validates `configs/record/user_holds.tsv`, canonical `seq_dir_identity()` tree paths, symlinks across `data/` and
    `precompute/`, `augvis_v2/manifest.json` assets, and RL owner ledger checkpoints before scale-out (exit `2` on drift).
- **Orphan-worker reaper hardening (`dexengine/record/session/persist_guard.py`):**
  - Hardened `arm_kill` and `watch_owner` reapers against `SIGPIPE` short-circuiting (`trap '' PIPE` + decoupled
    `kill -9`) and added `/proc/<owner>/stat` zombie (`Z`) detection so `render_clips` workers never outlive dead or
    zombie parents.
- **Stage-4 pipeline edge-case fixes (`dexengine/retarget/f0/{prejudge,repair_cfg}.py`, `dexengine/record/augment/{bake,bake_post}.py`, `configs/record/user_holds.tsv`):**
  - Added `stage4_eligible_clips()` and `f0.prejudge --skip-user-holds`, raised deterministic `f0` `SIDE_BUDGET_EVALS`
    from `45,000` to `75,000`, added configurable `DEXENGINE_BAKE_VARIANT_S` (`1800 s` default) + bounded CPU worker
    threads (`2`), and recorded verified raw-mocap defect holds in `configs/record/user_holds.tsv`.

### RL: Post-Grasp Contact-Gated Finger Smoothness (anti-tremor)

- **Pure train-only contact-gated finger smoothness (`configs/rl/recipe.yaml`, `configs/robots/hands/{wuji2,sharpa_wave,xhand_pro,dg5f_s}.yaml`, `dexengine/core/hands/spec.py`, `dexengine/rl/{cli_args/tracking_ppo,launch/plan,tasks/mdp/rewards/task,train/overrides_rewards}.py`):**
  - Added per-finger `finger_joint_group_idx` (`0..4`) SSOT to `HandSpec` across all 4 hands (29/29 CPU unit tests verified).
  - Added contact-gated sticky envelope `c_f(t) = max(1[F_f > 0.05], 0.85 * c_f(t-1))` over `ContactMatchBase._robot_obj_force_mag`,
    applying 1st- and 2nd-order finger action smoothness (`--finger_contact_rate_weight` / `FCARW`,
    `--finger_contact_acc_weight` / `FCAAW`, optional `--finger_smooth_anneal_start` / `FS_ANNEAL`) **only after
    contact**, leaving pre-grasp approach speed, action contract, switches, and Stage-4 unchanged.
  - Verified on unimanual (`clean10_idleL`) and bimanual shared-object (`clean10_both_sh`, 40 finger joints) benchmarks
    (seed 42, MI=1000, PARK judge): default `FCARW=0.35`, `FCAAW=0.50`, `FS_ANNEAL=0` preserved **100% (`6/6`)** of
    baseline-passing clips while reducing held-phase 3-finger target acceleration by **-38% to -49%** (thumb peak
    **-49%**, bimanual left hand **-57%**), obs direction flips by **-17% to -20%**, and `6 Hz+` high-frequency jitter
    by **-25% to -26%** (set `0/0/0` to disable, or `0.50/1.00/0.50` for strong fixed-horizon smoothing).

### Codebase cleanup & consolidation (output-preserving)

- Removed 10 redundant/dead files (thin CLI shims `stage4_decoupled.py`/`stage4_preflight.py` folded into
  `scripts/stage4_record.py`; orphaned `webmedia.py`/`auto_mi.py`; single-caller tiny modules `pipeline/clips.py`,
  `rl/run_context.py`, `rl/tasks/mdp/surface.py`, `placement/status_fold_scope.py`, `robots/bake_meta.py`,
  `robots/objects/render_overlay_tables.py` merged into their owning modules).
- Deduplicated shared helpers (`run_identity.git_state`, `decoupled._run_worker_loop`, `bake._send_to_pool`,
  `cameras._exo_cam_cfg`, `collision_groups.can_use_groups`, `token_policies._trunk_update_path`), removed hot-loop
  unused imports, 8 dead methods, 13 dead constants, and noisy debug logs across `record/`, `rl/`, and `retarget/`.
- Fixed Pillow `Image.fromarray(..., mode=...)` deprecation in `pbr_tex.py`, `driver_check.py` `git status` paths,
  unclosed `np.load` / `open` handles, and synced
  `docs/{acceleration,configuration,pipeline}.md` and `pyproject.toml` to `0.6.0` (`ruff` 0 errors, `code_shape` PASS).

## v0.5.5 (from v0.4)

`v0.5.5` updates DexEngine from `v0.4` with built-in floating-hand embodiment support (`DEXENGINE_ARM=floating`),
Stage-3 RL warm-start & early-stop speedups, Stage-2/4 kinematic & pose-augmentation throughput optimizations, and
Stage-4 inference, VRAM, rendering, and mass-scale pipeline accelerations — while preserving physical constraints,
contact thresholds, video/depth codecs (`libx264 -crf 17 -preset veryfast`, `zstd -12`), and LeRobot dataset schema
(`merge_check.shape_diff == []`). Arm outputs remain physically unchanged (measured Stage-4 render parity against
`v0.4`: **40.5–41.4 dB RGB PSNR**, **≤ 0.002 mm depth MAE**; exactness oracles enforce zero semantic drift).
`DEXENGINE_ARM=floating` runs every stage through the arm's code path, branching only where an arm is assumed, so
arm-agnostic improvements (trainer, caches, stores, writers) serve both bodies. Pipeline cache keys (`CODE_FILES`,
`AUG_CODE_FILES`, the render code set) change, so cached pieces recompute once.

### Known behavior: real-world actuator gains & finger tremor (from `v0.4` onward)

- **Higher-fidelity real-world gains with increased post-grasp finger tremor:** Starting in `v0.4` and carried into the
  `v0.5.5` codebase and Hugging Face dataset release, DexEngine reflects real-world robot arm and hand actuator gains
  more faithfully (`arm_plant=real_impedance`, `finger_plant=identified`, and flat `μ = 1.0` contact friction across
  all four hands). While this narrows the dynamics gap to physical hardware, the stiffer real-world finger gains
  interacting with rigid-body object contact introduce **noticeably more high-frequency finger tremor/oscillation
  during grasp-hold phases** compared to earlier softer-gain releases (`v0.2.1` and prior). Suppressing post-grasp
  finger tremor without relaxing contact or success criteria is targeted for the next release (`v0.6`).

### Stage-4 acceleration, inference & mass-scale efficiency

All new runtime accelerations preserve output schema, dataset codec (`libx264 -crf 17 -preset veryfast`, `zstd -12`),
and physical/visual parity. Opt-in switches leave legacy defaults intact unless enabled.

- **Zero-compile eager BF16 frozen-policy inference (`dexengine/rl/agents/token_policies.py`, `dexengine/rl/eval/run.py`, `dexengine/rl/train/frozen_eval_run.py`):**
  - Enabled eager BF16 + packed-`bmm` + Flash/CuDNN `F.scaled_dot_product_attention` (`_trunk_infer_eager_bf16`) as the
    default fast path when `DEXENGINE_TOKEN_FROZEN_BF16=1`, delivering **2.26×–4.26×** faster policy trunk inference
    across `B=128..4096` with **0.0 s** cold-start compile latency (eliminating the ~60 s `torch.compile` warmup tax on
    short single-clip rollouts; set `DEXENGINE_TOKEN_FROZEN_COMPILE=1` to opt into dynamic `torch.compile`).
  - Switched frozen replay / evaluation loops (`rl/eval/run.py`, `rl/train/frozen_eval_run.py`) to
    `torch.inference_mode()` with `.clone()` safety before buffer writes.
- **Bucketed active-env policy masking & fused rollout sync (`dexengine/rl/judge/rollouts_batch.py`):**
  - Added opt-in active-environment policy slicing (`V05_ACTIVE_ENV_POLICY=1`): when `PARK` is enabled, slices policy
    forward passes to bucketed active counts (`16..4096`), eliminating wasted forward compute on parked environments.
  - Fused `newly_done.any()` and `next_done[:batch_size].all()` into a single GPU-to-host sync check per step.
- **400× CUDA pinned-memory & 800× warmup-buffer reduction (`dexengine/rl/eval/traj_record.py`, `dexengine/record/rollout/recorder.py`):**
  - Replaced full-episode pinned host tensors (`~20.56 GiB` at `NE=4096`) with a **2-slot double-buffered pinned DMA
    staging ring** (`~50 MiB`, **~400×** less pinned RAM) feeding a pageable host buffer, releasing staging and trajectory
    buffers immediately on `finalize()`.
  - Added compact warmup-pass recording (`V05_COMPACT_WARMUP_BUF=1`, `14 * len(sides)` columns, **~800×** smaller) while
    preserving bit-exact `ep_table`, `ep_score`, and `ep_rank_key` (with `_buf_sides_cols()` keeping `AugRecorder` intact).
- **Pure-lossless single-env Stage-4 render accelerations (`dexengine/record/render/{cameras,episode,episode_frames,rig,body,clip,clip_all,clip_phases,clip_session,visibility}.py`, `dexengine/record/scene/{extras_rules,extras_apply}.py`, `dexengine/record/looks/{augvis/render,rev,look_run,look_d}.py`, `dexengine/record/episodes.py`):**
  - **`TiledCameraCfg` drop-in (`V05_TILED_CAMERA=1`)**: Switches collect cameras to Isaac Lab `TiledCameraCfg` for a
    **1.10×–1.48×** single-env render speedup at **41.0–41.4 dB RGB PSNR / ≤1 mm depth max**.
  - **Cached occlusion & sightline oracle (`V05_FAST_OCC=1`)**: Caches `_LAST_POSES` with a 2-step `<1e-5 m` exactness
    oracle for `OCC.gate` and `build_swept` sightlines (`~25–50 s → 0.02 s` per clip).
  - **Configurable renderer warmup (`V05_FIRST_WARMUP`)**: Exposes the first-frame path-tracer warmup count (default
    `32`; `8` verified `0 mm` depth / `>41 dB` RGB).
  - **Zero-allocation head calibration & floating-hand skip (`rig.py`)**: Reuses GPU `[1, K]` joint index/target buffers
    (`_v05_head_buf`) and skips redundant virtual-head updates (`_v05_vhead_key`).
  - **Batched random-look spare-card redraws (`V05_BATCH_REDRAW=1`)**: Groups spare-card `LOOK_REDRAW` clips into a
    single grouped session per wave (`redraw_grouped_random`) while preserving full `redraw_problems` compatibility.
  - **Same-Look Look-D grouping, per-trajectory caching & dryrun caching**: Grouped Look-D pose variants into one
    fixed-look render session (`V05_GROUP_LOOK_D`, default `1`), added deterministic per-trajectory random look-D
    caching (`per_traj_random`) and clip-level resume safety, cached identical `dryrun()` outputs, sorted clips by
    variant count to minimize `persist_kit` restarts, and handled symlinked sequence roots (`V054_SYMLINK_SEQDIR`).
  - **In-worker RAM caches & multi-dz stability**: Added in-worker `orig_camera` calibration reuse (`V05_CACHE_ORIG_CAM`),
    `IDLE.measure` cache (`V05_CACHE_IDLE`), `EXV.apply` cache (`V05_CACHE_EXV`, saving pre-`_place()` USD paths via
    `V054_EXV_CACHE_V2`), swept-volume cache (`V05_CACHE_SWEPT`), and cross-round `allow.json` reuse; rebuilt torso visual
    holders in-place when consecutive episodes carry different `root_z_offset_m` values (`body.py`, `episode.py`).
- **Mass-scale multi-env batched renderer (`dexengine/record/render/batched.py`, `dexengine/record/cache.py`):**
  - Added `BatchedRig`, `clone_room_prims`, `validate_env_spacing` (`>= 12 m` zero-bleed room spacing),
    `plan_render_waves`, and `render_wave` (`V05_BATCH_ENVS=4` sweet spot: **3.10×** env-FPS at `15.4 GiB` VRAM on a
    `48 GiB` GPU, single `sim.render()` + batched async D2H copy per step across `K` isolated Look-D rooms).
  - Registered `dexengine/record/render/batched.py` in `RENDER_CODE_FILES` and `capture_batch` in the look-guard test.
- **CPU/GPU decoupled Stage-4 pipeline (`dexengine/record/pipeline/decoupled.py`):**
  - Added atomic `O_CREAT|O_EXCL` filesystem `StageQueue` (`pending → cpu_claimed → gpu_ready → gpu_claimed → done`),
    stale-claim reclamation (`reclaim_stale`), `run_cpu_worker`, `run_gpu_worker`, and `gpu_env_defaults`, allowing CPU
    augmentation/prep workers and GPU render workers to scale independently without GPU idle stalls.
- **Store, writer, prefetch, persistent Kit & memory hygiene (`dexengine/record/store/{store,lerobot}.py`, `dexengine/record/render/writer.py`, `dexengine/record/session/{kit,launch,persist_kit}.py`, `dexengine/record/augment/scene.py`, `dexengine/rl/eval/run.py`):**
  - Hardlinked identical media/force files in `store.py` (`V054_STORE_OPT`), added configurable writer/encoder/zstd thread
    caps (`V05_RENDER_THREADS`, `V05_FFMPEG_THREADS`, `V05_ZSTD_THREADS`), skipped throwaway PPO/skrl Runner init in
    `rl/eval/run.py` for `--kinematic_replay --record_session`, and fixed `prefetch.py` concurrency (`V05_PREFETCH_CONCURRENT`).
  - Hardened persistent Kit sessions: kept `--sequence_dir` in `persist_kit.py` `app_key` (`PER_CLIP_ARGS`), guarded
    `SUP`/`EXV` log checks on `resumed_all` runs, unlinked defective `render_clip` JSONs before exit, made stall timeout
    (`V05_COLLECT_STALL_S`, default `1200`) and `RSS_GROW_MAX` (`DEXENGINE_PERSIST_RSS_GROW_MAX`) configurable, and
    accepted verified legacy articulated trees (`V054_ARTIC_LEGACY_COMBO`).

### Stage-3 RL training & Stage-2/4 kinematic throughput

- **Stage-3 RL warm-start v3 & online Auto-MI (`dexengine/rl/train/{trainer_build,overrides_schedule,post_hook,summary,auto_mi}.py`):**
  - Added `DEXENGINE_WARM_START_CKPT` same-embodiment and bimanual-to-unimanual (`trunk_{l,r}._idx_k`) weight and
    running-statistic transfer with dead-feature variance clamping, fresh optimizer/cosine schedule, and log-std reset
    (`DEXENGINE_WARM_START_LOG_STD`, `DEXENGINE_WARM_START_SP_*`, `DEXENGINE_WARM_START_TIGHTEN_SCALE`).
  - Added online PPO saturation/plateau early-stop (`DEXENGINE_AUTO_MI`) and dataset-agnostic clip-feature budget
    estimator (`auto_mi.py`) synchronized across ranks at checkpoint boundaries.
- **Stage-2 / Stage-4 ArmIK, sharded Judge-L & pose-augmentation throughput (`dexengine/placement/{arm_flip,final_guard,coarse_path/{dp,dp_solve},judge/{accept,aug_cells,confirm,gate,guard_pool,track}}.py`, `dexengine/record/augment/{cells_pick,cells_steps,coll_check,coll_gate,coll_pool,place_gen,run,stage_run,stage,bake}.py`):**
  - Switched 14 `ArmIK` call sites to `_dls_fast` (bitwise-exact DLS solve).
  - Batched `_track_live` confirmation in `aug_cells.py` (`V05_POSEAUG_CONFIRM_BATCH`, default `128`, wave floor `80`)
    and added clip-level parallel sharding for Judge-L in `cells_steps.py` (`V05_JUDGE_SHARDS`).
  - Added adaptive multi-wave Judge-L early stop (`V05_POSEAUG_CELLS_*`), `--no-ref` pv00 fallback (`V05_POSEAUG_ALLOW_NOREF`),
    resident collision worker pool (`coll_pool.py`, `V05_POSEAUG_COLL_POOL`), smart pre-bake ordering and duplicate pv00 skip,
    bundle-batched post-gate (`V05_POSEAUG_BATCH_POST`), optional `contact_all` sidecar aliasing (`bake.py`), fast
    `pen_cross_guard` rejection, inode-keyed LRU caches + `malloc_trim(0)`, and `gc.freeze()` + `nice -n 10` before fork.
- **Runtime & evaluation compatibility (`dexengine/rl/eval/cfg_overrides.py`, `scripts/capped.sh`):**
  - Stripped saturated `power`/`power_left` reward terms in eval when `arm_plant` is enabled; accepted canonical `K_TOP`
    marker in `stage.py`; honored `CAPPED_OUTER_CGROUP` in `scripts/capped.sh`.

### Floating hand as an embodiment (core + RL)

- The floating body (wrench and virtual-joint wrist drives, anchors, reset) lives as a built-in package under `dexengine/rl/tasks/floating_hand/`. The URDF generator and the USD bake
  moved to `dexengine/rl/assets/`. The bake sources `scripts/_isaac_env.sh` (IsaacLab location, venv, EULA) and puts
  the tree on `PYTHONPATH`, as the combo bake does.
- `hooks.floating_hand()` registers the built-in body when `DEXENGINE_ARM=floating` and prints
  `[HOOKS] floating hand: built-in body`. No plugin switch is needed. Recorded launch environments continue to resolve cleanly.
- `core.floating` is the single identity owner:
  - `DATA_WORLD_ARM = floating`: the floating hand reads its own data world.
  - `BODY_ARM = rby1` / `body_arm()`: base pose, robot spot, mounts and source URDF.
  - `SUPPORTED_HANDS` adds xhand_pro and dg5f_s. Their USD bakes run on GPU; a missing bake dies.
- `combo_for(hand, "floating")` returns `floating_<hand>`.
- Physics parity with the arm version. A CPU test resolves both robot configs for all four hands under the launcher's
  own plant defaults (`sysid_default.apply`); only arm and wrist keys may differ.
  - Gravity now acts on the floating hand; the wrench's load observer carries the weight. The paper's floating rows
    ran weightless.
  - The realistic finger plant (`configs/rl/finger_plant_<hand>.yaml`) is the floating hand's launch default for
    all four hands, matching the arm configuration. The arm plant and its observation stay arm-only.
  - The hand links take the arm body's identified-plant link damping for the same hand and profile
    (`arm_plant._floating_hand_link_damping`; 0 for all four hands).
- Training runs write `embodiment.json`. A warm start from a donor of the other embodiment dies.

### Stage 1 → 2: the floating data world (human demonstration + desk, no arm stages)

- `stage2_ground.sh --arm floating` keeps f0 and the desk rules. It replaces the arm placement search, arm IK, arm
  retime and gate with a closed-form anchor (`dexengine.placement.floating_anchor`, marker `[FH_ANCHOR]`):
  - **Yaw:** z × (R − L wrists) for two hands, wrist → main object for one hand. An undefined facing dies.
  - **xy:** the hand + object bbox centre goes to `X_WORK = -0.28`, clamped to the dataset desk box.
  - **Height:** `robot_z_off = stance_z_off(dataset)`, the first dz cell of the arm judge's policy (taco −0.1925 m).
  - An oracle test checks the yaw against the arm path's adopted yaw: median 0°, p95 18° on 114 taco rows.
- The unchanged bake, body and wrist steps and the contact derivation write `trees/floating_<hand>/` with an identity
  time map. `retime.time_map` is the single writer of those keys.
- `final_guard.check_floating` is the branch's final check. The floating world is lenient where only the arm body
  needs a rule: the invisible RB-Y1 has no collision, so it keeps no standing spot (`coords.robot_keepout` gives the
  floating hand a radius-0 disc). Objects on the desk and the hand above the desk top are still checked.
- The floating world has its own final ledger, `overfit/hands/<hand>/ledger_floating/status_final_<axis>.tsv`.
  `stage2_ground.sh --arm floating --fold` (or `python -m dexengine.placement.floating_anchor --fold-chunk DIR`)
  folds the anchor rows into it (OK → ADOPTED), and a floating combo's training roster reads it. The arm body's
  ledger and roster do not change.

### Stage 4: floating record, pose augmentation, render and store

- **Session:** reads the body from the canonical dump and prints `[COLLECT_SESSION] body: floating hand`. Arm and
  floating Kits never share a session.
- **Recorder:** on floating, adds `wrist_pose/<hand artic>` (the measured hand-root pose) and
  `wrist_target/<hand artic>` (the commanded wrist target). Partner class `robot_other` replaces `torso`.
- **Pose augmentation:** keeps the arm's variant counts, region, admit ladder and farthest-point ranking. A floating
  variant is a rigid shift of scene + hands under the fixed virtual RB-Y1 (`record.augment.floating`):
  - it bakes body and wrist only;
  - its speed gate is the finger budget plus wrist-speed invariance;
  - it has no torso term;
  - visibility uses the shared `render.fov` rule.
  The bake context of a floating tree comes from the anchor's adopted record.
- **Cameras:** an invisible RB-Y1 (`record/render/virtual_body.py`) stands where the arm body stands for the clip's
  stance. The arm render's static torso solve and head FK supply the ego L/R eyes, the head camera and the exo
  upper-body points. Pitch fit, framing, exo dolly, intrinsics and camera names are the one rig path. The exo stays
  fixed per clip, as in the arm data. Parity against pinocchio is ≤ 1e-5 m / 1e-6 rad; `DEXENGINE_VIRTUAL_RIG_CHECK=1`
  compares it with PhysX on an rby1 render.
- **Store:** floating stores carry `robot_embodiment`, finger joints, `observation.wrist_pose.<e>` and
  `action.wrist_target.<e>`. Merges and the scene layout die on a floating/arm mix.

## v0.4 (from v0.2.1)

`v0.4` brings DexEngine from `v0.2.1` to realistic robot/hand physics across all four hands, substantially higher
Stage 1–2 kinematic yield and speed, stronger Stage 3 RL convergence under realistic plants and contact friction, and
hardened multi-GPU cluster throughput — packaged as a pure pipeline (hand poses, object meshes, and object poses in;
physics-verified LeRobot datasets out). Note: reflecting stiffer real-world actuator gains more faithfully improves
sim-to-real dynamics alignment, but introduces noticeably higher high-frequency finger tremor during grasp-hold phases
compared to `v0.2.1` (addressed in the upcoming `v0.6` release).

### Realistic robot/hand physics & contact friction (all 4 hands)

- **RB-Y1 arm impedance plant (`arm_plant=real_impedance`, `configs/rl/arm_plant_rby1.yaml`,
  `dexengine/rl/tasks/mdp/actions/arm_plant.py`, `arm_plant_kernels.py`, `arm_command_path.py`, `docs/sysid.md`):**
  - Models the RB-Y1 arm in impedance mode (`Kp = [80×6, 40]`, `d_scale = 1.0`, torque cap `30 N·m`, 30 Hz command
    hold/latency with `12 rad/s²` acceleration cap, `link_damping = 0.0`, `distal_mass.mode = as_built`) using Rainbow
    Robotics' official RB-Y1 Model A v1.2 output-shaft motor profiles (`armature`, Coulomb & viscous friction) from
    `RainbowRobotics/rby1-sim-isaac` (`src/motor_profiles.py`, Apache-2.0).
  - Runs as fused float32 NVIDIA Warp CUDA kernels by default (+2.2%–2.6% overhead vs ideal PD;
    `DEXENGINE_ARM_PLANT_BACKEND=torch` restores the PyTorch path).
  - Auto-enabled on training launches for all four supported hands (`wuji2`, `xhand_pro`, `dg5f_s`, `sharpa_wave`;
    pass `--set arm_plant=ideal` to restore ideal PD).
- **Open-loop active-set clamped kinematic IK (`dexengine/rl/tasks/mdp/actions/ik_kinematic_warp.py`,
  `arm_ik_kinematics.py`, `residual_ik_state.py`):**
  - Under `arm_plant=real_impedance`, runs a 6-iteration active-set joint-limit-clamped kinematic DLS Warp kernel
    (with exact float64 PyTorch CPU fallback) seeded open-loop from `q_ref(t + lookahead)`, eliminating out-of-bounds
    joint commands and wrist-singularity inversions under impedance lag.
- **Four-hand realistic finger drives (`finger_plant=identified`,
  `configs/rl/finger_plant_{wuji2,xhand_pro,dg5f_s,sharpa_wave}.yaml`, `dexengine/rl/tasks/scene/finger_plant.py`):**
  - Applies `dt = 0.01 s`-stable damping (`Kd/Kp = 0.035 s`), rotor armature (`0.0005`), and per-joint Coulomb friction
    across all four hands (auto-enabled on training launches; `--set finger_plant=nominal` restores legacy defaults).
- **Opt-in arm-path retiming (`--retime-arm-path`, `dexengine/placement/retime/arm_path.py`, `scripts/stage2_ground.sh`):**
  - Retimes Stage 2 arm trajectories against the 30 Hz command-path velocity and acceleration caps (`off` by default).
- **Flat realistic contact friction (`configs/rl/recipe.yaml`, `dexengine/rl/launch/argv.py`,
  `dexengine/rl/train/{env_build,overrides_scene,overrides_physics}.py`, `dexengine/rl/eval/cfg_overrides.py`):**
  - Changed default contact friction from `2.0` (with initial `6.0 -> 2.0` decay) to flat `1.0` (`HAND_FRICTION=1.0`,
    `OBJECT_FRICTION=1.0`, `FRICTION_DECAY=0`) across train, judge, render, and replay, keeping `train_narrow` object
    friction DR (`0.75–1.25×`). Fixed bimanual `physics_dr_friction_left` and standalone eval DR parity. Pass
    `--set HAND_FRICTION=2.0 --set OBJECT_FRICTION=2.0 --set FRICTION_DECAY=1` to restore `v0.2.1` friction.

### Stage 1–2 Pre-RL kinematic yield & speed upgrades

- **Stage 1 yield & speed (`dexengine/retarget/scene/compose.py`, `dexengine/retarget/ik/{model,posture,solve,__main__}.py`,
  `dexengine/retarget/phases/robot.py`, `dexengine/data/mano_glitch_repair.py`, `dexengine/data/segment/gap_trim.py`,
  `configs/datasets/artic_ranges.json`):**
  - Unbounded floating-hand root translation slide joints (`*_pos_{x,y,z}`), removing the ±1 m rig clamp (`611` clips
    recovered across GRAB/HOT3D) while keeping `hand_rig_sha` intact.
  - Added wrist-local single-finger excursion spike repair (`mano_glitch_repair.py`), pure-GT gap trim/split and
    non-contact idle lead/trail trim (`gap_trim.py`), and 7 OakInk2 articulated object specs (`artic_ranges.json`).
  - Accelerated Stage 1 IK (`18.3×` HOT3D IK speedup) via mesh-stripped fast models, vectorized `PosturePrior.forces`,
    direct frame-0 palm-slide initialization, smart multistart/early-stop settle, and an opt-in batch pool.
- **Frame-0 & `contact_derive` fixes (`dexengine/retarget/f0/repair_obj_solve.py`,
  `dexengine/placement/bake/combo_util.py`, `dexengine/data/contact/derive_tree.py`):**
  - Clipped carried `prev` finger state to the frame finger box, propagated `F0_OBJ_WINDOW.json['sep']` before G2
    rigidity, and fingerprinted sidecars against pre-`f0_sep` base `qpos`.
- **Stage 2 placement yield, speed & 4-hand `uni_layout` (`dexengine/placement/repair/wrist_desk*.py`,
  `dexengine/placement/judge/*.py`, `dexengine/placement/reach_map/batch_ik.py`, `dexengine/placement/gate/f0_pen.py`,
  `dexengine/placement/collision/core.py`, `dexengine/placement/{fold_rules,search_policy,uni_layout}.py`,
  `dexengine/core/rules/cards_tail.py`, `scripts/stage2/_ground_lib.sh`):**
  - Accelerated Step 2e (`203.7×` faster via BLAS sphere-pruned `WDM.Arm.need_depth`), dual-seed `solve_fingers_batch`,
    z-only `comply_noncontact`, and `WRIST_TILT_MAX_DEG=30.0°`.
  - Added batched nullspace IK rescue, 360° yaw fallback, fast `pen_cross_guard` rejection, progressive flush
    (`32/128/512`), batched `gate_multi_g`, wider RB-Y1 static-torso `dz` layers (`-7.5..+2.5` cells), and one-hand
    `uni_layout` templates for all four hands (`xhand_pro`, `sharpa_wave`, `dg5f_s`, `wuji2`).
  - Full-corpus 9/9 dataset verification (zero physical threshold loosening): **+10.7%** Stage 1 clips
    (`12,951 -> 14,337`), **+30.6%** Stage 2 ADOPTED (`6,682 -> 8,726`, zero regressions across all 9 datasets), and
    **1.85×** faster Stage 2 Judge GPU-h (`2.05×` per clip).

### Stage 3 RL policy recovery, throughput & cluster hardening

- **Arm-plant observation (`arm_plant_obs=1`, `dexengine/rl/tasks/switches.py`, `dexengine/rl/launch/sysid_default.py`,
  `dexengine/rl/tasks/cfg/task.py`, `dexengine/rl/tasks/mdp/actions/residual_ik_{term,state}.py`,
  `dexengine/rl/agents/obs_layout.py`):**
  - Appends a 35-dim per-arm observation token `[q - q_ref, qd, q_path - q, qd_path, q_cmd - q]` exposing joint lag,
    command-path state, and in-flight target error. Auto-enabled on train/smoke launches whenever
    `arm_plant=real_impedance` (`--set arm_plant_obs=0` opts out; `before=False` preserves backward compatibility when
    judging older checkpoints via `--switches-from`).
- **Cosine LR schedule (`dexengine/rl/train/lr_schedule.py`, `agent_build.py`, `trainer_build.py`):**
  - Added picklable `CosineAfterHold` (`LambdaLR`), holding `learning_rate` flat for 50% of optimizer epochs
    (`DEXENGINE_LR_COSINE_HOLD_FRAC=0.5`), then decaying via cosine to 30% (`DEXENGINE_LR_MIN_RATIO=0.3`, e.g.
    `5.0e-4 -> 1.5e-4`). Preserves the exact LR curve across `--resume_iteration` restarts, writes
    `<exp_dir>/lr_schedule.json`, and adds validated `DEXENGINE_LEARNING_EPOCHS` / `DEXENGINE_LEARNING_RATE` overrides.
    Pass `--set DEXENGINE_LR_COSINE_HOLD_FRAC=0` to restore static LR.
- **Cluster throughput, memory & launch hardening (`dexengine/cluster/runner.py`, `dexengine/rl/launch/{gpu_recipe,cpu_affinity,mps,process,request,plan}.py`, `scripts/stage3_rl.py`):**
  - Added node-local `DEXENGINE_SLOT_SCRATCH` off NFS/PVC, RL VRAM-tier recipe helper (`gpu_recipe`), GPU-local NUMA
    CPU affinity & per-GPU RL worker thread caps (`cpu_affinity.py`), MPS startup retry with `control.log` diagnostics,
    clean `SIGTERM` MPS teardown, `DEXENGINE_MPS_PINNED_GPU` for multi-bundle non-0 GPUs, and strict `--set` key
    validation (unknown keys exit with code 2).
  - Updated `USD_MD5_PINS` in `dexengine/robots/usd/derived_usd.py` for `rby1_sharpa_wave` spacer USD parity.

### Stage 4, documentation & pure-pipeline packaging

- **Single-clip per-env collision groups (`dexengine/rl/tasks/scene/collision_groups.py`,
  `dexengine/rl/env_setup/{supports,extra_slots,objects,dyn_pairs}.py`):**
  - Added `collision_groups.require_env_groups(cfg)` so Isaac Lab creates `/World/collisions/group<i>` on single-clip
    unimanual scenes (`replicate_physics=False`) with support discs, extra slots, or static bodies.
- **Documentation & pure-pipeline packaging:**
  - Added single-page Stage 1–4 acceleration overview ([`docs/acceleration.md`](docs/acceleration.md)) and four-hand
    realistic plant guide ([`docs/sysid.md`](docs/sysid.md)).
  - Packaged as a clean pure-pipeline release (hand poses, object meshes, and object poses in; physics-verified LeRobot
    datasets out; internal experiment runners and test fixtures removed).

## v0.2.1 (from v0.1)

v0.2.1 is an acceleration release: all four stages run faster and in less memory, and defects found on the way are
fixed. Speed was chosen over bit-identical outputs. Results are not byte-for-byte those of v0.1; the entries below
name every place where a number, a file, a log line or a default changes, and the switch that restores the v0.1 path
where one exists. The rules of the data generation are the same; one margin changes (the torso filter's, by 10 µm on
CUDA). Changes that leave every output unchanged are listed last.

### Speed

- **Stage 3 (RL training), measured for this release** between v0.1 and this version on one host, one 32 GiB GPU,
  one 60-clip bimanual bundle, default launch of each, iterations 50 to 198: 6.6 s per iteration in v0.1 and 3.8 s
  in v0.2.1, about 1.7 times faster.
- **Reported during development, against the code before it and not measured again for this release:** two bundles
  on one GPU of 48 GiB or more (`python -m dexengine.cluster run`) gave about 2.5 times the bundles per GPU-hour of
  one single-process bundle per GPU; the stage 2 placement judge took about 19 % less wall time and about 30 % less
  GPU memory on 15 clips; in stage 4 the rig calibration ran about 2.3 times and the preview encoding about 2.7
  times faster.
- Stage 1 has no end-to-end figure; its changes are in single steps (the frame-0 kernels' build, the HOT3D touch
  labels, the wrist rotation rows).

### Stage 1: retargeting

- **Frame-0 repair on the GPU** (`dexengine/retarget/f0/gpu_specs.py`): the Warp kernels are built with FMA
  contraction on. v0.1 built them with it off, so that the result did not depend on the GPU generation; with it on,
  sums can differ from v0.1 and between GPU generations in the last bits, which can change an evaluation count.
  `DEXENGINE_F0_STRICT_FP=1` builds them as v0.1 did. The wrist rotation rows (`wrist_R_rows`) are computed in one
  batch and differ from the per-row path by at most about 1e-15. The engine tag is unchanged (`f0_gpu_v4`).
- **Identity test of the frame-0 expansion** (`dexengine/retarget/f0/gpu_eval.py`): the test uses a fixed non-zero
  probe vector; v0.1 expanded the first candidate row and compared it with itself, so a row the expansion leaves
  unchanged (all zeros, for example) made a coupled hand count as an identity expansion.
- **Contact arrays of a one-hand embodiment** (`dexengine/retarget/contact/detect.py`): `contact_right` and
  `contact_left` have 5 columns and `contact_pos_*` is (5, 3) for `right` and `left` too (the absent hand is zero);
  before, a one-hand run wrote the 10-column array.
- **`prejudge --hand`** (`dexengine/retarget/f0/prejudge.py`) also sets `DEXENGINE_HAND` and the frame-0 modules'
  hand configuration; in v0.1 it chose the spec folder only, so a `--hand` other than the environment's hand ran the
  repair with the environment's hand.
- **Object joint in the IK tracker** (`dexengine/retarget/ik/solve.py`): the start pose of a tracked object is
  written at the free joint of its body, found by name; v0.1 wrote the last 7 (or 14) entries of the state. When a
  tracked object has no free joint of its own, the v0.1 layout is still used.
- **HOT3D touch labels** (`dexengine/data/readers/hot3d_touch.py`): the fingertips are moved into the object frame
  and all frames of an object are measured against one tree of its surface points, where v0.1 built a tree of world
  points per frame. Distances differ in the last bits, so a distance exactly at the contact threshold can fall on the
  other side.

### Stage 2: IK grounding

- **Torso filter on CUDA** (`dexengine/placement/collision/torso_torch.py`, `torso_warp.py`): a float32 Warp kernel
  replaces the float64 path. The returned distance differs from the float64 one by about 1e-6 m; the skip distance
  and the lower-bound margin are widened by 10 µm (`FP32_SKIP_MARGIN_M`) with the aim that no pose is skipped that
  the float64 path examined. `DEXENGINE_TORSO_FP64=1` runs the v0.1 path.
- **SDF interpolation on CUDA** (`dexengine/placement/collision/sdf_grid.py`): float32 `grid_sample` replaces the
  float64 eight-corner read. `DEXENGINE_SDF_FP64=1` runs the v0.1 path.
- **Cross-repair filter** (`dexengine/placement/repair/xr_kernels.py`, `xr_gpu.py`): the GPU kernel only certifies
  separation (GJK); every pair it does not certify is measured on the CPU by the same rule as before.
  `DEXENGINE_XR_GPU_DIRECT=1` (default off) uses the GPU distances and witnesses directly and gives other values.
- **Coarse path** (`dexengine/placement/coarse_path/`): the backtrack and the gap interpolation of the dynamic
  program are O(T) (same values); the IK inside it, in the judge's tracking and in the reach-map build
  (`dexengine/placement/reach_map/build.py`) calls the solver's fast path (`_dls_fast`: same maths, fewer launches;
  equality with the plain path is stated by the code, not measured for this release); the error of the third polish
  pass and of `--reuse-npz` is the weighted 99th percentile (`stretch.weighted_p99`), where it was the plain one. The
  reach-map identity check is remembered while the map's `meta.npz` and the sampled wrist inputs keep their inode,
  mtime and size.
- **Judge tracking** (`dexengine/placement/judge/track.py`): the tracking state stays on the GPU and the
  unreachable test compares in float32; a value exactly at the limit can fall on the other side.
- **Judge margin sum** (`dexengine/placement/judge/search.py`): the reach-map margins are summed in float64 and cast
  once to float32 on the CPU and the GPU path alike; the secondary sort key can differ from v0.1's float32 running
  sum in its last bits.
- **`wrist_poses --sequence`** (`dexengine/placement/fk/wrist_poses.py`) matches the sequence name exactly; it was a
  substring match. Its output is written to a temporary file and renamed; the re-selection record and the
  cross-repair ledger are appended under a file lock.

### Stage 3: several workers on one GPU

- **Split and merge** (`dexengine/rl/launch/mps.py`, `dexengine/rl/train/mps_ipc_ppo.py`): a single-GPU training run
  of `NE` environments is split into `W` synchronized worker processes of `NE // W` environments each on the one GPU,
  under a private CUDA MPS daemon. Rank 0 runs one update on the merged rollout of all ranks, with the mini-batch
  count of one process, and copies the new weights and scaler statistics to the workers (the repository's test
  bounds the difference from a one-process update at 1e-6 on parameters). Rank 0 writes the training log, the
  checkpoints, the ledger and the W&B run; ranks `1..W-1` write `<stem>_rank<r>.log`. PhysX buffer overflows are
  checked in every rank's log. The per-step diagnostics count rank 0's environments only, and their progress sum is
  accumulated in float32. `--mps-workers N` (`MPS_WORKERS=N`) states `W`; `--mps-workers 1` is one process as in
  v0.1. Judge, render and replay launches and multi-GPU runs stay at one process, and a stated `W > 1` for them
  dies, as does a `W` that is not an integer >= 1. Without `nvidia-cuda-mps-control` on the PATH a default launch
  falls back to one process and says so; a stated `W > 1` dies.
- **More clips than environments per worker dies** (`dexengine/rl/tasks/mdp/trajectory/manager.py`): with the static
  clip assignment every rank needs at least one environment per clip, so a bundle with more clips than `NE // W`
  stops at the env build with the two ways out (fewer workers, more environments). A launch that ran in v0.1 at one
  process can meet this at the default `W`.
- **Default `W`** (`mps.auto_workers_for_gpu`, marker `[MPS_LAUNCH]`): a training launch that states no `W` runs 4
  workers when `NE >= 2048` is divisible by 4, the GPU has at least 28,000 MiB free and the launch does not share
  the GPU with another bundle (`DEXENGINE_GPU_SLOTS` above 1 always gives 2); otherwise 2 (also when the GPU's
  memory cannot be read), and 1 when `NE` is odd. A bimanual launch reuses the memory reading `wait_gpu` makes. The
  resolved `W` is recorded in `<run>_cmd.txt` (`RECIPE::MPS_WORKERS`) and reused by an automatic resume and by queue
  retries.
- **Bundles per GPU** (`python -m dexengine.cluster run`, `dexengine/cluster/runner.py`): `--gpu-mode
  throughput|single` (default `throughput`) and `--slots-per-gpu auto|N` (default `auto`), for every job that asks
  for one GPU. In `throughput` mode a GPU runs two bundles when 90 % of its total memory holds two times 20,500 MiB
  and 85 % of the host memory per GPU holds two times 28 GiB (never more than two); each bundle then runs 2 workers.
  The two share one MPS daemon per GPU that the runner starts, each with a private JIT cache and `TMPDIR`,
  `--slot-stagger-s` seconds apart, and without the launch's wait for free GPU memory (`BI_NEED_MIB=0`). Without
  `nvidia-cuda-mps-control` the runner falls back to one bundle on that GPU and says so. In `single` mode every GPU
  runs one bundle. For two bundles, and in `single` mode, the runner passes the mode and the slot count to the
  launch (`DEXENGINE_GPU_MODE`, `DEXENGINE_GPU_SLOTS`); it passes the GPU its daemon is pinned to
  (`DEXENGINE_MPS_PINNED_GPU`), so a bundle on a GPU other than the host's device 0 finds it. A launch whose GPU is
  not the pinned one, or that gets the pin without the daemon's pipe directory, dies. `scripts/stage3_rl.py
  --gpu-mode` states the mode of a direct launch, where it is printed and checked only; an unknown mode dies.
- **Memory** (`dexengine/rl/tasks/scene/object_pin.py`, `dexengine/rl/cli.py`, `dexengine/rl/launch/process.py`):
  the pin table is built in row chunks sized by the collision hull's vertex count and the disc count (same values),
  and the one-time scratch of the build and of the shared rollout is returned to the driver. Trainer processes
  default to `TORCHINDUCTOR_COMPILE_THREADS=1`, `MALLOC_ARENA_MAX=2` and `MALLOC_MMAP_THRESHOLD_=131072` (a value in
  the caller's environment wins). A worker's CPU threads are the cgroup's CPUs divided by workers x slots. Each rank
  keeps its Inductor and Warp caches under `DEXENGINE_JIT_CACHE_DIR` (default `~/.cache/dexengine`).

### Stage 3: changes in numbers

- **Training rollout in bfloat16** (`dexengine/rl/agents/token_policies.py`): the token trunk runs the training
  rollout and the deferred value pass under bfloat16 autocast and `torch.compile`, as the update pass already did;
  `DEXENGINE_TOKEN_EAGER_FP32=1` keeps the rollout in float32. Judge and frozen-replay rollouts stay in float32
  (`DEXENGINE_TOKEN_FROZEN_BF16=1` opts in), so a checkpoint is judged and replayed as before.
- **Optimizer** (`dexengine/rl/agents/per_side_ppo.py`, `ppo_fast.py`, `dexengine/rl/train/klsafe_ppo.py`,
  `dexengine/rl/train/agent_build.py`): the fused CUDA Adam (plain Adam when a loaded checkpoint's optimizer state
  has no fused buffers), policy and value backward passes one after the other, compiled loss and GAE. From the
  second epoch on, with the fused Adam, the KL early stop is evaluated on the GPU every 4 mini-batches; the epoch
  and mini-batch at which it breaks are those of v0.1's rule.
- **Arm IK** (`dexengine/rl/tasks/mdp/actions/ik_warp.py`): a Warp damped-least-squares solver with the reference
  lead fused replaces the Isaac Lab controller call. Joint targets agree with the previous solver to a mean
  difference below 5e-5 rad on the repository's test case (`tests/rl/test_perf_parity.py`); they are not
  bit-identical.
- **Object friction ramp** (`dexengine/rl/tasks/mdp/events/randomization.py`): while the ramp runs the friction is
  written every 16 steps, where it was written every step; the first and the final value are exact.
- **Tracking and fingertip gates** (`dexengine/rl/tasks/mdp/terminations/task.py`, `hand.py`): with a lag window the
  object rotation gate compares the quaternion dot product with the cosine of half the threshold and the position
  gate compares squared distances; the fingertip gate compares squared distances with a float32 threshold. The
  conditions are the same; a value exactly at a threshold can fall on the other side. Training terminations and the
  judge read these gates.
- **Nearest surface point of a fingertip** (`dexengine/rl/tasks/mdp/tip_surface_gpu.py`): a Warp kernel that rotates
  the five tips into the object frame replaces `torch.cdist` over all 2,048 surface points in the world frame. The
  squared distance is within about 3e-8 m of float64, so the chosen point can differ from v0.1 where `torch.cdist`'s
  expansion error (about 3e-4 m) exceeded the gap between two near-equidistant candidates; the new point is the
  closer one. Non-finite inputs give `NaN`; without CUDA the old path runs.
- **Object rotation reward** (`dexengine/rl/tasks/mdp/rewards/task.py`): the angle comes from the quaternion dot
  product (same value, less float32 rounding near zero: up to about 4.6e-3 per sample at angle 0).
- **Masses** (`dexengine/rl/tasks/mdp/physx_props.py`) are written after a float32 round trip through the inverse
  (`1/(1/m)`), the value PhysX returns for a mass; it can differ from the value v0.1 wrote in the last bit.
- **Empty slots and collision groups** (`dexengine/rl/tasks/scene/collision_obj_off.py`,
  `collision_extra_slots.py`, `collision_filter.py`, `extra_slot_audit.py`, `dexengine/rl/env_setup/supports.py`):
  the exclusion between extra slots and the main object uses per-environment collision groups, and so does the
  exclusion between the two arms' robots when every link pair of the two is excluded and the scene is not replicated
  (otherwise filtered pairs as before); an empty hidden extra slot is no longer in the filtered pairs (the audit
  expects `empty:ON`), and the stand-in of an empty support slot spawns with collision off. An env whose collision
  groups are still pending after authoring dies at load.
- **Arm feed-forward of two arms in one articulation**
  (`dexengine/rl/tasks/mdp/actions/residual_ik_feedforward.py`): each arm writes the effort of its own joints;
  before, the second arm's write covered every arm joint and with it the first arm's feed-forward torque (the effort
  modes `torque` and `both`; the default `lead` mode writes gravity compensation only, which both arms computed
  alike). Each arm keeps its own jerk buffer (they shared one). The logged jerk divides by the physics step cubed,
  where it used the env step.
- **`--strip_power_reward 1`** (`dexengine/rl/train/overrides_wrist_pose.py`) strips the left arm's power term
  (`power_left`) too; before, a bimanual run kept it.
- **Ramps after an in-training evaluation** (`dexengine/rl/train/frozen_eval_state.py`): the gravity ramp length and
  the friction-ramp state are saved and restored around the evaluation; before, the ramp length was overwritten
  first. The recipe runs without in-training evaluation, so a recipe launch is not affected.
- **Clip length by environment** (`dexengine/rl/tasks/env_objects.py`, `dexengine/rl/tasks/mdp/events/reset.py`,
  `dexengine/rl/tasks/scene/extra_slots.py`): the frame clamp reads the clip length of the environment; a process
  that loads a subset of the clips (render, evaluation) could clamp at another clip's length before. Training is the
  same.
- **Hand contact sensor in training and judging** (`dexengine/rl/app.py`, `strip_redundant_hand_contact`): the
  multi-body `{side}_hand_contact` sensor is left out of training and judge scenes when the five fingertip sensors
  cover it; record, replay and render keep it. The observation then reads the five fingertip sensors and dies when
  one of them is not on the expected fingertip body. The contact audit (`dexengine/rl/eval/contact_diag.py`) sums the
  fingertip sensors in that case, and reads the left hand's own sensor (it read the right hand's).

### Stage 3: files and log lines

- **`best_agent.pt` is not written by a launcher training**: the launcher trains without in-training evaluation, and
  such a run no longer lets skrl save its reward-based best checkpoint (`dexengine/rl/train/post_hook.py`). The
  numbered checkpoints are as before, written by one background thread with an atomic rename
  (`dexengine/rl/train/async_ckpt.py`). A checkpoint is handed to the writer only after the update passed the
  non-finite check; the checkpoint of a non-finite update is dropped and never reaches the disk.
- **Per-step log extras**: skrl no longer records the env's `log` extras every step
  (`dexengine/rl/train/trainer_build.py`); the snapshot at every checkpoint interval reads them, on rank 0 and for
  rank 0's environments only. Worker ranks show no progress bar.
- **Guard markers** (`dexengine/rl/tasks/guards.py`): `[FH_NAN_RESET]` and the absurd-step marker print one summary
  line at every 256th step that had events since the last one (events and environments since then, totals; the
  absurd-step line also sample environments, their clips and the names of the checked terms). v0.1 printed the first
  50 events and every 100th after, each with its environments, the term that fired, whether it was non-finite or
  absurd, and the number of elements made finite; these are no longer printed, and events after the last 256th step
  of a run are not reported. The values made finite are the same.
- **Launch records and restarts**: `<run>_cmd.txt` holds `RECIPE::MPS_WORKERS`; a training restarts by itself on an
  out-of-memory line in any worker's log (`dexengine/rl/launch/training.py`).
- **New log lines**: `[SELF_PEN_CACHE] hit=…` (stderr), `[TRAIN_SCENE] … removed`, `[SPLIT_OFF] … planned
  collision groups`, `[PRE_PARSE] obj-off/split-off … groups done`, and the record render's `… 0/N` head line
  before the first frame.

### Scene: look D in every scene

- Look D is part of every scene. The env class every gym id uses (`dexengine.rl.tasks.env_base.EvalEnv`) applies it
  through one builder (`dexengine.rl.env_setup.scene_look`) once the scene is built and cloned and before physics
  starts, in training, judging, the stage-1 trajectory record and every render. The record session and the pose still
  read the look the build applied (`look_d.applied`) and no longer apply one. The look layer adds no physics: the
  props' physics schemas are removed by a prefix rule (`Physics*`, `Physx*`) before physics parses the stage, and
  `tests/record/test_scene_look.py` checks every prim the layer adds and the physics materials of the colliders.
  Every desk of a scene shares one desk material (`look_desk`, was `look_desk_<i>` per desk); `render_meta`'s
  `desk_tile_m` holds one value and a new `desks` count.
- New switch `look_train_lite` (`DEXENGINE_LOOK_TRAIN_LITE`, default off; the training recipe
  `configs/rl/recipe.yaml` sets it on): training and judge processes then leave out the visual-only parts listed in
  `look_d.TRAIN_LITE_DROP` (ceiling, materials, LED panels, baseboards, props) and the visual desk mesh, and read no
  look mirror; physics is the same (the desk's colliders stay). Replay, the stage-1 trajectory record and every
  render always build the full look: the launcher sets the switch off for them, and such a process dies when it is
  on. Records written before the switch read it as off.
- With the switch off, training and judge processes read look D's MDLs and props from the look mirror, like the desk
  they already read.
- Drawing processes (the render and replay dumps, the frozen-render judge dump) use the training PhysX GPU buffer
  values: the switch `physx_lite` (`DEXENGINE_PHYSX_LITE`) is removed. Given on (a launch or trainer environment,
  `--set`, a record) it dies with the reason (`dexengine.rl.tasks.switches_removed`); a record that holds it off loads
  without it, and the closed-loop evaluation's preparation no longer accepts a difference in it. A drawing process
  therefore takes more GPU memory than before.

### Stage 3: float settle pin

- A clip whose object reference drifts above its support before the first touch no longer dies at env build. The
  training pin now raises only when it lowers the object by more than `FLOAT_SETTLE_MAX_M` at the rest frame (first
  touch - 1), the frame where the data statement measures the gap; lowerings above the cap at earlier frames are
  counted in the first pin line (`> cap n`). The lowering amount is unchanged, so a clip that trained in v0.1 trains
  the same.

### Stage 4: recording

- **Brightness early abort** (`dexengine/record/looks/rev.py`, `dexengine/record/render/episode.py`,
  `clip_phases.py`): in a per-look session, a brightness attempt whose probe frame fails the gate and for which the
  gate lists a next exposure stops at that frame (log line `early abort at <i>/<n>`), where it rendered the whole
  clip. Such an attempt has `probe_aborted: true` in `render_meta.json`, the line `[COLLECT_RENDER] DONE …
  probe_aborted=True`, and no video, depth or `head_view.npz`. When every attempt is out of range and the closest one
  was stopped, that exposure is rendered once in full; the record's `exhausted` then refers to the attempt taken.
  `DEXENGINE_BRIGHTNESS_EARLY_ABORT=0` renders every attempt in full.
- **Rig pose refresh** (`dexengine/record/render/rig.py`, `clip_session.py`): where the rig rendered two frames to
  bring body poses up to date (the pitch fit, the ego pose read, the head frame, the view check) it now updates the
  articulation kinematics without rendering. The renderer therefore enters the first recorded frame with fewer
  frames behind it; colour frames are not expected to be bit-identical to v0.1's. The look settle measures its frame
  difference on the GPU in float32 (`dexengine/record/looks/look_settle.py`); the recorded drift can differ in its
  last digits.
- **Depth check** (`dexengine/record/render/writer.py`): the depth stream is written through `zstd` and checked with
  the archive's integrity test, where v0.1 decoded it and compared it with the frames; the `DONE` line says `zstd
  integrity checked` where it said `round trip equal`. The stream carries the same `.npy` header and frames (the
  decoded depth was reported equal during development).
- **Preview depth video** (`dexengine/record/store/preview.py`): encoded with `-preset veryfast -threads 4`.
- **Partner rollout** (`dexengine/record/rollout/partner.py`): on CUDA the minimum separation is a float32 Warp
  kernel, and a contact-buffer overflow stops the rollout at its end, where it stopped at the step.
- **Self-penetration cache** (`dexengine/placement/collision/self_pen.py`, read by the record's store): measurements
  are kept in a SQLite file outside the data root, `$XDG_CACHE_HOME/dexengine/self_pen_v2.sqlite` (under
  `~/.cache/dexengine` when `XDG_CACHE_HOME` is unset), keyed by the URDF, the meshes, the measuring code and the
  joint table.
  `DEXENGINE_SELF_PEN_CACHE` moves the file, `DEXENGINE_SELF_PEN_NO_CACHE=1` turns it off; the store's manifest check
  measures again without it.
- **Augment sessions** (`dexengine/record/augment/`): the bake pool is shared by the clips of a bundle and reused
  only for the same bake environment (`DEXENGINE_AUG_SHARED_POOL=0` starts one per clip); `run.json` has a new field
  `ok`, and a session that hung at close but whose outputs passed is not run again. The duplicate-driver guard
  recognises the driver's own command line.
- **Store** (`dexengine/record/store/`): parquet columns are built from the flat array without a Python list (same
  type) and a video's features come from one decode; the lookup of ffmpeg / ffprobe (PATH, else `~/.local/bin`;
  missing is an error) lives in one module, `dexengine.record.ff_tools`.
- The camera-only load of a clip's original (`orig_camera`) skips supports, markers and extras when no look is
  measured on it.

### Rendering: a spacer in the RB-Y1 + SharpA Wave mount (render only)

- The render body of RB-Y1 + SharpA Wave showed 16 mm of empty space between the arm flange and the hand: the mount's
  clearance, for which the hand's maker publishes no part (its flange is the hand root). The mount now declares two
  render parts that fill it, a ring body and a thin band in its waist (`configs/robots/mounts/rby1+sharpa_wave.yaml`,
  meshes `assets/robots/mounts/rby1+sharpa_wave/*.stl`). They are designed in this repository
  (`dexengine/robots/mount_parts.py`, `--write` / `--check`), not measured from a real part. As every render part
  they reach the render body and the render URDF only: no collider, no mass, no joint, and the mount transform is the
  same, so training, judging and placement do not change. Renders of this robot differ from earlier ones at the wrist,
  and its render body has to be built again before the next record render (the render-plate parity refuses a body
  without the declared parts).

### Code changes with unchanged outputs

- Stage 1: thread-local Pinocchio data and locked caches in the frame-0 and object code; the frame-0 kernels are
  built without backward code.
- Stage 2: forward kinematics through `mj_kinematics`, the palm check's loop order; `scripts/stage2/bake_drive.sh`
  exports the interpreter it names.
- Stage 3: cached tables of reference derivatives and body poses (`trajectory/reference.py`, `bodies.py`), one
  write per reset for hand and arm, finger targets applied once per env step, cached PhysX property buffers, sensor,
  pose and observation caches keyed by the step, aliased articulations written once per step (`artic_dedup.py`), the
  non-finite guard as one fused norm (`train/nonfinite_guard.py`), GPU accumulation of skrl's tracked statistics
  (`agents/track_fast.py`), a trajectory-file cache (`eval/traj_file.py`), a wider overflow pattern
  (`launch/process.py`), and PhysX GPU buffers sized with the environment count (`physx_buffers.py`: outputs are the
  same as long as no buffer overflows, which every rank's log is checked for). Of these,
  `tests/rl/test_perf_parity.py` checks the reference-table cache bit for bit, the articulation de-duplication by
  call count, the tracked statistics to 1e-6, and the checkpoint thread and the overflow pattern by behaviour. The
  other items are equal by construction and have no test in this repository.
- Runtime: the Warp import is cached and the compiler's `TMPDIR` scope is skipped once the kernels are built
  (`dexengine/core/runtime_env.py`).

### New environment switches

| Switch | Default | Effect |
|---|---|---|
| `MPS_WORKERS` (`--mps-workers`) | unset: 2 for a single-GPU training, raised to 4 by the rule above; 1 otherwise | workers of a single-GPU training |
| `DEXENGINE_GPU_MODE` (`--gpu-mode`) | `single` for one bundle | plans the bundles per GPU in the cluster runner; printed and checked only in a direct launch |
| `DEXENGINE_GPU_SLOTS` | `1` | bundles sharing this GPU (set by the cluster runner) |
| `DEXENGINE_MPS_PINNED_GPU` | unset | GPU of the runner's shared MPS daemon (set by the cluster runner) |
| `DEXENGINE_JIT_CACHE_DIR` | `~/.cache/dexengine` | root of the per-rank Inductor and Warp caches |
| `DEXENGINE_MPS_RANK0_PPO` | `1` | `0` = each rank runs its own distributed update |
| `DEXENGINE_LOOK_TRAIN_LITE` | off (recipe: on) | training and judge scenes without look D's visual-only parts |
| `DEXENGINE_TOKEN_EAGER_FP32` | `0` | `1` = training rollout in float32 |
| `DEXENGINE_TOKEN_FROZEN_BF16` | `0` | `1` = judge and frozen replay in bfloat16 |
| `DEXENGINE_F0_STRICT_FP` | `0` | `1` = frame-0 kernels without FMA contraction (v0.1) |
| `DEXENGINE_TORSO_FP64` | `0` | `1` = float64 torso filter (v0.1) |
| `DEXENGINE_SDF_FP64` | `0` | `1` = float64 SDF interpolation (v0.1) |
| `DEXENGINE_XR_GPU_DIRECT` | `0` | `1` = cross-repair uses GPU distances directly |
| `DEXENGINE_SELF_PEN_CACHE` | `$XDG_CACHE_HOME/dexengine/self_pen_v2.sqlite` | self-penetration cache file |
| `DEXENGINE_SELF_PEN_NO_CACHE` | `0` | `1` = no self-penetration cache |
| `DEXENGINE_AUG_SHARED_POOL` | `1` | `0` = one bake pool per clip |
| `DEXENGINE_BRIGHTNESS_EARLY_ABORT` | `1` | `0` = every brightness attempt rendered in full |

Set by the launcher for its workers, not meant to be set by hand: `DEXENGINE_INTRA_GPU_MPS`,
`DEXENGINE_AUG_BAKE_POOL`, `DEXENGINE_AUG_BAKE_ENV_KEY`. Removed: `DEXENGINE_PHYSX_LITE` (dies when given on).

### Known limits

- A multi-worker training launch picks its rendezvous port by probing the loopback address only
  (`dexengine/rl/launch/mps.py`, `_free_port`). On a host where another process holds that port on another address
  the launch dies at its start with `EADDRINUSE`; launching again works.
- Two bundles per GPU on GPUs with more than 48 GiB keep the 48 GiB plan (two bundles at 2 workers); larger plans
  were not measured.
- The friction ramp's 16-step interval has no switch.
- The frame-0 engine tag did not change with the FMA default; the build in use is printed in the run's log
  (`fuse_fp=`).

## v0.1 (from v0)

v0.1 is v0 with the changes below. Each line states a change in behaviour or output; changes that leave every output
unchanged are listed last. A line marked (also in v0) is a change from the code that produced the v0 data that the v0
branch already carries.

### Data generation: scene and collision rules

- **Scene rules for every dataset:** touched still objects collide with the main objects, and a clip whose recorded
  overlap with a main object, on the shapes physics collides, is deeper than 5 mm is dropped; still objects within
  5 cm of the recorded object sweep stand in the scene; observed supports replace start discs; the render overlap gate
  also measures the main objects and extra slots; a clip whose recorded hand goes under the desk top is gated, and
  spawned objects standing off the desk are flagged.
- **Object below the desk:** a clip is dropped when the main object's lowest point goes more than 2 cm below the desk
  top in any frame, inside or outside the desk footprint, for every dataset.
- **Carried objects:** an extra object that rides another object is attached to its carrier for the whole clip.
- **Multi-clip slots:** a support disc, support object or extra object slot that holds assets of two or more clips
  always spawns per environment and keeps each environment on its clip. In v0 a one-hand run whose clips share one
  object cloned the first clip's slot into every environment, and a reset to another clip stopped on the slot check.
- **Augmentation control (pv00):** the identity variant of placement augmentation is a byte copy of the canonical
  clip's arrays (the tree's frame files except the contact files, which are remapped like every variant, and the
  arm IK and wrist caches), checked by sha256; its task_info carries the identity placement record. In v0 it
  re-solved the arm from the judge seed, so it could differ from the clip the judge passed and drop that clip (for
  example on desk penetration).
- **Placement variants and extra slots:** a placement variant (a moved and turned copy of a clip) takes the extra-slot
  classification of its source clip. The placement rule (a brushed still object in the robot keep-out or off the
  desk) stays the variant's own. A variant without its source tree beside it, with a mismatched placement record or
  with other extra objects stops, and with a ledger that carries the rule version, so does a variant whose source
  has no ledger row.
- **Receivers inside a container:** a still object receives a moved object that ends near its surface or with its
  centre inside the still object's convex hull. In v0 'inside' was the object's world-axis box, which also holds space
  outside the object and changes when the object turns.
- **Fingertip-sensor oracle:** a recording whose fingertip sensors read 0 N on every frame passes when the
  independent contact view shows force on the touched object only through links other than the fingertips
  (`ORACLE_NONTIP`). In v0 that recording stopped. A NaN anywhere in that contact view now stops the recording; in
  v0 it could pass as untouched.
- **Delivered scene:** the scene manifest states the delivered (full-physics) and the training collision tables. Each
  final carries `meta/scene_manifest.jsonl`, the scene and collision statement of every recorded clip.
- **Still-object collider:** pinned still objects collide through their visual mesh (triangles); dynamic bodies stay
  convex. In v0 they were convex cooked pieces, which made the robot appear inside empty space.
- **Robot and still objects in RL:** the robot now collides with still objects during training. Robot self-collision
  stays off.
- **Frame-0 dynamic object pairs:**
  - Two objects that keep their relative pose over the whole clip (2 mm / 2°) become one body; a pair that moves
    together without an exact one-body path is dropped.
  - Other overlapping dynamic pairs are separated at frame 0 by the frame-0 separation rule and keep their pair
    collision; only overlaps deeper than that rule allows turn the pair collision off, and such a clip is dropped if
    the visual overlap exceeds 5 mm in any frame. The pair decision reads the state training starts from: after the
    bimanual cross-repair, a pair that newly overlaps by more than 1 mm, or an off pair that the cross-repair pushed
    deeper, is read again on the final rows and the clip is dropped past 5 mm. Gate records made before this change
    are gated again once.
- **Robot self-penetration:** a clip whose output exceeds 20 mm is dropped.
- **Frame-0 separation:** a dynamic main object that starts inside a colliding body is moved out by up to 5 mm; deeper
  starts are dropped.
- **Frame-0 object repair:** frame-0 hand-object penetration deeper than 5 mm is repaired over the spawn-hold window,
  aiming at 2 mm. When no attempt reaches 2 mm, frame 0 keeps the shallowest attempt at or under 5 mm (the depth a
  side may start at without repair) that passes the repair's other checks; a side with no such attempt is dropped.
- **Frame-0 repair:**
  - The repaired wrist rotation is written into the qpos.
  - The frame-0 check places the hand with the same palm offset as training (SharpA 29.5 mm, Tesollo DG-5F-S 15 mm
    along the palm axis; wuji2 and XHand 0). In v0 the check used the hand without this offset.
  - The frame-0 hand and still-object repair runs inside the frame-0 window.
- **Floating objects:** a free main object resting above the desk or its disc settles onto it during the rest window;
  a clip whose object would jump more than 20 mm at the first touch is dropped.
- **Placement judge:** the desk check runs on the judge side instead of the stage-1 drop.
- **Earlier adoption records:** the placement judge never reads an earlier adoption record. A fresh judgement is
  unchanged, and a rerun gives the same placement as the first run.
- **Reference hand and still objects after frame 0:** measured only, never repaired.
- **Judge fix:** the all-frame confirmation mapped the coarse path to the wrong frames. This changes judge values.
- **Stage-1 step 2f (hand clear):** after the main-object contact sidecar, every base tree is measured and none is
  written. A reference hand inside a still object the robot collides with keeps its reference as recorded, with its
  depth. A clip whose true-shape object overlap, first-touch jump or moving-together pair rules it out is dropped for
  that hand. The per-(clip, side) ledger and the hand-scoped exclusion lines are read after stage 1. A tree's verdict
  is reused only while every input 2f reads is byte-equal: qpos, task_info, contact sidecars, scene files, MANO take,
  object geometry, shape rule and ruler.

### Data generation: inputs

- **HOT3D desk plane:** each HOT3D recording is levelled on its desk plane (one rotation of hands, objects and desk
  together), and the arrival distance of a receiving object is measured on surface samples of that object. An
  object is received by a still object under it when its surface comes within 5 mm of that object's top surface
  (ground-truth heights on surface samples) and its centre lies inside that object's footprint (top view). There is
  no centre-of-mass condition, so a bowl receives what lies in it. A receiver's bottom height reads the whole mesh.
- **Unit object quaternions:** the converter writes object quaternions at unit length in every clip, and every reader
  that builds a rotation requires unit length. A base built before this change is refused with its rebuild command.
- **Articulated joint values:** the joint-value sidecars of an articulated object stay on the qpos time axis through
  the frame-0 pad and the retime resample.
- **OakInk2 desk recovery:** the intake write is refused when an object has no collision hull, instead of fitting the
  desk from fewer objects.
- **Manual holds:** clips held by hand are listed in `configs/record/user_holds.tsv`, and every judging run
  reads that table; a missing table stops the run. The `--hold-clips` flag is gone.
- **Augment cell reuse:** a region dump or a judge chunk is reused only when the current judge code commit wrote it;
  anything else is judged again. Before judging, a clip whose judge inputs no longer match its adopted record is held,
  and the rest of the bundle goes on.
- **Human exclusions:** clips excluded by human decision are listed in the repository
  (`configs/datasets/<dataset>/excluded_clips.txt`). The reader takes their union with the pipeline's exclusion ledger
  in the data root, so a data root built from the raw datasets applies them too.
- **Articulated object key:** an articulated main object enters the train-set object key as `<asset id>@artic` instead
  of its mesh folder name. Its shape-family member is read from the articulated surface folder.
- **CPU bake arm IK:** an augment bake on the CPU solves the arm IK in float64, so the result does not depend on the
  host. A GPU bake keeps the float32 solver.
- **Record fields:** `retarget_diagnostics.json` names the posture prior by its path in the code tree (it was the
  checkout's absolute path). `INTAKE/h2o_table_plane.json` no longer copies `desk_z_intake`; that value stays in
  `support_audit_untilted.json`.
- **Run records:** ledgers, audits and tables of a run go to `records/` of the run tree instead of `docs/experiments/`.

### Robot and hand physics

- **Left and right:** hand friction (2.0), the mount height offset and gravity off are applied to every robot
  articulation. In v0 the left arm and hand of the split bimanual scene kept hand friction 0.5, and the mount height
  offset moved the right-side articulation only.
- **wuji2 and Tesollo DG-5F-S:** MCP hyperextension up to 20° where the vendor limit permits. On wuji2 this is all ten
  MCPs; on Tesollo only the little-finger MCP, since the other MCPs are one-sided in hardware. PIP and DIP stay cut at
  0°. The 20° applies to the simulated joint limit only; the retargeting IK keeps the 0° cut, so the kinematic
  reference is unchanged (opening it in the IK gave the same fingertip error and S-shaped fingers).
- **Tesollo finger force limit:** set to the vendor nominal fingertip force (19.4 N), the same rule as XHand and wuji2.
  v0 used the joint stall torque, which gives 8.60 N at the fingertip (0.44 of nominal). The applied joint cap becomes
  1.469 N·m (×2.26).
- **Tesollo DG-5F-S thumb retargeting:** after the IK, the thumb is re-solved kinematically with the fingertip kept
  where the IK put it, joint 1_2 inside a ±90° window and a previous-frame continuity term. On 50 TACO clips the
  Z-shaped thumb (pinned at the −153° hardware limit) goes from 42.1 % of frames to 0; thumb tip error p50/p95
  3.26/5.29 → 3.27/5.31 mm. The same window bounds the finger range of the later wrist/desk repair, the frame-0 repair
  and the finger-range gate, so no frame leaves the window after any stage. On the same clips the wrist/desk repair
  leaves 20 of 100 sides unresolved instead of 18 (two sides cross the 5 mm object-penetration limit). The simulated
  joint limit stays at the hardware value. Other Tesollo columns and the other hands are byte-identical.
- **Toothpaste flip cap:** a hinge on its tube.
- **Articulated object part masses:** split by part volume (total mass unchanged). Articulated USDs live in their own
  layer per bake generation, and their surface points live beside the USD in that layer.
- **PhysX GPU collision stack:** sized from the measured need. A buffer overflow invalidates the run.
- **Bimanual cross-repair:** the decision path uses deterministic math and the GPU pair filter drops only pairs it can
  certify; on 60 clips the outputs are byte-identical across three CPU families, with and without the GPU. Against
  v0, 2 of 50 sampled clips change repair status and wrist tracking error moves by −0.8 to +1.2 mm. The cross-repair
  process pins the OpenBLAS kernel, turns numpy's AVX-512 dispatch off and proves the loaded kernel.
- **Torso collider:** the decomposition is machine-independent (hull reduction no longer depends on the BLAS build),
  and reach maps are rebuilt. Every stage-1 entry pins the OpenBLAS kernel, turns numpy's AVX-512 dispatch off and
  proves the loaded kernel; a CPU without AVX2/FMA stops with a message.
- **Object USDs** record the convex-decomposition settings they were baked with.
- **Frame-0 input key:** the frame-0 reuse key hashes only what the frame-0 step reads (the object files it opens, the
  hand's collision links, meshes, joint chain and finger ranges) and no longer the recorded clip time. In v0 the key
  also hashed unread files (a whole mesh folder, the full robot URDF with its materials), so unrelated edits marked
  results stale while the values were unchanged. Each result also records its compute environment and the hash of each
  file it read. Frame-0 results cached by v0 are recomputed once.
- **Frame-0 articulated object cache:** the frame-0 repair keys its object geometry on the joint record as well as the
  mesh and the frame-0 joint value. In v0 two clips with the same mesh and frame-0 joint value but a different joint
  record shared one geometry inside a worker, so the result depended on solve order.
- **Generation declaration in the reuse keys:** the frame-0, judge and train-ready reuse keys now include the dataset's
  generation declaration that the contact-sidecar check reads, so a changed declaration no longer reuses results
  computed under the old one. The check's inputs are listed in one place. Keys of trees with contact sidecars change
  once; other keys are byte-identical.
- **Frame-0 wrist mapping:** the frame-0 repair writers (object window and desk) map the repaired wrist position into
  the qpos through the robot's own wrist mapping instead of one fitted from the clip. On clips whose wrists barely move
  the fitted mapping was singular, and the object-window writer failed on some wuji2 trees; these now repair.
- **SharpA frame-0 repair robot description:** the frame-0 repair reads the SharpA robot description that training and
  rendering use. v0 read an earlier merged description whose torso tilt (torso_3) differs (−0.305 ↔ −0.550). The
  repair works in palm coordinates, so the tilt cancels algebraically, but floating-point residue moves the result: on
  5 repaired SharpA clips, 2 are bit-identical and 3 differ by at most 3.7e-5 rad in joint values and 1.4e-4 in the
  wrist quaternion; the repair verdict is unchanged on all 5. The count over all SharpA trees has not been measured.

### Rendering

- **No video after bimanual training:** the bimanual training job no longer renders a video when training ends; the
  `DO_VIDEO` input and the `--no-video` flag are gone, and robot videos come only from the record render (also in v0).
- **MANO render:** hand and object stay in time on retimed (padded) clips.
- **One render path:** every robot frame comes from the record render (`scripts/stage4_record.py`) under one look,
  look D. `dexengine.record.looks.look_d.apply` builds the room walls itself (same geometry as before: 6 x 6 m, 2.6 m
  high, centred at (-0.7, 0)), zeroes the env cfg's dome and key light and binds look D's own floor, wall, ceiling and
  desk materials. The old render look's base layer, which look D used to draw over, is gone: its wall, floor and desk
  materials and its dome intensity were all replaced by look D before the first frame, so the visible output is meant
  to be unchanged; render_meta's `render_look.applied.canon_lights_prev` now records the dome at the env cfg's
  intensity instead of 1600. The record render's cache key covers the new look files, so cached renders are drawn
  again once (also in v0).
- **Frame guard:** `dexengine.record.looks.look_guard` makes the record rig's camera read, the episode writer, the
  random looks' reference stills, the pose still and the video encoders of the closed-loop evaluation (E5) die
  unless look D was applied to the current stage in the same process. A Kit-reuse worker drops the token at every
  clip's new stage. Render session logs must carry the token line (also in v0).
- **RL renderers removed:** the per-clip policy and replay videos (with their `--render_markers` and `--videos_*`
  flags), the tiled trajectory replay `DEXENGINE_TRAJ_RENDER`, the four-view kinematic replay, `cell_tools render`,
  `cell_session replay`, the gym viewport recorder `--video` and the RSI still frames are gone, with the old render
  look. The trainer draws nothing; with `--record_session` (replacing `--render_per_clip_videos`) it hands its env to
  the record session's function (`dexengine.rl.session_render`), and dies when no session attached one. `RENDER_ONLY`
  and `FROZEN_RENDER_OUT` only write dumps. Removed inputs die with a pointer to the record render
  (`dexengine.rl.render_removed`) (also in v0).
- **Pose still:** `rl.render.pose_check` (the frame-0 pose still of a new arm and hand) applies look D and passes the
  frame guard (also in v0).
- **Look-D mirror:** the mirror no longer lists the old base-layer materials; a mirror built before still verifies
  (also in v0).
- **Render-only objects of a root without the axis hand:** the generator of the record's render-only object index
  (`python -m dexengine.record.scene.render_only_build`) takes `--root-hands <hand>[,…]` for a root that does not hold
  the axis hand (for example one with `wuji2` only). The statement is checked against the base layers (a stated hand
  without base trees, a hand with base trees left out, or an unknown hand dies); every clip then takes the base tree of
  the first hand by name that has it. Without the statement such a root dies as before (also in v0).
- **Render-only object index built by the record:** `scripts/stage4_record.py drive` and `bundle` build a dataset's
  missing render-only object index for the whole dataset before their work, where the record render used to die with
  "render-only object index missing … run the generator first". The hands are derived from the base layers: the axis
  hand when it has base trees, otherwise the one hand of the root; any other root dies, and a clip that cannot be
  measured writes nothing and stops the run. An index already present is used as it is (also in v0).
- **View choice record:** `orig_fov.measured` is the original clip's own grasp-visibility measurement. In v0 it was
  the last probed variant's value. The pilot check now compares the original's record with that value.
- **Floor material:** the scene's floor plane no longer carries a material of its own (v0: a wood material that no
  frame shows, since look D binds its floor material before any frame). Trajectories and judge values are
  byte-identical.

### Runtime

- **Machine-sized pools:** every worker pool takes its size from one owner that reads the machine's CPU and memory
  limits (cgroup first, then the host) and a stated memory per task, and prints it as a `[CPU] … workers=… threads=…`
  line. On a large machine the sizes equal v0's fixed counts; on a small one the stage no longer runs out of memory
  (stage-1 base layer: 8 workers were killed at 8 GiB, 1 worker completes with the same output bytes).
- **RL checkpoints:** a checkpoint is kept every 25 PPO iterations (v0: 50). Training is unchanged; there are more
  checkpoint files.
- **Dry runs and stage checks:** a dry run (`DRYRUN=1`) of a training or judging launch also starts each trainer once
  on the CPU to run the scene checks before Kit, while `DUMP_ONLY=1` writes the launch dumps only. The TACO stage-1
  count no longer expects the clips the exclusion ledger explains; `stages.py --status` and the segment to-do no longer
  stop at step 2; a PARK probe batch with trajectory recording records its cut episodes; `scripts/capped.sh` runs
  without `systemd-run` when `CAPPED_OUTER_CGROUP` names the outer memory cap; H2O can be built from the raw release
  (`dexengine.data.readers.h2o_unpack`, `read_raw h2o derive`).
- **Augmentation failures:** a failed augmentation states its cause first (`timeout`, `crash`, `no_done`, `stop`,
  `error`; a missing input keeps the `[INPUT_MISSING]` marker). The generation time cap follows the work of the clip
  (checks × frames ÷ workers, never below the old 30 min) and the bundle deadline
  (`DEXENGINE_COLLECT_BUNDLE_DEADLINE`); a child with under 60 s left is not started (cause `timeout`). Past the cap
  the whole child process group is stopped.
- **Python:** the package needs Python 3.11 or newer (v0: 3.10), as the augmentation runner starts its children with
  `subprocess` `process_group`. Both tested environments meet it (Isaac Lab 3.11, retargeting 3.12).

### Code changes with unchanged outputs

Each item below was checked by comparing syntax trees: every changed Python hunk parses to the same tree as in v0
once comments, docstrings or message text are set aside, and every other changed line is a comment.

- Formatter (ruff) layout (also in v0).
- English-only source: comments, docstrings and message text (also in v0).
- Caches keyed by source bytes (render fingerprint, stage caches) are rebuilt once, since comment and docstring edits
  change those bytes without changing behaviour.

### Other code changes

- Function-size and design checks (also in v0).
- One asset source for rendering and training: each robot (arm, hand) and object has one USD; training uses it
  (render-only prims switched off by one function) and the renderer refuses any other body (also in v0).
- Package layout `dexengine/`; hand, arm and mount are set by config (also in v0).
- Stage speed-ups (record, judge, hand-clear ruler, frame-0 separation) (also in v0).
- Robot assets keep one plain name each in paths, configs and tests (also in v0).
- `dexengine.record.chain.canon_class` returns the class `canon_reference` (constant `CANON_REFERENCE`) for a clip
  that goes back to the canonical reference machine; the class and its constant were named after that machine's
  GPU. Nothing in this tree calls the function or stores the class (also in v0).
- The machine-sized pools change source bytes that cache keys hash: the first run after this change rebuilds the
  augment cache (generation, rollout, post gate), the judge-input parts and the torso-parts geometry cache. The 2f
  ruler's files are unchanged, so 2f verdicts stay current.
- Imports, log and error text, help text, lint fixes and code moves, with no intended output change.
- Remote job bundles state every file the scene build reads (all object surfaces, contact sidecars, MANO keypoints,
  cooked dumps, articulated parts, the H2O plane, clip lists, other-hand contact), taken from the readers' own path
  functions; an audit passes a unit only when its record shows the run opened nothing unstated. Every bundle digest
  changes, so existing bundles are repacked once.

### Known limits

- For datasets other than TACO, the reference yaw is computed from the clips present in the data root, so a root
  that holds only part of a dataset can give a different reference yaw.
- Piece clips (long clips cut into pieces) have no separate v0.1 acceptance-rate measurement.

## v0

v0 is the code release that matches the released v0 data (wuji2 and SharpA). It carries the data-generation behaviour
that produced that data, with the code cleanup of v0.1 applied (package layout, formatter, English, design checks,
output-identical speed-ups, hand/arm/mount by config). The behaviour changes that v0.1 makes are in the v0.1
section of this changelog on the v0.1 branch.

### Reference

v0 reproduces the code that generated the released v0 data:

- Collection, render and placement: the generation code of that data.
- Augmentation cells and extra cells: the cell rules (canonical cell fit, whole-cell shift, place reselect,
  canonical volume exemption, user hold table), the f0-key region-dump reuse and a 1-ulp same-function check of the
  region dump.
- Final merge: the `ORIG_DUP` rule (an original re-render of a clip already in the final skips just that clip).

### Differences from the generation code

- **Head camera:** the training robot's head camera body and the frame-0 repair's robot description carry the robot's
  ZED Mini (Stereolabs mesh, datasheet mass) at the calibrated mount, as in v0.1, instead of a larger stand-in camera
  body of untraced origin. The frame-0 input key of SharpA trees changes once; frame-0 values do not change (the hand
  kinematics and the hand collision description are identical).
- **One render path:** every robot frame comes from the record render (`scripts/stage4_record.py`) under one look,
  look D. `dexengine.record.looks.look_d.apply` builds the room walls itself (same geometry as before), zeroes the env
  cfg's dome and key light and binds look D's own floor, wall, ceiling and desk materials. The old render look's base
  layer, which look D drew over before the first frame, is gone, so the visible output is meant to be unchanged;
  render_meta's `render_look.applied.canon_lights_prev` records the dome at the env cfg's intensity instead of 1600,
  and cached renders are drawn again once (the record render's cache key covers the new look files).
- **Frame guard:** `dexengine.record.looks.look_guard` makes the record rig's camera read, the episode writer, the
  random looks' reference stills, the pose still and the video encoders of the closed-loop evaluation (E5) die unless
  look D was applied to the current stage in the same process. Render session logs must carry the token line.
- **RL renderers removed:** the per-clip policy and replay videos, the tiled trajectory replay
  (`DEXENGINE_TRAJ_RENDER`), the four-view kinematic replay, `cell_tools render`, `cell_session replay`, the gym
  viewport recorder (`--video`), the RSI still frames and the video after bimanual training (`DO_VIDEO`,
  `--no-video`) are gone. The trainer draws nothing; with `--record_session` it hands its env to the record session's
  function (`dexengine.rl.session_render`) and dies when no session attached one. `RENDER_ONLY` and
  `FROZEN_RENDER_OUT` only write dumps (`DRYRUN=1`). Removed inputs die with a pointer to the record render
  (`dexengine.rl.render_removed`). `rl.render.pose_check` applies look D and passes the frame guard. The training and
  judge launches are unchanged (their launch records are identical).
- **Render-only objects of a root without the axis hand:** the generator of the record's render-only object index
  (`python -m dexengine.record.scene.render_only_build`) takes `--root-hands <hand>[,…]` for a root that does not hold
  the axis hand (for example one with `wuji2` only). The statement is checked against the base layers (a stated hand
  without base trees, a hand with base trees left out, or an unknown hand dies); every clip then takes the base tree of
  the first hand by name that has it. Without the statement such a root dies as before.
- **Render-only object index built by the record:** `scripts/stage4_record.py drive` and `bundle` build a dataset's
  missing render-only object index for the whole dataset before their work (the generation code died with
  "render-only object index missing … run the generator first"). The hands are derived from the base layers: the axis
  hand when it has base trees, otherwise the one hand of the root; any other root dies, and a clip that cannot be
  measured writes nothing and stops the run. An index already present is used as it is.
- **Canonical oracle class:** `dexengine.record.chain.canon_class` returns the class `canon_reference` (constant
  `CANON_REFERENCE`) for a clip that goes back to the canonical reference machine; the class and its constant were
  named after that machine's GPU. Nothing in this tree calls the function or stores the class.

### Known limits

- **Not byte-reproducible from v0:** the SharpA judge and RL stages were run with older code, and the wuji2
  collection and render with collection code older than the reference. v0 reproduces that code's
  outputs, not those stored bytes.
- **Merge and top-up selection** are operating rules outside this repository. The public code takes the top-up table
  as an input (SharpA finals: 3,035 top-up episodes; wuji2: none).
- **wuji2 judge scope:** wuji2 judged only the clips that the first-generation Wuji hand had not dropped for
  hand-independent reasons (a provisional carry of that hand's final ledger). That carry and the first-generation hand
  are not part of this release.
- **Language annotations** use the text rules of the version that wrote the released text. The text is produced
  by a language model and is not byte-reproducible.
- **OakInk2 articulated-object clips:** clips whose stage-1 trees were built before articulated objects that barely
  move during the clip (hinge ≤ 2°, slide ≤ 0.5 cm) were merged into one rigid body are not in the v0 SharpA data
  (130 clips); v0.1 regenerates them with the merge.
- **xr repair and the math library:** the xr hand-pair penetration repair is sensitive to a 1-ulp difference in the
  system math library: on a 50-clip sample, 24/50 output arrays can differ across machines and 1/50 repair verdicts
  (REPAIRED/FAILED) flip; tracking-error differences are ≤ 0.13 mm and ≤ 0.007°. v0.1 makes this path
  machine-independent.
