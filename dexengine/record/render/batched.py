"""Tiled capture, bounded temporal windows and ordered episode output.

For one trajectory, split each window across environments and feed the writer in frame order.
For separate trajectories with a shared look, render_wave drives one writer per environment.
Room construction and per-environment USD overlays live in batch_scene.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

from dexengine.core import capacity
from dexengine.core.errors import InputMissingError
from dexengine.record.looks import look_d as LOOK
from dexengine.record.render import cameras as CC
from dexengine.record.render import episode as EP
from dexengine.record.render.batch_scene import (
    BATCH_ENV_SPACING_M,
    BATCH_MARK,
    MIN_ENV_SPACING_M,
    batched_env_count,
    clear_batched_overlays,
    clone_room_prims,
    env_origins_np,
    expand_env_roots,
    mirror_augvis_room,
    mirror_distractors,
    mirror_prim_subtree,
    mirror_torso_and_desk,
    mirror_traj_overlays,
    validate_env_spacing,
)
from dexengine.rl import lab_api as _lab

# Preserve imports from the original batched API used by launchers and robot setup.
__all__ = [
    "AUTO_VRAM_TIER_2_GIB",
    "AUTO_VRAM_TIER_4_GIB",
    "BATCH_ENV_SPACING_M",
    "BATCH_MARK",
    "BatchedRig",
    "DEFAULT_BATCH_ENVS",
    "EGO_KEYS",
    "MIN_ENV_SPACING_M",
    "TEMPORAL_WIN_PER_ENV",
    "auto_batch_envs",
    "batch_envs",
    "batched_env_count",
    "capture_frames_batched",
    "clear_batched_overlays",
    "clear_vram_cache",
    "clone_room_prims",
    "env_origins_np",
    "expand_env_roots",
    "gpu_vram_gib",
    "anchor_render_grid",
    "install_origin_zero_hook",
    "mirror_augvis_room",
    "mirror_distractors",
    "mirror_prim_subtree",
    "mirror_torso_and_desk",
    "mirror_traj_overlays",
    "plan_render_waves",
    "render_wave",
    "set_heads_all",
    "sync_batched_cameras",
    "temporal_windows",
    "validate_env_spacing",
]

DEFAULT_BATCH_ENVS = 4
AUTO_VRAM_TIER_4_GIB = 36.0  # >= 36 GiB (40-48+ GiB GPUs): K=4 sweet spot (2.40x, 13.9 GiB VRAM)
AUTO_VRAM_TIER_2_GIB = 20.0  # >= 20 GiB (24 GiB GPUs): K=2 safe tier
TEMPORAL_WIN_PER_ENV = 40  # <= 40 frames/env -> <= 1.4 GiB host buffer at K=4 (env_0 streams live)
EGO_KEYS = ("collect_ego_left", "collect_ego_right")

_GPU_VRAM_CACHE: dict[str | None, float] = {}


def clear_vram_cache() -> None:
    """Clear the per-process GPU VRAM probe cache (mainly for unit tests)."""
    _GPU_VRAM_CACHE.clear()


def _cuda_disabled_by_env() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    return raw is not None and raw.strip().lower() in ("", "-1", "none", "nodevfiles")


def _nvidia_smi_vram_gib() -> float:
    cmd = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        first = vis.split(",")[0].strip()
        if first:
            cmd = ["nvidia-smi", "-i", first, "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=5.0, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return 0.0
    if not out:
        return 0.0
    try:
        return float(out.splitlines()[0].strip()) / 1024.0
    except ValueError:
        return 0.0


def _probe_gpu_vram_gib() -> float:
    """Probe active GPU VRAM in GiB without importing torch/numpy before AppLauncher ([PRE_APP] safe)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None:
            try:
                if cuda.is_available():
                    return float(cuda.get_device_properties(0).total_memory) / float(1024**3)
            except Exception:  # noqa: BLE001 — fall back cleanly to nvidia-smi / 0.0
                pass
    if _cuda_disabled_by_env():
        return 0.0
    return _nvidia_smi_vram_gib()


def gpu_vram_gib(*, refresh: bool = False) -> float:
    """Cached per-process total VRAM (GiB) of the active CUDA device, or 0.0 when no GPU is visible."""
    key = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not refresh and key in _GPU_VRAM_CACHE:
        return _GPU_VRAM_CACHE[key]
    val = _probe_gpu_vram_gib()
    _GPU_VRAM_CACHE[key] = val
    return val


def auto_batch_envs(vram_gib: float | None = None) -> int:
    """VRAM-tiered automatic K policy: >=36 GiB -> 4, >=20 GiB -> 2, <20 GiB or no GPU -> 1."""
    gib = gpu_vram_gib() if vram_gib is None else float(vram_gib)
    if gib >= AUTO_VRAM_TIER_4_GIB:
        return 4
    if gib >= AUTO_VRAM_TIER_2_GIB:
        return 2
    return 1


def batch_envs() -> int:
    """Configured parallel render envs (V05_BATCH_ENVS; default 'auto': VRAM-tiered K=4/2/1, explicit int override)."""
    from dexengine.rl.app import ENTRY_ENV, KIT_PLAIN

    # A bundle shares the renderer's options with its physics subprocesses. Their many rollout
    # environments have ordinary physics spacing and no cameras. Only a render builds tiled rooms.
    if os.environ.get(ENTRY_ENV) in KIT_PLAIN:
        return 1
    raw = os.environ.get("V05_BATCH_ENVS", "auto").strip().lower()
    if not raw or raw == "auto":
        return auto_batch_envs()
    n = int(raw)
    if n < 1:
        raise ValueError(f"V05_BATCH_ENVS={n} must be >= 1")
    return n


@contextmanager
def anchor_render_grid(enabled: bool):
    """Shift the render grid as a whole. Training and replay must keep independent layouts."""
    if not enabled:
        yield
        return
    if not _lab.LAB3:
        install_origin_zero_hook()
        yield
        return
    # InteractiveScene creates a ReplicateSession without exposing its positions.
    # Scope the grid override to scene construction inside this render worker.
    from isaaclab.cloner import replicate_session

    original = replicate_session.grid_transforms

    def anchored(*args, **kwargs):
        positions, rotations = original(*args, **kwargs)
        return positions - positions[0], rotations

    replicate_session.grid_transforms = anchored
    try:
        yield
    finally:
        replicate_session.grid_transforms = original


def install_origin_zero_hook() -> bool:
    """Anchor GridCloner env_0 at (0, 0, 0) when V05_BATCH_ENVS > 1 so env_0 shares the exact K=1 world frame."""
    if batch_envs() <= 1:
        return False
    try:
        from isaacsim.core.cloner import GridCloner
    except ImportError:
        from omni.isaac.cloner import GridCloner
    if getattr(GridCloner, "_v06_origin_zero", False):
        return True
    orig = GridCloner.get_clone_transforms

    def _anchored(self, num_clones, position_offsets=None, orientation_offsets=None):
        positions, orientations = orig(
            self, num_clones, position_offsets=position_offsets, orientation_offsets=orientation_offsets
        )
        if positions:
            p0 = [float(positions[0][j]) for j in range(3)]
            if any(abs(v) > 1e-9 for v in p0):
                positions = [[float(p[j]) - p0[j] for j in range(3)] for p in positions]
                self._positions = positions
        return positions, orientations

    GridCloner.get_clone_transforms = _anchored
    GridCloner._v06_origin_zero = True
    return True


def sync_batched_cameras(rig, raw_env, cal: dict) -> None:
    """Sync exo camera poses and pinned head joints across all K parallel envs."""
    import numpy as np
    import torch

    k = int(getattr(raw_env, "num_envs", 1))
    if k <= 1:
        return
    eids_all = torch.arange(k, device=rig.dev, dtype=torch.long)
    pts = env_origins_np(raw_env.scene.env_origins)
    rel_pts = pts - pts[0:1]
    exo_0 = np.asarray(cal["exo"]["pos"], dtype=np.float64)
    exo_q0 = np.asarray(cal["exo"]["quat_opengl_wxyz"], dtype=np.float32)
    pos_all = torch.tensor(rel_pts + exo_0[None, :], dtype=torch.float32, device=rig.dev)
    quat_all = torch.tensor(np.repeat(exo_q0[None, :], k, axis=0), dtype=torch.float32, device=rig.dev)
    rig.cams["collect_exo_front"].set_world_poses(pos_all, _lab.to_lab(quat_all), convention="opengl", env_ids=eids_all)
    set_heads_all(rig, rig.pinned, eids_all, pts)


def set_heads_all(rig, pinned: dict, eids_all, origins_np=None) -> None:
    """Set pinned head joint angles (or floating-hand virtual eye camera poses) on all K parallel envs."""
    import numpy as np
    import torch

    k = int(len(eids_all))
    if rig.virtual is not None:
        pts = env_origins_np(rig.scene.env_origins) if origins_np is None else origins_np
        rig.virtual.set(pinned)
        for key in EGO_KEYS:
            p0, q0 = rig.pose(key)[:2]
            loc = np.asarray(p0, dtype=np.float64) - pts[0]
            pos_all = torch.tensor(pts + loc[None, :], dtype=torch.float32, device=rig.dev)
            q_all = torch.tensor(np.repeat(np.asarray(q0, np.float32)[None, :], k, axis=0), device=rig.dev)
            rig.cams[key].set_world_poses(pos_all, _lab.to_lab(q_all), convention="ros", env_ids=eids_all)
        return
    if not pinned:
        return
    rkey = (k, tuple((n, float(v)) for n, v in pinned.items()))
    cached = getattr(rig, "_v06_head_all_buf", None)
    if cached is not None and cached[0] == rkey:
        ids, pos, zeros = cached[1], cached[2], cached[3]
    else:
        jmap = getattr(rig, "_joint_name_map", None)
        if jmap is None:
            jmap = {n: i for i, n in enumerate(rig.robot.joint_names)}
            rig._joint_name_map = jmap
        ids = [jmap[n] for n in pinned]
        dev = getattr(rig, "dev", eids_all.device)
        pos = torch.tensor([[float(v) for v in pinned.values()]], device=dev).expand(k, -1).contiguous()
        zeros = torch.zeros_like(pos)
        rig._v06_head_all_buf = (rkey, ids, pos, zeros)
    rig.robot.write_joint_state_to_sim(pos, zeros, joint_ids=ids, env_ids=eids_all)
    rig.robot.set_joint_position_target(pos, joint_ids=ids, env_ids=eids_all)
    rig.env.sim.physics_sim_view.update_articulations_kinematic()


def plan_render_waves(episodes: list[dict], k: int = DEFAULT_BATCH_ENVS) -> list[list[dict]]:
    """Pack episodes into parallel waves of size <= k, keeping Look-D waves separated from random-look waves."""
    if k < 1:
        raise ValueError(f"k={k} must be >= 1")
    d_eps = [e for e in episodes if e.get("look") == LOOK.LOOK]
    r_eps = [e for e in episodes if e.get("look") != LOOK.LOOK]
    waves = [d_eps[i : i + k] for i in range(0, len(d_eps), k)]
    waves.extend(r_eps[i : i + k] for i in range(0, len(r_eps), k))
    return waves


def temporal_windows(n_frames: int, k: int, max_per_env: int = TEMPORAL_WIN_PER_ENV) -> list[list[range]]:
    """Split [0..n_frames) into memory-bounded sub-windows, each partitioned evenly across <= k envs."""
    if k < 1 or max_per_env < 1:
        raise ValueError(f"{BATCH_MARK} invalid k={k}, max_per_env={max_per_env}")
    win_size = k * max_per_env
    windows: list[list[range]] = []
    for w0 in range(0, n_frames, win_size):
        w1 = min(n_frames, w0 + win_size)
        m = w1 - w0
        active_k = min(k, m)
        base, rem = divmod(m, active_k)
        chunks: list[range] = []
        cur = w0
        for e in range(active_k):
            sz = base + (1 if e < rem else 0)
            chunks.append(range(cur, cur + sz))
            cur += sz
        windows.append(chunks)
    return windows


class BatchedRig:
    """K-env wrapper over TiledCamera sensors performing 1 render + 1 batched async D2H sync per step."""

    def __init__(self, raw_env, num_envs: int, active_cams: list[str] | None = None, base_rig=None):
        self.env = raw_env
        self.scene = raw_env.scene
        self.dev = raw_env.device
        self.num_envs = int(num_envs)
        self.base_rig = base_rig
        cam_names = ["collect_ego_left", "collect_ego_right"]
        if CC.exo_on():
            cam_names.append("collect_exo_front")
        self.active = list(active_cams) if active_cams is not None else cam_names
        self.cams = {k: self.scene[k] for k in self.active}
        self._kz = CC.zed_intrinsics()
        self._origins = None

    def render(self, n: int = 0) -> None:
        _lab.render_cameras(self.env.sim, [self.cams[k] for k in self.active], n)

    def _crop_batch(self, arr, is_ego: bool):
        if not is_ego:
            return arr
        k = self._kz
        y0, x0 = k["crop_y0"], k["crop_x0"]
        return arr[:, y0 : y0 + k["height"], x0 : x0 + k["width"]]

    def capture_batch(self, n: int = 0, active_k: int | None = None) -> list[dict]:
        """Render n extra warmup steps + 1 frame and return a list of K per-env frame dicts (single D2H sync)."""
        from dexengine.record.looks import look_guard as LG

        LG.require("render.batched.BatchedRig.capture_batch")
        caps, _, _ = self.capture_batch_full(n, active_k=active_k, with_meta=False)
        return caps

    def capture_batch_full(
        self, n: int = 0, active_k: int | None = None, *, with_meta: bool = True
    ) -> tuple[list[dict], list[list[float]], list[tuple]]:
        """Render n extra warmup steps + 1 frame -> (caps[K], heads[K], eyes_local[K]) in 1 batched D2H sync."""
        import numpy as np
        import torch

        from dexengine.record.looks import look_guard as LG

        LG.require("render.batched.BatchedRig.capture_batch")
        k_use = self.num_envs if active_k is None else int(active_k)
        if not 1 <= k_use <= self.num_envs:
            raise InputMissingError(f"{BATCH_MARK} active_k={k_use} outside 1..{self.num_envs}")
        self.render(n)
        pairs = [("egoL", "collect_ego_left"), ("egoR", "collect_ego_right")]
        if "collect_exo_front" in self.cams:
            pairs.append(("exo", "collect_exo_front"))
        gpu_bufs = {}
        for out_k, cam_k in pairs:
            fr = _lab.data(self.cams[cam_k]).output["rgb"][:k_use].detach()
            if fr.dtype != torch.uint8:
                fr = (fr * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
            gpu_bufs[out_k] = self._crop_batch(fr[..., :3], cam_k in EGO_KEYS).contiguous()
        dep = _lab.data(self.cams["collect_ego_left"]).output["distance_to_image_plane"][:k_use].detach()
        if dep.ndim == 4 and dep.shape[-1] == 1:
            dep = dep.squeeze(-1)
        gpu_bufs["depth_m"] = self._crop_batch(dep, True).contiguous()

        state_c = None
        br = self.base_rig
        if with_meta and br is not None and br.virtual is None:
            br.robot.update(1e-6)
            li_ego = br.rel["collect_ego_left"][0]
            hq = _lab.data(br.robot).joint_pos[:k_use, br.head_ids].detach()
            ep = _lab.data(br.robot).body_pos_w[:k_use, li_ego].detach()
            eq = _lab.body_quat(br.robot, li_ego, env_ids=slice(k_use), link=False).detach()
            state_c = torch.cat((hq, ep, eq), dim=-1).contiguous().to("cpu", non_blocking=True)

        cpu_bufs = {name: t.to("cpu", non_blocking=True) for name, t in gpu_bufs.items()}
        if str(self.dev).startswith("cuda"):
            # Copies above are all issued on this stream. Never block unrelated CUDA streams.
            torch.cuda.current_stream(self.dev).synchronize()
        np_bufs = {name: t.numpy() for name, t in cpu_bufs.items()}
        caps = [{name: arr[e] for name, arr in np_bufs.items()} for e in range(k_use)]
        if not with_meta or br is None:
            return caps, [], []
        if br.virtual is not None:
            h_one = br.virtual.readback()
            eye_one = br.pose("collect_ego_left")[:2]
            return caps, [list(h_one) for _ in range(k_use)], [eye_one for _ in range(k_use)]
        if self._origins is None:
            self._origins = env_origins_np(self.scene.env_origins)
        origins = self._origins
        nh = len(br.head_ids)
        st_np = state_c.numpy().astype(np.float64)
        rel_T = br.rel["collect_ego_left"][1]
        heads_out, eyes_out = [], []
        for e in range(k_use):
            heads_out.append([float(st_np[e, j]) for j in range(nh)])
            bp = st_np[e, nh : nh + 3] - (origins[e] - origins[0])
            bq = st_np[e, nh + 3 : nh + 7]
            Tl = np.eye(4, dtype=np.float64)
            Tl[:3, :3] = br.quat_to_mat(bq)
            Tl[:3, 3] = bp
            eye_p, eye_q = br.pose_from_T(Tl @ rel_T)[:2]
            eyes_out.append((eye_p, eye_q))
        return caps, heads_out, eyes_out


def _window_rows(chunks, steps, k, device):
    """Pair each temporal row with its padded source steps. Upload one index tensor per window."""
    rows = [[chunk[i] for chunk in chunks if i < len(chunk)] for i in range(len(chunks[0]))]
    indices = [[steps[j] for j in row] + [steps[row[0]]] * (k - len(row)) for row in rows]
    if str(device).startswith("cuda"):
        import torch

        indices = torch.as_tensor(indices, device=device, dtype=torch.long)
    return zip(rows, indices, strict=True)


def _graded_rows(batches, executor, params, tm, clk):
    """Pipeline one CPU grade against the next capture. No USD state crosses the thread boundary."""
    if executor is None:
        yield from batches
        return
    from dexengine.record.looks.augvis import photometric as PH

    def grade(caps):
        return [PH.apply_photometric_cap(cap, params) for cap in caps]

    def resolve(row):
        indices, future, heads, eyes = row
        t0 = clk()
        caps = future.result()
        tm["grade_wait"] += clk() - t0
        return indices, caps, heads, eyes

    pending = None
    for indices, caps, heads, eyes in batches:
        if pending is not None:
            yield resolve(pending)
        pending = indices, executor.submit(grade, caps), heads, eyes
    if pending is not None:
        yield resolve(pending)


def _consume_row(batch, bufs, steps, k_envs, tap, emit):
    """Evaluate brightness on the graded frames. Stream env 0 and hold the later chunks in order."""
    from dexengine.record.render import writer as CW

    indices, caps, hs, eyes = batch
    for e, fidx in enumerate(indices):
        if fidx == 0:
            print(f"{CW.FRAME_HEAD}0/{len(steps)} (step {steps[0]}) [K={k_envs}]", flush=True)
        if tap(fidx, caps[e]):
            print(
                f"{CW.FRAME_HEAD}early abort at {fidx}/{len(steps)} (brightness gate listed for re-render)",
                flush=True,
            )
            return True
        frame = (fidx, steps[fidx], caps[e], hs[e], eyes[e])
        if e == 0:
            emit(*frame)
        else:
            bufs[e].append(frame)
    return False


def capture_frames_batched(
    steps,
    clk,
    write_batch,
    rig,
    raw_env,
    heads,
    tm,
    tap,
    W,
    tally,
    per,
    cal,
    hv,
    hv_sides,
    first_cap,
    *,
    photometric=None,
):
    """Sub-windowed temporal K-chunk frame loop: renders K frames per sim.render() in exact sequential output order."""
    import torch

    from dexengine.record.render import writer as CW
    from dexengine.record.render.episode import FRAME_RENDERS, first_warmup_renders

    k_envs = int(getattr(raw_env, "num_envs", 1))
    eids_all = torch.arange(k_envs, device=raw_env.device, dtype=torch.long)
    origins = env_origins_np(raw_env.scene.env_origins)
    if not (abs(origins[0]) < 1e-6).all():
        raise ValueError(f"{BATCH_MARK} env_0 must be anchored at the origin, got {origins[0]}")
    brig = BatchedRig(raw_env, k_envs, active_cams=list(rig.active), base_rig=rig)
    brig._origins = origins
    first_w = first_warmup_renders()
    wins = temporal_windows(len(steps), k_envs)
    tm.setdefault("grade_wait", 0.0)
    tm.setdefault("capture_wall", 0.0)
    start = clk()

    def _emit(fidx: int, st: int, cap: dict, hd, eye) -> None:
        heads.append(hd)
        W.add(cap)
        c_e = clk()
        tally.add({g: per[g][st] for g in per}, eye[0], eye[1], cap["depth_m"], cal["zed"])
        tm["visible"] += clk() - c_e
        if hv is not None:
            c_e = clk()
            hv.add({s: v["pts"][st] for s, v in hv_sides.items()}, eye[0], eye[1], cal["zed"])
            tm["headview"] += clk() - c_e
        if fidx > 0 and fidx % 60 == 0:
            print(f"{CW.FRAME_HEAD}{fidx}/{len(steps)} (step {st})", flush=True)

    def _capture(chunks, wi):
        nonlocal first_cap
        for i, (indices, step_ids) in enumerate(_window_rows(chunks, steps, k_envs, raw_env.device)):
            c = clk()
            write_batch(step_ids, eids_all)
            set_heads_all(rig, rig.pinned, eids_all, origins)
            warmup = first_w if wi == i == 0 else FRAME_RENDERS
            caps, hs, eyes = brig.capture_batch_full(warmup, active_k=len(indices))
            dt = clk() - c
            if wi == i == 0:
                first_cap = dt
            tm["capture"] += dt
            yield indices, caps, hs, eyes

    pool = nullcontext()
    if photometric is not None:
        cap = capacity.plan("dexengine.record.render.batched:grade", 1)
        pool = ThreadPoolExecutor(cap.workers, thread_name_prefix="augvis")
    with pool as executor:
        for wi, chunks in enumerate(wins):
            bufs: list[list[tuple]] = [[] for _ in chunks]
            rows = _graded_rows(_capture(chunks, wi), executor, photometric, tm, clk)
            if any(_consume_row(batch, bufs, steps, k_envs, tap, _emit) for batch in rows):
                tm["capture_wall"] += clk() - start
                return first_cap, True
            for buf in bufs[1:]:
                for frame in buf:
                    _emit(*frame)
                buf.clear()
    tm["capture_wall"] += clk() - start
    return first_cap, False


def render_wave(
    batched_rig: BatchedRig,
    steps_list: list[list[int]],
    write_batch,
    writers: list,
    *,
    first_warmup: int | None = None,
    frame_renders: int = EP.FRAME_RENDERS,
    taps: list | None = None,
) -> list[dict]:
    """Render K episodes in lockstep across 1 BatchedRig, dispatching each frame to its own EpisodeWriter."""
    k = len(steps_list)
    if k == 0 or len(writers) != k:
        raise ValueError(f"{BATCH_MARK} steps_list ({k}) and writers ({len(writers)}) mismatch")
    first_w = EP.first_warmup_renders() if first_warmup is None else int(first_warmup)
    n_max = max(len(s) for s in steps_list)
    aborted = [False] * k
    done_frames = [0] * k
    first_cap = 0.0
    t_cap = 0.0
    clk = time.perf_counter
    for i in range(n_max):
        if all(aborted[e] or i >= len(steps_list[e]) for e in range(k)):
            break
        c = clk()
        cur_steps = [steps_list[e][min(i, len(steps_list[e]) - 1)] for e in range(k)]
        write_batch(cur_steps)
        caps = batched_rig.capture_batch(first_w if i == 0 else frame_renders, active_k=k)
        dt = clk() - c
        t_cap += dt
        if i == 0:
            first_cap = dt
        for e in range(k):
            if aborted[e] or i >= len(steps_list[e]):
                continue
            if taps is not None and taps[e] is not None and taps[e](i, caps[e]):
                aborted[e] = True
                continue
            writers[e].add(caps[e])
            done_frames[e] += 1
    return [
        {
            "frames": done_frames[e],
            "n": len(steps_list[e]),
            "aborted": aborted[e],
            "first_cap_s": first_cap,
            "wave_s": t_cap,
        }
        for e in range(k)
    ]
