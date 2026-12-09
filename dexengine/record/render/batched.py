"""Multi-env batched TiledCamera rendering (mass-scale v0.5.5 engine).

Empirically measured on a 48 GiB GPU (1920x1920 exo + 2x 1280x720 ego + depth):
  - CameraCfg (num_envs=1):       46.3 ms/step ->  21.6 env-fps ( 64.7 cam-fps) @ 11.6 GiB VRAM
  - TiledCameraCfg (num_envs=1):  31.4 ms/step ->  31.9 env-fps ( 95.6 cam-fps, 1.48x) @ 11.5 GiB VRAM
  - TiledCameraCfg (num_envs=4):  59.9 ms/step ->  66.8 env-fps (200.4 cam-fps, 3.10x) @ 15.4 GiB VRAM (sweet spot)

Each env occupies its own isolated Look-D room (6 m x 6 m) spaced >= MIN_ENV_SPACING_M (12 m) apart so cameras and
ceiling RectLights never bleed across env slots. A single sim.render() + batched async D2H copy captures all K active
episodes in lockstep and dispatches each frame to its independent EpisodeWriter.
"""

from __future__ import annotations

import math
import os
import time

from dexengine.core.errors import InputMissingError
from dexengine.record.looks import look_d as LOOK
from dexengine.record.render import cameras as CC
from dexengine.record.render import episode as EP

DEFAULT_BATCH_ENVS = 4
MIN_ENV_SPACING_M = 12.0  # 6 m room width + 6 m clearance guarantees zero inter-room bleed
EGO_KEYS = ("collect_ego_left", "collect_ego_right")


def batch_envs() -> int:
    """Configured parallel render envs (V05_BATCH_ENVS; default 1 preserves single-env compatibility)."""
    raw = os.environ.get("V05_BATCH_ENVS", "1").strip()
    n = int(raw) if raw else 1
    if n < 1:
        raise ValueError(f"V05_BATCH_ENVS={n} must be >= 1")
    return n


def validate_env_spacing(env_origins, min_spacing: float = MIN_ENV_SPACING_M) -> float:
    """Verify every pair of parallel env origins is at least min_spacing apart; returns minimum pairwise distance."""
    import numpy as np

    pts = np.asarray(env_origins, dtype=np.float64).reshape(-1, 3)
    if len(pts) <= 1:
        return float("inf")
    min_d = float("inf")
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = float(np.linalg.norm(pts[i, :2] - pts[j, :2]))
            min_d = min(min_d, d)
    if min_d < min_spacing:
        raise ValueError(f"[BATCH_RENDER] env spacing {min_d:.2f} m < required {min_spacing:.2f} m (inter-room bleed)")
    return min_d


def room_walls_at(origin_xy: tuple[float, float]) -> dict[str, list[tuple[float, float, float]]]:
    """Four inward-facing Look-D room wall quads translated to env origin (ox, oy)."""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    return {nm: [(x + ox, y + oy, z) for x, y, z in pts] for nm, pts in LOOK.room_walls().items()}


def clone_room_prims(stage, env_origins, *, lite: bool = False) -> list[str]:
    """Author isolated Look-D rooms and ceiling RectLight panels under /World/envs/env_{i}/ for env i >= 1."""
    from pxr import Gf, UsdGeom, UsdLux

    from dexengine.record.looks import usd_bind as UB

    validate_env_spacing(env_origins)
    created: list[str] = []
    h = LOOK.ROOM["h"]
    for i, orig in enumerate(env_origins):
        if i == 0:
            continue
        ox, oy, oz = float(orig[0]), float(orig[1]), float(orig[2])
        rroot = f"/World/envs/env_{i}/AugRoom"
        UsdGeom.Xform.Define(stage, rroot)
        for nm, pts in room_walls_at((ox, oy)).items():
            UB.uv_quad(stage, f"{rroot}/{nm}", [(x, y, z + oz) for x, y, z in pts], tile=LOOK.WALL_TILE_M)
        created.append(rroot)
        if lite:
            continue
        lroot = f"/World/envs/env_{i}/CollectLook"
        UsdGeom.Xform.Define(stage, lroot)
        x0, x1 = ox + LOOK.ROOM["cx"] - LOOK.ROOM["half"], ox + LOOK.ROOM["cx"] + LOOK.ROOM["half"]
        y0, y1 = oy + LOOK.ROOM["cy"] - LOOK.ROOM["half"], oy + LOOK.ROOM["cy"] + LOOK.ROOM["half"]
        UB.uv_quad(
            stage,
            f"{lroot}/ceiling",
            [(x0, y0, h + oz), (x0, y1, h + oz), (x1, y1, h + oz), (x1, y0, h + oz)],
            tile=1.2,
        )
        for pi, (px, py) in enumerate(LOOK.PANEL_XY):
            lt = UsdLux.RectLight.Define(stage, f"{lroot}/panel_{pi}")
            lt.CreateWidthAttr(LOOK.PANEL_SIZE[0])
            lt.CreateHeightAttr(LOOK.PANEL_SIZE[1])
            lt.CreateIntensityAttr(LOOK.PANEL_W / math.pi)
            lt.CreateNormalizeAttr(True)
            lt.CreateEnableColorTemperatureAttr(True)
            lt.CreateColorTemperatureAttr(LOOK.PANEL_K)
            UsdGeom.Xformable(lt).AddTranslateOp().Set(Gf.Vec3d(ox + px, oy + py, oz + h - 0.005))
        created.append(lroot)
    return created


def plan_render_waves(episodes: list[dict], k: int = DEFAULT_BATCH_ENVS) -> list[list[dict]]:
    """Pack episodes into parallel waves of size <= k, keeping Look-D waves separated from random-look waves."""
    if k < 1:
        raise ValueError(f"k={k} must be >= 1")
    d_eps = [e for e in episodes if e.get("look") == LOOK.LOOK]
    r_eps = [e for e in episodes if e.get("look") != LOOK.LOOK]
    waves = [d_eps[i : i + k] for i in range(0, len(d_eps), k)]
    waves.extend(r_eps[i : i + k] for i in range(0, len(r_eps), k))
    return waves


class BatchedRig:
    """K-env wrapper over TiledCamera sensors performing 1 render + 1 batched async D2H sync per step."""

    def __init__(self, raw_env, num_envs: int, active_cams: list[str] | None = None):
        self.env = raw_env
        self.scene = raw_env.scene
        self.dev = raw_env.device
        self.num_envs = int(num_envs)
        cam_names = ["collect_ego_left", "collect_ego_right"]
        if CC.exo_on():
            cam_names.append("collect_exo_front")
        self.active = list(active_cams) if active_cams is not None else cam_names
        self.cams = {k: self.scene[k] for k in self.active}
        self._kz = CC.zed_intrinsics()

    def render(self, n: int = 0) -> None:
        for _ in range(1 + int(n)):
            self.env.sim.render()
        for k in self.active:
            self.cams[k].update(0.0, force_recompute=True)

    def _crop_batch(self, arr, is_ego: bool):
        if not is_ego:
            return arr
        k = self._kz
        y0, x0 = k["crop_y0"], k["crop_x0"]
        return arr[:, y0 : y0 + k["height"], x0 : x0 + k["width"]]

    def capture_batch(self, n: int = 0, active_k: int | None = None) -> list[dict]:
        """Render n extra warmup steps + 1 frame and return a list of K per-env frame dicts (single D2H sync)."""
        import torch

        from dexengine.record.looks import look_guard as LG

        LG.require("render.batched.BatchedRig.capture_batch")
        k_use = self.num_envs if active_k is None else int(active_k)
        if not 1 <= k_use <= self.num_envs:
            raise InputMissingError(f"[BATCH_RENDER] active_k={k_use} outside 1..{self.num_envs}")
        self.render(n)
        pairs = [("egoL", "collect_ego_left"), ("egoR", "collect_ego_right")]
        if "collect_exo_front" in self.cams:
            pairs.append(("exo", "collect_exo_front"))
        gpu_bufs = {}
        for out_k, cam_k in pairs:
            fr = self.cams[cam_k].data.output["rgb"][:k_use].detach()
            if fr.dtype != torch.uint8:
                fr = (fr * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
            gpu_bufs[out_k] = self._crop_batch(fr[..., :3], cam_k in EGO_KEYS).contiguous()
        dep = self.cams["collect_ego_left"].data.output["distance_to_image_plane"][:k_use].detach()
        if dep.ndim == 4 and dep.shape[-1] == 1:
            dep = dep.squeeze(-1)
        gpu_bufs["depth_m"] = self._crop_batch(dep, True).contiguous()
        cpu_bufs = {name: t.to("cpu", non_blocking=True) for name, t in gpu_bufs.items()}
        if str(self.dev).startswith("cuda"):
            torch.cuda.synchronize(self.dev)
        np_bufs = {name: t.numpy() for name, t in cpu_bufs.items()}
        return [{name: arr[e] for name, arr in np_bufs.items()} for e in range(k_use)]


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
        raise ValueError(f"[BATCH_RENDER] steps_list ({k}) and writers ({len(writers)}) mismatch")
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
