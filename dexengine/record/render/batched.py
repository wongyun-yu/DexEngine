"""Multi-env batched TiledCamera rendering engine (v0.6 mass-scale Stage-4).

Empirically measured end-to-end on a 48 GiB GPU (197 frames x 5 looks, 1920x1920 exo + 2x 1280x720 ego + depth):
  - CameraCfg (K=1, W=32, zstd-12):      61.1 ms/frame (13.1 s / 197 f) @  6.4 GiB VRAM
  - TiledCameraCfg (K=4, W=8, zstd-6):   25.5 ms/frame ( 5.6 s / 197 f, 2.40x) @ 13.9 GiB VRAM (sweet spot; 2 slots/48G)
  - TiledCameraCfg (K=8, W=8, zstd-6):   20.7 ms/frame ( 5.2 s / 197 f, 2.55x) @ 24.5 GiB VRAM (3x settle overhead)

Each env occupies its own isolated Look-D room (6 m x 6 m) spaced BATCH_ENV_SPACING_M (24 m, exact multiple of
1.0/1.2/1.5 m UV tiles) apart so rooms, floors, and props never overlap.

Two execution modes share this engine:
  1. Sub-windowed temporal K-chunking (capture_frames_batched): renders EVERY episode (orig & aug, Look-D & every
     random look) at 100% K/K env utilization with exact independent augvis lighting/materials/distractors, hard-capped
     frame buffering (<= 40 frames/env), and exact sequential EpisodeWriter output order (0..N-1).
  2. Multi-episode wave rendering (plan_render_waves + render_wave): renders K episodes in lockstep when trajectories
     share the stage look.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

from dexengine.core.errors import InputMissingError
from dexengine.record.looks import look_d as LOOK
from dexengine.record.render import cameras as CC
from dexengine.record.render import episode as EP

DEFAULT_BATCH_ENVS = 4
AUTO_VRAM_TIER_4_GIB = 36.0  # >= 36 GiB (40-48+ GiB GPUs): K=4 sweet spot (2.40x, 13.9 GiB VRAM)
AUTO_VRAM_TIER_2_GIB = 20.0  # >= 20 GiB (24 GiB GPUs): K=2 safe tier
MIN_ENV_SPACING_M = 12.0  # 6 m room width + 6 m clearance guarantees zero inter-room bleed
BATCH_ENV_SPACING_M = 24.0  # > 20 m /World/Floor cuboid & exact multiple of 1.0/1.2/1.5 m UV tiles
TEMPORAL_WIN_PER_ENV = 40  # <= 40 frames/env -> <= 1.4 GiB host buffer at K=4 (env_0 streams live)
EGO_KEYS = ("collect_ego_left", "collect_ego_right")
BATCH_MARK = "[BATCH_RENDER]"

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
    raw = os.environ.get("V05_BATCH_ENVS", "auto").strip().lower()
    if not raw or raw == "auto":
        return auto_batch_envs()
    n = int(raw)
    if n < 1:
        raise ValueError(f"V05_BATCH_ENVS={n} must be >= 1")
    return n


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
        raise ValueError(f"{BATCH_MARK} env spacing {min_d:.2f} m < required {min_spacing:.2f} m (inter-room bleed)")
    return min_d


def env_origins_np(env_origins):
    """Convert torch/list env_origins to float64 numpy array [K, 3]."""
    import numpy as np

    arr = env_origins.detach().cpu().numpy() if hasattr(env_origins, "detach") else env_origins
    return np.asarray(arr, dtype=np.float64).reshape(-1, 3)


def _bind_existing_mat(stage, prim_path: str, mat_path: str) -> bool:
    from pxr import UsdShade

    prim = stage.GetPrimAtPath(prim_path)
    mat_p = stage.GetPrimAtPath(mat_path)
    if not prim.IsValid() or not mat_p.IsValid():
        return False
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        UsdShade.Material(mat_p), bindingStrength=UsdShade.Tokens.strongerThanDescendants
    )
    return True


def _clone_baseboards(stage, lroot: str, ox: float, oy: float, oz: float, room: dict) -> None:
    from pxr import Gf, UsdGeom

    from dexengine.record.looks import usd_bind as UB

    x0, x1 = ox + room["x0"], ox + room["x1"]
    y0, y1 = oy + room["y0"], oy + room["y1"]
    bh, bt = 0.10, 0.015
    UsdGeom.Xform.Define(stage, f"{lroot}/baseboard")
    boards = {
        "nx": ((x0 + bt / 2, (y0 + y1) / 2), (bt, y1 - y0)),
        "px": ((x1 - bt / 2, (y0 + y1) / 2), (bt, y1 - y0)),
        "ny": (((x0 + x1) / 2, y0 + bt / 2), (x1 - x0, bt)),
        "py": (((x0 + x1) / 2, y1 - bt / 2), (x1 - x0, bt)),
    }
    for nm, ((cx, cy), (sx, sy)) in boards.items():
        c = UsdGeom.Cube.Define(stage, f"{lroot}/baseboard/{nm}")
        c.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, oz + bh / 2))
        xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, bh))
    _bind_existing_mat(stage, f"{lroot}/baseboard", f"{UB.MATERIALS}/look_baseboard")


def clone_room_prims(stage, env_origins, *, lite: bool = False) -> list[str]:
    """Author isolated Look-D rooms, ceiling RectLights, materials, baseboards, and props for env i >= 1."""
    from pxr import Gf, UsdGeom, UsdLux

    from dexengine.record.looks import usd_bind as UB

    pts = env_origins_np(env_origins)
    validate_env_spacing(pts)
    created: list[str] = []
    h = LOOK.ROOM["h"]
    room0 = {
        "x0": LOOK.ROOM["cx"] - LOOK.ROOM["half"],
        "x1": LOOK.ROOM["cx"] + LOOK.ROOM["half"],
        "y0": LOOK.ROOM["cy"] - LOOK.ROOM["half"],
        "y1": LOOK.ROOM["cy"] + LOOK.ROOM["half"],
        "h": h,
    }
    for i, _orig in enumerate(pts):
        if i == 0:
            continue
        # /World/envs/env_{i} already carries xformOp:translate = env_origins[i], so all children under
        # /World/envs/env_{i}/... MUST be authored in local (0, 0, 0) coordinates to avoid double-translation!
        rroot = f"/World/envs/env_{i}/AugRoom"
        UsdGeom.Xform.Define(stage, rroot)
        for nm, qpts in LOOK.room_walls().items():
            wpath = f"{rroot}/{nm}"
            UB.uv_quad(stage, wpath, [(x, y, z) for x, y, z in qpts], tile=LOOK.WALL_TILE_M)
            if not lite:
                _bind_existing_mat(stage, wpath, f"{UB.MATERIALS}/look_{nm}")
        if not lite and stage.GetPrimAtPath("/World/Floor").IsValid():
            fpath = f"{rroot}/floor"
            if mirror_prim_subtree(stage, "/World/Floor", fpath, (0.0, 0.0, 0.0)):
                _bind_existing_mat(stage, fpath, f"{UB.MATERIALS}/look_floor")
        created.append(rroot)
        if lite:
            continue
        lroot = f"/World/envs/env_{i}/CollectLook"
        UsdGeom.Xform.Define(stage, lroot)
        x0, x1 = room0["x0"], room0["x1"]
        y0, y1 = room0["y0"], room0["y1"]
        UB.uv_quad(
            stage,
            f"{lroot}/ceiling",
            [(x0, y0, h), (x0, y1, h), (x1, y1, h), (x1, y0, h)],
            tile=1.2,
        )
        _bind_existing_mat(stage, f"{lroot}/ceiling", f"{UB.MATERIALS}/look_ceiling")
        for pi, (px, py) in enumerate(LOOK.PANEL_XY):
            lt = UsdLux.RectLight.Define(stage, f"{lroot}/panel_{pi}")
            lt.CreateWidthAttr(LOOK.PANEL_SIZE[0])
            lt.CreateHeightAttr(LOOK.PANEL_SIZE[1])
            lt.CreateIntensityAttr(LOOK.PANEL_W / math.pi)
            lt.CreateNormalizeAttr(True)
            lt.CreateEnableColorTemperatureAttr(True)
            lt.CreateColorTemperatureAttr(LOOK.PANEL_K)
            UsdGeom.Xformable(lt).AddTranslateOp().Set(Gf.Vec3d(px, py, h - 0.005))
        _clone_baseboards(stage, lroot, 0.0, 0.0, 0.0, room0)
        _clone_look_props(stage, lroot, 0.0, 0.0, 0.0)
        created.append(lroot)
    return created


def _clone_look_props(stage, lroot: str, ox: float, oy: float, oz: float) -> None:
    """Copy /World/CollectLook/props verbatim into env_{i}/CollectLook/props (env_{i} parent applies env_origins[i])."""
    src_props = f"{LOOK.LOOK_ROOT}/props"
    if not stage.GetPrimAtPath(src_props).IsValid():
        return
    mirror_prim_subtree(stage, src_props, f"{lroot}/props", (ox, oy, oz))


def batched_env_count(stage) -> int:
    """Number of parallel envs with cloned AugRoom prims on this stage (1 when single-env)."""
    k = 1
    while stage.GetPrimAtPath(f"/World/envs/env_{k}/AugRoom").IsValid():
        k += 1
    return k


def mirror_augvis_room(stage, tag: str, spec: dict, gains: list[float], open_room: bool) -> int:
    """Mirror wall materials, panel lights, and room-open shadow primvars onto cloned env_1..K-1 rooms."""
    from pxr import Sdf, UsdGeom, UsdLux

    k = batched_env_count(stage)
    if k <= 1:
        return 0
    jit = spec.get("jitter") or [1.0] * len(LOOK.PANEL_XY)
    base = LOOK.PANEL_W / math.pi * float(spec["light_scale"])
    lk = float(spec["light_k"])
    for i in range(1, k):
        for nm in LOOK.WALLS:
            wpath = f"/World/envs/env_{i}/AugRoom/{nm}"
            _bind_existing_mat(stage, wpath, f"/World/AugMaterials/augvis_{tag}_{nm}")
            prim = stage.GetPrimAtPath(wpath)
            if prim.IsValid():
                UsdGeom.PrimvarsAPI(prim).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(open_room)
        _bind_existing_mat(stage, f"/World/envs/env_{i}/AugRoom/floor", f"/World/AugMaterials/augvis_{tag}_floor")
        cprim = stage.GetPrimAtPath(f"/World/envs/env_{i}/CollectLook/ceiling")
        if cprim.IsValid():
            UsdGeom.PrimvarsAPI(cprim).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(open_room)
        for pi in range(len(LOOK.PANEL_XY)):
            lt = UsdLux.RectLight(stage.GetPrimAtPath(f"/World/envs/env_{i}/CollectLook/panel_{pi}"))
            if lt:
                lt.GetIntensityAttr().Set(base * gains[pi] * float(jit[pi]))
                lt.GetColorTemperatureAttr().Set(lk)
    return k - 1


def mirror_prim_subtree(stage, src_root: str, dst_root: str, offset: tuple[float, float, float]) -> bool:
    """Copy a visual-only USD subtree from src_root to dst_root and apply world translation offset."""
    from pxr import Gf, Sdf, UsdGeom

    if stage.GetPrimAtPath(dst_root).IsValid():
        stage.RemovePrim(dst_root)
    src_p = stage.GetPrimAtPath(src_root)
    if not src_p.IsValid():
        return False
    layer = stage.GetRootLayer()
    parent_path = str(Sdf.Path(dst_root).GetParentPath())
    if not stage.GetPrimAtPath(parent_path).IsValid():
        UsdGeom.Xform.Define(stage, parent_path)
    if not Sdf.CopySpec(layer, Sdf.Path(src_root), layer, Sdf.Path(dst_root)):
        return False
    dst_p = stage.GetPrimAtPath(dst_root)
    xf = UsdGeom.Xformable(dst_p)
    ox, oy, oz = offset
    ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
    if "xformOp:translate:batchOffset" in ops:
        ops["xformOp:translate:batchOffset"].Set(Gf.Vec3d(ox, oy, oz))
    else:
        existing = list(xf.GetOrderedXformOps())
        op = xf.AddTranslateOp(opSuffix="batchOffset")
        op.Set(Gf.Vec3d(ox, oy, oz))
        xf.SetXformOpOrder([op, *existing])
    return True


def mirror_distractors(stage) -> int:
    """Clone /World/AugVis/distractors onto /World/envs/env_{i}/AugVis/distractors (env_{i} parent handles offset)."""
    k = batched_env_count(stage)
    if k <= 1:
        return 0
    n = 0
    for i in range(1, k):
        dst = f"/World/envs/env_{i}/AugVis/distractors"
        if mirror_prim_subtree(stage, "/World/AugVis/distractors", dst, (0.0, 0.0, 0.0)):
            n += 1
    return n


def expand_env_roots(stage, roots: list[str]) -> list[str]:
    """Expand /World/envs/env_0/... object roots to include cloned env_1..K-1 prims when batched."""
    k = batched_env_count(stage)
    if k <= 1:
        return list(roots)
    out = list(roots)
    for r in roots:
        if "/World/envs/env_0/" not in r:
            continue
        for i in range(1, k):
            cand = r.replace("/World/envs/env_0/", f"/World/envs/env_{i}/", 1)
            if stage.GetPrimAtPath(cand).IsValid():
                out.append(cand)
    return out


def mirror_torso_and_desk(raw_env, binds, body: dict) -> None:
    """Mirror env_0 torso visual adjustment (collect_body) and desk_stretch onto env_1..K-1."""
    import omni.usd
    from pxr import UsdGeom

    from dexengine.record.render import desk_stretch as DS

    k = int(getattr(raw_env, "num_envs", 1))
    if k <= 1:
        return
    stage = omni.usd.get_context().get_stage()
    vis_meta = (body or {}).get("visual") or {}
    vis0 = vis_meta.get("visuals")
    if vis0 and "/World/envs/env_0/" in vis0:
        src_holder = str(stage.GetPrimAtPath(vis0).GetParent().GetPath().AppendChild("collect_body"))
        for i in range(1, k):
            vi = vis0.replace("/World/envs/env_0/", f"/World/envs/env_{i}/", 1)
            vp = stage.GetPrimAtPath(vi)
            if vp.IsValid():
                dst_holder = str(vp.GetParent().GetPath().AppendChild("collect_body"))
                mirror_prim_subtree(stage, src_holder, dst_holder, (0.0, 0.0, 0.0))
                UsdGeom.Imageable(vp).MakeInvisible()
    ds_plan = (body or {}).get("desk_stretch")
    if ds_plan and "desk" not in ds_plan:
        d0 = raw_env.cfg.scene.desk.prim_path
        for i in range(1, k):
            dp = d0.replace("{ENV_REGEX_NS}", f"/World/envs/env_{i}").replace("env_.*", f"env_{i}")
            root = stage.GetPrimAtPath(dp)
            if root.IsValid():
                DS.stretch_prim(root, ds_plan)


def mirror_traj_overlays(raw_env, supports: dict, extras: dict) -> None:
    """Mirror supports, extras, and place markers from env_0 onto env_1..K-1 shifted by env_origins."""
    import omni.usd
    from pxr import UsdGeom, UsdShade

    from dexengine.record.render import markers_shapes as PMS
    from dexengine.record.scene import extras as EXV
    from dexengine.record.scene import supports as SUP

    k = int(getattr(raw_env, "num_envs", 1))
    if k <= 1:
        return
    stage = omni.usd.get_context().get_stage()
    for i in range(1, k):
        # /World/envs/env_{i} parent xform already applies env_origins[i]; copy at local (0, 0, 0)
        if stage.GetPrimAtPath(SUP.ROOT).IsValid():
            mirror_prim_subtree(stage, SUP.ROOT, f"/World/envs/env_{i}/CollectLook/supports", (0.0, 0.0, 0.0))
        if stage.GetPrimAtPath(EXV.ROOT).IsValid():
            mirror_prim_subtree(stage, EXV.ROOT, f"/World/envs/env_{i}/CollectLook/extras", (0.0, 0.0, 0.0))
        if stage.GetPrimAtPath(PMS.ROOT).IsValid():
            mirror_prim_subtree(stage, PMS.ROOT, f"/World/envs/env_{i}/CollectLook/place_markers", (0.0, 0.0, 0.0))
        for d in supports.get("discs", []):
            p0_str = raw_env.scene[d["slot"]].cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
            p0 = stage.GetPrimAtPath(p0_str.replace("env_.*", "env_0"))
            pi = stage.GetPrimAtPath(p0_str.replace("env_0", f"env_{i}").replace("env_.*", f"env_{i}"))
            if p0.IsValid() and pi.IsValid():
                UsdGeom.Imageable(pi).MakeVisible()
                mat = UsdShade.MaterialBindingAPI(p0).ComputeBoundMaterial()[0]
                if mat:
                    UsdShade.MaterialBindingAPI.Apply(pi).Bind(
                        mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
                    )


def clear_batched_overlays(raw_env, supports: dict) -> list[str]:
    """Remove per-trajectory mirrored overlays from env_1..K-1 so the scene prim oracle stays exact."""
    import omni.usd
    from pxr import UsdGeom, UsdShade

    k = int(getattr(raw_env, "num_envs", 1))
    if k <= 1:
        return []
    stage, gone = omni.usd.get_context().get_stage(), []
    for i in range(1, k):
        for p in (
            f"/World/envs/env_{i}/CollectLook/supports",
            f"/World/envs/env_{i}/CollectLook/extras",
            f"/World/envs/env_{i}/CollectLook/place_markers",
        ):
            if stage.GetPrimAtPath(p).IsValid():
                stage.RemovePrim(p)
                gone.append(p)
        for d in supports.get("discs", []):
            p0_str = raw_env.scene[d["slot"]].cfg.prim_path.replace("{ENV_REGEX_NS}", f"/World/envs/env_{i}")
            pi = stage.GetPrimAtPath(p0_str.replace("env_.*", f"env_{i}"))
            if pi.IsValid():
                UsdGeom.Imageable(pi).MakeInvisible()
                UsdShade.MaterialBindingAPI(pi).UnbindAllBindings()
    return gone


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
    rig.cams["collect_exo_front"].set_world_poses(pos_all, quat_all, convention="opengl", env_ids=eids_all)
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
            rig.cams[key].set_world_poses(pos_all, q_all, convention="ros", env_ids=eids_all)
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
            fr = self.cams[cam_k].data.output["rgb"][:k_use].detach()
            if fr.dtype != torch.uint8:
                fr = (fr * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
            gpu_bufs[out_k] = self._crop_batch(fr[..., :3], cam_k in EGO_KEYS).contiguous()
        dep = self.cams["collect_ego_left"].data.output["distance_to_image_plane"][:k_use].detach()
        if dep.ndim == 4 and dep.shape[-1] == 1:
            dep = dep.squeeze(-1)
        gpu_bufs["depth_m"] = self._crop_batch(dep, True).contiguous()

        state_c = None
        br = self.base_rig
        if with_meta and br is not None and br.virtual is None:
            br.robot.update(1e-6)
            li_ego = br.rel["collect_ego_left"][0]
            hq = br.robot.data.joint_pos[:k_use, br.head_ids].detach()
            ep = br.robot.data.body_pos_w[:k_use, li_ego].detach()
            eq = br.robot.data.body_quat_w[:k_use, li_ego].detach()
            state_c = torch.cat((hq, ep, eq), dim=-1).contiguous().to("cpu", non_blocking=True)

        cpu_bufs = {name: t.to("cpu", non_blocking=True) for name, t in gpu_bufs.items()}
        if str(self.dev).startswith("cuda"):
            torch.cuda.synchronize(self.dev)
        np_bufs = {name: t.numpy() for name, t in cpu_bufs.items()}
        caps = [{name: arr[e] for name, arr in np_bufs.items()} for e in range(k_use)]
        if not with_meta or br is None:
            return caps, [], []
        if br.virtual is not None:
            h_one = br.virtual.readback()
            eye_one = br.pose("collect_ego_left")[:2]
            return caps, [list(h_one) for _ in range(k_use)], [eye_one for _ in range(k_use)]
        origins = env_origins_np(self.scene.env_origins)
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


def capture_frames_batched(
    steps, clk, write_batch, rig, raw_env, heads, tm, tap, W, tally, per, cal, hv, hv_sides, first_cap
):
    """Sub-windowed temporal K-chunk frame loop: renders K frames per sim.render() in exact sequential output order."""
    import torch

    from dexengine.record.render import writer as CW
    from dexengine.record.render.episode import FRAME_RENDERS, first_warmup_renders

    k_envs = int(getattr(raw_env, "num_envs", 1))
    eids_all = torch.arange(k_envs, device=raw_env.device, dtype=torch.long)
    origins = env_origins_np(raw_env.scene.env_origins)
    brig = BatchedRig(raw_env, k_envs, active_cams=list(rig.active), base_rig=rig)
    first_w = first_warmup_renders()
    wins = temporal_windows(len(steps), k_envs)
    logged_0 = False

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

    for wi, chunks in enumerate(wins):
        ak = len(chunks)
        max_len = max(len(c) for c in chunks)
        bufs: list[list[tuple]] = [[] for _ in range(ak)]
        for i in range(max_len):
            cur_steps = [
                steps[chunks[e][i]] if (e < ak and i < len(chunks[e])) else steps[chunks[0][min(i, len(chunks[0]) - 1)]]
                for e in range(k_envs)
            ]
            c = clk()
            write_batch(cur_steps, eids_all)
            set_heads_all(rig, rig.pinned, eids_all, origins)
            caps, hs, eyes = brig.capture_batch_full(first_w if (wi == 0 and i == 0) else FRAME_RENDERS, active_k=ak)
            dt = clk() - c
            if wi == 0 and i == 0:
                first_cap = dt
            tm["capture"] += dt
            for e in range(ak):
                if i >= len(chunks[e]):
                    continue
                fidx = chunks[e][i]
                if fidx == 0 and not logged_0:
                    print(f"{CW.FRAME_HEAD}0/{len(steps)} (step {steps[0]}) [K={k_envs}]", flush=True)
                    logged_0 = True
                if tap(fidx, caps[e]):
                    print(
                        f"{CW.FRAME_HEAD}early abort at {fidx}/{len(steps)} (brightness gate listed for re-render)",
                        flush=True,
                    )
                    return first_cap, True
                if e == 0:
                    _emit(fidx, steps[fidx], caps[0], hs[0], eyes[0])
                else:
                    bufs[e].append((fidx, steps[fidx], caps[e], hs[e], eyes[e]))
        for e in range(1, ak):
            for fidx, st, cap, hd, eye in bufs[e]:
                _emit(fidx, st, cap, hd, eye)
            bufs[e].clear()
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
