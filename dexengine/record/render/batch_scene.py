"""Build the USD scene shared by the tiled cameras.

Each environment has an isolated room. The origin offsets apply to walls, lights, props and
trajectory overlays. USD imports stay inside the functions that need a running Kit app.
"""

from __future__ import annotations

import math

from dexengine.record.looks import look_d as LOOK

BATCH_MARK = "[BATCH_RENDER]"
MIN_ENV_SPACING_M = 12.0  # 6 m room width + 6 m clearance guarantees zero inter-room bleed
BATCH_ENV_SPACING_M = 24.0  # > 20 m /World/Floor cuboid & exact multiple of 1.0/1.2/1.5 m UV tiles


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
    dst_path = Sdf.Path(dst_root)
    parent_path = dst_path.GetParentPath()
    if not stage.GetPrimAtPath(parent_path).IsValid():
        UsdGeom.Xform.Define(stage, parent_path)
    # The robot parent may exist only through a reference or an inherited clone. CopySpec
    # edits this layer directly, so author missing overs without changing the composed type.
    if not parent_path.IsAbsoluteRootPath() and not layer.GetPrimAtPath(parent_path):
        Sdf.CreatePrimInLayer(layer, parent_path)
    if not Sdf.CopySpec(layer, Sdf.Path(src_root), layer, dst_path):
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
                if not mirror_prim_subtree(stage, src_holder, dst_holder, (0.0, 0.0, 0.0)):
                    raise RuntimeError(f"{BATCH_MARK} missing torso copy {src_holder} → {dst_holder}")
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
