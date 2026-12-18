"""USD visual-only primitives, OmniPBR material registry, and modular architectural builders for v0.7 rooms.

Strict invariants:
  - `[PRE_APP]` safe: `pxr` and `numpy` are imported lazily inside functions (never at module top level).
  - ZERO physics APIs authored; referenced 3D models & plant props are stripped via `strip_physics_tree`.
  - All materials are scoped under `/World/AugMaterials/augvis_room_<id>` (covered by `clip_session.LOOK_OWNED`).
  - Graceful fallback when Look-D mirror `SM_Plant01.usd` is unavailable.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOM_MATS_PREFIX = "/World/AugMaterials/augvis_room_"

# Exact model bottom-Z offsets measured via USD BBoxCache (all models up=Z, mpu=1.0)
MODEL_MIN_Z: dict[str, float] = {
    "jug_01": 0.000,
    "planter_pot_clay": 0.000,
    "potted_plant_04": 0.000,
    "retro_multimeter": 0.000,
    "multi_cleaner_bottle": 0.000,
    "wooden_cutting_board": 0.000,
    "stationery_supplies": -0.074,
    "vintage_stapler": -0.013,
    "Camera_01": 0.000,
    "wooden_bowl_01": 0.001,
}


@dataclass
class BuildCtx:
    """Per-scene stage build context passed to all 40 room builders."""

    stage: Any
    ml: MatLib
    room: dict[str, float]
    arch_root: str
    lights_root: str
    sun_path: str
    lighting: Any = None

    def p(self, name: str) -> str:
        return f"{self.arch_root}/{name}"

    def lp(self, name: str) -> str:
        return f"{self.lights_root}/{name}"


def tex_set(augvis_root: Path, folder: str) -> dict[str, str]:
    """Locate `(albedo, rough, normal)` texture maps inside `<augvis_root>/textures/<folder>`."""
    d = Path(augvis_root) / "textures" / folder
    files = sorted(os.listdir(d))
    alb = next(f for f in files if any(k in f.lower() for k in ("color", "diff", "albedo")))
    rgh = next(f for f in files if "rough" in f.lower())
    nrm = next(f for f in files if "nor" in f.lower())
    return {"albedo": str(d / alb), "rough": str(d / rgh), "normal": str(d / nrm)}


def model_diff_tex(augvis_root: Path, model_name: str) -> str:
    """Locate the diffuse JPG/PNG texture inside `<augvis_root>/models/<model_name>/textures`."""
    td = Path(augvis_root) / "models" / model_name / "textures"
    files = sorted(os.listdir(td))
    alb = next(f for f in files if "diff" in f.lower() and f.lower().endswith((".jpg", ".jpeg", ".png")))
    return str(td / alb)


class MatLib:
    """Per-room OmniPBR material registry scoped cleanly under `/World/AugMaterials/augvis_room_<scene_id>`."""

    def __init__(self, stage, scene_id: str, *, augvis_root: Path, proc_tex: dict[str, str]):
        from pxr import UsdGeom

        self.stage = stage
        self.scene_id = scene_id
        self.augvis_root = Path(augvis_root)
        self.proc = proc_tex
        self.root = f"{ROOM_MATS_PREFIX}{scene_id}"
        UsdGeom.Scope.Define(stage, "/World/AugMaterials")
        UsdGeom.Xform.Define(stage, self.root)
        self._cache: dict[str, Any] = {}

    def _connect_mdl(self, mat, sh):
        from pxr import Sdf

        out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
        for o in (mat.CreateSurfaceOutput("mdl"), mat.CreateDisplacementOutput("mdl"), mat.CreateVolumeOutput("mdl")):
            o.ConnectToSource(out)
        return mat

    def world(
        self,
        name: str,
        *,
        folder: str | None = None,
        tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
        diffuse: tuple[float, float, float] = (0.85, 0.85, 0.85),
        metallic: float = 0.0,
        roughness: float = 0.5,
        rough_influence: float = 0.65,
        specular: float = 0.45,
        tile_m: float = 1.2,
        bump: float = 0.35,
    ):
        if name in self._cache:
            return self._cache[name]
        from pxr import Gf, Sdf, UsdShade

        mpath = Sdf.Path(f"{self.root}/{name}")
        mat = UsdShade.Material.Define(self.stage, mpath)
        sh = UsdShade.Shader.Define(self.stage, mpath.AppendChild("Shader"))
        sh.SetSourceAsset("OmniPBR.mdl", "mdl")
        sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
        sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
        sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
        sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(specular))
        sh.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(True)
        sc = 1.0 / max(tile_m, 0.05)
        sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(sc, sc))
        if folder:
            ts = tex_set(self.augvis_root, folder)
            a = sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
            a.Set(Sdf.AssetPath(ts["albedo"]))
            a.GetAttr().SetMetadata("colorSpace", "sRGB")
            r = sh.CreateInput("reflectionroughness_texture", Sdf.ValueTypeNames.Asset)
            r.Set(Sdf.AssetPath(ts["rough"]))
            r.GetAttr().SetMetadata("colorSpace", "raw")
            sh.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(
                float(rough_influence)
            )
            n = sh.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset)
            n.Set(Sdf.AssetPath(ts["normal"]))
            n.GetAttr().SetMetadata("colorSpace", "raw")
            sh.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(float(bump))
        else:
            sh.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
        self._cache[name] = self._connect_mdl(mat, sh)
        return self._cache[name]

    def uv_image(
        self,
        name: str,
        image_path: str,
        *,
        tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
        roughness: float = 0.55,
        metallic: float = 0.0,
        specular: float = 0.42,
        tile_uv: tuple[float, float] = (1.0, 1.0),
        project_world: bool = False,
        emissive_intensity: float = 0.0,
    ):
        """Bind a single image texture (procedural PNG or PolyHaven model diff JPG) cleanly via OmniPBR."""
        if name in self._cache:
            return self._cache[name]
        from pxr import Gf, Sdf, UsdShade

        mpath = Sdf.Path(f"{self.root}/{name}")
        mat = UsdShade.Material.Define(self.stage, mpath)
        sh = UsdShade.Shader.Define(self.stage, mpath.AppendChild("Shader"))
        sh.SetSourceAsset("OmniPBR.mdl", "mdl")
        sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
        sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
        sh.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
        sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(specular))
        sh.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(bool(project_world))
        sh.CreateInput("world_or_object", Sdf.ValueTypeNames.Bool).Set(bool(project_world))
        sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(float(tile_uv[0]), float(tile_uv[1])))
        a = sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
        a.Set(Sdf.AssetPath(image_path))
        a.GetAttr().SetMetadata("colorSpace", "sRGB")
        if emissive_intensity > 0.0:
            sh.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
            em = sh.CreateInput("emissive_mask_texture", Sdf.ValueTypeNames.Asset)
            em.Set(Sdf.AssetPath(image_path))
            em.GetAttr().SetMetadata("colorSpace", "sRGB")
            sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
            sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(float(emissive_intensity))
        self._cache[name] = self._connect_mdl(mat, sh)
        return self._cache[name]

    def solid(
        self,
        name: str,
        rgb: tuple[float, float, float],
        *,
        metallic: float = 0.0,
        roughness: float = 0.48,
        specular: float = 0.45,
        emissive: float = 0.0,
    ):
        if name in self._cache:
            return self._cache[name]
        from pxr import Gf, Sdf, UsdShade

        mpath = Sdf.Path(f"{self.root}/{name}")
        mat = UsdShade.Material.Define(self.stage, mpath)
        sh = UsdShade.Shader.Define(self.stage, mpath.AppendChild("Shader"))
        sh.SetSourceAsset("OmniPBR.mdl", "mdl")
        sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
        sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
        sh.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
        sh.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(specular))
        if emissive > 0.0:
            sh.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
            sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(float(emissive))
        self._cache[name] = self._connect_mdl(mat, sh)
        return self._cache[name]

    def model_mat(self, model_name: str, roughness: float = 0.45, metallic: float = 0.0):
        return self.uv_image(
            f"mod_{model_name}",
            model_diff_tex(self.augvis_root, model_name),
            roughness=roughness,
            metallic=metallic,
            project_world=False,
        )


def bind_mat(stage, prim_path: str, mat) -> None:
    from pxr import UsdShade

    prim = stage.GetPrimAtPath(prim_path)
    if prim and prim.IsValid():
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)


def set_vis(stage, path: str, visible: bool) -> None:
    from pxr import UsdGeom

    p = stage.GetPrimAtPath(path)
    if p and p.IsValid():
        im = UsdGeom.Imageable(p)
        if visible:
            im.MakeVisible()
        else:
            im.MakeInvisible()


def strip_physics_tree(root_prim) -> tuple[int, int]:
    from pxr import Usd

    if not root_prim or not root_prim.IsValid():
        return 0, 0
    removed = 0
    for sub in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        for sch in list(sub.GetPrimTypeInfo().GetAppliedAPISchemas()):
            if sch.startswith(("Physics", "Physx")):
                sub.RemoveAppliedSchema(sch)
                removed += 1
    left = sum(
        1
        for sub in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
        for sch in sub.GetPrimTypeInfo().GetAppliedAPISchemas()
        if sch.startswith(("Physics", "Physx"))
    )
    return removed, left


def add_box(stage, path: str, center, size, mat=None, rot_xyz=None):
    from pxr import Gf, UsdGeom

    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(c)
    xf.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    if rot_xyz is not None:
        xf.AddRotateXYZOp().Set(Gf.Vec3f(float(rot_xyz[0]), float(rot_xyz[1]), float(rot_xyz[2])))
    xf.AddScaleOp().Set(Gf.Vec3f(float(size[0]), float(size[1]), float(size[2])))
    if mat is not None:
        bind_mat(stage, path, mat)
    return c


def add_cyl(stage, path: str, center, radius: float, height: float, mat=None, axis: str = "Z", rot_xyz=None):
    from pxr import Gf, UsdGeom

    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(float(radius))
    c.CreateHeightAttr(float(height))
    c.CreateAxisAttr(axis)
    xf = UsdGeom.Xformable(c)
    xf.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    if rot_xyz is not None:
        xf.AddRotateXYZOp().Set(Gf.Vec3f(float(rot_xyz[0]), float(rot_xyz[1]), float(rot_xyz[2])))
    if mat is not None:
        bind_mat(stage, path, mat)
    return c


def _cyl_ring_pt(axis: str, h_signed: float, ca: float, sa: float):
    from pxr import Gf

    if axis == "X":
        return Gf.Vec3f(h_signed, ca, sa)
    if axis == "Y":
        return Gf.Vec3f(ca, h_signed, sa)
    return Gf.Vec3f(ca, sa, h_signed)


def add_smooth_cyl(stage, path: str, center, radius: float, height: float, mat=None, axis: str = "Z", segs: int = 36):
    """High-resolution smooth cylinder mesh (36 sides) for washer doors, hampers & round fixtures."""
    from pxr import Gf, UsdGeom

    r, h2 = float(radius), float(height) * 0.5
    pts, fvc, fvi = [], [], []
    for h_s in (-h2, h2):
        for k in range(segs):
            a = 2.0 * math.pi * k / segs
            pts.append(_cyl_ring_pt(axis, h_s, r * math.cos(a), r * math.sin(a)))
    c_bot, c_top = len(pts), len(pts) + 1
    pts.append(_cyl_ring_pt(axis, -h2, 0.0, 0.0))
    pts.append(_cyl_ring_pt(axis, h2, 0.0, 0.0))
    for k in range(segs):
        kn = (k + 1) % segs
        fvc.extend([4, 3, 3])
        fvi.extend([k, kn, segs + kn, segs + k, c_bot, kn, k, c_top, segs + k, segs + kn])
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr(fvc)
    m.CreateFaceVertexIndicesAttr(fvi)
    m.CreateDoubleSidedAttr(True)
    UsdGeom.Xformable(m).AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    if mat is not None:
        bind_mat(stage, path, mat)
    return m


def add_sphere(stage, path: str, center, radius: float, mat=None, scale=None):
    from pxr import Gf, UsdGeom

    s = UsdGeom.Sphere.Define(stage, path)
    s.CreateRadiusAttr(float(radius))
    xf = UsdGeom.Xformable(s)
    xf.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))
    if mat is not None:
        bind_mat(stage, path, mat)
    return s


def add_uv_quad(stage, path: str, pts, mat=None, u_max: float = 1.0, v_max: float = 1.0):
    """Single-sided UV quad with exact [0,u_max] x [0,v_max] UVs."""
    from pxr import Gf, Sdf, UsdGeom

    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateDoubleSidedAttr(True)
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(u_max, 0.0), Gf.Vec2f(u_max, v_max), Gf.Vec2f(0.0, v_max)])
    if mat is not None:
        bind_mat(stage, path, mat)
    return m


def add_rect_light(stage, path: str, pos, size, watts: float, kelvin: float, rot_xyz=(0.0, 0.0, 0.0)):
    from pxr import Gf, UsdGeom, UsdLux

    lt = UsdLux.RectLight.Define(stage, path)
    lt.CreateWidthAttr(float(size[0]))
    lt.CreateHeightAttr(float(size[1]))
    lt.CreateIntensityAttr(float(watts) / math.pi)
    lt.CreateNormalizeAttr(True)
    lt.CreateEnableColorTemperatureAttr(True)
    lt.CreateColorTemperatureAttr(float(kelvin))
    xf = UsdGeom.Xformable(lt)
    xf.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    if rot_xyz != (0.0, 0.0, 0.0):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(float(rot_xyz[0]), float(rot_xyz[1]), float(rot_xyz[2])))
    return lt


def add_distant_sun(stage, path: str, intensity: float, kelvin: float, rot_xyz=(-42.0, 28.0, 0.0), angle: float = 2.0):
    from pxr import Gf, UsdGeom, UsdLux

    lt = UsdLux.DistantLight.Define(stage, path)
    lt.CreateIntensityAttr(float(intensity))
    lt.CreateAngleAttr(float(angle))
    lt.CreateEnableColorTemperatureAttr(True)
    lt.CreateColorTemperatureAttr(float(kelvin))
    UsdGeom.Xformable(lt).AddRotateXYZOp().Set(Gf.Vec3f(float(rot_xyz[0]), float(rot_xyz[1]), float(rot_xyz[2])))
    return lt


def add_model_prop(stage, ml: MatLib, path: str, model_name: str, pos, yaw: float = 0.0, scale: float = 1.0, mat=None):
    """Place a verified local `augvis_v2` 3D model flushed cleanly onto `pos[2]`, stripped of physics APIs."""
    from pxr import Gf, UsdGeom

    src = ml.augvis_root / "models" / model_name / f"{model_name}_1k.usdc"
    if not src.is_file():
        m_fb = mat if mat is not None else ml.solid(f"fb_{model_name}", (0.76, 0.72, 0.66), roughness=0.45)
        return add_cyl(stage, path, (pos[0], pos[1], pos[2] + 0.09 * scale), 0.06 * scale, 0.18 * scale, m_fb)
    min_z = MODEL_MIN_Z.get(model_name, 0.0)
    xf = UsdGeom.Xform.Define(stage, path)
    prim = xf.GetPrim()
    from dexengine.record.looks.augvis.model_paths import deactivate_replaced_materialx, model_path

    prim.GetReferences().AddReference(model_path(src))
    xf.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2]) - min_z * float(scale)))
    if yaw != 0.0:
        xf.AddRotateZOp().Set(float(yaw))
    if scale != 1.0:
        xf.AddScaleOp().Set(Gf.Vec3f(float(scale), float(scale), float(scale)))
    strip_physics_tree(prim)
    bind_mat(stage, path, mat if mat is not None else ml.model_mat(model_name))
    deactivate_replaced_materialx(prim)
    return prim


def _resolve_plant_mirror() -> str | None:
    try:
        from dexengine.record.looks import look_assets as LA

        src = LA.local("Assets/Isaac/4.5/Isaac/Environments/Office/Props/SM_Plant01.usd")
        return src if Path(src).is_file() else None
    except (FileNotFoundError, OSError, SystemExit, ValueError, RuntimeError):
        return None


def _add_procedural_plant(stage, ml: MatLib, path: str, pos, yaw: float, scale: float):
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    if yaw != 0.0:
        xf.AddRotateZOp().Set(float(yaw))
    if scale != 1.0:
        xf.AddScaleOp().Set(Gf.Vec3f(float(scale), float(scale), float(scale)))
    m_pot = ml.solid("plant_pot_fb", (0.74, 0.50, 0.36), roughness=0.62)
    m_fol = ml.uv_image(
        "plant_fol_fb", ml.proc["foliage_hedge"], roughness=0.78, tile_uv=(2.0, 2.0), project_world=True
    )
    add_cyl(stage, f"{path}/pot", (0.0, 0.0, 0.14), 0.13, 0.28, m_pot)
    for idx, (dx, dy, dz, rad) in enumerate(
        ((0.0, 0.0, 0.42, 0.17), (-0.09, 0.07, 0.36, 0.13), (0.09, -0.06, 0.38, 0.14), (0.02, 0.09, 0.48, 0.12))
    ):
        add_sphere(stage, f"{path}/leaf_{idx}", (dx, dy, dz), rad, m_fol, scale=(1.0, 1.0, 1.15))
    return xf.GetPrim()


def add_plant_prop(stage, ml: MatLib, path: str, pos, yaw: float = 0.0, scale: float = 1.0):
    """Place Look-D mirror `SM_Plant01.usd` (0 physics APIs), falling back gracefully if mirror is absent."""
    from pxr import Gf, Usd, UsdGeom

    src = _resolve_plant_mirror()
    if src is not None:
        ref = Usd.Stage.Open(src, Usd.Stage.LoadNone)
        if ref is not None:
            mpu, up = UsdGeom.GetStageMetersPerUnit(ref), UsdGeom.GetStageUpAxis(ref)
            xf = UsdGeom.Xform.Define(stage, path)
            prim = xf.GetPrim()
            prim.GetReferences().AddReference(src)
            t_op = xf.AddTranslateOp()
            xf.AddRotateZOp().Set(float(yaw))
            if up == "Y":
                xf.AddRotateXOp().Set(90.0)
            s = float(mpu * scale)
            xf.AddScaleOp().Set(Gf.Vec3f(s, s, s))
            t_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))
            bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim)
            lo = bb.ComputeAlignedRange().GetMin()
            t_op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2]) - float(lo[2])))
            strip_physics_tree(prim)
            return prim
    potted = ml.augvis_root / "models" / "potted_plant_04" / "potted_plant_04_1k.usdc"
    if potted.is_file():
        return add_model_prop(stage, ml, path, "potted_plant_04", pos, yaw=yaw, scale=scale * 1.45)
    return _add_procedural_plant(stage, ml, path, pos, yaw, scale)


# ---------------------------------------------------------------------------
# Modular Architectural, Factory, Robotics, Home & Outdoor Builders
# ---------------------------------------------------------------------------
def build_rug(stage, pfx: str, cx: float, cy: float, sx: float, sy: float, mat, border_mat=None):
    add_box(stage, f"{pfx}_body", (cx, cy, 0.009), (sx, sy, 0.008), mat)
    if border_mat is not None:
        add_box(stage, f"{pfx}_b0", (cx - sx / 2 + 0.025, cy, 0.010), (0.05, sy, 0.009), border_mat)
        add_box(stage, f"{pfx}_b1", (cx + sx / 2 - 0.025, cy, 0.010), (0.05, sy, 0.009), border_mat)


def build_hazard_tape(stage, ml: MatLib, pfx: str, x: float, y0: float, y1: float, width: float = 0.095):
    m_haz = ml.uv_image("hazard_tape", ml.proc["hazard_stripes"], roughness=0.50, tile_uv=(1.0, 1.0))
    pts = [
        (x - width / 2, y0, 0.012),
        (x + width / 2, y0, 0.012),
        (x + width / 2, y1, 0.012),
        (x - width / 2, y1, 0.012),
    ]
    add_uv_quad(stage, f"{pfx}_strip", pts, m_haz, u_max=0.35, v_max=max(1.0, (y1 - y0) / 0.42))


def _build_conveyor_items(stage, ml: MatLib, pfx: str, cx: float, cy: float, length: float, z0: float, items: str):
    m_tb = ml.solid("tote_blue", (0.16, 0.38, 0.66), roughness=0.38)
    m_tg = ml.solid("tote_grey", (0.52, 0.56, 0.60), roughness=0.42)
    m_tr = ml.solid("tote_red", (0.72, 0.22, 0.18), roughness=0.40)
    m_box = ml.world("kraft_box", folder="Chipboard004", tint=(0.86, 0.74, 0.58), roughness=0.82, tile_m=0.6, bump=0.18)
    m_tape = ml.solid("box_tape", (0.82, 0.72, 0.52), roughness=0.35)
    if items == "battery":
        m_cell = ml.solid("batt_cell", (0.76, 0.80, 0.84), metallic=0.85, roughness=0.22)
        m_tray = ml.solid("clean_tray", (0.20, 0.46, 0.72), roughness=0.34)
        for idx, dy in enumerate((-1.15, -0.38, 0.38, 1.15)):
            if abs(dy) <= length / 2 - 0.22:
                add_box(stage, f"{pfx}_tr_{idx}", (cx, cy + dy, z0 + 0.035), (0.38, 0.50, 0.07), m_tray)
                for c_i in range(4):
                    add_box(
                        stage,
                        f"{pfx}_cl_{idx}_{c_i}",
                        (cx, cy + dy - 0.15 + c_i * 0.10, z0 + 0.105),
                        (0.28, 0.065, 0.09),
                        m_cell,
                    )
        return
    tote_specs = (
        (-1.25, (0.36, 0.46, 0.22), m_tb, 4.0),
        (-0.55, (0.32, 0.38, 0.24), m_box, -6.0),
        (0.18, (0.36, 0.46, 0.22), m_tb, 2.0),
        (0.88, (0.34, 0.40, 0.20), m_tg, -3.0),
        (1.48, (0.36, 0.42, 0.26), m_box, 5.0),
    )
    parcel_specs = (
        (-1.35, (0.34, 0.42, 0.22), m_box, 8.0),
        (-0.72, (0.28, 0.30, 0.18), m_box, -12.0),
        (-0.10, (0.38, 0.46, 0.28), m_box, 3.0),
        (0.58, (0.30, 0.36, 0.20), m_tr, -5.0),
        (1.22, (0.36, 0.44, 0.24), m_box, 10.0),
    )
    specs = parcel_specs if items == "parcels" else tote_specs
    tag = "pr" if items == "parcels" else "it"
    for idx, (dy, sz, mt, yaw) in enumerate(specs):
        if abs(dy) > length / 2 - 0.22:
            continue
        add_box(stage, f"{pfx}_{tag}_{idx}", (cx, cy + dy, z0 + sz[2] / 2), sz, mt, rot_xyz=(0, 0, yaw))
        if items == "parcels" or mt == m_box:
            add_box(
                stage,
                f"{pfx}_{tag}_tp_{idx}",
                (cx, cy + dy, z0 + sz[2] + 0.002),
                (0.055, sz[1] - 0.02, 0.004),
                m_tape,
                rot_xyz=(0, 0, yaw),
            )
        else:
            add_box(
                stage,
                f"{pfx}_{tag}_rim_{idx}",
                (cx, cy + dy, z0 + sz[2] - 0.012),
                (sz[0] + 0.02, sz[1] + 0.02, 0.024),
                mt,
                rot_xyz=(0, 0, yaw),
            )


def build_conveyor_line(
    stage,
    ml: MatLib,
    pfx: str,
    cx: float,
    cy: float,
    length: float = 3.8,
    width: float = 0.56,
    height: float = 0.78,
    *,
    stainless: bool = False,
    items: str = "totes",
):
    """Realistic industrial roller/belt conveyor running along Y at world X=`cx`."""
    m_rail = ml.solid(
        "conv_rail", (0.76, 0.79, 0.82) if stainless else (0.34, 0.38, 0.42), metallic=0.80, roughness=0.30
    )
    m_leg = ml.solid("conv_leg", (0.68, 0.72, 0.75) if stainless else (0.24, 0.27, 0.30), metallic=0.72, roughness=0.38)
    m_belt = ml.solid(
        "conv_belt", (0.24, 0.30, 0.34) if stainless else (0.14, 0.15, 0.16), metallic=0.05, roughness=0.68
    )
    m_roller = ml.solid("conv_roller", (0.82, 0.84, 0.86), metallic=0.88, roughness=0.22)
    m_motor = ml.solid("conv_motor", (0.18, 0.42, 0.66), metallic=0.45, roughness=0.38)
    m_yellow = ml.solid("conv_safety_y", (0.88, 0.68, 0.12), metallic=0.15, roughness=0.42)
    add_box(stage, f"{pfx}_bed", (cx, cy, height - 0.025), (width - 0.06, length, 0.045), m_belt)
    add_box(stage, f"{pfx}_rail_l", (cx - width / 2, cy, height), (0.045, length + 0.06, 0.11), m_rail)
    add_box(stage, f"{pfx}_rail_r", (cx + width / 2, cy, height), (0.045, length + 0.06, 0.11), m_rail)
    add_box(stage, f"{pfx}_guard", (cx - width / 2 - 0.024, cy, height + 0.025), (0.008, length, 0.024), m_yellow)
    n_roll = max(10, int(length / 0.17))
    for i in range(n_roll):
        ry = cy - length / 2 + 0.08 + i * ((length - 0.16) / (n_roll - 1))
        add_cyl(stage, f"{pfx}_rol_{i:02d}", (cx, ry, height + 0.006), 0.022, width - 0.08, m_roller, axis="X")
    for k, ly in enumerate((cy - length * 0.42, cy - length * 0.14, cy + length * 0.14, cy + length * 0.42)):
        add_box(
            stage,
            f"{pfx}_legL_{k}",
            (cx - width / 2 + 0.03, ly, height / 2 - 0.02),
            (0.045, 0.045, height - 0.04),
            m_leg,
        )
        add_box(
            stage,
            f"{pfx}_legR_{k}",
            (cx + width / 2 - 0.03, ly, height / 2 - 0.02),
            (0.045, 0.045, height - 0.04),
            m_leg,
        )
        add_box(stage, f"{pfx}_cross_{k}", (cx, ly, 0.24), (width - 0.06, 0.035, 0.035), m_leg)
    add_cyl(
        stage,
        f"{pfx}_motor",
        (cx - width / 2 - 0.10, cy + length * 0.36, height - 0.08),
        0.075,
        0.18,
        m_motor,
        axis="X",
    )
    _build_conveyor_items(stage, ml, pfx, cx, cy, length, height + 0.028, items)


def _build_pegboard_tools(
    stage, ml: MatLib, pfx: str, fx: float, facing: int, cy: float, width: float, z_bot: float, bh: float
):
    m_frame = ml.solid("peg_frame", (0.20, 0.22, 0.24), metallic=0.68, roughness=0.38)
    m_steel = ml.solid("tool_steel", (0.78, 0.81, 0.84), metallic=0.88, roughness=0.24)
    m_red = ml.solid("tool_red", (0.76, 0.18, 0.14), roughness=0.42)
    m_blue = ml.solid("tool_blue", (0.16, 0.40, 0.72), roughness=0.42)
    m_yellow = ml.solid("tool_yel", (0.88, 0.68, 0.14), roughness=0.42)
    m_orange = ml.solid("tool_org", (0.86, 0.38, 0.12), roughness=0.42)
    m_wood_h = ml.solid("tool_wood", (0.68, 0.48, 0.28), roughness=0.58)
    tx = fx + facing * 0.028
    tz_lo = z_bot + min(0.42, bh * 0.42)
    for i in range(6):
        wy, wlen, wz = cy - width * 0.40 + i * 0.11, 0.28 - i * 0.022, tz_lo + 0.04
        add_box(stage, f"{pfx}_wr_s_{i}", (tx, wy, wz), (0.014, 0.024, wlen), m_steel)
        add_cyl(stage, f"{pfx}_wr_t_{i}", (tx, wy, wz + wlen / 2), 0.024, 0.016, m_steel, axis="X")
        add_cyl(stage, f"{pfx}_wr_b_{i}", (tx, wy, wz - wlen / 2), 0.020, 0.016, m_steel, axis="X")
    for j, (hy, hmat) in enumerate(((cy - 0.28, m_wood_h), (cy - 0.10, m_red))):
        hz = tz_lo + 0.02
        add_box(stage, f"{pfx}_hm_hdl_{j}", (tx, hy, hz - 0.06), (0.024, 0.028, 0.26), hmat)
        add_box(stage, f"{pfx}_hm_hd_{j}", (tx, hy, hz + 0.08), (0.036, 0.125, 0.042), m_steel)
    for k, smat in enumerate((m_red, m_yellow, m_blue, m_red, m_orange)):
        sy, sz = cy + 0.08 + k * 0.085, tz_lo + 0.05
        add_cyl(stage, f"{pfx}_sd_h_{k}", (tx, sy, sz + 0.07), 0.016, 0.10, smat)
        add_cyl(stage, f"{pfx}_sd_b_{k}", (tx, sy, sz - 0.05), 0.005, 0.15, m_steel)
    sq_y, sq_z = cy + 0.62, tz_lo + 0.03
    add_box(stage, f"{pfx}_sq_v", (tx, sq_y, sq_z), (0.012, 0.042, 0.30), m_steel)
    add_box(stage, f"{pfx}_sq_h", (tx, sq_y + 0.10, sq_z + 0.13), (0.012, 0.22, 0.042), m_steel)
    for c_i in range(2):
        cy_c = cy + 0.94 + c_i * 0.13
        add_box(stage, f"{pfx}_cl_b_{c_i}", (tx, cy_c, sq_z), (0.016, 0.024, 0.28), m_steel)
        add_box(stage, f"{pfx}_cl_t_{c_i}", (tx, cy_c + 0.04, sq_z + 0.12), (0.024, 0.09, 0.028), m_orange)
        add_box(stage, f"{pfx}_cl_m_{c_i}", (tx, cy_c + 0.04, sq_z - 0.03), (0.024, 0.09, 0.028), m_orange)
    bin_z = z_bot + 0.13
    add_box(stage, f"{pfx}_bin_rail", (fx + facing * 0.015, cy, bin_z + 0.03), (0.016, width - 0.14, 0.024), m_frame)
    n_bins = max(6, int((width - 0.20) / 0.22))
    bin_cols = (m_blue, m_red, m_yellow, m_blue, m_red, m_blue, m_yellow, m_red)
    for b_i in range(n_bins):
        by = cy - (width - 0.34) / 2 + b_i * ((width - 0.34) / max(1, n_bins - 1))
        add_box(
            stage,
            f"{pfx}_bin_{b_i}",
            (fx + facing * 0.085, by, bin_z),
            (0.14, 0.16, 0.11),
            bin_cols[b_i % len(bin_cols)],
        )


def build_pegboard_tool_wall(
    stage,
    ml: MatLib,
    pfx: str,
    wall_x: float,
    facing: int,
    cy: float = 0.0,
    width: float = 2.6,
    z_bot: float = 0.62,
    z_top: float = 1.62,
    *,
    style: str = "dark",
):
    """Perforated industrial pegboard with hanging wrenches, hammers, screwdrivers, clamps & Akro parts bins."""
    tex_key = {"dark": "pegboard_dark", "steel": "pegboard_steel", "wood": "pegboard_wood"}[style]
    m_board = ml.uv_image(
        f"peg_{style}",
        ml.proc[tex_key],
        roughness=0.45 if style != "wood" else 0.65,
        metallic=0.55 if style != "wood" else 0.0,
        tile_uv=(width / 0.32, (z_top - z_bot) / 0.32),
    )
    m_frame = ml.solid("peg_frame", (0.20, 0.22, 0.24), metallic=0.68, roughness=0.38)
    bx, cz, bh = wall_x + facing * 0.025, 0.5 * (z_bot + z_top), z_top - z_bot
    add_box(stage, f"{pfx}_backing", (bx, cy, cz), (0.024, width + 0.06, bh + 0.06), m_frame)
    fx, y0, y1 = bx + facing * 0.015, cy - width / 2, cy + width / 2
    pts = (
        [(fx, y0, z_bot), (fx, y1, z_bot), (fx, y1, z_top), (fx, y0, z_top)]
        if facing < 0
        else [(fx, y1, z_bot), (fx, y0, z_bot), (fx, y0, z_top), (fx, y1, z_top)]
    )
    add_uv_quad(stage, f"{pfx}_face", pts, m_board, u_max=width / 0.30, v_max=bh / 0.30)
    _build_pegboard_tools(stage, ml, pfx, fx, facing, cy, width, z_bot, bh)


def build_tool_chest(
    stage, ml: MatLib, pfx: str, cx: float, cy: float, facing: int, width: float = 1.38, color: str = "red"
):
    """Industrial rolling mechanic's tool cabinet chest."""
    rgb = (0.70, 0.14, 0.12) if color == "red" else (0.20, 0.22, 0.25)
    m_body = ml.solid(f"chest_{color}", rgb, metallic=0.35, roughness=0.36)
    m_alu = ml.solid("chest_alu", (0.82, 0.84, 0.86), metallic=0.86, roughness=0.22)
    m_dark = ml.solid("chest_dark", (0.14, 0.15, 0.16), roughness=0.55)
    m_top = ml.world(
        "chest_wood", folder="oak_veneer_01", tint=(0.94, 0.86, 0.74), roughness=0.48, tile_m=0.8, bump=0.24
    )
    add_box(stage, f"{pfx}_body", (cx, cy, 0.44), (0.50, width, 0.72), m_body)
    add_box(stage, f"{pfx}_top", (cx, cy, 0.818), (0.53, width + 0.04, 0.036), m_top)
    fx = cx + facing * 0.256
    for i, dz in enumerate((0.18, 0.31, 0.44, 0.56, 0.68)):
        add_box(stage, f"{pfx}_drw_g_{i}", (fx, cy, dz - 0.055), (0.008, width - 0.08, 0.008), m_dark)
        add_box(stage, f"{pfx}_drw_p_{i}", (fx + facing * 0.010, cy, dz + 0.01), (0.016, width - 0.18, 0.016), m_alu)
    for k, (dx, dy) in enumerate(
        ((-0.20, -width * 0.42), (0.20, -width * 0.42), (-0.20, width * 0.42), (0.20, width * 0.42))
    ):
        add_cyl(stage, f"{pfx}_whl_{k}", (cx + dx, cy + dy, 0.045), 0.045, 0.036, m_dark, axis="X")


def build_pallet_rack(
    stage, ml: MatLib, pfx: str, cx: float, cy: float, width: float = 2.8, depth: float = 0.62, seed: int = 1
):
    """Heavy-duty warehouse pallet racking (blue uprights, orange beams, wood pallets, kraft cartons & totes)."""
    import numpy as np

    m_up = ml.solid("rack_blue", (0.12, 0.30, 0.56), metallic=0.45, roughness=0.40)
    m_bm = ml.solid("rack_orange", (0.88, 0.36, 0.10), metallic=0.35, roughness=0.40)
    m_pal = ml.world("rack_pal", folder="Planks021", tint=(0.88, 0.78, 0.62), roughness=0.76, tile_m=0.8, bump=0.28)
    m_box = ml.world(
        "rack_kraft", folder="Chipboard004", tint=(0.86, 0.74, 0.56), roughness=0.84, tile_m=0.6, bump=0.18
    )
    m_tb = ml.solid("rack_tote_b", (0.16, 0.38, 0.66), roughness=0.40)
    m_tg = ml.solid("rack_tote_g", (0.48, 0.52, 0.56), roughness=0.42)
    m_tape = ml.solid("rack_tape", (0.82, 0.72, 0.52), roughness=0.35)
    for k, py in enumerate((cy - width / 2, cy, cy + width / 2)):
        add_box(stage, f"{pfx}_upF_{k}", (cx - depth / 2, py, 1.15), (0.06, 0.06, 2.30), m_up)
        add_box(stage, f"{pfx}_upB_{k}", (cx + depth / 2, py, 1.15), (0.06, 0.06, 2.30), m_up)
    rng = np.random.default_rng(seed)
    for t_i, bz in enumerate((0.12, 0.86, 1.60)):
        add_box(stage, f"{pfx}_bmF_{t_i}", (cx - depth / 2, cy, bz), (0.05, width + 0.06, 0.08), m_bm)
        add_box(stage, f"{pfx}_bmB_{t_i}", (cx + depth / 2, cy, bz), (0.05, width + 0.06, 0.08), m_bm)
        for bay in (-width * 0.25, width * 0.25):
            by, bid = cy + bay, int((bay + 2) * 10)
            add_box(stage, f"{pfx}_pal_{t_i}_{bid}", (cx, by, bz + 0.065), (depth - 0.04, width * 0.44, 0.05), m_pal)
            for b_i, ox in enumerate((-width * 0.13, width * 0.11)):
                h, bw, bd = (
                    float(rng.uniform(0.32, 0.48)),
                    float(rng.uniform(0.36, 0.46)),
                    float(rng.uniform(0.42, 0.52)),
                )
                mt = m_box if (t_i + b_i + seed) % 3 != 0 else (m_tb if b_i == 0 else m_tg)
                add_box(stage, f"{pfx}_bx_{t_i}_{bid}_{b_i}", (cx, by + ox, bz + 0.09 + h / 2), (bd, bw, h), mt)
                if mt == m_box:
                    add_box(
                        stage,
                        f"{pfx}_tp_{t_i}_{bid}_{b_i}",
                        (cx, by + ox, bz + 0.09 + h + 0.002),
                        (bd - 0.02, 0.05, 0.004),
                        m_tape,
                    )


def _build_cobot_wrist(stage, pfx: str, l2: float, wr_deg: float, m_joint, m_metal, m_pad) -> None:
    from pxr import Gf, UsdGeom

    wr_xf = UsdGeom.Xform.Define(stage, f"{pfx}/sh_piv/el_piv/wr_piv")
    wr_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, l2))
    wr_xf.AddRotateYOp().Set(float(wr_deg))
    add_cyl(stage, f"{pfx}/sh_piv/el_piv/wr_piv/flange", (0.0, 0.0, 0.040), 0.032, 0.06, m_metal)
    add_box(stage, f"{pfx}/sh_piv/el_piv/wr_piv/grip_body", (0.0, 0.0, 0.095), (0.052, 0.098, 0.052), m_joint)
    add_box(stage, f"{pfx}/sh_piv/el_piv/wr_piv/finger_l", (0.0, -0.035, 0.150), (0.020, 0.015, 0.072), m_metal)
    add_box(stage, f"{pfx}/sh_piv/el_piv/wr_piv/finger_r", (0.0, 0.035, 0.150), (0.020, 0.015, 0.072), m_metal)
    add_box(stage, f"{pfx}/sh_piv/el_piv/wr_piv/pad_l", (0.0, -0.026, 0.165), (0.022, 0.008, 0.036), m_pad)
    add_box(stage, f"{pfx}/sh_piv/el_piv/wr_piv/pad_r", (0.0, 0.026, 0.165), (0.022, 0.008, 0.036), m_pad)


def build_bg_cobot_arm(
    stage,
    ml: MatLib,
    pfx: str,
    base_pos: tuple[float, float, float],
    yaw: float = 0.0,
    *,
    theme: str = "white_cobalt",
    pose: str = "reach",
    scale: float = 1.0,
):
    """Visual-only 6-DoF articulated collaborative robot arm with 2-finger gripper (0 physics APIs)."""
    from pxr import Gf, UsdGeom

    palettes = {
        "white_cobalt": ((0.90, 0.91, 0.92), (0.20, 0.22, 0.25), (0.16, 0.46, 0.80)),
        "orange_black": ((0.88, 0.36, 0.08), (0.16, 0.17, 0.19), (0.82, 0.84, 0.86)),
        "titanium_teal": ((0.64, 0.67, 0.70), (0.20, 0.22, 0.24), (0.16, 0.62, 0.62)),
        "medical_white": ((0.94, 0.96, 0.97), (0.34, 0.42, 0.46), (0.22, 0.68, 0.72)),
    }
    shell_rgb, joint_rgb, ring_rgb = palettes[theme]
    m_shell = ml.solid(f"rob_sh_{theme}", shell_rgb, metallic=0.25 if "white" in theme else 0.45, roughness=0.28)
    m_joint = ml.solid(f"rob_jt_{theme}", joint_rgb, metallic=0.55, roughness=0.36)
    m_ring = ml.solid(f"rob_rg_{theme}", ring_rgb, metallic=0.65, roughness=0.26)
    m_metal = ml.solid("rob_flange", (0.80, 0.82, 0.85), metallic=0.88, roughness=0.22)
    m_pad = ml.solid("rob_pad", (0.12, 0.13, 0.14), roughness=0.72)
    xf = UsdGeom.Xform.Define(stage, pfx)
    xf.AddTranslateOp().Set(Gf.Vec3d(float(base_pos[0]), float(base_pos[1]), float(base_pos[2])))
    xf.AddRotateZOp().Set(float(yaw))
    if scale != 1.0:
        xf.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    poses = {
        "reach": (42.0, -108.0, -48.0),
        "inspect": (32.0, -112.0, -34.0),
        "pick": (48.0, -116.0, -44.0),
        "high": (18.0, -88.0, -38.0),
    }
    sh_deg, el_deg, wr_deg = poses.get(pose, poses["reach"])
    add_cyl(stage, f"{pfx}/base_plate", (0.0, 0.0, 0.014), 0.095, 0.028, m_joint)
    add_cyl(stage, f"{pfx}/base_col", (0.0, 0.0, 0.082), 0.064, 0.115, m_shell)
    add_cyl(stage, f"{pfx}/base_ring", (0.0, 0.0, 0.140), 0.068, 0.016, m_ring)
    add_cyl(stage, f"{pfx}/sh_housing", (0.0, 0.0, 0.175), 0.056, 0.135, m_joint, axis="Y")
    add_cyl(stage, f"{pfx}/sh_cap", (0.0, 0.070, 0.175), 0.050, 0.016, m_ring, axis="Y")
    l1, l2 = 0.27, 0.24
    sh_xf = UsdGeom.Xform.Define(stage, f"{pfx}/sh_piv")
    sh_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.175))
    sh_xf.AddRotateYOp().Set(float(sh_deg))
    add_cyl(stage, f"{pfx}/sh_piv/upper_arm", (0.0, 0.036, l1 / 2), 0.040, l1, m_shell)
    add_cyl(stage, f"{pfx}/sh_piv/el_housing", (0.0, 0.0, l1), 0.048, 0.12, m_joint, axis="Y")
    add_cyl(stage, f"{pfx}/sh_piv/el_cap", (0.0, -0.062, l1), 0.042, 0.015, m_ring, axis="Y")
    el_xf = UsdGeom.Xform.Define(stage, f"{pfx}/sh_piv/el_piv")
    el_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, l1))
    el_xf.AddRotateYOp().Set(float(el_deg))
    add_cyl(stage, f"{pfx}/sh_piv/el_piv/forearm", (0.0, -0.028, l2 / 2), 0.032, l2, m_shell)
    add_cyl(stage, f"{pfx}/sh_piv/el_piv/wr_housing", (0.0, 0.0, l2), 0.038, 0.09, m_joint, axis="Y")
    add_cyl(stage, f"{pfx}/sh_piv/el_piv/wr_ring", (0.0, 0.047, l2), 0.034, 0.014, m_ring, axis="Y")
    _build_cobot_wrist(stage, pfx, l2, wr_deg, m_joint, m_metal, m_pad)


def build_bg_mobile_humanoid(stage, ml: MatLib, pfx: str, pos: tuple[float, float, float], yaw: float = 180.0):
    """Visual-only background wheeled dual-arm mobile humanoid robot (0 physics APIs)."""
    from pxr import Gf, UsdGeom

    m_white = ml.solid("mh_white", (0.88, 0.90, 0.92), metallic=0.22, roughness=0.28)
    m_dark = ml.solid("mh_dark", (0.18, 0.20, 0.23), metallic=0.45, roughness=0.40)
    m_alu = ml.solid("mh_alu", (0.76, 0.79, 0.82), metallic=0.82, roughness=0.26)
    m_teal = ml.solid("mh_teal", (0.16, 0.64, 0.74), metallic=0.35, roughness=0.30, emissive=8.0)
    xf = UsdGeom.Xform.Define(stage, pfx)
    xf.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    xf.AddRotateZOp().Set(float(yaw))
    xf.AddScaleOp().Set(Gf.Vec3f(0.84, 0.84, 0.84))
    add_box(stage, f"{pfx}/base", (0.0, 0.0, 0.12), (0.56, 0.48, 0.20), m_dark)
    add_box(stage, f"{pfx}/base_shell", (0.0, 0.0, 0.18), (0.52, 0.44, 0.10), m_white)
    add_cyl(stage, f"{pfx}/lidar", (0.22, 0.0, 0.25), 0.045, 0.05, m_dark)
    add_cyl(stage, f"{pfx}/lidar_ring", (0.22, 0.0, 0.255), 0.047, 0.012, m_teal)
    for k, (wx, wy) in enumerate(((-0.18, -0.24), (0.18, -0.24), (-0.18, 0.24), (0.18, 0.24))):
        add_cyl(stage, f"{pfx}/wheel_{k}", (wx, wy, 0.06), 0.06, 0.04, m_dark, axis="Y")
    add_cyl(stage, f"{pfx}/spine", (-0.04, 0.0, 0.56), 0.058, 0.68, m_alu)
    add_box(stage, f"{pfx}/torso", (0.0, 0.0, 0.98), (0.22, 0.34, 0.36), m_white)
    add_box(stage, f"{pfx}/chest_trim", (0.115, 0.0, 1.00), (0.014, 0.22, 0.16), m_dark)
    add_box(stage, f"{pfx}/chest_led", (0.124, 0.0, 1.04), (0.008, 0.14, 0.022), m_teal)
    add_cyl(stage, f"{pfx}/neck", (0.0, 0.0, 1.20), 0.036, 0.09, m_dark)
    add_box(stage, f"{pfx}/head", (0.02, 0.0, 1.30), (0.16, 0.19, 0.13), m_white)
    add_box(stage, f"{pfx}/visor", (0.104, 0.0, 1.30), (0.012, 0.15, 0.055), m_dark)
    add_box(stage, f"{pfx}/eye_l", (0.112, -0.038, 1.30), (0.006, 0.024, 0.014), m_teal)
    add_box(stage, f"{pfx}/eye_r", (0.112, 0.038, 1.30), (0.006, 0.024, 0.014), m_teal)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        add_sphere(stage, f"{pfx}/sh_{side}", (0.0, sgn * 0.21, 1.08), 0.048, m_dark)
        add_cyl(stage, f"{pfx}/ua_{side}", (0.06, sgn * 0.23, 0.94), 0.036, 0.28, m_alu, rot_xyz=(0, 22, 0))
        add_sphere(stage, f"{pfx}/el_{side}", (0.12, sgn * 0.23, 0.80), 0.042, m_dark)
        add_cyl(stage, f"{pfx}/fa_{side}", (0.24, sgn * 0.21, 0.78), 0.032, 0.26, m_white, rot_xyz=(0, 82, 0))
        add_box(stage, f"{pfx}/gr_{side}", (0.38, sgn * 0.20, 0.77), (0.08, 0.055, 0.048), m_dark)


def build_alu_robot_table(
    stage, ml: MatLib, pfx: str, cx: float, cy: float, sx: float = 0.72, sy: float = 1.65, h: float = 0.72, top_mat=None
):
    """80/20 extruded aluminum optical / robotics lab workbench."""
    m_alu = ml.solid("alu_8020", (0.76, 0.79, 0.82), metallic=0.84, roughness=0.28)
    m_top = top_mat if top_mat is not None else ml.solid("opt_top", (0.24, 0.26, 0.28), metallic=0.35, roughness=0.40)
    add_box(stage, f"{pfx}_top", (cx, cy, h - 0.02), (sx, sy, 0.04), m_top)
    legs = (
        (-sx / 2 + 0.04, -sy / 2 + 0.04),
        (sx / 2 - 0.04, -sy / 2 + 0.04),
        (-sx / 2 + 0.04, sy / 2 - 0.04),
        (sx / 2 - 0.04, sy / 2 - 0.04),
    )
    for k, (dx, dy) in enumerate(legs):
        add_box(stage, f"{pfx}_leg_{k}", (cx + dx, cy + dy, (h - 0.04) / 2), (0.042, 0.042, h - 0.04), m_alu)
    add_box(stage, f"{pfx}_barF", (cx - sx / 2 + 0.04, cy, 0.22), (0.036, sy - 0.08, 0.036), m_alu)
    add_box(stage, f"{pfx}_barB", (cx + sx / 2 - 0.04, cy, 0.22), (0.036, sy - 0.08, 0.036), m_alu)


def build_gantry_frame(
    stage, ml: MatLib, pfx: str, cx: float, cy: float, sx: float = 0.86, sy: float = 2.20, h: float = 1.95
):
    """80/20 aluminum overhead gantry & safety cage frame."""
    m_alu = ml.solid("gantry_alu", (0.78, 0.81, 0.84), metallic=0.84, roughness=0.26)
    m_yel = ml.solid("gantry_yel", (0.90, 0.68, 0.12), roughness=0.38)
    for k, (dx, dy) in enumerate(((-sx / 2, -sy / 2), (sx / 2, -sy / 2), (-sx / 2, sy / 2), (sx / 2, sy / 2))):
        add_box(stage, f"{pfx}_p_{k}", (cx + dx, cy + dy, h / 2), (0.052, 0.052, h), m_alu)
    add_box(stage, f"{pfx}_topF", (cx - sx / 2, cy, h - 0.026), (0.052, sy + 0.05, 0.052), m_alu)
    add_box(stage, f"{pfx}_topB", (cx + sx / 2, cy, h - 0.026), (0.052, sy + 0.05, 0.052), m_alu)
    add_box(stage, f"{pfx}_topL", (cx, cy - sy / 2, h - 0.026), (sx, 0.052, 0.052), m_alu)
    add_box(stage, f"{pfx}_topR", (cx, cy + sy / 2, h - 0.026), (sx, 0.052, 0.052), m_alu)
    add_box(stage, f"{pfx}_strip", (cx - sx / 2 - 0.005, cy, h - 0.026), (0.01, sy, 0.016), m_yel)


def build_monitor(
    stage, ml: MatLib, pfx: str, pos, facing: int, width: float = 0.54, height: float = 0.32, medical: bool = False
):
    """Sleek studio / lab monitor with crisp telemetry display UV texture."""
    m_alu = ml.solid("mon_alu", (0.72, 0.75, 0.78), metallic=0.82, roughness=0.28)
    m_blk = ml.solid("mon_blk", (0.14, 0.15, 0.17), metallic=0.35, roughness=0.38)
    tex_k = "monitor_medical" if medical else "monitor_telemetry"
    m_scr = ml.uv_image(f"scr_{tex_k}", ml.proc[tex_k], roughness=0.22, emissive_intensity=3.2 if medical else 4.5)
    x, y, z0 = pos
    add_box(stage, f"{pfx}_base", (x, y, z0 + 0.008), (0.15, 0.18, 0.016), m_alu)
    add_box(stage, f"{pfx}_neck", (x - facing * 0.03, y, z0 + 0.12), (0.024, 0.044, 0.22), m_alu)
    cz = z0 + 0.26
    add_box(stage, f"{pfx}_frame", (x, y, cz), (0.024, width, height), m_blk)
    fx, w2, h2 = x + facing * 0.014, width / 2 - 0.016, height / 2 - 0.016
    pts = (
        [(fx, y + w2, cz - h2), (fx, y - w2, cz - h2), (fx, y - w2, cz + h2), (fx, y + w2, cz + h2)]
        if facing < 0
        else [(fx, y - w2, cz - h2), (fx, y + w2, cz - h2), (fx, y + w2, cz + h2), (fx, y - w2, cz + h2)]
    )
    add_uv_quad(stage, f"{pfx}_scr", pts, m_scr)


def build_framed_quad(
    stage,
    ml: MatLib,
    pfx: str,
    wall_x: float,
    facing: int,
    cy: float,
    cz: float,
    w: float,
    h: float,
    tex_key: str,
    frame_mat=None,
):
    """Wall-mounted framed artwork, calibration checkerboard, or whiteboard."""
    m_fr = frame_mat if frame_mat is not None else ml.solid("art_fr", (0.24, 0.22, 0.20), roughness=0.45)
    m_art = ml.uv_image(f"quad_{tex_key}", ml.proc[tex_key], roughness=0.62)
    bx = wall_x + facing * 0.022
    add_box(stage, f"{pfx}_fr", (bx, cy, cz), (0.032, w + 0.05, h + 0.05), m_fr)
    fx = bx + facing * 0.019
    pts = (
        [
            (fx, cy + w / 2, cz - h / 2),
            (fx, cy - w / 2, cz - h / 2),
            (fx, cy - w / 2, cz + h / 2),
            (fx, cy + w / 2, cz + h / 2),
        ]
        if facing < 0
        else [
            (fx, cy - w / 2, cz - h / 2),
            (fx, cy + w / 2, cz - h / 2),
            (fx, cy + w / 2, cz + h / 2),
            (fx, cy - w / 2, cz + h / 2),
        ]
    )
    add_uv_quad(stage, f"{pfx}_img", pts, m_art)


def build_bookshelf(
    stage,
    ml: MatLib,
    pfx: str,
    cx: float,
    cy: float,
    facing: int,
    width: float = 2.0,
    depth: float = 0.34,
    n_tiers: int = 4,
    wood_mat=None,
    seed: int = 1,
):
    """Multi-tier architectural bookcase stocked with varied colorful hardcover books."""
    import numpy as np

    m_w = (
        wood_mat
        if wood_mat is not None
        else ml.world("bk_wood", folder="oak_veneer_01", tint=(0.94, 0.86, 0.74), roughness=0.46, tile_m=1.0, bump=0.25)
    )
    palette = (
        (0.18, 0.28, 0.42),
        (0.68, 0.28, 0.20),
        (0.32, 0.44, 0.34),
        (0.84, 0.78, 0.66),
        (0.76, 0.56, 0.24),
        (0.24, 0.24, 0.26),
        (0.54, 0.34, 0.26),
        (0.42, 0.52, 0.58),
    )
    book_cols = [ml.solid(f"bk_c{i}", rgb, roughness=0.66) for i, rgb in enumerate(palette)]
    h_tot = 0.14 + n_tiers * 0.35
    add_box(stage, f"{pfx}_sideL", (cx, cy - width / 2, h_tot / 2), (depth, 0.032, h_tot), m_w)
    add_box(stage, f"{pfx}_sideR", (cx, cy + width / 2, h_tot / 2), (depth, 0.032, h_tot), m_w)
    add_box(stage, f"{pfx}_mid", (cx, cy, h_tot / 2), (depth - 0.02, 0.026, h_tot), m_w)
    add_box(stage, f"{pfx}_back", (cx - facing * (depth / 2 - 0.01), cy, h_tot / 2), (0.02, width, h_tot), m_w)
    rng = np.random.default_rng(seed)
    for t in range(n_tiers + 1):
        sz = 0.14 + t * 0.35
        add_box(stage, f"{pfx}_sh_{t}", (cx, cy, sz), (depth, width, 0.028), m_w)
        if t < n_tiers:
            for bay in (-1, 1):
                y_cur = cy + (0.05 if bay > 0 else -width / 2 + 0.05)
                y_end = cy + (width / 2 - 0.05 if bay > 0 else -0.05)
                b_idx = 0
                while y_cur + 0.045 < y_end:
                    bw, bh, bd = (
                        float(rng.uniform(0.026, 0.052)),
                        float(rng.uniform(0.19, 0.29)),
                        float(rng.uniform(0.18, 0.25)),
                    )
                    if rng.random() > 0.14:
                        col = book_cols[int(rng.integers(0, len(book_cols)))]
                        bx = cx + facing * (depth / 2 - bd / 2 - 0.03)
                        add_box(
                            stage,
                            f"{pfx}_b_{t}_{bay + 1}_{b_idx}",
                            (bx, y_cur + bw / 2, sz + 0.014 + bh / 2),
                            (bd, bw - 0.003, bh),
                            col,
                        )
                    y_cur += bw + float(rng.uniform(0.002, 0.008))
                    b_idx += 1


def build_gondola_aisle(
    stage,
    ml: MatLib,
    pfx: str,
    cx: float,
    cy: float,
    facing: int,
    width: float = 3.2,
    seed: int = 1,
    mode: str = "grocery",
):
    """Commercial retail grocery / pharmacy / pantry gondola shelving stocked with colorful goods."""
    import numpy as np

    m_frame = ml.solid("gond_fr", (0.90, 0.91, 0.92), roughness=0.38)
    m_price = ml.solid("gond_pr", (0.86, 0.22, 0.18) if mode == "grocery" else (0.24, 0.56, 0.72), roughness=0.45)
    m_dark = ml.solid("gond_dk", (0.22, 0.24, 0.26), roughness=0.50)
    pals = {
        "grocery": (
            (0.84, 0.24, 0.18),
            (0.22, 0.52, 0.76),
            (0.88, 0.68, 0.18),
            (0.26, 0.62, 0.34),
            (0.90, 0.86, 0.76),
            (0.76, 0.38, 0.16),
            (0.36, 0.28, 0.56),
        ),
        "pharmacy": (
            (0.92, 0.94, 0.95),
            (0.28, 0.64, 0.74),
            (0.32, 0.66, 0.48),
            (0.86, 0.88, 0.90),
            (0.22, 0.46, 0.72),
        ),
    }
    pal = pals.get(
        mode, ((0.82, 0.72, 0.56), (0.88, 0.84, 0.76), (0.64, 0.48, 0.32), (0.46, 0.56, 0.44), (0.78, 0.42, 0.24))
    )
    pmats = [ml.solid(f"gond_{mode}_{i}", rgb, roughness=0.40) for i, rgb in enumerate(pal)]
    depth = 0.42
    add_box(stage, f"{pfx}_back", (cx - facing * (depth / 2 - 0.01), cy, 0.95), (0.025, width, 1.90), m_frame)
    add_box(stage, f"{pfx}_toe", (cx, cy, 0.06), (depth, width, 0.12), m_dark)
    rng = np.random.default_rng(seed)
    for t, sz in enumerate((0.14, 0.50, 0.86, 1.22, 1.56)):
        add_box(stage, f"{pfx}_sh_{t}", (cx, cy, sz), (depth, width, 0.026), m_frame)
        add_box(stage, f"{pfx}_pr_{t}", (cx + facing * (depth / 2 + 0.004), cy, sz), (0.008, width, 0.028), m_price)
        if t < 4:
            n_groups = int(width / 0.36)
            for g in range(n_groups):
                gy = cy - width / 2 + 0.20 + g * ((width - 0.40) / max(1, n_groups - 1))
                mt = pmats[(g + t * 2 + seed) % len(pmats)]
                is_cyl = (g + t) % 3 == 0
                for sub in (-0.08, 0.08):
                    px = cx + facing * 0.05
                    sid = int((sub + 1) * 10)
                    if is_cyl:
                        h = float(rng.uniform(0.16, 0.24))
                        add_cyl(stage, f"{pfx}_p_{t}_{g}_{sid}", (px, gy + sub, sz + 0.014 + h / 2), 0.044, h, mt)
                    else:
                        h = float(rng.uniform(0.18, 0.26))
                        add_box(
                            stage, f"{pfx}_p_{t}_{g}_{sid}", (px, gy + sub, sz + 0.014 + h / 2), (0.14, 0.12, h), mt
                        )


def build_laundry_appliances(stage, ml: MatLib, pfx: str, wall_x: float, facing: int, cy: float = 0.0):
    """Side-by-side modern front-load washer & dryer under butcher-block folding counter."""
    m_white = ml.solid("ap_white", (0.94, 0.95, 0.96), roughness=0.26, specular=0.55)
    m_chrome = ml.solid("ap_chrome", (0.80, 0.83, 0.86), metallic=0.88, roughness=0.20)
    m_glass = ml.solid("ap_glass", (0.10, 0.12, 0.15), metallic=0.25, roughness=0.14, specular=0.72)
    m_panel = ml.solid("ap_panel", (0.20, 0.22, 0.25), roughness=0.35)
    m_wood = ml.world("ap_wood", folder="oak_veneer_01", tint=(0.98, 0.90, 0.78), roughness=0.42, tile_m=0.9, bump=0.24)
    towels = (
        ml.solid("towel_cream", (0.92, 0.89, 0.83), roughness=0.88),
        ml.solid("towel_sage", (0.62, 0.68, 0.62), roughness=0.88),
        ml.solid("towel_slate", (0.48, 0.56, 0.64), roughness=0.88),
    )
    cx = wall_x + facing * 0.34
    for i, dy in enumerate((-0.36, 0.36)):
        yy = cy + dy
        add_box(stage, f"{pfx}_unit_{i}", (cx, yy, 0.43), (0.62, 0.64, 0.86), m_white)
        fx = cx + facing * 0.312
        add_box(stage, f"{pfx}_ctrl_{i}", (fx, yy, 0.79), (0.014, 0.60, 0.11), m_panel)
        add_smooth_cyl(
            stage, f"{pfx}_dial_{i}", (fx + facing * 0.014, yy, 0.79), 0.032, 0.022, m_chrome, axis="X", segs=24
        )
        add_smooth_cyl(
            stage, f"{pfx}_ring_{i}", (fx + facing * 0.010, yy, 0.44), 0.22, 0.024, m_chrome, axis="X", segs=36
        )
        add_smooth_cyl(
            stage, f"{pfx}_drum_{i}", (fx + facing * 0.014, yy, 0.44), 0.175, 0.026, m_glass, axis="X", segs=36
        )
    add_box(stage, f"{pfx}_sidecab", (cx, cy + 1.08, 0.43), (0.58, 0.66, 0.86), m_white)
    add_box(stage, f"{pfx}_counter", (cx, cy + 0.36, 0.882), (0.66, 2.24, 0.044), m_wood)
    for s_i, mt in enumerate(towels):
        add_box(stage, f"{pfx}_twl_{s_i}", (cx, cy + 0.96, 0.935 + s_i * 0.056), (0.34, 0.42, 0.052), mt)
    add_model_prop(stage, ml, f"{pfx}_det1", "multi_cleaner_bottle", (cx, cy - 0.54, 0.904), yaw=-28.0, scale=1.18)
    add_model_prop(
        stage,
        ml,
        f"{pfx}_det2",
        "multi_cleaner_bottle",
        (cx - facing * 0.04, cy - 0.38, 0.904),
        yaw=18.0,
        scale=1.08,
        mat=ml.solid("det_blue", (0.28, 0.58, 0.82), roughness=0.35),
    )
    add_box(stage, f"{pfx}_shelf", (wall_x + facing * 0.16, cy + 0.25, 1.26), (0.28, 2.10, 0.036), m_wood)


def build_shoji_wall(stage, ml: MatLib, pfx: str, wall_x: float, facing: int, width: float = 4.4, h: float = 2.45):
    """Backlit Japanese shoji rice-paper screen with fine hinoki kumiko lattice."""
    m_paper = ml.uv_image("shoji_p", ml.proc["shoji_washi"], roughness=0.72, emissive_intensity=2.4)
    m_cedar = ml.world(
        "shoji_cedar", folder="Planks021", tint=(0.98, 0.90, 0.74), roughness=0.52, tile_m=1.0, bump=0.22
    )
    bx, y0, y1 = wall_x + facing * 0.025, -width / 2, width / 2
    pts = (
        [(bx, y0, 0.08), (bx, y1, 0.08), (bx, y1, h), (bx, y0, h)]
        if facing < 0
        else [(bx, y1, 0.08), (bx, y0, 0.08), (bx, y0, h), (bx, y1, h)]
    )
    add_uv_quad(stage, f"{pfx}_paper", pts, m_paper, u_max=3.0, v_max=2.0)
    mx = bx + facing * 0.014
    add_box(stage, f"{pfx}_kick", (mx, 0.0, 0.18), (0.026, width, 0.34), m_cedar)
    for i in range(13):
        yy = y0 + i * (width / 12)
        add_box(stage, f"{pfx}_v_{i:02d}", (mx, yy, h / 2), (0.026, 0.044 if i % 3 == 0 else 0.018, h), m_cedar)
    for j in range(9):
        zz = 0.34 + j * ((h - 0.34) / 8)
        add_box(stage, f"{pfx}_h_{j:02d}", (mx, 0.0, zz), (0.026, width, 0.036 if j in (0, 8) else 0.016), m_cedar)


def build_window_wall(
    stage,
    ml: MatLib,
    pfx: str,
    axis: str,
    wall_coord: float,
    facing: int,
    span: float = 3.2,
    z0: float = 0.42,
    z1: float = 2.25,
    mull_rgb=(0.16, 0.17, 0.18),
    sky_tex: str = "sky_clear",
):
    """Architectural mullion daylight window with glowing sunlit sky glass."""
    m_sky = ml.uv_image(f"win_{sky_tex}", ml.proc[sky_tex], roughness=0.25, emissive_intensity=3.6)
    m_fr = ml.solid(f"win_fr_{int(mull_rgb[0] * 100)}", mull_rgb, metallic=0.60, roughness=0.35)
    cz, h = 0.5 * (z0 + z1), z1 - z0
    if axis == "X":
        gx, y0, y1 = wall_coord + facing * 0.025, -span / 2, span / 2
        pts = (
            [(gx, y0, z0), (gx, y1, z0), (gx, y1, z1), (gx, y0, z1)]
            if facing < 0
            else [(gx, y1, z0), (gx, y0, z0), (gx, y0, z1), (gx, y1, z1)]
        )
        add_uv_quad(stage, f"{pfx}_glass", pts, m_sky)
        mx = gx + facing * 0.022
        for i in range(5):
            add_box(stage, f"{pfx}_mv_{i}", (mx, y0 + i * (span / 4), cz), (0.045, 0.045, h + 0.04), m_fr)
        for j, zz in enumerate((z0, z0 + h * 0.52, z1)):
            add_box(stage, f"{pfx}_mh_{j}", (mx, 0.0, zz), (0.045, span + 0.04, 0.045), m_fr)
        return
    gy, x0, x1 = wall_coord + facing * 0.025, -0.3 - span / 2, -0.3 + span / 2
    pts = (
        [(x0, gy, z0), (x1, gy, z0), (x1, gy, z1), (x0, gy, z1)]
        if facing > 0
        else [(x1, gy, z0), (x0, gy, z0), (x0, gy, z1), (x1, gy, z1)]
    )
    add_uv_quad(stage, f"{pfx}_glass", pts, m_sky)
    my = gy + facing * 0.022
    for i in range(5):
        add_box(stage, f"{pfx}_mv_{i}", (x0 + i * (span / 4), my, cz), (0.045, 0.045, h + 0.04), m_fr)
    for j, zz in enumerate((z0, z1)):
        add_box(stage, f"{pfx}_mh_{j}", (-0.3, my, zz), (span + 0.04, 0.045, 0.045), m_fr)


def build_hedge_row(
    stage, ml: MatLib, pfx: str, wall_x: float, facing: int, y0: float = -2.4, y1: float = 2.4, h: float = 0.68
):
    """Trimmed architectural boxwood garden hedge with dappled leaf texture + cedar garden fence slats."""
    m_fol = ml.uv_image("hedge_fol", ml.proc["foliage_hedge"], roughness=0.86, tile_uv=(3.0, 3.0), project_world=True)
    m_wood = ml.world("hedge_fen", folder="Wood048", tint=(0.90, 0.78, 0.62), roughness=0.66, tile_m=1.1, bump=0.28)
    fx, cx, cy, span = wall_x + facing * 0.08, wall_x + facing * 0.24, 0.5 * (y0 + y1), y1 - y0
    for i in range(4):
        add_box(stage, f"{pfx}_fen_{i}", (fx, cy, 0.12 + i * 0.14), (0.024, span, 0.11), m_wood)
    add_box(stage, f"{pfx}_box", (cx, cy, h * 0.48), (0.28, span, h * 0.96), m_fol)
    add_box(stage, f"{pfx}_crown", (cx, cy, h * 0.95), (0.24, span - 0.04, 0.06), m_fol)


def _jitter_k(base_k: float, ctx: BuildCtx) -> float:
    lt = ctx.lighting
    if lt is None:
        return float(base_k)
    lo, hi = getattr(lt, "kelvin_range", (3500.0, 6200.0))
    return max(float(lo), min(float(hi), float(base_k) + float(lt.kelvin_delta)))


def _jitter_w(watts: float, ctx: BuildCtx) -> float:
    lt = ctx.lighting
    return float(watts) * (1.0 if lt is None else float(lt.intensity_scale))


def _az_deg(ctx: BuildCtx) -> float:
    return 0.0 if ctx.lighting is None else float(ctx.lighting.azimuth_deg)


def _rotate_xy_clamped(pos_xy: tuple[float, float], room: dict[str, float], az_deg: float) -> tuple[float, float]:
    if abs(az_deg) < 1e-4:
        return pos_xy
    cx, cy = 0.5 * (room["x0"] + room["x1"]), 0.5 * (room["y0"] + room["y1"])
    rad = math.radians(az_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx, dy = pos_xy[0] - cx, pos_xy[1] - cy
    nx = max(room["x0"] + 0.16, min(room["x1"] - 0.16, cx + dx * ca - dy * sa))
    ny = max(room["y0"] + 0.16, min(room["y1"] - 0.16, cy + dx * sa + dy * ca))
    return (nx, ny)


def build_outdoor_sky_enclosure(
    ctx: BuildCtx,
    sky_key: str = "sky_clear",
    sun_rot=(-42.0, 26.0, 0.0),
    sun_kelvin: float = 5400.0,
    sun_int: float = 1450.0,
):
    """Open-air outdoor sky shell inside Exo 5m far clip + directional sun + sky fill (lighting-jitter aware)."""
    stage, ml, room = ctx.stage, ctx.ml, ctx.room
    x0, x1, y0, y1, h = room["x0"], room["x1"], room["y0"], room["y1"], room["h"]
    m_sky = ml.uv_image(f"outsky_{sky_key}", ml.proc[sky_key], roughness=0.95, specular=0.0, emissive_intensity=5.2)
    m_zenith = ml.solid(f"zen_{sky_key}", (0.50, 0.74, 0.96), roughness=0.95, specular=0.0, emissive=5.2)
    hz = h + 0.8
    sky_walls = {
        "sky_px": [(x1, y1, 0.0), (x1, y0, 0.0), (x1, y0, hz), (x1, y1, hz)],
        "sky_nx": [(x0, y0, 0.0), (x0, y1, 0.0), (x0, y1, hz), (x0, y0, hz)],
        "sky_ny": [(x1, y0, 0.0), (x0, y0, 0.0), (x0, y0, hz), (x1, y0, hz)],
        "sky_py": [(x0, y1, 0.0), (x1, y1, 0.0), (x1, y1, hz), (x0, y1, hz)],
    }
    for nm, pts in sky_walls.items():
        add_uv_quad(stage, ctx.p(nm), pts, m_sky)
    add_uv_quad(stage, ctx.p("sky_top"), [(x0, y0, hz), (x0, y1, hz), (x1, y1, hz), (x1, y0, hz)], m_zenith)
    az = _az_deg(ctx)
    s_k = _jitter_k(sun_kelvin, ctx)
    sky_k = _jitter_k(6100.0, ctx)
    add_distant_sun(
        stage,
        ctx.sun_path,
        intensity=_jitter_w(sun_int, ctx),
        kelvin=s_k,
        rot_xyz=(sun_rot[0], sun_rot[1], sun_rot[2] + az),
        angle=2.4,
    )
    for idx, (lx, ly) in enumerate(((-2.0, -1.2), (-2.0, 1.2), (-0.4, -1.2), (-0.4, 1.2), (1.1, -1.2), (1.1, 1.2))):
        add_rect_light(
            stage, ctx.lp(f"sky_{idx}"), (lx, ly, h + 0.45), (1.8, 1.3), watts=_jitter_w(138.0, ctx), kelvin=sky_k
        )
    bx, by = _rotate_xy_clamped((0.0, y1 - 0.18), room, az)
    add_rect_light(
        stage,
        ctx.lp("sun_bounce_py"),
        (bx, by, 1.55),
        (3.4, 1.6),
        watts=_jitter_w(260.0, ctx),
        kelvin=s_k,
        rot_xyz=(-70.0, 0.0, az),
    )


def _add_side_rect(
    ctx: BuildCtx,
    name: str,
    xy: tuple[float, float],
    z: float,
    size,
    watts: float,
    kelvin: float,
    rot_x: float,
    *,
    jitter_az: bool,
) -> None:
    az = _az_deg(ctx) if jitter_az else 0.0
    px, py = _rotate_xy_clamped(xy, ctx.room, az) if jitter_az else xy
    add_rect_light(
        ctx.stage, ctx.lp(name), (px, py, z), size, watts=_jitter_w(watts, ctx), kelvin=kelvin, rot_xyz=(rot_x, 0.0, az)
    )


def build_indoor_lights(
    ctx: BuildCtx,
    *,
    style: str = "nordic",
    key_k: float = 5000.0,
    fill_k: float = 5400.0,
    key_w: float = 310.0,
    sky_w: float = 78.0,
    key_side: str = "py",
):
    """Calibrated interior daylight / architectural LED lighting rigs (lighting-jitter aware)."""
    stage, room = ctx.stage, ctx.room
    y0, y1, h = room["y0"], room["y1"], room["h"]
    kk, fk = _jitter_k(key_k, ctx), _jitter_k(fill_k, ctx)
    if style == "linear_lab":
        for idx, ly in enumerate((-1.35, 0.0, 1.35)):
            add_rect_light(
                stage, ctx.lp(f"lin_{idx}"), (-0.5, ly, h - 0.015), (3.6, 0.34), watts=_jitter_w(122.0, ctx), kelvin=kk
            )
        _add_side_rect(ctx, "clere_py", (-0.2, y1 - 0.14), 2.05, (3.2, 0.72), 185.0, fk, -68.0, jitter_az=True)
        _add_side_rect(ctx, "clere_ny", (-0.2, y0 + 0.14), 2.05, (2.6, 0.62), 95.0, fk, 68.0, jitter_az=False)
    elif style == "highbay_factory":
        for idx, (lx, ly) in enumerate(((-2.2, -1.1), (-2.2, 1.1), (-0.5, -1.1), (-0.5, 1.1), (1.1, -1.1), (1.1, 1.1))):
            add_rect_light(
                stage, ctx.lp(f"hb_{idx}"), (lx, ly, h - 0.02), (1.35, 0.42), watts=_jitter_w(112.0, ctx), kelvin=kk
            )
        _add_side_rect(ctx, "side_fill", (0.0, y1 - 0.14), 1.75, (3.0, 0.90), 165.0, fk, -70.0, jitter_az=True)
    elif style == "gallery_3pt":
        add_rect_light(
            stage, ctx.lp("top_soft"), (-0.3, 0.0, h - 0.015), (2.6, 2.0), watts=_jitter_w(220.0, ctx), kelvin=kk
        )
        _add_side_rect(ctx, "key_py", (0.1, y1 - 0.14), 1.55, (2.4, 1.6), 260.0, kk, -72.0, jitter_az=True)
        _add_side_rect(ctx, "fill_ny", (-0.6, y0 + 0.14), 1.55, (2.2, 1.4), 115.0, fk, 72.0, jitter_az=False)
    else:
        base_xy = (-0.1, y1 - 0.14) if key_side == "py" else (-0.1, y0 + 0.14)
        _add_side_rect(
            ctx, "win_key", base_xy, 1.50, (2.6, 1.65), key_w, kk, -72.0 if key_side == "py" else 72.0, jitter_az=True
        )
        for idx, (lx, ly) in enumerate(((-1.8, -1.1), (-1.8, 1.1), (-0.4, -1.1), (-0.4, 1.1), (1.0, -1.1), (1.0, 1.1))):
            add_rect_light(
                stage, ctx.lp(f"sky_{idx}"), (lx, ly, h - 0.015), (1.25, 0.75), watts=_jitter_w(sky_w, ctx), kelvin=fk
            )
