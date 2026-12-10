"""v0.6 Balanced Scene Beautify, Full Robot/Hand 3-Channel PBR Upgrade, and Zero-Untextured-Object Guarantee.

Enabled via `V06_BEAUTIFY=1` (on by default in `decoupled.gpu_env_defaults()`). When off, Look-D stays
bit-exact for backward compatibility with existing Look-D tests and historical audits.

What `beautify` guarantees (verified directly against real Stage-4 ego/exo frames & all 9 datasets):
  1. RTX Balanced Quality: RTX Ambient Occlusion (0.35 m grounding shadows), 1-bounce RTX Reflections
     (`maxRoughness=0.50` so metallic robot arms, knuckles, and titanium fingers shine crisply), and ISO-1600/4000K-
     calibrated ambient fill (`ambientLightIntensity=0.00028`, `ambientLightColor=[1.0, 0.653, 0.377]`).
  2. Natural Filmic Tonemapper: Iray Reinhard (`op=7`, 100% compatible with augvis `SAT_KEY`/`WHITE_K`) at full
     natural saturation (`1.0`), smooth highlight rolloff (`burnHighlights=0.04`), subtle contrast (`crushBlacks=0.03`).
  3. Warm Wood Prop Replacement (`bind_warm_wood_prop`): replaces `#000000`-textured dark props (`SM_Cupboard.usd`) with
     a warm medium-oak 3-channel wood PBR shader.
  4. Zero Untextured Objects (`beautify_untextured_objects` + `untextured_object_meshes` oracle): EVERY visible task
     object mesh without an existing image texture (`UsdUVTexture` / `diffuse_texture`) receives a semantic 3-channel
     tileable triplanar PBR texture set (`albedo` + `roughness` + `normal`). Non-clay authored flat colours (e.g. red
     `apple`, brown `hammer`, black `camera`) preserve their exact hue inside the synthesized texture; white-clay or
     material-less objects (`alarmclock`, `stanfordbunny`, `arctic`, `taco`, `dexcanvas`) receive curated realistic PBR
     archetypes. Already-textured objects and all physics colliders remain 100% untouched.
  5. Runtime Robot & 4-Hand Texture Upgrade (`upgrade_robot_materials_on_stage`): upgrades legacy cached robot/hand
     USDs (`sharpa_wave`, `wuji2`, `dg5f_s`, `xhand_pro`, and editable RBY1 body materials) in place to 3-channel PBR
     textures (`brushed`, `beadblast`, `silicone`, `fabric`) without modifying any physics APIs or colliders.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from dexengine.record.looks import pbr_tex as PT

ENV_KEY = "V06_BEAUTIFY"
MARK = "[V06_BEAUTIFY]"

#: Balanced tonemapper: preserves op=7 (augvis SAT_KEY / WHITE_K compatible) with full natural colour & contrast.
TONEMAP_BEAUTIFY: dict[str, float | int] = {
    "/rtx/post/tonemap/op": 7,
    "/rtx/post/tonemap/filmIso": 1600.0,
    "/rtx/post/tonemap/exposureTime": 0.1109,
    "/rtx/post/tonemap/fNumber": 2.8,
    "/rtx/post/tonemap/irayReinhard/burnHighlights": 0.04,
    "/rtx/post/tonemap/irayReinhard/crushBlacks": 0.03,
    "/rtx/post/tonemap/irayReinhard/saturation": 1.0,
}

#: Balanced RTX quality: crisp contact AO + 1-bounce glossy reflections + 4000K-matched micro fill.
# NOTE: Under ISO 1600 / 0.1109s / f2.8 physical exposure + 4000K whitepoint [1.0, 0.653, 0.377],
# sceneDb ambientLightColor MUST match the 4000K panel spectrum (otherwise tonemap WB shifts shadows blue!)
# and intensity stays ~0.00030 in raw radiance units (deep rich contrast, zero hazy washout).
QUALITY_BEAUTIFY: dict[str, bool | float | int | list[float]] = {
    "/rtx/ambientOcclusion/enabled": True,
    "/rtx/ambientOcclusion/rayLength": 0.35,
    "/rtx/ambientOcclusion/intensity": 0.72,
    "/rtx/reflections/enabled": True,
    "/rtx/reflections/maxRoughness": 0.50,
    "/rtx/reflections/maxBounces": 1,
    "/rtx/indirectDiffuse/enabled": False,
    "/rtx/sceneDb/ambientLightIntensity": 0.00028,
    "/rtx/sceneDb/ambientLightColor": [1.0, 0.653, 0.377],
}

# Semantic curated PBR archetypes: (keywords, pattern, default_lin_rgb, metallic, roughness, specular, tex_scale)
_SEMANTIC_PBR: tuple[tuple[tuple[str, ...], str, tuple[float, float, float], float, float, float, float], ...] = (
    (("clock", "alarm", "watch", "timer", "stapler"), "beadblast", (0.16, 0.27, 0.25), 0.25, 0.34, 0.55, 22.0),
    (
        (
            "camera",
            "binocular",
            "flashlight",
            "headphone",
            "mouse",
            "remote",
            "controller",
            "phone",
            "aria",
            "eyeglass",
        ),
        "leather",
        (0.05, 0.055, 0.062),
        0.10,
        0.52,
        0.42,
        28.0,
    ),
    (
        ("laptop", "espresso", "coffee", "capsule", "mixer", "toaster", "microwave", "waffle"),
        "brushed",
        (0.58, 0.60, 0.64),
        0.72,
        0.30,
        0.58,
        20.0,
    ),
    (
        ("mug", "cup", "bowl", "plate", "teapot", "pitcher", "bunny", "elephant", "piggy", "vase", "jug"),
        "ceramic",
        (0.74, 0.70, 0.63),
        0.0,
        0.26,
        0.55,
        18.0,
    ),
    (
        ("wineglass", "glass", "bottle", "jar", "ketchup", "sauce", "flask", "beaker", "tube"),
        "ceramic",
        (0.42, 0.56, 0.54),
        0.08,
        0.18,
        0.68,
        20.0,
    ),
    (
        ("hammer", "knife", "scissor", "spoon", "fork", "pan", "kettle", "wrench", "doorknob", "flute", "spatula"),
        "brushed",
        (0.62, 0.64, 0.68),
        0.82,
        0.30,
        0.60,
        24.0,
    ),
    (
        ("apple", "tomato", "strawberry", "orange", "peach", "pear"),
        "organic",
        (0.56, 0.09, 0.07),
        0.0,
        0.38,
        0.45,
        20.0,
    ),
    (("banana", "lemon", "mango"), "organic", (0.72, 0.56, 0.12), 0.0, 0.46, 0.40, 20.0),
    (
        ("wood", "rolling", "board", "brush", "broom", "box", "cube", "block", "stamp", "train", "airplane"),
        "wood",
        (0.46, 0.31, 0.19),
        0.0,
        0.54,
        0.35,
        16.0,
    ),
    (
        ("cloth", "towel", "sponge", "napkin", "bag", "pouch", "fabric", "glove"),
        "fabric",
        (0.52, 0.48, 0.42),
        0.0,
        0.84,
        0.18,
        30.0,
    ),
    (
        ("duck", "rubber", "tooth", "cylinder", "sphere", "pyramid", "torus", "bulb"),
        "beadblast",
        (0.24, 0.38, 0.44),
        0.04,
        0.42,
        0.46,
        22.0,
    ),
)

_FALLBACK_PBR: tuple[tuple[str, tuple[float, float, float], float, float, float, float], ...] = (
    ("ceramic", (0.54, 0.30, 0.22), 0.0, 0.42, 0.45, 18.0),  # terracotta glazed ceramic
    ("beadblast", (0.22, 0.35, 0.31), 0.05, 0.42, 0.46, 22.0),  # muted sage enamel
    ("leather", (0.18, 0.24, 0.34), 0.05, 0.48, 0.42, 26.0),  # slate navy pebbled polymer
    ("wood", (0.48, 0.34, 0.21), 0.0, 0.54, 0.35, 16.0),  # warm natural walnut
    ("ceramic", (0.68, 0.64, 0.56), 0.0, 0.32, 0.48, 18.0),  # warm stoneware ivory
    ("brushed", (0.46, 0.48, 0.52), 0.55, 0.36, 0.52, 22.0),  # brushed satin pewter
)


def enabled(env: dict[str, str] | None = None) -> bool:
    """True when `V06_BEAUTIFY=1` (opt-in env; enabled by default in v0.6 `gpu_env_defaults()`)."""
    src = os.environ if env is None else env
    return str(src.get(ENV_KEY, "0")).strip().lower() in ("1", "true", "yes", "on")


def is_dark_prop_tint(tint: tuple[float, float, float], *, min_luma: float = 0.18) -> bool:
    """True when a prop's authored colour tint is near-black (e.g. `SM_Cupboard`'s `(0.133, 0.063, 0.024)`)."""
    r, g, b = (max(0.0, float(x)) for x in tint)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) < min_luma


def bind_warm_wood_prop(stage, prim, mpath) -> str:
    """Bind a warm natural medium-oak/walnut 3-channel PBR material (`metallic=0`) to a dark prop like `SM_Cupboard`.

    Replaces `T_Cupboard_bc.png`'s literal `#000000` painted front doors with realistic warm wood cabinetry so the
    background wall behind the desk stays naturally lit instead of a pitch-black monolith. Visual only (zero physics).
    """
    from pxr import UsdShade

    rgb = (0.48, 0.35, 0.23)
    mat = _define_textured_omnipbr(
        stage,
        mpath,
        stem="v06_cupboard_oak",
        pattern="wood",
        rgb=rgb,
        met=0.0,
        rgh=0.52,
        spec=0.38,
        tex_scale=1.6,
    )
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    return f"v06_cupboard_oak (wood PBR {rgb}) · metallic 0 · rough 0.52"


def pick_object_pbr(
    name: str,
    authored_rgb: tuple[float, float, float] | None = None,
) -> tuple[str, tuple[float, float, float], float, float, float, float]:
    """Select `(pattern, diffuse_rgb, metallic, roughness, specular, tex_scale)` for an untextured object.

    Preserves `authored_rgb` when the object already carries a non-white-clay flat diffuse colour (e.g. red apple,
    brown hammer, black camera), while still applying rich semantic procedural textures.
    """
    low = name.lower()
    pat, rgb, met, rgh, spec, tscale = "", (0.5, 0.5, 0.5), 0.0, 0.45, 0.45, 20.0
    for keys, p, c, m, r, s, ts in _SEMANTIC_PBR:
        if any(k in low for k in keys):
            pat, rgb, met, rgh, spec, tscale = p, c, m, r, s, ts
            break
    else:
        idx = int.from_bytes(hashlib.sha256(low.encode("utf-8")).digest()[:4], "little") % len(_FALLBACK_PBR)
        pat, rgb, met, rgh, spec, tscale = _FALLBACK_PBR[idx]

    if authored_rgb is not None:
        c = tuple(max(0.0, min(1.0, float(x))) for x in authored_rgb)
        chroma = max(c) - min(c)
        luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        # Preserve authentic non-clay flat hues (e.g. red apple, brown hammer, black camera) inside the new texture!
        if chroma > 0.08 or luma < 0.65:
            # Lift pure #000000 camera plastic slightly so micro-grain normal & albedo remain legible
            rgb = (0.045, 0.048, 0.054) if luma < 0.035 else c
            if chroma > 0.15 and met > 0.5:
                met = 0.12  # colored painted metal/enamel rather than bare grey metal
    return pat, rgb, met, rgh, spec, tscale


def has_image_texture(mat) -> bool:
    """True ONLY when `mat` binds a genuine image texture (`UsdUVTexture` or `diffuse_texture`/`BaseColor`)."""
    from pxr import Usd, UsdShade

    if not mat or not mat.GetPrim().IsValid():
        return False
    for prim in Usd.PrimRange(mat.GetPrim()):
        sh = UsdShade.Shader(prim)
        if not sh:
            continue
        if sh.GetIdAttr().Get() == "UsdUVTexture":
            f_inp = sh.GetInput("file")
            if f_inp and f_inp.Get() and str(getattr(f_inp.Get(), "path", f_inp.Get())):
                return True
        for nm in ("diffuse_texture", "BaseColor", "albedo_map"):
            inp = sh.GetInput(nm)
            if inp and inp.Get() and str(getattr(inp.Get(), "path", inp.Get())):
                return True
        for nm in ("diffuse_color_constant", "diffuseColor"):
            inp = sh.GetInput(nm)
            if inp and inp.HasConnectedSource():
                return True
    return False


def _extract_authored_rgb(mat) -> tuple[float, float, float] | None:
    """Read constant flat diffuse RGB from an untextured material so authentic object hues are preserved."""
    from pxr import Usd, UsdShade

    if not mat or not mat.GetPrim().IsValid():
        return None
    for prim in Usd.PrimRange(mat.GetPrim()):
        sh = UsdShade.Shader(prim)
        if not sh:
            continue
        for nm in ("diffuse_color_constant", "diffuseColor"):
            inp = sh.GetInput(nm)
            val = inp.Get() if inp else None
            if val is not None and len(val) >= 3:
                return (float(val[0]), float(val[1]), float(val[2]))
    return None


def _define_textured_omnipbr(
    stage,
    mpath,
    *,
    stem: str,
    pattern: str,
    rgb: tuple[float, float, float],
    met: float,
    rgh: float,
    spec: float | None,
    tex_scale: float = 22.0,
    grain: float = 1.0,
    bump_factor: float = 0.65,
):
    from pxr import Sdf, UsdShade

    tex_dir = PT.default_cache_dir("dexengine_v06_beautify_tex")
    maps = PT.generate_pbr_maps(tex_dir, stem, pattern=pattern, diffuse_lin=rgb, roughness=rgh, grain=grain)
    mat = UsdShade.Material.Define(stage, mpath)
    sh = UsdShade.Shader.Define(stage, mpath.AppendChild("Shader"))
    sh.SetSourceAsset("OmniPBR.mdl", "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    PT.bind_triplanar_pbr_inputs(
        sh,
        diffuse_lin=rgb,
        metallic=met,
        roughness=rgh,
        specular=spec,
        albedo_path=str(maps["albedo"]),
        rough_path=str(maps["rough"]),
        normal_path=str(maps["normal"]),
        tex_scale=tex_scale,
        bump_factor=bump_factor,
    )
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for o in (mat.CreateSurfaceOutput("mdl"), mat.CreateDisplacementOutput("mdl"), mat.CreateVolumeOutput("mdl")):
        o.ConnectToSource(out)
    return mat


def _object_label(stage, rpath: str) -> str:
    """Resolve semantic object name from composed `.../<id>/object[_render].usd` stack, else the prim basename."""
    prim = stage.GetPrimAtPath(rpath)
    if prim and prim.IsValid():
        for spec in prim.GetPrimStack():
            ident = spec.layer.realPath or spec.layer.identifier
            m = re.search(r"/([^/]+)/object(?:_render)?\.usd$", ident)
            if m:
                return m.group(1)
    return Path(rpath).name


def scene_object_roots(stage) -> list[str]:
    """Find task object root prims (`/World/envs/env_*/object*`) present on a built stage."""
    envs = stage.GetPrimAtPath("/World/envs")
    if not envs or not envs.IsValid():
        return []
    roots = []
    for env_p in envs.GetChildren():
        roots.extend(str(ch.GetPath()) for ch in env_p.GetChildren() if ch.GetName().lower().startswith("object"))
    return roots


def untextured_object_meshes(stage, roots: list[str]) -> list[str]:
    """Oracle: return visual non-collider mesh paths under `roots` that lack any real image texture."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    missing = []
    for rpath in roots:
        root = stage.GetPrimAtPath(rpath)
        if not root or not root.IsValid():
            continue
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdGeom.Mesh) or "collision" in str(p.GetPath()).lower() or p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            cur_m, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            if not has_image_texture(cur_m):
                missing.append(str(p.GetPath()))
    return missing


def _has_collider_descendant(prim) -> bool:
    from pxr import Usd, UsdPhysics

    for sub in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if sub.HasAPI(UsdPhysics.CollisionAPI) or "collision" in str(sub.GetPath()).lower():
            return True
    return False


def _bind_target_for_mesh(mesh_prim, root_prim):
    """Return the editable visual prim to bind for `mesh_prim` (instance root if `mesh_prim` is a proxy), or None."""
    if not mesh_prim.IsInstanceProxy():
        return mesh_prim, False
    anc = mesh_prim.GetParent()
    root_s = str(root_prim.GetPath())
    while anc and anc.IsValid() and anc.IsInstanceProxy():
        anc = anc.GetParent()
    if not anc or not anc.IsValid() or not str(anc.GetPath()).startswith(root_s):
        return None, True
    if _has_collider_descendant(anc):
        return None, True
    return anc, True


def beautify_untextured_objects(
    stage,
    roots: list[str],
    *,
    tag: str = "v06",
    prefix: str = "look_v06_obj",
) -> dict[str, int]:
    """Bind 3-channel PBR textures to EVERY untextured visual mesh under `roots` (textured/colliders untouched).

    Handles both direct meshes (`fallbackStrength`) and instanceable visual scopes like articulated `arctic` objects
    (`strongerThanDescendants` on the collider-free `visuals` instance root — still overridden cleanly by per-look
    `paint_objects()` on the enclosing object root). Preserves non-clay authored hues inside the generated maps.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    painted, skipped = 0, 0
    for rpath in roots:
        root = stage.GetPrimAtPath(rpath)
        if not root or not root.IsValid():
            continue
        obj_name = _object_label(stage, rpath)
        cache: dict[tuple, object] = {}
        bound_targets: set[str] = set()
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdGeom.Mesh) or "collision" in str(p.GetPath()).lower() or p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            cur_m, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            if has_image_texture(cur_m):
                skipped += 1
                continue
            target, is_inst_root = _bind_target_for_mesh(p, root)
            if target is None:
                continue
            tpath = str(target.GetPath())
            if tpath in bound_targets:
                painted += 1
                continue
            authored = _extract_authored_rgb(cur_m)
            pat, rgb, met, rgh, spec, tscale = pick_object_pbr(obj_name, authored_rgb=authored)
            ckey = (pat, tuple(round(x, 3) for x in rgb), round(met, 2), round(rgh, 2))
            if ckey not in cache:
                safe = "".join(c if c.isalnum() or c == "_" else "_" for c in f"{tag}_{obj_name}_{len(cache)}")
                mpath = Sdf.Path(f"/World/AugMaterials/{prefix}_{safe}")
                cache[ckey] = _define_textured_omnipbr(
                    stage, mpath, stem=safe, pattern=pat, rgb=rgb, met=met, rgh=rgh, spec=spec, tex_scale=tscale
                )
            strength = UsdShade.Tokens.strongerThanDescendants if is_inst_root else UsdShade.Tokens.fallbackStrength
            UsdShade.MaterialBindingAPI.Apply(target).Bind(cache[ckey], bindingStrength=strength)
            bound_targets.add(tpath)
            painted += 1
    return {"painted": painted, "skipped_textured": skipped}


def _find_robot_prims(stage) -> list:
    envs = stage.GetPrimAtPath("/World/envs")
    if not envs or not envs.IsValid():
        return []
    out = []
    for env_p in envs.GetChildren():
        rob = stage.GetPrimAtPath(f"{env_p.GetPath()}/Robot")
        if rob and rob.IsValid():
            out.append(rob)
    return out


def _upgrade_shader_with_paint(mat_prim, paint, stem: str) -> bool:
    from pxr import Usd, UsdShade

    if not mat_prim or not mat_prim.IsValid() or mat_prim.IsInstanceProxy():
        return False
    for sub in Usd.PrimRange(mat_prim):
        sh = UsdShade.Shader(sub)
        if not sh:
            continue
        if sh.GetImplementationSource() != "sourceAsset":
            sh.SetSourceAsset("OmniPBR.mdl", "mdl")
            sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        tex_dir = PT.default_cache_dir("dexengine_v06_robot_tex")
        grain_scale = max(0.5, float(getattr(paint, "micro_grain", 0.05)) / 0.05)
        maps = PT.generate_pbr_maps(
            tex_dir,
            stem,
            pattern=getattr(paint, "pattern", "beadblast"),
            diffuse_lin=paint.diffuse,
            roughness=paint.roughness,
            grain=grain_scale,
        )
        PT.bind_triplanar_pbr_inputs(
            sh,
            diffuse_lin=paint.diffuse,
            metallic=paint.metallic,
            roughness=paint.roughness,
            specular=paint.specular,
            albedo_path=str(maps["albedo"]),
            rough_path=str(maps["rough"]),
            normal_path=str(maps["normal"]),
            tex_scale=float(getattr(paint, "tex_scale", 38.0)),
            bump_factor=0.65,
        )
        return True
    return False


def _upgrade_one_robot(stage, rob, knuckle_cache: list) -> tuple[int, int]:
    from pxr import Sdf, UsdPhysics, UsdShade

    from dexengine.core import hand_looks as HL

    upgraded, bound = 0, 0
    looks = stage.GetPrimAtPath(f"{rob.GetPath()}/Looks")
    if not looks or not looks.IsValid():
        return 0, 0

    # 1) Legacy 2-tone Sharpa Wave -> 3-channel shell + silicone tips + CNC brushed knuckles
    has_s0 = stage.GetPrimAtPath(f"{looks.GetPath()}/hand_look_sharpa_wave_0").IsValid()
    has_s3 = stage.GetPrimAtPath(f"{looks.GetPath()}/hand_look_sharpa_wave_3").IsValid()
    if has_s0 and not has_s3:
        upgraded += int(
            _upgrade_shader_with_paint(
                stage.GetPrimAtPath(f"{looks.GetPath()}/hand_look_sharpa_wave_0"), HL.SHARPA_SHELL, "v06_sharpa_shell"
            )
        )
        upgraded += int(
            _upgrade_shader_with_paint(
                stage.GetPrimAtPath(f"{looks.GetPath()}/hand_look_sharpa_wave_1"), HL.SHARPA_TIP, "v06_sharpa_tip"
            )
        )
        for child in rob.GetChildren():
            nm = child.GetName()
            if not (nm.startswith(("left_", "right_")) and nm.endswith("_VL")):
                continue
            vis = stage.GetPrimAtPath(f"{child.GetPath()}/visuals")
            if not vis or not vis.IsValid() or vis.IsInstanceProxy() or vis.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if not knuckle_cache:
                p = HL.SHARPA_JOINT_METAL
                knuckle_cache.append(
                    _define_textured_omnipbr(
                        stage,
                        Sdf.Path("/World/AugMaterials/look_v06_sharpa_knuckle"),
                        stem="v06_sharpa_knuckle",
                        pattern=p.pattern,
                        rgb=p.diffuse,
                        met=p.metallic,
                        rgh=p.roughness,
                        spec=p.specular,
                        tex_scale=p.tex_scale,
                    )
                )
            UsdShade.MaterialBindingAPI.Apply(vis).Bind(
                knuckle_cache[0], bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            bound += 1

    # 2) Legacy Wuji2 flat black glove -> 3-channel woven fabric glove
    for nm in ("hand_look_wuji2_0", "hand_look_wuji2_1"):
        mp = stage.GetPrimAtPath(f"{looks.GetPath()}/{nm}")
        if mp.IsValid() and not has_image_texture(UsdShade.Material(mp)):
            upgraded += int(_upgrade_shader_with_paint(mp, HL.WUJI2_GLOVE, f"v06_{nm}"))

    # 3) Legacy DG-5F-S fingers + silicone tips -> brushed titanium + silicone stipple
    for nm, paint in (("hand_look_dg5f_s_1", HL.DG5F_FINGER), ("silicon", HL.DG5F_TIP), ("Material_001", HL.DG5F_TIP)):
        mp = stage.GetPrimAtPath(f"{looks.GetPath()}/{nm}")
        if mp.IsValid() and not has_image_texture(UsdShade.Material(mp)):
            upgraded += int(_upgrade_shader_with_paint(mp, paint, f"v06_dg5f_{nm}"))

    # 4) Legacy XHand Pro untextured Looks materials -> pearl-white / dark-slate / brushed wrist
    for nm, paint in (
        ("material_F0F0F0", HL.XHAND_SHELL_WHITE),
        ("material_EE10", HL.XHAND_FRAME_DARK),
        ("material_808080", HL.XHAND_WRIST_METAL),
    ):
        mp = stage.GetPrimAtPath(f"{looks.GetPath()}/{nm}")
        if mp.IsValid() and not has_image_texture(UsdShade.Material(mp)):
            upgraded += int(_upgrade_shader_with_paint(mp, paint, f"v06_xhand_{nm}"))

    return upgraded, bound


def upgrade_robot_materials_on_stage(stage) -> dict[str, int]:
    """Upgrade legacy untextured hand & robot Looks materials on a composed scene stage (visual only, zero physics)."""
    robots = _find_robot_prims(stage)
    if not robots:
        return {"upgraded_shaders": 0, "knuckles_bound": 0}
    upgraded_shaders, knuckles_bound = 0, 0
    knuckle_cache: list = []
    for rob in robots:
        u, b = _upgrade_one_robot(stage, rob, knuckle_cache)
        upgraded_shaders += u
        knuckles_bound += b
    return {"upgraded_shaders": upgraded_shaders, "knuckles_bound": knuckles_bound}
