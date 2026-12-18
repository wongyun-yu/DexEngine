"""Resolve model texture paths without changing the files in the verified asset mirror."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dexengine.core.errors import InputMissingError


def model_path(source: Path) -> str:
    """Kit composes the reference in this process. Keep its anonymous layer alive for the worker."""
    layer = _local_layer(source)
    return layer.identifier if layer is not None else str(source)


@lru_cache(maxsize=64)
def _local_layer(source: Path):
    """The model set is immutable for the lifetime of a worker. Load a worker-local anonymous layer only
    when a model refers to the author's staging area or a missing EXR roughness map.
    """
    from pxr import Sdf, UsdUtils

    src = str(source)
    textures = {}
    for group in UsdUtils.ExtractExternalReferences(src):
        for path in group:
            asset = Path(path)
            if asset.parent.name != "textures":
                continue
            local = source.parent / "textures" / asset.name
            if not asset.is_absolute() and (source.parent / asset).is_file():
                continue
            if not local.is_file() and local.name.endswith("_rough_1k.exr"):
                local = local.with_suffix(".jpg")
            if not local.is_file():
                raise InputMissingError(f"[AUG_VIS] model {source.name} missing texture {asset.name}")
            textures[path] = str(local.absolute())
    if not textures:
        return None

    original = Sdf.Layer.FindOrOpen(src)
    layer = Sdf.Layer.OpenAsAnonymous(src)

    def resolve(path: str) -> str:
        if not path or path in textures:
            return textures.get(path, path)
        return Sdf.ComputeAssetPathRelativeToLayer(original, path)

    UsdUtils.ModifyAssetPaths(layer, resolve)
    print(f"[AUG_VIS] {source.name} resolved {len(textures)} packaged textures", flush=True)
    return layer


def _prune_unused_materialx(root) -> int:
    """Keep the model's effective bindings, including mesh subsets.

    The source prop can still contain MaterialX networks after we rebind it
    to OmniPBR. Kit 6 may compile these unreachable networks as well. Author
    deactivation on this temporary reference only, never in the source file.
    """
    from pxr import Usd, UsdGeom, UsdShade

    live, materials = set(), []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdShade.Material) and prim.HasAttribute("outputs:mtlx:surface"):
            materials.append(prim)
        if prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Subset):
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if material:
                live.add(material.GetPath())
    count = 0
    for prim in materials:
        if prim.GetPath() not in live and not prim.IsInstanceProxy():
            prim.SetActive(False)
            count += 1
    return count


def deactivate_replaced_materialx(root) -> None:
    """Call after the final material binding on either a distractor or a room prop."""
    from dexengine.rl import lab_api

    if lab_api.LAB3:
        count = _prune_unused_materialx(root)
        if count:
            print(f"[AUG_VIS] {root.GetPath()} deactivated {count} unused MaterialX networks", flush=True)
