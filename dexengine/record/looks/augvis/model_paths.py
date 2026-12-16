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
