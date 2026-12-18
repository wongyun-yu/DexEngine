"""Split robot filenames shared by asset generation, retargeting and the simulator."""

import pathlib

#: Side tags: the right articulation R (with the torso) · left L. The split USD pair and the floating hand's per-side
# URDFs share them.
SPLIT_SIDE_TAGS = (("right", "R"), ("left", "L"))


def split_usd_pair(canon_usd) -> tuple[pathlib.Path, pathlib.Path]:
    """Canonical combo USD place -> ``(R usd, L usd)`` places; pure derivation.

    Rule (one copy with the generator): ``<dir>/<combo>.usd`` ->
    ``<dir>/../<combo>_split/<combo>_split_{R,L}.usd``.
    """
    src = pathlib.Path(canon_usd)
    stem = src.stem
    d = src.parent.parent / f"{stem}_split"
    right, left = (d / f"{stem}_split_{t}.usd" for _side, t in SPLIT_SIDE_TAGS)
    return right, left


def split_urdf_pair(combo_urdf) -> tuple[pathlib.Path, pathlib.Path]:
    """Combo URDF place -> the floating hand's per-side URDF ``(R, L)`` places; pure derivation. The URDFs live in **the
    same folder** (``<dir>/<combo>.urdf`` -> ``<dir>/<combo>_split_{R,L}.urdf``, keeping the depth of the relative mesh
    paths ``../../…``).
    The generator dexengine/rl/assets/make_floating_urdf.py writes through this function."""
    src = pathlib.Path(combo_urdf)
    right, left = (src.parent / f"{src.stem}_split_{t}.urdf" for _side, t in SPLIT_SIDE_TAGS)
    return right, left
