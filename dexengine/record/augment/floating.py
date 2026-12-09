"""Placement augment on the floating hand (``DEXENGINE_ARM=floating``): the rules that differ from the arm.

Variant (the same as the arm): a rigid shift (dx, dy, dyaw) of the scene + the active hands' reference on the desk plane
(augment.place_src make_variant · canonical rigid_pl), relative to the fixed virtual RB-Y1 (it supplies the cameras
only: no arm, no torso, no reach). Cell counts, the region, the admit ladder and the farthest-point ranking are
policy.py's, unchanged (arm-agnostic). What the floating hand does not have, and what replaces it:
  base      the variant moves the canonical FINAL tree (trajectory_kinematic.npz): the floating world has no arm IK
            and no arm-limit retime, so the tree the policy trained on is the tree the variant shifts
            (base_kin; the arm moves the tree its IK saw, before retime and cross repair).
  bake      body + wrist caches only (bake_steps): no ik (stage_dp), no xr (arm cross repair), no retime. A rigid shift
            keeps the time axis.
  speed     rigid shifts keep wrist and finger speeds exactly, so the floating speed gate is (1) the fingers against
            the finger budget (the arm gate's finger half: hand_surface.finger_budget · stretch.frame_ratio ·
            gate GATE_SPEED_P99_MAX) and (2) the wrist speed invariance oracle: the variant wrist cache's linear and
            angular frame speeds equal the canonical clip's (WRIST_SPEED_TOL_*). No wrist speed number is invented;
            the canonical clip's wrist already passed the floating Stage 1/2.
  collision desk overhang (place_src _desk_last, shared) · hand / object / desk / support · hands crossing: the
            post-gate terms POST_TERMS (no torso). The geometric pre-check needs a floating final guard
            (wrist pose + fingers instead of arm q) from dexengine.placement — collision_check dies by name until it
            is wired (GUARD_ATTR).
  view      no floating rule here: the off-screen rule is the shared one (render.fov: the orig-round render
            session's ego left-eye pose + window points -> predict; acceptance = the measured vis_strict of
            record.episodes.choose_rows). It is arm-agnostic; for the floating hand the ego camera comes from the
            virtual RB-Y1 rig (dexengine.record.render), so no second visibility path is added.
Markers: ``[AUG_FLOAT] …``.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np

from dexengine.core import floating as FL

MARK = "[AUG_FLOAT]"
#: post-gate terms of the floating hand (policy.POST_TERMS without the torso: the floating hand has none)
POST_TERMS = ("desk", "support", "cross")
#: wrist speed invariance tolerances per frame (float32 caches): linear m · angular rad
WRIST_SPEED_TOL_M = 1e-5
WRIST_SPEED_TOL_RAD = 1e-4
#: dexengine.placement attribute that checks one floating tree (wrist poses + fingers vs desk / support / other hand)
GUARD_MODULE, GUARD_ATTR = "dexengine.placement.final_guard", "check_floating"


def on(arm: str) -> bool:
    """Is the augmented arm the floating hand (core.floating.is_floating)?"""
    return FL.is_floating(arm)


def tree_arm(arm: str) -> str:
    """The arm whose data world (trees, wrist caches, placements) the augment reads — core.floating.data_world_arm (the
    floating hand reads its own data world; an arm reads itself)."""
    return FL.data_world_arm(arm)


def base_kin(tree: Path) -> tuple[dict, bool, str]:
    """(arrays, xr ran, source name) of the floating base: the canonical final tree as it is (module doc)."""
    f = Path(tree) / "0/trajectory_kinematic.npz"
    if not f.is_file():
        raise SystemExit(f"{MARK} {Path(tree).name}: {f.name} missing — not a floating tree")
    return dict(np.load(f, allow_pickle=True)), False, f.name


def bake_steps(tree: Path, wrist: dict, name: str) -> list[str]:
    """The floating bake chain of one variant: body -> wrist x2 (the arm chain's step forms; no ik · xr · retime)."""

    def w(s: str) -> str:
        return f"wrist:--data_dir,{Path(tree).parent},--output_dir,{wrist[s]},--side,{s},--sequence,{name}"

    return [f"body:{tree},-q", w("left"), w("right")]


def _frame_speeds(pos, quat) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame linear (m) and angular (rad, of the relative rotation; component order irrelevant) wrist steps."""
    p, q = np.asarray(pos, np.float64), np.asarray(quat, np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    lin = np.linalg.norm(np.diff(p, axis=0), axis=1)
    dot = np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0.0, 1.0)
    return lin, 2.0 * np.arccos(dot)


def wrist_invariance(canon: dict, var: dict) -> str:
    """'' when the variant wrist {positions, quaternions} moves at the canonical wrist's frame speeds (a rigid shift
    keeps them), else the reason."""
    if len(canon["positions"]) != len(var["positions"]):
        return f"wrist frames {len(var['positions'])} != canonical {len(canon['positions'])}"
    (lc, ac), (lv, av) = (
        _frame_speeds(canon["positions"], canon["quaternions"]),
        _frame_speeds(var["positions"], var["quaternions"]),
    )
    dl = float(np.max(np.abs(lc - lv), initial=0.0))
    da = float(np.max(np.abs(ac - av), initial=0.0))
    if dl > WRIST_SPEED_TOL_M or da > WRIST_SPEED_TOL_RAD:
        return f"wrist speed changed by the shift (lin {dl:.2e} m · ang {da:.2e} rad per frame): not a rigid shift"
    return ""


def finger_speed(fv, fbud) -> tuple[float, float, str]:
    """(p99, max, reason) of one side's fingers against the finger budget — the arm gate's finger half."""
    from dexengine.placement.retime import stretch as VST

    fv = np.asarray(fv, np.float64)
    if len(fv) < 2:
        return 0.0, 0.0, ""
    r = VST.frame_ratio(fv, fbud)
    return float(np.percentile(r, 99)), float(r.max()), ""


def speed_check(canon_w: dict, var_w: dict, fv: dict, fbud) -> tuple[bool, str, dict]:
    """Floating speed gate per active side (module doc) -> (pass, reason, {side: [p99, max]}).
    canon_w / var_w = {side: {positions, quaternions}} · fv = {side: (T, n) finger values}."""
    from dexengine.placement.gate import core as GT

    vals, why = {}, ""
    for s in var_w:
        rp, rm, fw = finger_speed(fv[s], fbud)
        vals[s] = [round(rp, 4), round(rm, 4)]
        wi = wrist_invariance(canon_w[s], var_w[s])
        if wi or fw or not rp <= GT.GATE_SPEED_P99_MAX:
            why = why or (f"{s} {wi}" if wi else f"{s} finger r_p99={rp:.2f} > {GT.GATE_SPEED_P99_MAX}")
    return not why, why, vals


def _wrist(d: Path, name: str) -> dict:
    z = np.load(Path(d) / f"{name}.npz")
    return {"positions": np.asarray(z["positions"]), "quaternions": np.asarray(z["quaternions"])}


def speed(src, shadow: Path, name: str) -> tuple[bool, str, dict]:
    """speed_check of variant `name` in the shadow root against the canonical clip (src) — place_gen.after_bake's
    floating branch."""
    from dexengine.placement.collision import hand_surface as HSF

    tree = Path(shadow) / src.trees_rel / name
    qpos = np.load(tree / "0/trajectory_kinematic.npz")["qpos"]
    fv = HSF.guard_finger_q(tree, src.hand, idle=(), qpos=qpos)
    cw = {s: _wrist(src.main / src.wrist_rel[s], src.tree_name) for s in src.active}
    vw = {s: _wrist(Path(shadow) / src.wrist_rel[s], name) for s in src.active}
    return speed_check(cw, vw, fv, HSF.finger_budget(src.hand))


def _seam(module: str, attr: str, what: str):
    try:
        fn = getattr(importlib.import_module(module), attr, None)
    except ImportError:
        fn = None
    if fn is None:
        raise SystemExit(f"{MARK} {what} is not wired: {module}.{attr} is missing (floating hand) — no silent pass")
    return fn


def collision_check(arm: str, hand: str, tree: Path, z_off: float) -> tuple[bool, str]:
    """The floating geometric collision pre-check of one tree (hand / object / desk / support · hands crossing) ->
    (ok, reason). Owner = dexengine.placement (GUARD_MODULE.GUARD_ATTR); dies by name until it exists."""
    ok, why = _seam(GUARD_MODULE, GUARD_ATTR, "the floating collision gate")(arm, hand, tree, z_off)
    return bool(ok), str(why)


def lengths(tree: Path, wrist: dict, name: str) -> tuple[int, dict]:
    """(tree rows, {side: wrist cache rows | -1 missing}) of one baked floating variant — the floating length rule
    (the arm's halfwrite_lengths compares arm IK caches the floating hand does not have)."""
    nq = len(np.load(Path(tree) / "0/trajectory_kinematic.npz")["qpos"])
    nw = {}
    for s, d in wrist.items():
        f = Path(d) / f"{name}.npz"
        nw[s] = len(np.load(f)["positions"]) if f.is_file() else -1
    return nq, nw


def length_record(rec: dict, tree: Path, wrist: dict, name: str, b: dict) -> dict:
    """rec status baked when every wrist cache has the tree's rows, else reject · why length (bake record b)."""
    nq, nw = lengths(tree, wrist, name)
    b.update(T=nq, T_pre=nq, stretch=1.0, solver=dict.fromkeys(nw, "none (floating)"))
    if any(n != nq for n in nw.values()):
        rec.update(status="reject", why="length", detail=f"qpos={nq} wrist={nw}", bake=b)
        return rec
    rec.update(status="baked", bake=b)
    return rec
