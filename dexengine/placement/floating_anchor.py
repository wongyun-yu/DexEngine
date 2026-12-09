"""Stage 2 for the floating hand (`stage2_ground.sh --arm floating`): put a desk under the demonstration and bake.

The arm Stage 2 searches a placement (dx·dy·yaw·dz) the arm can reach, solves arm IK and retimes for the arm limits.
A floating hand has no arm, so none of that runs. Instead the scene anchor is computed in closed form, with a virtual
RB-Y1 standing at its canonical base pose (``floating.body_arm``), and written as the same ``<tree>.adopted.json``
the judge writes. The unchanged bake stages (bake → body → wrist, ``placement.bake.chain``) then write the tree and
the wrist tables into the floating data world (``trees/floating_<hand>/`` · ``precompute/…/floating_<hand>/``).

Anchor rule (one rule for every dataset; it dies where it cannot be applied):
  yaw  the demo's facing direction over the first FIRST_FRAMES frames after the f0 pad is turned to FACING_DEG
       (capture +y = scene +x, the direction the virtual robot faces).
         two hands in the source layout: facing = z × (right wrist − left wrist)   (horizontal)
         one hand                     : facing = wrist → that side's main object  (horizontal)
       Sign measured on 120 rby1 taco sharpa_wave trees: the placed facing of the arm path's adopted yaw has median
       0.0° and |·| p95 18° residual against FACING_DEG (the oracle test freezes those rows).
  xy   the bbox centre (scene) of the active wrists + main objects over all frames goes to (X_WORK, 0); then the shift
       is clamped so the frame-0 main objects lie inside the dataset desk box (frames.desk_bounds_dataset — the box
       the judge's desk mask uses). Objects that cannot fit die.
  z    the placement is planar (z unchanged), as on the arm path: the desk height comes from the same support stamp
       (coords.stamp_scene, called by the bake). The virtual RB-Y1 stands at the dataset's standard arm stance:
       robot_z_off = stance_z_off(dataset) = the first dz cell of search_policy.dz_cells_for(dataset) × CELL_M (the
       stance the arm judge tries first; taco −0.1925 m, adopted on 300/300 sampled arm clips), so the head cameras
       sit where they sit in the arm data (record.render.body solves the same torso pitch for it).

Marker: ``[FH_ANCHOR] <clip> rule=… yaw=… facing_src=… pivot=… d=… bbox_scene=… clamp=…``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

MARK = "[FH_ANCHOR]"
#: capture +y = scene +x (scene = Rz(−90°)·capture): the direction the (virtual) robot faces
FACING_DEG = 90.0
#: The scene x the hand + object bbox centre is moved to. No owner holds this quantity (search_policy.CENTER_SCENE
#: targets the wrist-mean pivot of some datasets only), so it is defined here once from data: the median scene x of
#: the bbox centre (both wrists + main objects, all frames) of 120 rby1_sharpa_wave taco trees as the arm path placed
#: them = −0.277 (p05 −0.353 · p95 −0.242; y median −0.013), rounded to the cm.
X_WORK = -0.28
#: frames after the f0 pad the facing is read over (0.5 s at 50 fps)
FIRST_FRAMES = 25
#: shortest horizontal vector a direction is read from (m) — below it the direction is undefined and the rule dies
MIN_SPAN = 0.02


class AnchorUndefined(ValueError):
    """The anchor rule cannot be applied to this clip (undefined direction · objects cannot fit on the desk)."""


def _dir_deg(v, what: str) -> float:
    v = np.asarray(v, float)[:2]
    n = float(np.hypot(v[0], v[1]))
    if not math.isfinite(n) or n < MIN_SPAN:
        raise AnchorUndefined(f"{MARK} {what}: horizontal length {n:.4f} m < {MIN_SPAN} — direction undefined")
    return math.degrees(math.atan2(v[1], v[0]))


def facing_bimanual(p_right, p_left) -> float:
    """Facing (deg, capture) of two wrists (T, 3): z × mean(right − left)."""
    d = np.asarray(p_right, float)[:, :2].mean(0) - np.asarray(p_left, float)[:, :2].mean(0)
    return _dir_deg(np.array([-d[1], d[0]]), "z × (right − left wrist)")


def facing_one_hand(p_wrist, p_obj) -> float:
    """Facing (deg, capture) of one hand: mean(object − wrist), horizontal."""
    d = np.asarray(p_obj, float)[:, :2].mean(0) - np.asarray(p_wrist, float)[:, :2].mean(0)
    return _dir_deg(d, "wrist → object")


def wrap180(a: float) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


def anchor_yaw(facing_deg: float) -> float:
    """Placement yaw (deg) that turns the demo facing to FACING_DEG."""
    return wrap180(FACING_DEG - facing_deg)


def _rot(p2, yaw_deg, pivot):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    R = np.array([[c, -s], [s, c]])
    pv = np.asarray(pivot, float)[:2]
    return (np.asarray(p2, float) - pv) @ R.T + pv


def anchor_xy(pts_cap, obj0_cap, yaw_deg: float, desk_box) -> dict:
    """(dx, dy, pivot) in capture for the bbox rule. pts_cap (N, 2): wrists + main objects over all frames; obj0_cap
    (M, 2): main objects at frame 0; desk_box ((x0, x1), (y0, y1)) scene. Dies when the objects cannot fit."""
    from dexengine.placement.coords.frames import capture_to_scene, scene_to_capture  # noqa: PLC0415

    pts = np.asarray(pts_cap, float)[:, :2]
    pivot = (pts.min(0) + pts.max(0)) / 2.0
    rp = capture_to_scene(_rot(pts, yaw_deg, pivot))
    c = (rp.min(0) + rp.max(0)) / 2.0
    shift = np.array([X_WORK, 0.0]) - c  # scene
    clamp = np.zeros(2)
    if len(obj0_cap):
        o = capture_to_scene(_rot(obj0_cap, yaw_deg, pivot)) + shift
        for k in (0, 1):
            lo, hi = desk_box[k][0] - o[:, k].min(), desk_box[k][1] - o[:, k].max()
            if lo > hi:
                raise AnchorUndefined(
                    f"{MARK} frame-0 objects span {o[:, k].max() - o[:, k].min():.3f} m on scene "
                    f"{'xy'[k]} > desk box {desk_box[k]} — they cannot all stand on the desk"
                )
            clamp[k] = min(max(0.0, lo), hi)
    shift = shift + clamp
    d = scene_to_capture(shift)
    return {"dx": float(d[0]), "dy": float(d[1]), "pivot": [float(pivot[0]), float(pivot[1]), 0.0],
            "bbox_scene": [float(c[0] + shift[0]), float(c[1] + shift[1])], "clamp_scene": [float(clamp[0]), float(clamp[1])]}


def _wrists(src: Path, qpos, lay):
    """{side: (T, 3) wrist positions (capture)} of every hand block in the source layout (BaseMap = the bake's
    convention owner of the hand roots)."""
    import mujoco  # noqa: PLC0415

    from dexengine.placement import retime_variants as RV  # noqa: PLC0415

    model = mujoco.MjModel.from_xml_path(str(src / "scene.xml"))
    out = {}
    for side, s in lay.hands.items():
        p, _R = RV.BaseMap(model, int(s)).to_world(qpos[:, int(s) : int(s) + 6])
        out[side] = p
    return out


def stance_z_off(dataset: str) -> float:
    """robot_z_off of the floating hand's virtual RB-Y1 = the dataset's standard arm stance: the first cell of the
    arm judge's dz policy (search_policy.dz_cells_for — the stance it tries first) × CELL_M. One owner for the anchor
    writer and final_guard.check_floating; an unknown dataset dies in dz_cells_for."""
    from dexengine.placement.search_policy import CELL_M, dz_cells_for  # noqa: PLC0415

    first = dz_cells_for(dataset).split(",")[0]
    return round(float(first) * CELL_M, 6)


def compute_anchor(src: Path, dataset: str, clip: str) -> dict:
    """The adopted placement of one source clip (f0 shadow staging) by the closed-form rule + its marker line."""
    from dexengine.core.paths import qpos_layout  # noqa: PLC0415
    from dexengine.placement.bake.combo_util import f0_pad_of  # noqa: PLC0415
    from dexengine.placement.coords.frames import desk_bounds_dataset  # noqa: PLC0415

    qpos = np.load(src / "0" / "trajectory_kinematic.npz")["qpos"].astype(np.float64)
    lay = qpos_layout.read(str(src), nq=qpos.shape[1])
    pad = f0_pad_of(src)
    T = len(qpos)
    sel = slice(min(pad, T - 1), min(pad + FIRST_FRAMES, T))
    W = _wrists(src, qpos, lay)
    from dexengine.placement.collision import idle_arm as IA  # noqa: PLC0415

    ti = json.loads((src / "task_info.json").read_text())
    # active / idle sides: the one-hand rule's single owner (the judge and the bake call the same function)
    act, _idle, as_rule = IA.active_idle_for_tree(ti.get("case"), tuple(lay.hands), tuple(lay.manip_sides()))
    active = [s for s in ("right", "left") if s in act]
    if len(lay.hands) == 2:
        rule = "bimanual"
        fac = facing_bimanual(W["right"][sel], W["left"][sel])
    elif len(lay.hands) == 1:
        rule = "one_hand"
        side = next(iter(lay.hands))
        s_obj = lay.main.get(side)
        if s_obj is None:
            raise AnchorUndefined(f"{MARK} {clip}: one-hand layout ({side}) without a main object — wrist → object undefined")
        fac = facing_one_hand(W[side][sel], qpos[sel, int(s_obj) : int(s_obj) + 3])
    else:
        raise AnchorUndefined(f"{MARK} {clip}: {len(lay.hands)} hand blocks — the rule needs 1 or 2")
    yaw = anchor_yaw(fac)
    mains = sorted(set(int(s) for s in lay.main.values()))
    pts = np.concatenate([W[s][:, :2] for s in active] + [qpos[:, s : s + 2] for s in mains])
    obj0 = np.array([qpos[0, s : s + 2] for s in mains]).reshape(-1, 2)
    xy = anchor_xy(pts, obj0, yaw, desk_bounds_dataset(dataset))
    ad = {
        "sequence": f"{clip}",
        "dx": round(xy["dx"], 6),
        "dy": round(xy["dy"], 6),
        "yaw": round(yaw, 4),
        "pivot": xy["pivot"],
        "robot_z_off": stance_z_off(dataset),
        "valid": True,
        "source": "floating_anchor",
        "anchor_rule": rule,
        "active_sides": active,
        "idle_sides": [s for s in ("right", "left") if s not in active],
        "active_sides_source": f"idle_arm.active_idle_for_tree ({as_rule})",
    }
    print(
        f"{MARK} {clip} rule={rule} facing_src={fac:+.2f}deg yaw={yaw:+.2f}deg pivot=({xy['pivot'][0]:+.4f},"
        f"{xy['pivot'][1]:+.4f}) d=({ad['dx']:+.4f},{ad['dy']:+.4f}) bbox_scene=({xy['bbox_scene'][0]:+.3f},"
        f"{xy['bbox_scene'][1]:+.3f}) clamp=({xy['clamp_scene'][0]:+.3f},{xy['clamp_scene'][1]:+.3f}) "
        f"X_WORK={X_WORK} active={','.join(active)}",
        flush=True,
    )
    return ad


def store_identity_time_map(tree: Path) -> None:
    """No arm retime: the tree keeps the demo's time axis. Its time map (the keys contact derivation and the render
    overlay read) is stored as the identity through the warp's one writer (retime.time_map), safety 1.0."""
    from dexengine.placement.retime import retime as RT  # noqa: PLC0415
    from dexengine.placement.retime_variants import _rt  # noqa: PLC0415

    kp = tree / "0" / "trajectory_kinematic.npz"
    z = dict(np.load(kp))
    T = len(z["qpos"])
    tau = np.arange(T, dtype=np.float64) * _rt.DT
    z.update(RT.time_map(tau, np.ones(max(T - 1, 1)), _rt.DT, 1.0, T))
    np.savez(kp, **z)
    print(f"{MARK} {tree.name}: identity time map stored (T={T} · no arm retime)", flush=True)


def ground_clip(clip: str, hand: str, dataset: str, emb: str, f0_root: Path, out_dir: Path) -> tuple[str, str]:
    """Anchor + bake one clip into the floating world → (state, detail). States: OK · ANCHOR_UNDEFINED · BAKE_FAIL ·
    FINAL_GUARD (final_guard.check_floating: place rule on the desk · hand under the desk top). A non-OK clip may keep
    a tree on disk: the adopted list is baked_ok.txt, not the directory."""
    from dexengine.core import paths as P  # noqa: PLC0415
    from dexengine.core.arms import FLOATING_ARM  # noqa: PLC0415
    from dexengine.placement.bake import chain  # noqa: PLC0415

    combo = P.combo_id(FLOATING_ARM, hand)
    spider = P.HAND_SPEC_DIR[hand]
    src = Path(f0_root) / spider / emb / clip
    tree = P.tree_name(clip)
    try:
        ad = compute_anchor(src, dataset, clip)
    except AnchorUndefined as e:
        print(str(e), flush=True)
        return "ANCHOR_UNDEFINED", str(e).replace("\t", " ")
    pdir = P.placement_dir(combo, dataset)
    pdir.mkdir(parents=True, exist_ok=True)
    ad["sequence"] = tree
    (pdir / f"{tree}{P.PLACEMENT_SFX}").write_text(json.dumps(ad, indent=1))
    troot = P.trees_dir(combo, dataset, emb)
    wroot = P.robots_dir(combo, dataset)
    specs = [
        f"bake:--combo,{combo},--base,{clip},--dataset,{dataset},--emb,{emb},--processed_root,{f0_root},--src-layer,base",
        f"body:{troot}/{tree},-q",
    ] + [
        f"wrist:--data_dir,{troot},--output_dir,{wroot}/wrist_poses_{sd},--side,{sd},--sequence,{tree}"
        for sd in ("right", "left")
    ]
    rc = chain.run_specs(specs[:1])
    if rc != 0:
        return "BAKE_FAIL", f"bake rc={rc}"
    store_identity_time_map(troot / tree)
    rc = chain.run_specs(specs[1:])
    if rc != 0:
        return "BAKE_FAIL", f"body/wrist rc={rc}"
    from dexengine.placement import final_guard as FG  # noqa: PLC0415

    ok, why = FG.check_floating(FLOATING_ARM, hand, troot / tree, ad["robot_z_off"])
    if not ok:
        return "FINAL_GUARD", why.replace("\t", " ")
    return "OK", f"yaw={ad['yaw']:+.2f} rule={ad['anchor_rule']}"


#: Columns of the floating world's final ledger (final_ledger.REQUIRED first). OK rows are folded as ADOPTED — the
#: status the training roster reads (train_ready_util); the other states keep their names.
LEDGER_COLS = ("clip", "status", "detail", "chunk")
STATUS_TSV = "floating_status.tsv"


def fold_ledger(hand: str, dataset: str, emb: str, rows, chunk) -> str:
    """Fold one chunk's rows [(clip, state, detail)] into the floating world's final ledger
    (core.rules.ledger.ledger_file(..., floating=True) — the roster of floating training). OK → ADOPTED; a clip's
    latest fold wins; other clips stay. Atomic. Returns the marker line."""
    import csv  # noqa: PLC0415
    import os  # noqa: PLC0415

    from dexengine.core import paths as P  # noqa: PLC0415
    from dexengine.core.rules.ledger import ledger_file, ledger_key  # noqa: PLC0415
    from dexengine.placement import final_ledger as FL  # noqa: PLC0415

    p = ledger_file(ledger_key(dataset, emb), hand, root=P.main_root(), floating=True)
    cur = {r["clip"]: r for r in FL.read_final_rows(p)} if p.is_file() else {}
    for c, st, why in rows:
        cur[c] = {"clip": c, "status": "ADOPTED" if st == "OK" else st, "detail": why, "chunk": str(chunk)}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, **FL.WRITER)
        w.writerow(LEDGER_COLS)
        for c in sorted(cur):
            w.writerow([cur[c].get(k) or "" for k in LEDGER_COLS])
    os.replace(tmp, p)
    n = sum(1 for r in cur.values() if r["status"] == "ADOPTED")
    return f"{MARK} ledger: folded {len(rows)} rows of {chunk} → {p} (rows {len(cur)} · ADOPTED {n})"


def read_status(chunk) -> list[tuple[str, str, str]]:
    """Rows of a chunk's floating_status.tsv (clip, state, detail)."""
    rows = []
    for ln in (Path(chunk) / STATUS_TSV).read_text().splitlines():
        if ln.strip():
            c, st, why = (ln.split("\t") + ["", ""])[:3]
            rows.append((c, st, why))
    return rows


def main(argv=None) -> int:
    """CLI of the floating branch of stage2_ground.sh — one status row per input clip (sum == input). --fold also
    folds the rows into the floating world's final ledger; --fold-chunk DIR folds a finished chunk only."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hand", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--clips", help="base clip names, one per line")
    ap.add_argument("--f0-root", help="f0 shadow root (below it <hand spec dir>/<emb>/<clip>)")
    ap.add_argument("--out", help="chunk folder: floating_status.tsv · baked_ok.txt · summary.txt")
    ap.add_argument("--fold", action="store_true", help="then fold the rows into the floating world's final ledger")
    ap.add_argument("--fold-chunk", help="only fold this finished chunk's floating_status.tsv")
    a = ap.parse_args(argv)
    from dexengine.core import floating as FH  # noqa: PLC0415

    if a.hand not in FH.SUPPORTED_HANDS:
        raise SystemExit(f"{MARK} hand {a.hand!r} has no floating body — {FH.SUPPORTED_HANDS}")
    if a.fold_chunk:
        if a.clips or a.f0_root or a.out or a.fold:
            raise SystemExit(f"{MARK} --fold-chunk folds a finished chunk only (no --clips · --f0-root · --out · --fold)")
        print(fold_ledger(a.hand, a.dataset, a.emb, read_status(a.fold_chunk), a.fold_chunk), flush=True)
        return 0
    if not (a.clips and a.f0_root and a.out):
        raise SystemExit(f"{MARK} --clips, --f0-root and --out are required (or --fold-chunk DIR)")
    clips = [c.strip() for c in Path(a.clips).read_text().splitlines() if c.strip()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{MARK} floating Stage 2: no placement search · no arm IK · no arm retime · {len(clips)} clips "
          f"· body_arm={FH.BODY_ARM} X_WORK={X_WORK}", flush=True)
    rows = []
    for c in clips:
        try:
            st, why = ground_clip(c, a.hand, a.dataset, a.emb, Path(a.f0_root), out)
        except Exception as e:  # noqa: BLE001 — recorded per clip; the count check below keeps the sum
            st, why = "BAKE_FAIL", f"{type(e).__name__}: {e}".replace("\t", " ").replace("\n", " ")[:300]
        rows.append((c, st, why))
        print(f"[FH_STAGE2] {c}\t{st}\t{why}", flush=True)
    # not status_ledger.tsv: another schema (status_fold must not read it as an arm chunk ledger)
    (out / STATUS_TSV).write_text("".join(f"{c}\t{s}\t{w}\n" for c, s, w in rows))
    (out / "baked_ok.txt").write_text("".join(f"{c}\n" for c, s, _w in rows if s == "OK"))  # contact derive input
    n_ok = sum(1 for _c, s, _w in rows if s == "OK")
    summ = f"floating stage2: input {len(clips)} · rows {len(rows)} · OK {n_ok}\n"
    (out / "summary.txt").write_text(summ)
    print(summ, end="", flush=True)
    if len(rows) != len(clips):
        return 1
    if a.fold:
        print(fold_ledger(a.hand, a.dataset, a.emb, rows, out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
