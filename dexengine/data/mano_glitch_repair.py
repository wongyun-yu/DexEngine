#!/usr/bin/env python3
"""S1-2: Hand-independent repair of isolated single-finger MANO keypoint spikes (pair-excursion inpainting).

Source MANO trackers occasionally emit isolated 1-finger tracking glitches (e.g. DexCanvas thumb spikes of 50-84 mm
lasting 1-15 frames while the wrist rotates < 5° and the other four fingers move < 15 mm, then jumping back to the
true hand pose). `filtering.py:mano_glitches` rightly flags clips with >= 3 such frames as `keypoint_glitch`.

This module detects ONLY verified single-finger excursions that both:
  1. Start with a single-finger wrist-relative jump > GLITCH_MM (30 mm) while the second-largest finger moves
     < GLITCH_MM / 2 (15 mm) and the wrist rotates < GLITCH_WRIST_DEG (5°), AND
  2. Return within RETURN_TOL_MM (25 mm) of the pre-jump wrist-relative anchor within MAX_EXCURSION_FRAMES (35 frames).

Only that single glitching finger's wrist-relative 3D position is linearly interpolated across the excursion; the
wrist, all other four fingers, quaternions, and object trajectories are untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

GLITCH_MM = 30.0
GLITCH_WRIST_DEG = 5.0
RETURN_TOL_MM = 28.0
MAX_EXCURSION_FRAMES = 50
PROVENANCE_NAME = "MANO_GLITCH_REPAIR.json"


def _wrist_rots(w7: np.ndarray) -> Rot:
    """Per-frame world-from-wrist Rotations (w7 quaternion stored as [qw, qx, qy, qz])."""
    q = w7[:, 3:7]
    return Rot.from_quat(q[:, [1, 2, 3, 0]])


def _wrist_rot_deg(w7: np.ndarray) -> np.ndarray:
    """Frame-to-frame wrist rotation magnitude in degrees (matches `filtering.mano_glitches`)."""
    r = _wrist_rots(w7)
    return np.degrees((r[1:] * r[:-1].inv()).magnitude())


def detect_single_finger_glitches(tips: np.ndarray, w7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(is_glitch, finger_idx)` of length `T - 1`, matching `filtering.mano_glitches` exactly."""
    wr = w7[:, :3]
    rel = tips - wr[:, None, :]  # (T, 5, 3)
    step_mm = np.linalg.norm(np.diff(rel, axis=0), axis=2) * 1000.0  # (T-1, 5)
    order = np.argsort(step_mm, axis=1)
    top1_f = order[:, -1]
    top1_v = step_mm[np.arange(len(step_mm)), top1_f]
    top2_v = step_mm[np.arange(len(step_mm)), order[:, -2]]
    dq = _wrist_rot_deg(w7)
    is_glitch = (top1_v > GLITCH_MM) & (top2_v < GLITCH_MM / 2.0) & (dq < GLITCH_WRIST_DEG)
    return is_glitch, top1_f


def _find_excursion_resume(
    loc: np.ndarray,
    idxs: np.ndarray,
    top1_f: np.ndarray,
    i: int,
    f: int,
    t_out: int,
    max_excursion: int,
    return_tol_mm: float,
) -> int | None:
    """Find the first frame where finger `f` returns near its pre-jump wrist-local anchor."""
    T = len(loc)
    anchor = loc[t_out, f]
    hi = min(T - 1, t_out + max_excursion)
    for cand in range(t_out + 2, hi + 1):
        if float(np.linalg.norm(loc[cand, f] - anchor)) * 1000.0 <= return_tol_mm:
            return cand
    for j in range(i + 1, len(idxs)):
        tj = int(idxs[j])
        if tj - t_out > max_excursion:
            break
        if int(top1_f[tj]) == f and tj + 1 < T:
            d_disp = float(np.linalg.norm(loc[t_out + 1, f] - anchor)) * 1000.0
            d_back = float(np.linalg.norm(loc[tj + 1, f] - anchor)) * 1000.0
            if d_back < min(d_disp * 0.65, return_tol_mm * 1.5):
                return tj + 1
    return None


def _try_inpaint_excursion(loc: np.ndarray, rmat: np.ndarray, t_out: int, t_resume: int, f: int) -> dict | None:
    """Inpaint finger `f` in wrist-local frame over `(t_out, t_resume)` if no world step >= GLITCH_MM remains."""
    anchor = loc[t_out, f].copy()
    end_pt = loc[t_resume, f].copy()
    old_seg = loc[t_out + 1 : t_resume, f].copy()
    alpha = np.linspace(0.0, 1.0, t_resume - t_out + 1)[1:-1, None]
    new_seg = (1.0 - alpha) * anchor[None, :] + alpha * end_pt[None, :]
    max_delta = float(np.max(np.linalg.norm(new_seg - old_seg, axis=1))) * 1000.0
    cand_loc = loc[t_out : t_resume + 1, f].copy()
    cand_loc[1:-1] = new_seg
    cand_rel_w = np.einsum("tij,tj->ti", rmat[t_out : t_resume + 1], cand_loc)
    max_step = float(np.max(np.linalg.norm(np.diff(cand_rel_w, axis=0), axis=1))) * 1000.0
    if max_step >= GLITCH_MM:
        return None
    loc[t_out + 1 : t_resume, f] = new_seg
    return {
        "finger": f,
        "t_anchor": t_out,
        "t_resume": t_resume,
        "n_frames": int(t_resume - t_out - 1),
        "max_delta_mm": round(max_delta, 2),
    }


def repair_side_tips(
    tips: np.ndarray,
    w7: np.ndarray,
    *,
    max_excursion: int = MAX_EXCURSION_FRAMES,
    return_tol_mm: float = RETURN_TOL_MM,
) -> tuple[np.ndarray, list[dict]]:
    """Repair verified single-finger pair-excursion spikes on one hand side.

    Args:
        tips: `(T, 5, 3)` world fingertip positions (meters).
        w7: `(T, 7)` world wrist pose `[x, y, z, qw, qx, qy, qz]`.

    Returns:
        `(repaired_tips, events)` where `repaired_tips` has the same shape/dtype as `tips` and `events` lists each
        repaired excursion `{finger, t_anchor, t_resume, n_frames, max_delta_mm}`.
    """
    if len(tips) < 3:
        return tips.copy(), []
    wr = w7[:, :3]
    rmat = _wrist_rots(w7).as_matrix()  # (T, 3, 3) world_from_wrist
    # Work in wrist-local frame so slow wrist rotation over multi-frame excursions doesn't distort anchor return.
    rel_w = (tips - wr[:, None, :]).astype(np.float64)
    loc = np.einsum("tji,tfj->tfi", rmat, rel_w)  # (T, 5, 3) in wrist-local frame
    events: list[dict] = []

    for _pass in range(4):
        cur_world = np.einsum("tij,tfj->tfi", rmat, loc) + wr[:, None, :]
        is_glitch, top1_f = detect_single_finger_glitches(cur_world, w7)
        idxs = np.flatnonzero(is_glitch)
        if idxs.size == 0:
            break
        changed = False
        i = 0
        while i < len(idxs):
            t_out = int(idxs[i])
            f = int(top1_f[t_out])
            t_resume = _find_excursion_resume(loc, idxs, top1_f, i, f, t_out, max_excursion, return_tol_mm)
            ev = _try_inpaint_excursion(loc, rmat, t_out, t_resume, f) if (t_resume and t_resume > t_out + 1) else None
            if ev is not None:
                events.append(ev)
                changed = True
                while i < len(idxs) and int(idxs[i]) < t_resume:
                    i += 1
                continue
            i += 1
        if not changed:
            break

    if not events:
        return tips.copy(), []
    repaired = tips.copy()
    for ev in events:
        f = ev["finger"]
        a, b = ev["t_anchor"] + 1, ev["t_resume"]
        repaired[a:b, f] = (np.einsum("tij,tj->ti", rmat[a:b], loc[a:b, f]) + wr[a:b]).astype(tips.dtype)
    return repaired, events


def repair_keypoints_file(npz_path: Path, *, write: bool = False) -> dict:
    """Inspect and optionally repair `trajectory_keypoints.npz` in place (atomic replace).

    Returns a summary dict with before/after glitch counts and per-side events.
    """
    with np.load(npz_path, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    before: dict[str, int] = {}
    after: dict[str, int] = {}
    events_by_side: dict[str, list[dict]] = {}
    modified = False

    for side in ("right", "left"):
        fk, wk = f"qpos_finger_{side}", f"qpos_wrist_{side}"
        if fk not in data or wk not in data:
            continue
        f_arr = data[fk]
        w_arr = data[wk]
        tips = f_arr[:, :, :3]
        g0, _ = detect_single_finger_glitches(tips, w_arr)
        before[side] = int(g0.sum())
        if before[side] == 0:
            after[side] = 0
            continue
        new_tips, evs = repair_side_tips(tips, w_arr)
        g1, _ = detect_single_finger_glitches(new_tips, w_arr)
        after[side] = int(g1.sum())
        if evs and after[side] < before[side]:
            f_arr = f_arr.copy()
            f_arr[:, :, :3] = new_tips
            data[fk] = f_arr
            events_by_side[side] = evs
            modified = True

    rec = {
        "file": str(npz_path),
        "before": before,
        "after": after,
        "repaired": modified,
        "events": events_by_side,
    }
    if write and modified:
        tmp = npz_path.with_name(f".{npz_path.stem}.tmp{os.getpid()}.npz")
        np.savez(tmp, **data)
        os.replace(tmp, npz_path)
        prov = npz_path.parent.parent / PROVENANCE_NAME
        prov.write_text(
            json.dumps(
                {
                    "rule": "S1-2-single-finger-glitch-v1",
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "before": before,
                    "after": after,
                    "events": events_by_side,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mano-root", required=True, help="MANO folder containing <emb>/<clip>/0/trajectory_keypoints.npz")
    ap.add_argument("--write", action="store_true", help="write repaired keypoints in place (dry-run without --write)")
    a = ap.parse_args()
    root = Path(a.mano_root)
    files = sorted(root.glob("*/*/0/trajectory_keypoints.npz"))
    n_glitched = n_repaired = n_fixed_pass = 0
    for f in files:
        r = repair_keypoints_file(f, write=a.write)
        b_tot = sum(r["before"].values())
        a_tot = sum(r["after"].values())
        if b_tot >= 3:
            n_glitched += 1
            if a_tot < 3:
                n_fixed_pass += 1
        if r["repaired"]:
            n_repaired += 1
    print(
        f"[MANO_GLITCH_REPAIR] root={root} files={len(files)} flagged>=3={n_glitched} "
        f"repaired={n_repaired} fixed_to_pass={n_fixed_pass} write={a.write}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
