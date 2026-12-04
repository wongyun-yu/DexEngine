#!/usr/bin/env python3
"""Stage-1 clean segmentation overlays:
  - S1-3 (`gt_gap_clean_units`): Pure-GT edge trim and mid-gap clean split for datasets with source object GT gaps
    (HOT3D, `filtering.GT_GAP_DATASETS`). ZERO GT interpolation: every emitted piece lies strictly outside all
    main-object `long` GT gaps (`filtering.object_gt_gaps(ds, piece_ti) == []`) and contains >= MIN_GRASP_S (0.5 s)
    of active human grasp contact.
  - S1-4 (`idle_trim_window`): Global physics-grounded non-contact idle lead/trail trim. Trims ONLY non-contact
    prefix/suffix intervals outside `[active_start - 0.35 s, active_end + 0.35 s]` (where `active` = `case.grasp_s` ∪
    `case.move_runs` over main/used objects) when that non-contact interval contains unplayable idle-body frames
    (`wrist_z < desk_z - 2 cm` or wrist XY excursion `> 30 cm` outside the active manipulation XY bbox).

Both overlays produce standard `data/<ds>/INTAKE/units/<emb>.json` registry entries compatible with
`segment/split.py --apply` and `stage1/split_apply.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from dexengine.core import paths as _P
from dexengine.data import filtering as F
from dexengine.data import mano_frame as MF
from dexengine.data.filtering_refs import mains_by_hand

#: S1-3 constants (pure-GT gap trim/split; zero GT interpolation)
GAP_MIN_EDGE_S = 1.0
GAP_MIN_SPLIT_S = 1.5
GAP_MIN_GRASP_S = 0.5
S13_RULE_NAME = "S1-3 v1 — pure-GT edge trim & mid-gap clean split (zero GT interpolation, >=0.5s active grasp)"

#: S1-4 constants (global physics-grounded non-contact idle lead/trail trim)
IDLE_PAD_S = 0.35
IDLE_MIN_TRIM_S = 0.5
IDLE_MIN_KEEP_S = 1.0
IDLE_Z_BELOW_M = -0.02
IDLE_XY_FAR_M = 0.30
S14_RULE_NAME = "S1-4 v1 — global physics-grounded non-contact idle lead/trail trim (z<-2cm or xy>30cm outside active)"


def _active_object_names(ti: dict) -> set[str]:
    c = ti.get("case") or {}
    used = set(c.get("used") or [])
    mains = {str(o["name"]) for o in (ti.get("objects") or []) if o.get("role") == "main"}
    return mains | used


def _grasp_spans_frames(ti: dict, fps: float, *, objs: set[str] | None = None) -> list[tuple[int, int]]:
    c = ti.get("case") or {}
    gs = c.get("grasp_s") or {}
    out: list[tuple[int, int]] = []
    for obj, per in gs.items():
        if objs is not None and obj not in objs:
            continue
        for sd in ("left", "right"):
            out.extend(
                (int(round(float(iv[0]) * fps)), int(round(float(iv[1]) * fps)))
                for iv in (per or {}).get(sd) or []
            )
    return out


def _move_spans_frames(ti: dict, *, objs: set[str] | None = None) -> list[tuple[int, int]]:
    c = ti.get("case") or {}
    mr = c.get("move_runs") or {}
    out: list[tuple[int, int]] = []
    for obj, per in mr.items():
        if objs is not None and obj not in objs:
            continue
        for sd in ("left", "right"):
            out.extend((int(iv[0]), int(iv[1])) for iv in (per or {}).get(sd) or [])
    return out


def _merged_overlap_frames(spans: list[tuple[int, int]], lo: int, hi: int) -> int:
    clipped = sorted((max(lo, a), min(hi, b)) for a, b in spans if min(hi, b) > max(lo, a))
    if not clipped:
        return 0
    total = 0
    ca, cb = clipped[0]
    for a, b in clipped[1:]:
        if a <= cb:
            cb = max(cb, b)
        else:
            total += cb - ca
            ca, cb = a, b
    return total + (cb - ca)


def _label_window(ti: dict, t0: int, t1: int, fps: float) -> dict[str, str | None]:
    c = ti.get("case") or {}
    gs = c.get("grasp_s") or {}
    out: dict[str, str | None] = {}
    for sd in ("left", "right"):
        best = (0, None)
        for obj, per in gs.items():
            ov = _merged_overlap_frames(
                [(int(round(float(iv[0]) * fps)), int(round(float(iv[1]) * fps))) for iv in (per or {}).get(sd) or []],
                t0,
                t1,
            )
            if ov > best[0]:
                best = (ov, obj)
        out[sd] = best[1]
    return out


def _main_gap_ids(ti: dict) -> set[str]:
    try:
        gap_ids = set(mains_by_hand(ti).values())
    except Exception:  # noqa: BLE001
        gap_ids = set()
    if gap_ids:
        return gap_ids
    return {
        str(o.get("obj_id") or o["name"])
        for o in (ti.get("objects") or [])
        if o.get("role") == "main" and (o.get("obj_id") or o.get("name"))
    }


def _overlapping_bad_spans(g: dict, gap_ids: set[str], T: int, dt: float, a_base: int) -> list[tuple[int, int]]:
    w0, w1 = a_base * dt, (a_base + T - 1) * dt
    bad_spans: list[tuple[int, int]] = []
    for name, rows in sorted((g.get("objects") or {}).items()):
        if name not in gap_ids:
            continue
        for t0_s, t1_s, _gs in rows.get("long") or []:
            if t0_s <= w1 and t1_s >= w0:
                # Forbid all k where t0_s <= (a_base + k) * dt <= t1_s plus 1e-9 guard so filtering returns [].
                k_lo = max(0, int(math.floor((t0_s - 1e-9) / dt)) - a_base)
                k_hi = min(T, int(math.ceil((t1_s + 1e-9) / dt)) - a_base + 1)
                if k_hi > k_lo:
                    bad_spans.append((k_lo, k_hi))
    return bad_spans


def _complement_spans(bad_spans: list[tuple[int, int]], T: int) -> list[tuple[int, int]]:
    bad_spans = sorted(bad_spans)
    merged: list[tuple[int, int]] = [bad_spans[0]]
    for lo, hi in bad_spans[1:]:
        if lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    clean: list[tuple[int, int]] = []
    cur = 0
    for lo, hi in merged:
        if lo > cur:
            clean.append((cur, lo))
        cur = max(cur, hi)
    if cur < T:
        clean.append((cur, T))
    return clean


def gt_gap_clean_units(ds: str, ti: dict, T: int, *, root: Path | None = None) -> list[dict] | None:
    """S1-3: Compute pure-GT clean intervals strictly avoiding all `long` main-object GT gaps.

    Returns:
        - `None` if `ds` is not in `GT_GAP_DATASETS` or the clip has NO overlapping main-object GT gap.
        - `[]` if a gap overlaps and NO clean pure-GT sub-interval meets duration + grasp requirements.
        - `[{t0, t1, left, right, gt_gap_cut}]` of valid pure-GT sub-intervals otherwise.
    """
    if ds not in F.GT_GAP_DATASETS:
        return None
    root_p = _P.main_root() if root is None else Path(root)
    mf = root_p / ti["provenance"]["mano_dir"] / "task_info.json"
    g = json.loads(mf.read_text()).get("object_gt_gap") if mf.is_file() else None
    gap_ids = _main_gap_ids(ti) if g else set()
    if not gap_ids:
        return None
    seg = ti["segment"]
    dt = float(ti["ref_dt"])
    fps = 1.0 / dt
    a_base = int(seg["start"]) + int((seg.get("frame_map") or {}).get("offset") or 0)
    bad_spans = _overlapping_bad_spans(g, gap_ids, T, dt, a_base)
    if not bad_spans:
        return None
    clean = _complement_spans(bad_spans, T)
    if not clean:
        return []

    is_edge_only = len(clean) == 1
    min_f = int(round((GAP_MIN_EDGE_S if is_edge_only else GAP_MIN_SPLIT_S) * fps))
    min_grasp_f = int(round(GAP_MIN_GRASP_S * fps))
    main_names = {str(o["name"]) for o in (ti.get("objects") or []) if o.get("role") == "main" and o.get("name")}
    grasp_spans = _grasp_spans_frames(ti, fps, objs=main_names or None) or _grasp_spans_frames(ti, fps, objs=None)

    return [
        {
            "t0": int(a),
            "t1": int(b),
            **_label_window(ti, a, b, fps),
            "gt_gap_cut": {"rule": "S1-3", "kind": "edge_trim" if is_edge_only else "mid_split", "T_before": int(T)},
        }
        for a, b in clean
        if b - a >= min_f and _merged_overlap_frames(grasp_spans, a, b) >= min_grasp_f
    ]


def _load_window_wrists(ds: str, ti: dict, c: dict, T: int, t_offset: int, wrists: np.ndarray | None) -> np.ndarray:
    if wrists is not None:
        return wrists[t_offset : t_offset + T]
    T_parent = int(c.get("T") or ti["segment"]["T"])
    kpm = MF.mano_keypoints_base(ti, ds, ti["clip_id"], T_parent, ti["hands"])
    wr_full = np.stack([kpm["wrist"][sd] for sd in ti["hands"]], axis=1)  # (T_parent, H, 3)
    return wr_full[t_offset : t_offset + T]


def _idle_bad_flags(
    f_arr: np.ndarray, dz: float | None, bounds: tuple[float, float, float, float]
) -> tuple[bool, bool]:
    xmin, ymin, xmax, ymax = bounds
    z_bad = bool((f_arr[:, :, 2] - dz < IDLE_Z_BELOW_M).any()) if dz is not None else False
    dx = np.maximum(0.0, np.maximum(xmin - f_arr[:, :, 0], f_arr[:, :, 0] - xmax))
    dy = np.maximum(0.0, np.maximum(ymin - f_arr[:, :, 1], f_arr[:, :, 1] - ymax))
    return z_bad, bool((np.hypot(dx, dy) > IDLE_XY_FAR_M).any())


def idle_trim_window(
    ds: str,
    ti: dict,
    T: int,
    *,
    wrists: np.ndarray | None = None,
    t_offset: int = 0,
) -> tuple[int, int, dict] | None:
    """S1-4: Physics-grounded non-contact idle lead/trail trim on window `[t_offset, t_offset + T)`.

    Trims prefix `[0, g0)` and/or suffix `[g1, T)` ONLY when that non-contact interval has unplayable idle frames:
      - `wrist_z < desk_z + IDLE_Z_BELOW_M` (when `support.desk_z` is present), OR
      - horizontal distance outside the active manipulation XY bbox `> IDLE_XY_FAR_M` (30 cm).
    """
    c = ti.get("case") or {}
    if not c:
        return None
    fps = float(c.get("fps") or (1.0 / float(ti.get("ref_dt") or 0.02)))
    active_objs = _active_object_names(ti)
    spans = _grasp_spans_frames(ti, fps, objs=active_objs or None) + _move_spans_frames(ti, objs=active_objs or None)
    loc_spans = [
        (max(0, a - t_offset), min(T, b - t_offset))
        for a, b in spans
        if min(T, b - t_offset) > max(0, a - t_offset)
    ]
    if not loc_spans:
        return None

    pad_f = int(round(IDLE_PAD_S * fps))
    g0 = max(0, min(a for a, _ in loc_spans) - pad_f)
    g1 = min(T, max(b for _, b in loc_spans) + pad_f)
    min_keep_f = int(round(IDLE_MIN_KEEP_S * fps))
    if g1 - g0 < min_keep_f or (g0 == 0 and g1 == T):
        return None

    wr = _load_window_wrists(ds, ti, c, T, t_offset, wrists)
    if len(wr) != T:
        return None

    sup = ti.get("support") or {}
    dz = float(sup["desk_z"]) if sup.get("desk_z") is not None else None
    act_xy = wr[g0:g1, :, :2].reshape(-1, 2)
    xmin, ymin = act_xy.min(axis=0)
    xmax, ymax = act_xy.max(axis=0)
    bounds = (float(xmin), float(ymin), float(xmax), float(ymax))

    t0_new, t1_new = 0, T
    hit_z = hit_xy = False
    if g0 > 0:
        zb, xyb = _idle_bad_flags(wr[:g0], dz, bounds)
        if zb or xyb:
            t0_new, hit_z, hit_xy = g0, hit_z | zb, hit_xy | xyb
    if g1 < T:
        zb, xyb = _idle_bad_flags(wr[g1:], dz, bounds)
        if zb or xyb:
            t1_new, hit_z, hit_xy = g1, hit_z | zb, hit_xy | xyb

    kept = t1_new - t0_new
    if (T - kept) / fps < IDLE_MIN_TRIM_S or kept < min_keep_f:
        return None
    meta = {
        "rule": "S1-4",
        "by_z": hit_z,
        "by_xy": hit_xy,
        "t0_before": int(t_offset),
        "t1_before": int(t_offset + T),
    }
    return int(t0_new), int(t1_new), meta


def _apply_idle_trim_parent(
    ds: str,
    clip: str,
    ti: dict,
    T: int,
    fps: float,
    cur_units: list[dict] | None,
    out: dict[str, list[dict]],
    stats: dict[str, int],
) -> None:
    try:
        kpm = MF.mano_keypoints_base(ti, ds, clip, T, ti["hands"])
        wr_full = np.stack([kpm["wrist"][sd] for sd in ti["hands"]], axis=1)
    except Exception:  # noqa: BLE001
        return
    if cur_units:
        new_units = []
        any_tr = False
        for u in cur_units:
            a, b = int(u["t0"]), int(u["t1"])
            tr = idle_trim_window(ds, ti, b - a, wrists=wr_full, t_offset=a)
            if tr is not None:
                dt0, dt1, meta = tr
                new_units.append(dict(u, t0=a + dt0, t1=a + dt1, idle_trim=meta))
                any_tr = True
                stats["s14_pieces"] += 1
            else:
                new_units.append(u)
        if any_tr:
            out[clip] = new_units
            stats["s14_parents"] += 1
    else:
        tr = idle_trim_window(ds, ti, T, wrists=wr_full, t_offset=0)
        if tr is not None:
            t0_n, t1_n, meta = tr
            out[clip] = [
                {
                    "name": f"{clip}_t0",
                    "t0": t0_n,
                    "t1": t1_n,
                    **_label_window(ti, t0_n, t1_n, fps),
                    "idle_trim": dict(meta, created=True),
                }
            ]
            stats["s14_parents"] += 1
            stats["s14_pieces"] += 1


def overlay_table(
    ds: str,
    emb: str,
    hand_dir: str,
    base_parents: dict[str, list[dict]],
    *,
    enable_gt_gap: bool = True,
    enable_idle_trim: bool = True,
    root: Path | None = None,
) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Overlay S1-3 (pure-GT gap trim/split) and S1-4 (physics-grounded idle lead/trail trim) onto a units table.

    Parents already split by D36/D41 keep their piece names (`_tN`) and may have their windows refined by S1-4 (or
    split around a GT gap by S1-3). Unsplit parents that trigger S1-3 or S1-4 become `_t0`, `_t1`, ... pieces so
    `candidates.py` drops the parent as `SPLIT_PARENT` and admits the clean pieces.
    """
    root_p = _P.main_root() if root is None else Path(root)
    base_dir = root_p / _P.data_layout.render("base", ds, hand=hand_dir, emb=emb)
    out: dict[str, list[dict]] = {c: [dict(u) for u in us] for c, us in base_parents.items()}
    stats = {"parents_checked": 0, "s13_parents": 0, "s13_pieces": 0, "s14_parents": 0, "s14_pieces": 0}
    if not base_dir.is_dir():
        return out, stats

    parents = sorted(
        c
        for c in base_dir.iterdir()
        if c.is_dir() and not re.fullmatch(r".+_t\d+", c.name) and (c / "task_info.json").is_file()
    )
    for pdir in parents:
        clip = pdir.name
        ti = json.loads((pdir / "task_info.json").read_text())
        c = ti.get("case") or {}
        if not c:
            continue
        T = int(c.get("T") or ti["segment"]["T"])
        fps = float(c.get("fps") or (1.0 / float(ti.get("ref_dt") or 0.02)))
        stats["parents_checked"] += 1

        cur_units = out.get(clip)
        if enable_gt_gap and ds in F.GT_GAP_DATASETS and not cur_units:
            gt_us = gt_gap_clean_units(ds, ti, T, root=root_p)
            if gt_us:
                out[clip] = [
                    {
                        "name": f"{clip}_t{i}",
                        "t0": u["t0"],
                        "t1": u["t1"],
                        "left": u.get("left"),
                        "right": u.get("right"),
                        "gt_gap_cut": u["gt_gap_cut"],
                    }
                    for i, u in enumerate(gt_us)
                ]
                stats["s13_parents"] += 1
                stats["s13_pieces"] += len(out[clip])
                cur_units = out[clip]

        if enable_idle_trim:
            _apply_idle_trim_parent(ds, clip, ti, T, fps, cur_units, out, stats)
    return out, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--emb", required=True, choices=("bimanual", "right", "left"))
    ap.add_argument("--hand", required=True, help="hand spec dir (e.g. wuji2)")
    ap.add_argument("--no-gt-gap", action="store_true")
    ap.add_argument("--no-idle-trim", action="store_true")
    ap.add_argument("--write", action="store_true", help="overlay onto INTAKE/units/<emb>.json")
    a = ap.parse_args()

    reg = _P.units_registry(a.dataset, a.emb, _P.main_root())
    r0 = json.loads(reg.read_text()) if reg.is_file() else {
        "rule": "S1-3+S1-4 overlay",
        "reference_hand_dir": a.hand,
        "min_seconds": 1.0,
        "nested": False,
        "parents": {},
        "contained_removed": {},
    }
    table, stats = overlay_table(
        a.dataset,
        a.emb,
        a.hand,
        r0.get("parents") or {},
        enable_gt_gap=not a.no_gt_gap,
        enable_idle_trim=not a.no_idle_trim,
    )
    print(
        f"[GAP_TRIM] {a.dataset}/{a.emb}({a.hand}): parents_checked={stats['parents_checked']} · "
        f"S1-3={stats['s13_parents']} parents ({stats['s13_pieces']} pieces) · "
        f"S1-4={stats['s14_parents']} parents ({stats['s14_pieces']} pieces) · "
        f"total_registry_parents={len(table)} pieces={sum(len(v) for v in table.values())} · write={a.write}",
        flush=True,
    )
    if a.write:
        from dexengine.data import tree_io as _TIO  # noqa: PLC0415

        reg.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(r0, parents=table, s13_rule=S13_RULE_NAME, s14_rule=S14_RULE_NAME)
        _TIO.write_json_if_changed(reg, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
