"""Dataset-agnostic automatic MI prior & online convergence policy (v0.5).

Stage A (static prior, 0 GPU cost): inspects clip task_info.json + trajectory lengths for a bundle
without ever branching on dataset names. Outputs (mi_min, mi_max, tier, features).
Stage B (online early-stop in post_hook.py): checks rolling chunk trajectory completion rate at
checkpoint boundaries once iter >= mi_min and stops cleanly when saturated or plateaued.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _is_articulated_task(ti: dict) -> bool:
    if ti.get("articulated") or ti.get("is_articulated") or ti.get("has_articulation"):
        return True
    objs = ti.get("objects")
    if isinstance(objs, dict):
        objs = list(objs.values())
    if isinstance(objs, list):
        for o in objs:
            if not isinstance(o, dict):
                continue
            if o.get("articulated") or o.get("is_articulated") or o.get("articulation") or o.get("joint_names"):
                return True
            if str(o.get("kind", "")).lower() in ("artic", "articulated") or str(o.get("type", "")).lower() in ("artic", "articulated"):
                return True
    for k in ("object_right", "object_left"):
        v = ti.get(k)
        if isinstance(v, dict) and (v.get("articulated") or v.get("is_articulated") or v.get("joint_names")):
            return True
    if "artic" in str(ti.get("scene_variant", "")).lower():
        return True
    return False


def _count_objects(ti: dict) -> int:
    objs = ti.get("objects")
    if isinstance(objs, (list, dict)):
        return max(1, len(objs))
    n = 0
    for k in ("object_right", "object_left", "object_names", "object_ids"):
        v = ti.get(k)
        if isinstance(v, (list, dict)) and v:
            n = max(n, len(v))
        elif isinstance(v, str) and v:
            n += 1
    return max(1, n)


def _active_hands(ti: dict, emb: str) -> int:
    if emb in ("right", "left"):
        return 1
    act = ti.get("active_hands") or ti.get("active_sides")
    if isinstance(act, (list, tuple)) and act:
        return len(act)
    idle = ti.get("idle_sides") or ti.get("idle_hands")
    if isinstance(idle, (list, tuple)) and len(idle) >= 1:
        return 1
    return 2


def infer_clip_features(seq_dir: Path, seq_list: Path, emb: str = "bimanual") -> dict:
    """Inspect clip task_info.json + trajectory lengths (dataset-name-agnostic)."""
    seq_dir = Path(seq_dir)
    clips = [ln.strip() for ln in Path(seq_list).read_text(encoding="utf-8").splitlines() if ln.strip()]
    lengths: list[int] = []
    n_objs: list[int] = []
    active_counts: list[int] = []
    n_artic = 0
    n_aerial = 0
    for c in clips:
        cand = seq_dir / c
        if not cand.is_dir():
            cand = seq_dir / f"{c}_pl_rt"
        ti_p = cand / "task_info.json"
        if ti_p.is_file():
            try:
                ti = json.loads(ti_p.read_text(encoding="utf-8"))
            except Exception:
                ti = {}
            if _is_articulated_task(ti):
                n_artic += 1
            if str(ti.get("scene") or "").lower() == "aerial":
                n_aerial += 1
            n_objs.append(_count_objects(ti))
            active_counts.append(_active_hands(ti, emb))
            if isinstance(ti.get("num_frames"), int) and ti["num_frames"] > 0:
                lengths.append(int(ti["num_frames"]))
                continue
        kin_p = cand / "0/trajectory_kinematic.npz"
        if kin_p.is_file():
            try:
                with np.load(kin_p, mmap_mode="r") as z:
                    if "qpos" in z.files:
                        lengths.append(int(z["qpos"].shape[0]))
            except Exception:
                pass
    t_arr = np.asarray(lengths, dtype=float) if lengths else np.asarray([200.0])
    return {
        "n_clips": len(clips),
        "emb": emb,
        "active_hands_mean": round(float(np.mean(active_counts)) if active_counts else (1.0 if emb in ("right", "left") else 2.0), 2),
        "has_articulation": n_artic > 0,
        "artic_clips": n_artic,
        "aerial_clips": n_aerial,
        "n_objects_mean": round(float(np.mean(n_objs)) if n_objs else 1.0, 2),
        "T_p50": int(round(float(np.percentile(t_arr, 50)))),
        "T_p75": int(round(float(np.percentile(t_arr, 75)))),
        "T_max": int(round(float(t_arr.max()))),
    }


def recommend_mi_bounds(feats: dict, *, warm_start: bool = True) -> dict:
    """Map dataset-agnostic physical clip features -> (mi_min, mi_max, tier, reason)."""
    if not warm_start:
        return {"mi_min": 1600, "mi_max": 1600, "tier": "cold_canonical", "reason": "cold_start"}
    if feats.get("has_articulation"):
        return {
            "mi_min": 1000,
            "mi_max": 1200,
            "tier": "articulated",
            "reason": f"artic_clips={feats['artic_clips']}",
        }
    uni = feats.get("emb") in ("right", "left") or float(feats.get("active_hands_mean", 2.0)) <= 1.05
    if uni:
        return {
            "mi_min": 400,
            "mi_max": 800,
            "tier": "unimanual_rigid",
            "reason": f"active_hands={feats['active_hands_mean']}",
        }
    t75 = int(feats.get("T_p75", 200))
    nobj = float(feats.get("n_objects_mean", 1.0))
    nclips = int(feats.get("n_clips", 30))
    if t75 <= 180 and nobj <= 1.25 and nclips <= 32:
        return {
            "mi_min": 600,
            "mi_max": 800,
            "tier": "bimanual_easy",
            "reason": f"T_p75={t75},nobj={nobj},clips={nclips}",
        }
    if t75 >= 300 or nobj >= 2.25 or nclips >= 50:
        return {
            "mi_min": 800,
            "mi_max": 1200,
            "tier": "bimanual_hard",
            "reason": f"T_p75={t75},nobj={nobj},clips={nclips}",
        }
    return {
        "mi_min": 600,
        "mi_max": 1000,
        "tier": "bimanual_standard",
        "reason": f"T_p75={t75},nobj={nobj},clips={nclips}",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Infer dataset-agnostic adaptive MI bounds from clip features.")
    ap.add_argument("--seq-dir", required=True, type=Path)
    ap.add_argument("--seq-list", required=True, type=Path)
    ap.add_argument("--emb", default="bimanual")
    ap.add_argument("--warm-start", action="store_true")
    ap.add_argument("--shell", action="store_true", help="Print shell KEY=VALUE lines")
    a = ap.parse_args()
    feats = infer_clip_features(a.seq_dir, a.seq_list, a.emb)
    rec = recommend_mi_bounds(feats, warm_start=a.warm_start)
    out = {**rec, "features": feats}
    if a.shell:
        print(f"AUTO_MI_MIN={rec['mi_min']}")
        print(f"AUTO_MI_MAX={rec['mi_max']}")
        print(f"AUTO_MI_TIER={rec['tier']}")
        print(f"AUTO_MI_REASON={rec['reason']!r}")
    else:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
