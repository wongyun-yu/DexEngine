#!/usr/bin/env python3
"""Robot self-penetration of a delivered trajectory: the owner of rule J-self-pen (threshold, counted pair classes,
measurement, verdict, merge reason and the manifest statement).

Rule: a delivered trajectory whose executed joints (`observation.joint_pos.robot`, every frame) have the robot inside
itself by more than ROBOT_SELF_PEN_MAX_M on a counted pair class is dropped. The unit is the trajectory; a clip leaves
only when every trajectory of it is dropped. Measured on the output, since training runs with robot self-collision off
and a clean reference can still give a penetrating rollout.
Joints read: every movable joint of the merged URDF, by name from the recorded table — arms, head and both hands'
fingers (HandSpec order). No neutral fill: a movable joint the table does not name, or a recorded joint that is not
movable in the URDF (a value the ruler could not place), raises. The torso is fixed joints of the canonical-variant URDF
(the body the sim spawns), so it has no recorded value. Ruler = cross_sets.CrossSetModel (the canon collision sets; no
second ruler): sets
RULER_SETS, robot geometry RULER_GEOM (arm and torso links = the sim colliders, hand links = the URDF <collision>
bodies), the URDF of sim_collider.resolved_urdf, no objects (the two sets read none). Depth = minus the signed distance
of mj_geomDistance (GJK/EPA).
Pair classes = the ruler's class strings mapped by CLASS_OF (link_shapes.group_of puts the EE link with the hand):
  AA arm-arm · AT arm <-> torso · HT hand <-> torso · HA hand <-> the other arm · HH hand-hand.
COUNTED = AA AT HT HA; HH is not counted. A class string outside CLASS_OF raises: a new ruler class is never silently
left uncounted.

Layers: worst (ruler rows of one frame -> the deepest counted pair) · measure (joint arrays, every frame) · verdict ·
marker · reason · statement · measure_joints (a recorded joint table by name) · measure_parquet (one episode file).
Wired in the final merge (record.store.merge_self_pen): a dropped trajectory's episodes are not merged and the pieces
line records them.
Marker: `[SELF_PEN] <trajectory> max <mm> pair <a>|<b> frame <f> -> keep|drop`, one line per measured trajectory.

  <retarget venv> -m dexengine.placement.collision.self_pen <episode parquet> --info <meta/info.json>
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import hashlib
import json
import os
import sqlite3
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Drop line: a counted pair deeper than this (m) in any frame of a recorded trajectory drops that trajectory.
ROBOT_SELF_PEN_MAX_M = 0.020
#: The canon collision sets measured: crossed hand/arm <-> hand/arm and arm/hand <-> torso.
RULER_SETS = ("1_cross", "4_torso")
#: Robot geometry of the ruler (cross_sets / link_shapes.ROBOT_GEOMS).
RULER_GEOM = "collision"
#: Query distance of the ruler (m): rows nearer than this come back; only penetrations (< 0) are counted.
QUERY_DISTMAX_M = 0.01
#: Ruler class string -> pair class.
CLASS_OF = {
    "arm-arm": "AA",
    "Rarm-torso": "AT",
    "Larm-torso": "AT",
    "Rhand-torso": "HT",
    "Lhand-torso": "HT",
    "hand-arm": "HA",
    "arm-hand": "HA",
    "hand-hand": "HH",
}
#: Pair classes the rule counts (hand-hand is not counted).
COUNTED = ("AA", "AT", "HT", "HA")
#: The recorded column measured (LeRobot feature of the delivered episodes).
JOINTS = "observation.joint_pos.robot"
MARK = "[SELF_PEN]"
REASON_HEAD = "self_pen"
STATEMENT_KEYS = ("class", "frame", "frames", "max_mm", "pair", "rule", "state", "verdict")
SIDES = ("right", "left")


@dataclass(frozen=True)
class Result:
    """The deepest counted penetration of one trajectory: depth (m, 0.0 = none), its class and links ('' = none), its
    frame (-1 = none) and the number of frames measured."""

    depth_m: float
    cls: str
    a: str
    b: str
    frame: int
    frames: int


def rule() -> dict:
    """The rule part of a statement: threshold, counted classes and the ruler."""
    return {
        "threshold_mm": round(ROBOT_SELF_PEN_MAX_M * 1000.0, 3),
        "counted": list(COUNTED),
        "ruler": {"module": "dexengine.placement.collision.cross_sets", "sets": list(RULER_SETS), "geom": RULER_GEOM},
        "measured": JOINTS,
    }


def worst(rows) -> tuple[float, str, str, str]:
    """Ruler rows of one frame [(set, class, link a, link b, distance, fromto)] -> (depth m, class, a, b) of the deepest
    counted penetration, (0.0, '', '', '') when there is none. An unknown class raises."""
    best = (0.0, "", "", "")
    for _set, cls, a, b, dist, _ft in rows:
        if cls not in CLASS_OF:
            raise ValueError(f"{MARK} ruler class {cls!r} has no pair class (known {sorted(CLASS_OF)})")
        if CLASS_OF[cls] in COUNTED and -float(dist) > best[0]:
            best = (-float(dist), CLASS_OF[cls], a, b)
    return best


def measure(model, body: dict, fingers: dict, base) -> Result:
    """Every frame of a trajectory on the ruler model: body {side: (joint names, (T, k))} = the non-finger joints, set
    by name (CrossSetModel.build_q) · fingers {side: (T, nF)} · base = the robot base position (the robot-only sets do
    not depend on it). The four arrays must have one length."""
    lens = {f"body {s}": len(body[s][1]) for s in SIDES} | {f"fingers {s}": len(fingers[s]) for s in SIDES}
    if len(set(lens.values())) != 1:
        raise ValueError(f"{MARK} joint arrays of different lengths {lens}")
    T = lens["body right"]
    best, at = (0.0, "", "", ""), -1
    for t in range(T):
        model.set_pose({s: (body[s][0], body[s][1][t]) for s in SIDES}, {s: fingers[s][t] for s in SIDES}, {}, base)
        w = worst(model.distances(QUERY_DISTMAX_M, sets=RULER_SETS)[2])
        if w[0] > best[0]:
            best, at = w, t
    return Result(best[0], best[1], best[2], best[3], at, T)


def verdict(res: Result) -> str:
    return "drop" if res.depth_m > ROBOT_SELF_PEN_MAX_M else "keep"


def marker(clip: str, res: Result) -> str:
    """The [SELF_PEN] line (mm with two decimals, as the statement: 20.004 mm never reads "20.0 -> drop")."""
    return (
        f"{MARK} {clip} max {res.depth_m * 1000.0:.2f} pair {res.a or '-'}|{res.b or '-'} frame {res.frame} -> "
        f"{verdict(res)}"
    )


def reason(res: Result) -> str | None:
    """The drop reason (head REASON_HEAD), None for a keep."""
    if verdict(res) == "keep":
        return None
    return f"{REASON_HEAD}{res.depth_m * 1000.0:.2f}mm({res.a}|{res.b}@{res.frame})"


def statement(res: Result) -> dict:
    """The manifest statement of one measured trajectory (keys STATEMENT_KEYS)."""
    return {
        "state": "measured",
        "max_mm": round(res.depth_m * 1000.0, 2),
        "class": res.cls,
        "pair": f"{res.a}|{res.b}" if res.a else "",
        "frame": res.frame,
        "frames": res.frames,
        "verdict": verdict(res),
        "rule": rule(),
    }


_MODELS: dict = {}


def model_for(layout):
    """The ruler model of a layout's URDF and fingers (no objects), built once per process."""
    from dexengine.placement.collision import cross_sets as CC  # noqa: PLC0415

    key = (str(layout.urdf), tuple(layout.finger_names["right"]), tuple(layout.finger_names["left"]))
    if key not in _MODELS:
        _MODELS[key] = CC.CrossSetModel(layout, tree_dir=None, geom=RULER_GEOM)
    return _MODELS[key]


class RobotLayout:
    """What the ruler reads of the robot (CrossSetModel's layout): the merged URDF of (arm, hand), the finger joint
    names per side (HandSpec order) and no object bodies."""

    def __init__(self, arm: str, hand: str):
        from dexengine.placement.collision import sim_collider as SC  # noqa: PLC0415
        from dexengine.placement.collision.hand_layout import _hand_spec_for  # noqa: PLC0415

        spec = _hand_spec_for(hand)
        self.arm, self.hand = arm, spec.name
        self.finger_names = {"right": tuple(spec.finger_joint_names_right), "left": tuple(spec.left())}
        self.urdf = SC.resolved_urdf(arm, spec.name)
        self.obj_body = {"right": None, "left": None}


def body_joints(model, layout) -> list:
    """The movable joints of the ruler's URDF that are not fingers (arms, head), in model order."""
    fing = {n for s in SIDES for n in layout.finger_names[s]}
    return [n for n in model.jq if n not in fing]


_MEAS_MEMO: dict = {}
_ROBOT_FP_CACHE: dict[tuple, str] = {}
_CACHE_CONN: dict[str, sqlite3.Connection] = {}
_CACHE_CTX: contextvars.ContextVar[tuple[bool, dict | None]] = contextvars.ContextVar(
    "self_pen_cache_ctx", default=(True, None)
)
CACHE_MARK = "[SELF_PEN_CACHE]"


@contextlib.contextmanager
def no_cache(fresh: dict | None = None):
    """Disable RAM/SQLite self_pen caching inside the block (oracle checks re-measure instead of reading cache)."""
    cur_on, cur_fresh = _CACHE_CTX.get()
    # Preserve an outer fresh map if an inner no_cache() is entered without overriding it.
    tok = _CACHE_CTX.set((False, fresh if fresh is not None else cur_fresh))
    try:
        yield
    finally:
        _CACHE_CTX.reset(tok)


def _disk_cache_path() -> Path | None:
    if os.environ.get("DEXENGINE_SELF_PEN_NO_CACHE", "0") == "1":
        return None
    raw = os.environ.get("DEXENGINE_SELF_PEN_CACHE", "").strip()
    if raw:
        return Path(raw)
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "dexengine" / "self_pen_v2.sqlite"


def _disk_conn() -> sqlite3.Connection | None:
    p = _disk_cache_path()
    if p is None:
        return None
    key = str(p)
    conn = _CACHE_CONN.get(key)
    if conn is not None:
        return conn
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(key, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS self_pen ("
            "k TEXT PRIMARY KEY, depth_m REAL, cls TEXT, a TEXT, b TEXT, frame INTEGER, frames INTEGER)"
        )
        _CACHE_CONN[key] = conn
    except (OSError, sqlite3.Error):
        return None
    return conn


def _hash_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else ""


def _ruler_code_fp() -> list[tuple[str, str]]:
    """Source digests of the collision ruler modules so any code edit invalidates cached measurements."""
    root = Path(__file__).resolve().parents[2]
    rels = (
        "placement/collision/self_pen.py",
        "placement/collision/cross_sets.py",
        "placement/collision/cross_sets_build.py",
        "placement/collision/link_shapes.py",
        "placement/collision/sim_collider.py",
        "placement/collision/torso_split.py",
        "placement/collision/det_fk.py",
        "placement/collision/det_math.py",
        "core/arms.py",
        "robots/wrist_hull.py",
    )
    return [(r, _hash_file(root / r)) for r in rels]


def _urdf_mesh_fps(urdf: Path) -> list[tuple[str, str]]:
    """Digests of all mesh files referenced by ``urdf`` (both hand <collision> and arm/torso <visual> meshes)."""
    from dexengine.core import paths as P  # noqa: PLC0415

    seen: dict[str, str] = {}
    root = ET.fromstring(urdf.read_bytes())
    for el in root.iter("mesh"):
        fn = el.attrib.get("filename", "")
        if not fn or fn in seen:
            continue
        mp = P.urdf_mesh(urdf, fn)
        seen[fn] = _hash_file(mp) if mp is not None else ""
    return sorted(seen.items())


def _robot_fp(combo: str, urdf: Path) -> str | None:
    """Full robot + ruler fingerprint (URDF + meshes + torso/arm/hand specs + ruler constants/code).

    Returns None when ``urdf`` does not exist on disk or ruler helpers are monkeypatched (disables caching in tests).
    """
    if not urdf.is_file():
        return None
    if getattr(RobotLayout, "__module__", "") != __name__ or getattr(model_for, "__module__", "") != __name__:
        return None
    st = urdf.stat()
    ckey = (combo, str(urdf), st.st_ino, st.st_mtime_ns, st.st_size)
    hit = _ROBOT_FP_CACHE.get(ckey)
    if hit is not None:
        return hit
    import mujoco  # noqa: PLC0415

    from dexengine.core import arms as CA  # noqa: PLC0415
    from dexengine.core import paths as P  # noqa: PLC0415
    from dexengine.placement.collision import sim_collider as SC  # noqa: PLC0415
    from dexengine.placement.collision import torso_split as TS  # noqa: PLC0415

    arm, hand, _variant = P.split_combo(combo, P.ARM_IDS, P.HAND_IDS)
    layout = RobotLayout(arm, hand)
    arm_spec = CA.ARM_REGISTRY.get(arm)
    payload = json.dumps(
        {
            "combo": combo,
            "urdf": _hash_file(urdf),
            "meshes": _urdf_mesh_fps(urdf),
            "sim_coll_rev": getattr(SC, "ARM_SIM_COLLIDER_REV", {}).get(arm),
            "arm_spec": repr(arm_spec),
            "fingers": {s: list(layout.finger_names[s]) for s in SIDES},
            "torso_consts": [
                getattr(TS, "TORSO_SPLIT_FRONT_P90_MM", None),
                getattr(TS, "TORSO_SPLIT_MAX_PARTS", None),
                getattr(TS, "ARM_REACH", None),
                getattr(TS, "_SPLIT_PIX_M", None),
                getattr(TS, "_SPLIT_DENSITY", None),
            ],
            "rule": rule(),
            "query_distmax_m": QUERY_DISTMAX_M,
            "class_of": sorted(CLASS_OF.items()),
            "robust_zero": True,
            "mujoco": getattr(mujoco, "__version__", ""),
            "code": _ruler_code_fp(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    fp = hashlib.sha256(payload.encode()).hexdigest()
    _ROBOT_FP_CACHE[ckey] = fp
    return fp


def _disk_key(combo: str, urdf: Path, names: list, tkey: str) -> str | None:
    rfp = _robot_fp(combo, urdf)
    if rfp is None:
        return None
    payload = json.dumps([rfp, list(names), tkey], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _disk_get(dkey: str) -> Result | None:
    conn = _disk_conn()
    if conn is None:
        return None
    try:
        row = conn.execute(
            "SELECT depth_m, cls, a, b, frame, frames FROM self_pen WHERE k = ?", (dkey,)
        ).fetchone()
    except sqlite3.Error:
        return None
    return Result(float(row[0]), str(row[1]), str(row[2]), str(row[3]), int(row[4]), int(row[5])) if row else None


def _disk_put(dkey: str, res: Result) -> None:
    conn = _disk_conn()
    if conn is None:
        return
    try:
        conn.execute(
            "INSERT OR REPLACE INTO self_pen (k, depth_m, cls, a, b, frame, frames) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (dkey, float(res.depth_m), res.cls, res.a, res.b, int(res.frame), int(res.frames)),
        )
        conn.commit()
    except sqlite3.Error:
        return


def _measure_joints_raw(combo: str, names: list, Q: np.ndarray) -> Result:
    """Uncached MuJoCo measurement of joint table Q on the ruler."""
    from dexengine.core import paths as P  # noqa: PLC0415

    arm, hand, _variant = P.split_combo(combo, P.ARM_IDS, P.HAND_IDS)
    layout = RobotLayout(arm, hand)
    model = model_for(layout)
    body = body_joints(model, layout)
    ix = {n: i for i, n in enumerate(names)}
    gone = [n for n in [*body, *layout.finger_names["right"], *layout.finger_names["left"]] if n not in ix]
    extra = [n for n in names if n not in model.jq]
    if gone or extra:
        raise KeyError(
            f"{MARK} recorded joints vs the movable joints of {Path(layout.urdf).name}: missing {gone[:4]} · not "
            f"movable {extra[:4]} — no neutral fill"
        )
    body_q = {"right": (body, Q[:, [ix[n] for n in body]]), "left": ([], Q[:, []])}
    fingers = {s: Q[:, [ix[n] for n in layout.finger_names[s]]] for s in SIDES}
    return measure(model, body_q, fingers, np.zeros(3))


def _measure_worker(args: tuple) -> tuple[str, Result]:
    tkey, combo, names, Q = args
    return tkey, _measure_joints_raw(combo, names, Q)


def _urdf_for_combo(combo: str) -> Path:
    from dexengine.core import paths as P  # noqa: PLC0415

    arm, hand, _variant = P.split_combo(combo, P.ARM_IDS, P.HAND_IDS)
    return Path(RobotLayout(arm, hand).urdf)


def measure_joints(combo: str, names: list, Q, *, use_cache: bool = True) -> Result:
    """A recorded robot joint table Q (T, len(names)) of the robot `combo` (`<arm>_<hand>`, the dataset's robot_type)
    on the ruler, every movable joint set from its column (module doc: no neutral fill)."""
    Q = np.asarray(Q, float)
    tkey = table_key(Q)
    ctx_on, ctx_fresh = _CACHE_CTX.get()
    if ctx_fresh is not None:
        fhit = ctx_fresh.get((combo, tuple(names), tkey))
        if fhit is not None:
            return fhit
    allow_cache = use_cache and ctx_on
    dkey = _disk_key(combo, _urdf_for_combo(combo), names, tkey) if allow_cache else None
    if dkey is not None:
        hit = _MEAS_MEMO.get(dkey)
        if hit is not None:
            print(f"{CACHE_MARK} hit=mem key={dkey[:12]}", file=sys.stderr, flush=True)
            return hit
        hit = _disk_get(dkey)
        if hit is not None:
            if len(_MEAS_MEMO) >= 1024:
                _MEAS_MEMO.pop(next(iter(_MEAS_MEMO)))
            _MEAS_MEMO[dkey] = hit
            print(f"{CACHE_MARK} hit=sqlite key={dkey[:12]}", file=sys.stderr, flush=True)
            return hit
    res = _measure_joints_raw(combo, names, Q)
    if dkey is not None:
        _disk_put(dkey, res)
        if len(_MEAS_MEMO) >= 1024:
            _MEAS_MEMO.pop(next(iter(_MEAS_MEMO)))
        _MEAS_MEMO[dkey] = res
    return res


def measure_joints_batch(
    combo: str,
    names: list,
    items: list[tuple[str, np.ndarray]],
    max_workers: int | None = None,
    *,
    use_cache: bool = True,
) -> dict[str, Result]:
    """Measure unique `(table_key, Q)` tables using RAM/SQLite cache (when enabled) and ProcessPoolExecutor."""
    out: dict[str, Result] = {}
    todo: list[tuple[str, str, list, np.ndarray, str | None]] = []
    ctx_on, _ = _CACHE_CTX.get()
    allow_cache = use_cache and ctx_on
    urdf = _urdf_for_combo(combo) if (items and allow_cache) else None
    n_mem = n_disk = 0
    for tkey, Q in items:
        if tkey in out:
            continue
        dkey = _disk_key(combo, urdf, names, tkey) if (allow_cache and urdf is not None) else None
        if dkey is not None:
            hit = _MEAS_MEMO.get(dkey)
            if hit is not None:
                out[tkey] = hit
                n_mem += 1
                continue
            hit = _disk_get(dkey)
            if hit is not None:
                _MEAS_MEMO[dkey] = hit
                out[tkey] = hit
                n_disk += 1
                continue
        todo.append((tkey, combo, names, np.asarray(Q, float), dkey))
    if n_mem or n_disk:
        print(
            f"{CACHE_MARK} batch hit={n_mem + n_disk}/{len(out) + len(todo)} "
            f"(mem={n_mem} sqlite={n_disk} miss={len(todo)})",
            file=sys.stderr,
            flush=True,
        )
    if not todo:
        return out
    from dexengine.core import capacity  # noqa: PLC0415

    dkeys = {tkey: dkey for tkey, _, _, _, dkey in todo}
    with capacity.sized("dexengine.placement.collision.self_pen", len(todo), max_workers) as cap:
        if cap.workers <= 1:
            for tkey, c, n, Q, dkey in todo:
                res = _measure_joints_raw(c, n, Q)
                if dkey is not None:
                    _disk_put(dkey, res)
                    _MEAS_MEMO[dkey] = res
                out[tkey] = res
            return out
        with ProcessPoolExecutor(cap.workers, initializer=capacity.worker_init, initargs=cap.initargs) as ex:
            for tkey, res in ex.map(_measure_worker, [(tkey, c, n, Q) for tkey, c, n, Q, _ in todo]):
                dkey = dkeys[tkey]
                if dkey is not None:
                    _disk_put(dkey, res)
                    _MEAS_MEMO[dkey] = res
                out[tkey] = res
    return out


def read_joints(parquet) -> np.ndarray:
    """The executed robot joints (T, n) of one episode file."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    col = pq.read_table(str(parquet), columns=[JOINTS]).column(0).combine_chunks()
    if pa.types.is_fixed_size_list(col.type):
        return col.values.to_numpy(zero_copy_only=False).reshape(len(col), col.type.list_size).astype(np.float64)
    return np.asarray(col.to_pylist(), float)


def table_key(Q) -> str:
    """The identity of one joint table (shape and bytes): the looks of one rollout share it."""
    import hashlib  # noqa: PLC0415

    Q = np.ascontiguousarray(Q)
    return hashlib.sha256(repr((Q.shape, Q.dtype.str)).encode() + Q.tobytes()).hexdigest()


def measure_parquet(parquet, info: dict) -> Result:
    """One episode file of a LeRobot dataset whose meta/info.json is `info` (robot_type + joint names)."""
    names = list(info["features"][JOINTS]["names"])
    return measure_joints(str(info["robot_type"]), names, read_joints(parquet))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("parquet")
    ap.add_argument("--info", required=True, help="the dataset's meta/info.json")
    a = ap.parse_args(argv)
    res = measure_parquet(a.parquet, json.loads(Path(a.info).read_text(encoding="utf-8")))
    print(marker(Path(a.parquet).name, res), flush=True)
    print(json.dumps(statement(res), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
