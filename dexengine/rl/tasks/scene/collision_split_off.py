"""Split-articulation inter-robot OFF (``canon_r2r3off``: ``r2,r3l``) as per-env collision groups.

Rule: under ``DEXENGINE_BI_SPLIT_ARTIC=1`` with ``DEXENGINE_BI_SPLIT_OFF=r2,r3l``, every rigid body of ``/Robot``
(right arm, right hand, torso, head, base) is blocked against every rigid body of ``/RobotL`` (left arm, left hand).
Every other pair keeps its exact collision rule: each articulation collides with desk, main objects, supports,
dyn-pair groups, obj-off groups, and global group; both stay blocked against ``robot_off`` / ``both_off`` and other
envs; intra-articulation pairs keep ``enabledSelfCollisions=False``.

Why collision groups instead of ``FilteredPairsAPI``: authoring all ``/Robot x /RobotL`` pairs as ``FilteredPairsAPI``
creates ~450 targets/env (~1.84M USD relationships at NE=4096), bloating stage authoring, host RAM, GPU narrowphase
memory, and substep pair filtering. Authoring two collision groups per env (``robot_r<j>`` and ``robot_l<j>``)
achieves the exact same PhysX collision truth table with 0 ``FilteredPairsAPI`` targets.

Timing: planned in ``collision_filter.split_author_off_rows`` before parsing (``plan``), authored LAST in
``PostSpawnHookScene.filter_collisions`` (after ``collision_groups``, ``collision_dyn_pairs``, and
``collision_obj_off`` so their group partner graphs are inherited verbatim), and checked at POSTINIT
(``assert_done``). Needs only pxr.
"""

from __future__ import annotations

from dexengine.rl.tasks.scene import collision_groups as CG

PLAN_ATTR = "_split_off_group_plan"  # scene attribute: [env_root, ...]
INFO_ATTR = "_split_off_groups"
RIGHT_GROUP = "robot_r"
LEFT_GROUP = "robot_l"
MARK = "[SPLIT_OFF_GROUPS]"


def can_use_groups(scene) -> bool:
    """True when Isaac Lab builds per-env collision groups (non-replicated PostSpawnHookScene)."""
    return bool(getattr(type(scene), "AUTHORS_ROBOT_OFF_GROUPS", False)) and not bool(
        getattr(getattr(scene, "cfg", None), "replicate_physics", True)
    )


def plan(scene, env_roots: list[str]) -> int:
    """Queue env roots whose ``/Robot`` <-> ``/RobotL`` collision is cut via collision groups."""
    if not env_roots:
        return 0
    if not can_use_groups(scene):
        raise RuntimeError(f"{MARK} scene {type(scene).__name__} cannot author per-env split-off collision groups")
    todo = list(getattr(scene, PLAN_ATTR, None) or [])
    for r in env_roots:
        if r not in todo:
            todo.append(r)
    setattr(scene, PLAN_ATTR, todo)
    return len(todo)


def author_pending(scene) -> dict | None:
    """Author queued split-off robot groups and read them back (None when nothing is queued)."""
    todo = getattr(scene, PLAN_ATTR, None)
    if not todo:
        return None
    info = author(scene.stage, sorted(todo))
    setattr(scene, PLAN_ATTR, None)
    setattr(scene, INFO_ATTR, info)
    return info


def assert_done(scene) -> None:
    """POSTINIT gate: a plan still pending means ``/Robot`` <-> ``/RobotL`` still collide."""
    if todo := getattr(scene, PLAN_ATTR, None):
        raise RuntimeError(f"{MARK} {len(todo)} envs still wait for split-off groups: filter_collisions never ran")


def _adj_map(filt: dict[str, set[str]]) -> dict[str, set[str]]:
    """Build symmetric collision-partner adjacency map in O(E) from ``GroupIndex.filt``."""
    adj: dict[str, set[str]] = {g: set(ts) for g, ts in filt.items()}
    for g, ts in filt.items():
        for t in ts:
            adj.setdefault(t, set()).add(g)
    return adj


def _rows(stage, env_roots: list[str]) -> list:
    """Resolve current parent group (``robot<j>`` or ``group<j>``) and its exact collision partners per env."""
    env2g = CG._env_groups(stage)
    ix = CG.GroupIndex(stage)
    if not ix.invert:
        raise RuntimeError(f"{MARK} stage collision group filter is not inverted: listed groups would not collide")
    adj = _adj_map(ix.filt)
    out = []
    for root in env_roots:
        g = env2g.get(root)
        if g is None:
            raise RuntimeError(f"{MARK} {root} has no env group under {CG.ROOT}")
        j = g.rsplit("group", 1)[-1]
        r_path, l_path = f"{root}/Robot", f"{root}/RobotL"
        if not (stage.GetPrimAtPath(r_path).IsValid() and stage.GetPrimAtPath(l_path).IsValid()):
            raise RuntimeError(f"{MARK} {root}: missing /Robot or /RobotL")
        rg = f"{CG.ROOT}/{CG.ROBOT_GROUP}{j}"
        parent = rg if rg in ix.filt else g
        partners = sorted(G for G in adj.get(parent, ()) if G in ix.filt and G != rg)
        out.append((root, g, j, parent, r_path, l_path, partners))
    return out


def _apply_row(lay, row) -> None:
    """Write ``robot_r<j>`` and ``robot_l<j>`` specs for one env and detach both from ``parent``."""
    from pxr import Sdf  # noqa: PLC0415

    _root, _g, j, parent, r_path, l_path, partners = row
    ps = lay.GetPrimAtPath(parent)
    if parent.rsplit("/", 1)[-1].startswith(CG.ROBOT_GROUP):
        inc = ps.relationships[CG.INC].targetPathList
        drop = {Sdf.Path(r_path), Sdf.Path(l_path)}
        inc.appendedItems = [p for p in inc.appendedItems if p not in drop]
        inc.prependedItems = [p for p in inc.prependedItems if p not in drop]
        inc.explicitItems = [p for p in inc.explicitItems if p not in drop]
    else:
        exc = ps.relationships.get(CG.EXC) or Sdf.RelationshipSpec(ps, CG.EXC, False)
        exc.targetPathList.Append(r_path)
        exc.targetPathList.Append(l_path)

    for nm, member in ((f"{RIGHT_GROUP}{j}", r_path), (f"{LEFT_GROUP}{j}", l_path)):
        gp = f"{CG.ROOT}/{nm}"
        CG._group_spec(lay, gp, [member], [gp, *partners])
        for p in partners:
            pp = lay.GetPrimAtPath(p)
            rel = pp.relationships.get(CG.FILT) or Sdf.RelationshipSpec(pp, CG.FILT, False)
            rel.targetPathList.Append(gp)


def author(stage, env_roots: list[str]) -> dict:
    """Author ``robot_r<j>`` / ``robot_l<j>`` collision groups for ``env_roots`` and verify via read-back."""
    from pxr import Sdf  # noqa: PLC0415

    rows = _rows(stage, env_roots)
    lay = stage.GetRootLayer()
    for _root, _g, j, _parent, _rp, _lp, _partners in rows:
        for nm in (f"{RIGHT_GROUP}{j}", f"{LEFT_GROUP}{j}"):
            if stage.GetPrimAtPath(f"{CG.ROOT}/{nm}").IsValid():
                raise RuntimeError(f"{MARK} {CG.ROOT}/{nm} already exists: authored twice")
    with Sdf.ChangeBlock():
        for row in rows:
            _apply_row(lay, row)
    readback(stage, rows)
    info = {"groups": 2 * len(rows), "envs": len(rows)}
    print(
        f"{MARK} /Robot <-> /RobotL = collision groups {info['groups']} (envs {info['envs']} x 2 · "
        "0 FilteredPairs · all env/robot-off/dyn-pair/obj-off partners preserved · read-back ok)",
        flush=True,
    )
    return info


def readback(stage, rows: list) -> None:
    """Verify every authored env: ``/Robot`` in ``robot_r<j>``, ``/RobotL`` in ``robot_l<j>``, mutually blocked."""
    ix = CG.GroupIndex(stage)
    adj = _adj_map(ix.filt)
    bad = []
    for root, _g, j, _parent, r_path, l_path, partners in rows:
        gr, gl = f"{CG.ROOT}/{RIGHT_GROUP}{j}", f"{CG.ROOT}/{LEFT_GROUP}{j}"
        rb, lb = CG._bodies(stage, r_path), CG._bodies(stage, l_path)
        for label, bodies, want in (("Robot", rb, gr), ("RobotL", lb, gl)):
            wrong = [(b, sorted(v)) for b in bodies if (v := ix.groups_of(b)) != {want}]
            if not bodies or wrong:
                bad.append(f"{root} {label}: bodies {len(bodies)} · not in {want} alone: {wrong[:2]}")
            reach = sorted(G for G in adj.get(want, ()) if G in ix.filt)
            if reach != sorted({want, *partners}):
                bad.append(f"{root} {want} collides with {reach}, not {sorted({want, *partners})}")
        if ix.allow(gr, gl):
            bad.append(f"{root} {gr} <-> {gl} still collide")
    if bad:
        raise RuntimeError(f"{MARK} read-back: {len(bad)} mismatches: " + " · ".join(bad[:3]))


def cut(stage, cls: dict[str, str], robot_bodies: set[str]) -> tuple[int, int]:
    """Count ``(R2_cut, R3l_cut)`` inter-articulation robot pairs blocked by collision groups (for collision_check)."""
    if not robot_bodies:
        return 0, 0
    right_arm_hand = [b for b in robot_bodies if cls.get(b) in ("RA", "RH")]
    torso = [b for b in robot_bodies if cls.get(b) == "OTHER"]
    left = [b for b in robot_bodies if cls.get(b) in ("LA", "LH")]
    if not left or not (right_arm_hand or torso):
        return 0, 0
    ix = CG.GroupIndex(stage)
    r2 = sum(ix.blocked(a, b) for a in right_arm_hand for b in left)
    r3l = sum(ix.blocked(a, b) for a in torso for b in left)
    return r2, r3l
