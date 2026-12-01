"""Extra-slot <-> main-object off as collision groups (mirroring collision_groups and collision_dyn_pairs).

Rule: inside an env where one or more active extra slots have `objects == "OFF"` (moving · touched · carried_attached),
none of those slots collide with the main task objects (`object_right`, `object_left`); every other pair keeps its row
(robot <-> slot follows `robot_off`, main object <-> main object follows `dyn_pairs`, main object <-> desk/receiver/
support stays on, nothing crosses envs).

Why collision groups instead of FilteredPairs: in PhysX 5 GPU simulation, `FilteredPairsAPI` targeting dynamic main
objects allocates ~365 KiB per pair in GPU narrowphase memory — on heavy multi-slot bundles (e.g. oakink2, 4096 envs,
K=3), authoring FilteredPairs on extra slots pushed peak VRAM past 31.3 GiB (OOM on 32 GiB GPUs), whereas collision groups
drop the exact same scene to ~22 GiB with zero FilteredPairs on extra slots.

Timing: planned in `collision_extra_slots` before parsing (`plan`), authored in `PostSpawnHookScene.filter_collisions`
right after `collision_groups` and `collision_dyn_pairs` (`author_pending`), checked at POSTINIT (`assert_done`).
Empty hidden extra slots (`kind is None`, `collision_enabled=False`) have no collider and are neither filtered nor
grouped. Needs only pxr.
"""

from __future__ import annotations

from dexengine.rl.tasks.scene import collision_groups as CG

PLAN_ATTR = "_obj_off_plan"  # scene attribute: {env_root: ([slot_roots], [main_obj_roots])}
INFO_ATTR = "_obj_off_groups"
MAIN_GROUP = "main_obj"
OBJ_OFF_GROUP = "obj_off"
BOTH_OFF_GROUP = "both_off"
MARK = "[OBJ_OFF_GROUPS]"


def can_use_groups(scene) -> bool:
    """True when Isaac Lab builds per-env collision groups (non-replicated PostSpawnHookScene)."""
    return bool(getattr(type(scene), "AUTHORS_ROBOT_OFF_GROUPS", False)) and not bool(
        getattr(getattr(scene, "cfg", None), "replicate_physics", True)
    )


def plan(scene, env_root: str, slots: list[str], main_objs: list[str]) -> None:
    """Queue `(env_root, obj-off slot roots, main object roots)` for collision-group authoring."""
    if not slots:
        return
    if not can_use_groups(scene):
        raise RuntimeError(f"{MARK} scene {type(scene).__name__} cannot author per-env obj-off collision groups")
    if not main_objs:
        raise RuntimeError(f"{MARK} {env_root}: no main object roots to separate from {slots}")
    todo = getattr(scene, PLAN_ATTR, None)
    if todo is None:
        todo = {}
        setattr(scene, PLAN_ATTR, todo)
    prev_s, prev_o = todo.get(env_root, ([], []))
    merged_s = prev_s + [s for s in slots if s not in prev_s]
    merged_o = prev_o + [o for o in main_objs if o not in prev_o]
    todo[env_root] = (merged_s, merged_o)


def author_pending(scene) -> dict | None:
    """Author the queued obj-off groups and read them back (None when nothing is queued)."""
    todo = getattr(scene, PLAN_ATTR, None)
    if not todo:
        return None
    items = [(r, s, o) for r, (s, o) in sorted(todo.items())]
    info = author(scene.stage, items)
    setattr(scene, PLAN_ATTR, None)
    setattr(scene, INFO_ATTR, info)
    return info


def assert_done(scene) -> None:
    """POSTINIT gate: a plan still pending means extra <-> main object still collide."""
    if todo := getattr(scene, PLAN_ATTR, None):
        raise RuntimeError(f"{MARK} {len(todo)} envs still wait for obj-off groups: filter_collisions never ran")


def _rows(stage, todo: list) -> list:
    """Resolve env group, pre-existing main-object groups (e.g. dyn_pairs) and slot splits (pure vs robot-off)."""
    env2g = CG._env_groups(stage)
    ix = CG.GroupIndex(stage)
    if not ix.invert:
        raise RuntimeError(f"{MARK} stage collision group filter is not inverted: listed groups would not collide")
    out = []
    for root, slots, main_objs in todo:
        g = env2g.get(root)
        if g is None:
            raise RuntimeError(f"{MARK} {root} has no env group under {CG.ROOT}")
        j = g.rsplit("group", 1)[-1]
        og = f"{CG.ROOT}/{CG.OFF_GROUP}{j}"
        g_partners = sorted(G for G in ix.filt if ix.allow(g, G))
        og_partners = sorted(G for G in ix.filt if ix.allow(og, G)) if og in ix.filt else []
        existing_main = sorted({grp for o in main_objs for grp in ix.groups_of(o) if grp != g})
        need_main = any(g in ix.groups_of(o) for o in main_objs)
        if existing_main and need_main:
            raise RuntimeError(f"{MARK} {root}: main objects split between {g} and {existing_main}")
        pure = [s for s in slots if og not in ix.groups_of(s)]
        both = [s for s in slots if og in ix.groups_of(s)]
        out.append((root, g, j, og, main_objs, need_main, existing_main, pure, both, g_partners, og_partners))
    return out


def _apply_row(lay, row) -> int:
    """Write the Sdf group specs for one env; return number of new groups created."""
    _root, g, j, og, main_objs, need_main, existing_main, pure, both, g_partners, og_partners = row
    from pxr import Sdf  # noqa: PLC0415

    gs = lay.GetPrimAtPath(g)
    g_exc = gs.relationships.get(CG.EXC) or Sdf.RelationshipSpec(gs, CG.EXC, False)
    made = 0
    if need_main:
        mg = f"{CG.ROOT}/{MAIN_GROUP}{j}"
        CG._group_spec(lay, mg, main_objs, [mg, *g_partners])
        for o in main_objs:
            g_exc.targetPathList.Append(o)
        for p in g_partners:
            lay.GetPrimAtPath(p).relationships[CG.FILT].targetPathList.Append(mg)
        main_groups = {mg}
        made += 1
    else:
        main_groups = set(existing_main)

    pure_path = None
    if pure:
        pure_path = f"{CG.ROOT}/{OBJ_OFF_GROUP}{j}"
        partners = [p for p in g_partners if p not in main_groups]
        CG._group_spec(lay, pure_path, pure, [pure_path, *partners])
        for s in pure:
            g_exc.targetPathList.Append(s)
        for p in partners:
            lay.GetPrimAtPath(p).relationships[CG.FILT].targetPathList.Append(pure_path)
        made += 1

    if both:
        bp = f"{CG.ROOT}/{BOTH_OFF_GROUP}{j}"
        ogs = lay.GetPrimAtPath(og)
        og_inc = ogs.relationships[CG.INC].targetPathList
        both_set = {Sdf.Path(s) for s in both}
        og_inc.appendedItems = [p for p in og_inc.appendedItems if p not in both_set]
        og_inc.prependedItems = [p for p in og_inc.prependedItems if p not in both_set]
        og_inc.explicitItems = [p for p in og_inc.explicitItems if p not in both_set]
        partners = [p for p in og_partners if p not in main_groups]
        if pure_path:
            partners.append(pure_path)
        CG._group_spec(lay, bp, both, [bp, *partners])
        for p in partners:
            lay.GetPrimAtPath(p).relationships[CG.FILT].targetPathList.Append(bp)
        made += 1
    return made


def author(stage, todo: list) -> dict:
    """Author obj-off collision groups for `todo = [(env_root, [slots], [main_objs])]` and verify via read-back."""
    from pxr import Sdf  # noqa: PLC0415

    rows = _rows(stage, todo)
    lay = stage.GetRootLayer()
    for _root, _g, j, _og, _mo, need_main, _em, pure, both, _gp, _ogp in rows:
        names = (
            ([f"{MAIN_GROUP}{j}"] if need_main else [])
            + ([f"{OBJ_OFF_GROUP}{j}"] if pure else [])
            + ([f"{BOTH_OFF_GROUP}{j}"] if both else [])
        )
        for nm in names:
            if stage.GetPrimAtPath(f"{CG.ROOT}/{nm}").IsValid():
                raise RuntimeError(f"{MARK} {CG.ROOT}/{nm} already exists: authored twice")
    groups = 0
    with Sdf.ChangeBlock():
        for row in rows:
            groups += _apply_row(lay, row)
    readback(stage, rows)
    n_slots = sum(len(r[7]) + len(r[8]) for r in rows)
    info = {"groups": groups, "envs": len(rows), "slots": n_slots}
    print(
        f"{MARK} extra <-> main object = collision groups {groups} (envs {len(rows)} · slots {n_slots} · "
        "0 FilteredPairs · read-back ok)",
        flush=True,
    )
    return info


def readback(stage, rows: list) -> None:
    """Verify every authored env: obj-off slots blocked vs main objects, robot rules and env partners preserved."""
    ix = CG.GroupIndex(stage)
    bad = []
    for root, g, j, _og, main_objs, need_main, existing_main, pure, both, g_partners, _ogp in rows:
        rg = f"{CG.ROOT}/{CG.ROBOT_GROUP}{j}"
        mg_want = {f"{CG.ROOT}/{MAIN_GROUP}{j}"} if need_main else set(existing_main)
        mo_bodies = [b for o in main_objs for b in CG._bodies(stage, o)]
        if not mo_bodies or any(not (ix.groups_of(b) <= mg_want and ix.groups_of(b)) for b in mo_bodies):
            bad.append(f"{root}: main objects not in {sorted(mg_want)}")
        for s in pure:
            sb = CG._bodies(stage, s)
            want = {f"{CG.ROOT}/{OBJ_OFF_GROUP}{j}"}
            if not sb or any(ix.groups_of(b) != want for b in sb):
                bad.append(f"{root} {s}: not in {want}")
            if any(not ix.blocked(b, o) for b in sb for o in mo_bodies):
                bad.append(f"{root} {s}: still collides with main object")
            if rg in ix.filt and not ix.allow(next(iter(want)), rg):
                bad.append(f"{root} {s}: blocked against robot {rg}")
        for s in both:
            sb = CG._bodies(stage, s)
            want = {f"{CG.ROOT}/{BOTH_OFF_GROUP}{j}"}
            if not sb or any(ix.groups_of(b) != want for b in sb):
                bad.append(f"{root} {s}: not in {want}")
            if any(not ix.blocked(b, o) for b in sb for o in mo_bodies):
                bad.append(f"{root} {s}: still collides with main object")
            if rg in ix.filt and ix.allow(next(iter(want)), rg):
                bad.append(f"{root} {s}: still collides with robot {rg}")
        if need_main:
            mg = f"{CG.ROOT}/{MAIN_GROUP}{j}"
            bad.extend(
                f"{root}: main_obj blocked against {partner}"
                for partner in (*g_partners, g)
                if partner in ix.filt and not ix.allow(mg, partner)
            )
    if bad:
        raise RuntimeError(f"{MARK} read-back: {len(bad)} mismatches: " + " · ".join(bad[:3]))
