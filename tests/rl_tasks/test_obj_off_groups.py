"""Extra-slot <-> main-object collision groups (CPU, pxr only).

Verifies that `collision_obj_off` separates obj-off extra slots from main task objects via PhysicsCollisionGroup
(zero FilteredPairs) while preserving robot-off groups, dyn-pair groups, desk/receiver collisions, global group and
cross-env isolation, and that `extra_slot_audit` reads the cuts back from the stage.
"""

from __future__ import annotations

import types

import pytest

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from dexengine.rl.tasks.scene import collision_dyn_pairs as DG  # noqa: E402
from dexengine.rl.tasks.scene import collision_groups as CG  # noqa: E402
from dexengine.rl.tasks.scene import collision_obj_off as OG  # noqa: E402
from dexengine.rl.tasks.scene import extra_slot_audit as xa  # noqa: E402

ENVS = ["/World/envs/env_0", "/World/envs/env_1"]
GROUND = "/World/ground"


def _body(stage, path):
    UsdGeom.Xform.Define(stage, path)
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(path))
    return path


def _clone_groups(stage, global_paths):
    UsdPhysics.Scene.Define(stage, "/physicsScene").GetPrim().CreateAttribute(
        "physxScene:invertCollisionGroupFilter", Sdf.ValueTypeNames.Bool
    ).Set(True)
    UsdGeom.Scope.Define(stage, CG.ROOT)
    lay = stage.GetRootLayer()
    glob = None
    if global_paths:
        glob = CG.ROOT + "/global_group"
        CG._group_spec(lay, glob, global_paths, [glob])
    for i, env in enumerate(ENVS):
        g = f"{CG.ROOT}/group{i}"
        CG._group_spec(lay, g, [env], [g, *([glob] if glob else [])])
        if glob:
            lay.GetPrimAtPath(glob).relationships[CG.FILT].targetPathList.Append(g)


def _scene(with_global=True):
    stage = Usd.Stage.CreateInMemory()
    for env in ENVS:
        for p in (
            "Robot/link_a",
            "RobotL/link_b",
            "DeskCollisionTop",
            "object_right/body",
            "object_left/body",
            "extra_object_0/body",
            "extra_object_1/body",
            "extra_object_2/body",
            "support_disc_0/body",
        ):
            _body(stage, f"{env}/{p}")
    _body(stage, GROUND)
    _clone_groups(stage, [GROUND] if with_global else [])

    class Scene:
        AUTHORS_ROBOT_OFF_GROUPS = True

    sc = Scene()
    sc.stage = stage
    sc.env_prim_paths = list(ENVS)
    sc.cfg = types.SimpleNamespace(replicate_physics=False)
    return sc


@pytest.mark.parametrize("with_global", [True, False])
@pytest.mark.parametrize("with_dyn_pairs", [False, True])
def test_obj_off_groups_with_robot_off_and_dyn_pairs(with_global, with_dyn_pairs):
    sc = _scene(with_global)
    e0, e1 = ENVS
    # env_0: disc is robot-off; extra_0 is pure obj-off (moving); extra_1 is BOTH robot-off & obj-off (touched);
    # extra_2 stays in env group (receiver).
    CG.plan(sc, e0, [f"{e0}/support_disc_0", f"{e0}/extra_object_1"])
    CG.author_pending(sc)
    if with_dyn_pairs:
        DG.author(sc.stage, [(e0, f"{e0}/object_right", f"{e0}/object_left")])
    OG.plan(sc, e0, [f"{e0}/extra_object_0", f"{e0}/extra_object_1"], [f"{e0}/object_right", f"{e0}/object_left"])
    info = OG.author_pending(sc)
    assert info["envs"] == 1 and info["slots"] == 2
    OG.assert_done(sc)

    ix = CG.GroupIndex(sc.stage)
    rob = [f"{e0}/Robot/link_a", f"{e0}/RobotL/link_b"]
    objs = [f"{e0}/object_right/body", f"{e0}/object_left/body"]
    ex0, ex1, ex2 = f"{e0}/extra_object_0/body", f"{e0}/extra_object_1/body", f"{e0}/extra_object_2/body"
    disc, desk = f"{e0}/support_disc_0/body", f"{e0}/DeskCollisionTop"

    # Pure obj-off (moving): blocked vs main objs, allowed vs robot, desk, receiver, disc
    assert all(ix.blocked(ex0, o) for o in objs)
    assert not any(ix.blocked(ex0, r) for r in rob)
    assert not ix.blocked(ex0, desk) and not ix.blocked(ex0, ex2) and not ix.blocked(ex0, disc)
    # Both off (touched w/o robot-static): blocked vs main objs AND blocked vs robot
    assert all(ix.blocked(ex1, o) for o in objs)
    assert all(ix.blocked(ex1, r) for r in rob)
    assert not ix.blocked(ex1, ex0)
    # Receiver stays colliding with main objs and robot
    assert not any(ix.blocked(ex2, o) for o in objs) and not any(ix.blocked(ex2, r) for r in rob)
    # Disc stays blocked vs robot, allowed vs main objs
    assert all(ix.blocked(disc, r) for r in rob) and not any(ix.blocked(disc, o) for o in objs)
    # Main objs keep robot, desk, and dyn_pairs rule
    assert not any(ix.blocked(o, r) for o in objs for r in rob)
    assert not any(ix.blocked(o, desk) for o in objs)
    assert ix.blocked(objs[0], objs[1]) is with_dyn_pairs
    # Cross-env isolation & global ground preserved
    for a in [*rob, *objs, ex0, ex1, ex2, disc]:
        assert ix.blocked(a, f"{e1}/object_right/body")
        assert not ix.blocked(a, GROUND)


def test_extra_slot_audit_reads_obj_off_groups_with_zero_filtered_pairs():
    sc = _scene(with_global=False)
    e0 = ENVS[0]
    CG.plan(sc, e0, [f"{e0}/extra_object_1"])
    CG.author_pending(sc)
    OG.plan(sc, e0, [f"{e0}/extra_object_0", f"{e0}/extra_object_1"], [f"{e0}/object_right", f"{e0}/object_left"])
    OG.author_pending(sc)
    slots = [f"{e0}/extra_object_0", f"{e0}/extra_object_1", f"{e0}/extra_object_2"]
    robot = {f"{e0}/Robot/link_a", f"{e0}/RobotL/link_b"}
    objs = {f"{e0}/object_right/body", f"{e0}/object_left/body"}
    assert xa.filter_pairs(sc.stage, e0, slots, robot | objs) == set()
    gp = xa.group_pairs(sc.stage, slots, robot | objs)
    got = xa.rows(slots, ["moving", "touched", None], robot, objs, gp)
    assert xa.norm(got["RE"]) == "moving:ON touched:OFF empty:ON"
    assert xa.norm(got["OE"]) == "moving:OFF touched:OFF empty:ON"


def test_pending_plan_and_planted_defect_fail():
    sc = _scene(with_global=False)
    e0 = ENVS[0]
    OG.plan(sc, e0, [f"{e0}/extra_object_0"], [f"{e0}/object_right"])
    with pytest.raises(RuntimeError, match="still wait"):
        OG.assert_done(sc)
    OG.author_pending(sc)
    # Plant defect: allow obj_off0 <-> main_obj0
    og_p = sc.stage.GetPrimAtPath(f"{CG.ROOT}/{OG.OBJ_OFF_GROUP}0").GetRelationship(CG.FILT)
    og_p.AddTarget(Sdf.Path(f"{CG.ROOT}/{OG.MAIN_GROUP}0"))
    rows = [
        (
            e0,
            f"{CG.ROOT}/group0",
            "0",
            f"{CG.ROOT}/robot_off0",
            [f"{e0}/object_right"],
            True,
            [],
            [f"{e0}/extra_object_0"],
            [],
            [],
            [],
        )
    ]
    with pytest.raises(RuntimeError, match="still collides with main object"):
        OG.readback(sc.stage, rows)

    # Plant defect: sever robot0 <-> main_obj0; readback must catch it.
    sc2 = _scene(with_global=False)
    CG.plan(sc2, e0, [f"{e0}/extra_object_1"])
    CG.author_pending(sc2)
    OG.plan(sc2, e0, [f"{e0}/extra_object_0"], [f"{e0}/object_right"])
    OG.author_pending(sc2)
    mg_rel = sc2.stage.GetPrimAtPath(f"{CG.ROOT}/{OG.MAIN_GROUP}0").GetRelationship(CG.FILT)
    rg_rel = sc2.stage.GetPrimAtPath(f"{CG.ROOT}/{CG.ROBOT_GROUP}0").GetRelationship(CG.FILT)
    mg_rel.RemoveTarget(Sdf.Path(f"{CG.ROOT}/{CG.ROBOT_GROUP}0"))
    rg_rel.RemoveTarget(Sdf.Path(f"{CG.ROOT}/{OG.MAIN_GROUP}0"))
    rows2 = [
        (
            e0,
            f"{CG.ROOT}/group0",
            "0",
            f"{CG.ROOT}/robot_off0",
            [f"{e0}/object_right"],
            True,
            [],
            [f"{e0}/extra_object_0"],
            [],
            [f"{CG.ROOT}/{CG.ROBOT_GROUP}0", f"{CG.ROOT}/robot_off0"],
            [],
        )
    ]
    with pytest.raises(RuntimeError, match=f"main_obj blocked against {CG.ROOT}/{CG.ROBOT_GROUP}0"):
        OG.readback(sc2.stage, rows2)
