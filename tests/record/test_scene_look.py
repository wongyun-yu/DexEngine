"""Look D is part of every scene (dexengine.rl.env_setup.scene_look) and its layer carries no physics.

Physics oracle (independent of look_d's own stripper): every prim of the stage is read before and after
look_d.build() — instance proxies included — as (type, physics applied schemas, physics attributes, effective physics
material of a collider). A prim the look adds may hold no physics schema or physics type (physics attributes without
their schema are not read by PhysX — assumed); a prim that existed keeps its whole physics view. The effective physics
material follows the rule assumed for PhysX (to be confirmed by the Isaac A/B): the material bound for the physics
purpose (falling back to the all-purpose binding) counts only when it carries PhysicsMaterialAPI. The look rebinds
/World/Floor and the desk tops all-purpose with strongerThanDescendants, so the oracle also reads the colliders'
materials, which an API walk alone would not see.
The fake scene follows Isaac Lab's patterns (a physics-purpose material on the ground collider and the desk collider,
a robot link with a collider and a head camera, two cloned desks); its props carry the physics APIs the mirror's props
carry (and a PhysX one). With the look mirror present (DEXENGINE_MAIN_ROOT), the same oracle runs on the real props.
Mode: train-lite only in training and judge processes; the switch defaults to off and older records read it as off.
Structure: look_d.apply has one caller (scene_look.apply), scene_look.apply one (EvalEnv's event_manager setter).
"""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

from dexengine.record.looks import look_assets as LA  # noqa: E402
from dexengine.record.looks import look_d as LD  # noqa: E402
from dexengine.record.looks import look_guard as LG  # noqa: E402
from dexengine.record.looks import rev as RV  # noqa: E402
from dexengine.rl import app as TK  # noqa: E402
from dexengine.rl.tasks import switches  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PHYS = ("Physics", "Physx")  # schema and type name prefixes (UsdPhysics, PhysxSchema)
PHYS_ATTR = ("physics:", "physx")  # attribute namespaces


# ---- the oracle ----------------------------------------------------------------------------------------------------
def _eff_material(prim):
    if not prim.HasAPI(UsdPhysics.CollisionAPI):
        return None
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    return str(mat.GetPath()) if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI) else None


def physics_view(stage) -> dict:
    """{prim path: (type if physics, physics schemas, physics attributes, effective physics material)}. Schemas come
    from the prim type info (GetAppliedSchemas leaves out schemas without a loaded plugin, e.g. PhysxSchema)."""
    out = {}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        tp = prim.GetTypeName()
        out[str(prim.GetPath())] = (
            tp if tp.startswith(PHYS) else "",
            tuple(sorted(s for s in prim.GetPrimTypeInfo().GetAppliedAPISchemas() if s.startswith(PHYS))),
            tuple(
                sorted((a.GetName(), repr(a.Get())) for a in prim.GetAttributes() if a.GetName().startswith(PHYS_ATTR))
            ),
            _eff_material(prim),
        )
    return out


def physics_changes(before: dict, after: dict) -> list[str]:
    """What the look changed in physics: an added prim with a physics type, schema or material, or a changed physics
    view of an existing prim. An added prim's physics attributes alone do not count: PhysX reads them only through
    their applied schema (the mirror's props keep physics:approximation · physics:collisionEnabled authored in their
    files once their collision APIs are removed)."""
    bad = [f"added {p}: {v}" for p, v in after.items() if p not in before and (v[0], v[1], v[3]) != ("", (), None)]
    bad += [f"changed {p}: {before[p]} -> {after[p]}" for p in before if p in after and before[p] != after[p]]
    bad += [f"removed {p}" for p in before if p not in after]
    return bad


# ---- the fake scene and mirror -----------------------------------------------------------------------------------
def _phys_material(stage, path, mu):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(mu)
    api.CreateDynamicFrictionAttr(mu)
    return mat


def _collider(stage, path, mat=None, purpose="physics"):
    c = UsdGeom.Cube.Define(stage, path)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat, materialPurpose=purpose)
    return c


def _desk(stage, env):
    m = UsdGeom.Mesh.Define(stage, f"/World/envs/{env}/Desk/Top/Wood")
    m.CreatePointsAttr([Gf.Vec3f(0, -0.6, 0.76), Gf.Vec3f(0.6, -0.6, 0.76), Gf.Vec3f(0.6, 0.6, 0.76)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])


def fake_scene(n_envs: int = 2, trap: bool = False):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    UsdLux.DomeLight.Define(stage, "/World/light").CreateIntensityAttr(2500.0)
    UsdGeom.Cube.Define(stage, "/World/Floor")  # the visual floor: no collision
    _collider(stage, "/World/GroundPlane/collisionPlane", _phys_material(stage, "/World/PhysicsMaterials/ground", 1.0))
    for i in range(n_envs):
        env = f"env_{i}"
        _desk(stage, env)
        dm = _phys_material(stage, f"/World/envs/{env}/deskMaterial", 0.8)
        _collider(stage, f"/World/envs/{env}/DeskCollisionTop", dm)
        link = UsdGeom.Xform.Define(stage, f"/World/envs/{env}/Robot/head_link").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(link)
        UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(f"/World/envs/{env}/Robot"))
        _collider(stage, f"/World/envs/{env}/Robot/head_link/collision", dm)
        UsdGeom.Camera.Define(stage, f"/World/envs/{env}/Robot/head_link/HeadCamera")
    if trap:  # a collider whose physics material is bound all-purpose under the look's floor binding
        _collider(stage, "/World/Floor/trap", _phys_material(stage, "/World/PhysicsMaterials/trap", 0.3), purpose="")
    return stage


def _fake_prop(path: Path) -> None:
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, "/Root")
    st.SetDefaultPrim(root.GetPrim())
    c = UsdGeom.Cube.Define(st, "/Root/mesh")
    c.CreateSizeAttr(0.5)
    p = c.GetPrim()
    UsdPhysics.CollisionAPI.Apply(p)
    UsdPhysics.MeshCollisionAPI.Apply(p)
    UsdPhysics.RigidBodyAPI.Apply(p)
    p.AddAppliedSchema("PhysxCollisionAPI")
    st.Save()


@pytest.fixture
def fake_mirror(tmp_path, monkeypatch):
    """look_d.local -> files under tmp (empty MDLs, props with physics APIs); the metal-0 rebinding (a visual material
    swap that needs the real textures) is a no-op here and runs in the real-mirror test."""
    made = {}

    def local(src):
        if src not in made:
            p = tmp_path / "mirror" / Path(src).name
            p.parent.mkdir(exist_ok=True)
            _fake_prop(p) if p.suffix in (".usd", ".usda", ".usdc") else p.write_text("")
            made[src] = p
        return str(made[src])

    monkeypatch.setattr(LD, "local", local)
    monkeypatch.setattr(LD, "verify_mirror", lambda check_sha=True: 0)
    monkeypatch.setattr(RV, "metal0_apply", lambda stage, props: None)
    return made


@pytest.fixture
def fake_carb(monkeypatch):
    store = {}
    settings = types.SimpleNamespace(set=store.__setitem__, get=store.get)
    carb = types.ModuleType("carb")
    carb.settings = types.SimpleNamespace(get_settings=lambda: settings)
    monkeypatch.setitem(sys.modules, "carb", carb)
    LG.clear("test")
    yield store
    LG.clear("test")


# ---- physics identity of the layer ---------------------------------------------------------------------------------
def test_look_layer_adds_no_physics(fake_mirror):
    stage = fake_scene()
    before = physics_view(stage)
    done = LD.build(stage)
    after = physics_view(stage)
    assert physics_changes(before, after) == []
    assert done["physics_api_removed"] == 4 * len(LA.PROPS)  # Collision · MeshCollision · RigidBody · PhysxCollision
    assert done["desks"] == 2 and stage.GetPrimAtPath("/World/AugMaterials/look_desk").IsValid()
    assert not stage.GetPrimAtPath("/World/AugMaterials/look_desk_1").IsValid()  # one material for every desk


def test_the_oracle_sees_a_prop_that_keeps_its_physics(fake_mirror, monkeypatch):
    """Negative trial: without the stripper the props' colliders are added physics."""
    monkeypatch.setattr(LD, "_strip_physics", lambda root: (0, 0))
    stage = fake_scene()
    before = physics_view(stage)
    LD.build(stage)
    bad = physics_changes(before, physics_view(stage))
    assert len(bad) == len(LA.PROPS) and all("/World/CollectLook/props/" in b for b in bad)


def test_the_oracle_sees_a_rebound_physics_material(fake_mirror):
    """Negative trial: a collider whose physics material is bound all-purpose below the look's floor binding loses it
    (the look's MDL wins and carries no PhysicsMaterialAPI) — the oracle reports it."""
    stage = fake_scene(trap=True)
    before = physics_view(stage)
    LD.build(stage)
    after = physics_view(stage)
    assert physics_changes(before, after) == [
        f"changed /World/Floor/trap: {before['/World/Floor/trap']} -> {after['/World/Floor/trap']}"
    ]
    assert (before["/World/Floor/trap"][3], after["/World/Floor/trap"][3]) == ("/World/PhysicsMaterials/trap", None)


def test_a_physics_prim_in_a_prop_dies(fake_mirror, tmp_path):
    stage = fake_scene()
    src = Path(fake_mirror.get(LA.PROPS[0][0]) or LD.local(LA.PROPS[0][0]))
    st = Usd.Stage.Open(str(src))
    UsdPhysics.RevoluteJoint.Define(st, "/Root/joint")
    st.Save()
    with pytest.raises(SystemExit, match="physics prim"):
        LD.build(stage)


def _real_mirror() -> dict:
    """{mirror path: local file} of the props and MDLs, resolved at collection (the suite's fixtures move the data root
    to a temporary folder); {} when any is missing."""
    try:
        srcs = [s for s, *_ in LA.PROPS] + list(LA.MDL.values())
        files = {s: LA.local(s) for s in srcs}
    except (Exception, SystemExit):  # noqa: BLE001 — a file missing from the mirror (InputMissingError) or no data root
        return {}
    return files if all(Path(f).is_file() for f in files.values()) else {}


REAL = _real_mirror()


@pytest.mark.skipif(not REAL, reason="look mirror absent (python -m dexengine.record.looks.look_d --mirror)")
def test_real_props_add_no_physics(monkeypatch):
    monkeypatch.setattr(LD, "local", REAL.__getitem__)
    monkeypatch.setattr(LD, "verify_mirror", lambda check_sha=True: 0)  # the desk asset is not opened here
    stage = fake_scene()
    before = physics_view(stage)
    done = LD.build(stage)
    assert physics_changes(before, physics_view(stage)) == [] and done["physics_api_removed"] > 0


# ---- full and train-lite ------------------------------------------------------------------------------------------
def test_full_look_sets_the_token_and_the_record_reads_it(fake_mirror, fake_carb):
    stage = fake_scene(n_envs=1)
    meta = LD.apply(stage)
    assert LG.applied() and LD.applied(stage) is meta
    assert meta["applied"]["desk_tile_m"] == [1.0] and fake_carb["/rtx/post/tonemap/op"] == 7
    with pytest.raises(SystemExit, match="carries no full look"):
        LD.applied(fake_scene(n_envs=1))  # another stage


def test_train_lite_drops_the_listed_parts_only(fake_mirror, fake_carb, monkeypatch):
    monkeypatch.setattr(LD, "verify_mirror", lambda check_sha=True: pytest.fail("train-lite reads no mirror"))
    stage = fake_scene()
    before = physics_view(stage)
    assert LD.apply(stage, lite=True) == {}
    assert physics_changes(before, physics_view(stage)) == []
    assert not LG.applied()  # no token: a frame write dies
    with pytest.raises(SystemExit, match="carries no full look"):
        LD.applied(stage)
    assert all(stage.GetPrimAtPath(f"{LD.ROOM_ROOT}/{w}").IsValid() for w in LD.WALLS)
    assert not stage.GetPrimAtPath(LD.LOOK_ROOT).IsValid() and not stage.GetPrimAtPath("/World/AugMaterials").IsValid()
    assert stage.GetPrimAtPath("/World/light").GetAttribute("inputs:intensity").Get() == 0.0
    assert set(LD.TRAIN_LITE_DROP) < set(LD.PARTS) and "room" not in LD.TRAIN_LITE_DROP


# ---- mode and switch -----------------------------------------------------------------------------------------------
@pytest.fixture
def lite_switch(monkeypatch):
    def set_(on: bool):
        monkeypatch.setattr(switches, "current", lambda environ=None: switches.build({"look_train_lite": on}))

    return set_


LITE_ENV = "DEXENGINE_LOOK_TRAIN_LITE"


@pytest.mark.parametrize(
    ("entry", "extra", "want"),
    [
        ("train", {}, True),
        ("judge", {}, True),
        ("judge", {TK.TRAJ_RECORD: "x.npz"}, None),
        ("render", {}, None),
        ("replay", {}, None),
    ],
)
def test_train_lite_only_in_training_and_judging(lite_switch, entry, extra, want):
    env = {TK.ENTRY_ENV: entry, **extra}
    lite_switch(False)
    assert TK.look_lite(env) is False
    lite_switch(True)
    if want is None:
        with pytest.raises(ValueError, match="always build the full look D"):
            TK.look_lite(env)
    else:
        assert TK.look_lite(env) is want


def test_switch_defaults_off_and_older_records_read_it_off(tmp_path, capsys):
    assert switches.ENV_NAME["look_train_lite"] == LITE_ENV and switches.RLSwitches().look_train_lite is False
    p = switches.write(tmp_path / "sw.json", switches.RLSwitches())
    body = json.loads(p.read_text())
    del body["values"]["look_train_lite"]
    p.write_text(json.dumps(body))
    sw, given = switches.read(p)
    assert sw.look_train_lite is False and "look_train_lite" in given
    assert "filled look_train_lite=False" in capsys.readouterr().out


def test_drawing_calls_force_the_full_look():
    from dexengine.rl.launch import modes

    assert modes.FULL_LOOK == {LITE_ENV: "0"} and LITE_ENV in switches.FIELD_OF


# ---- structure: one caller each ------------------------------------------------------------------------------------
def _callers(module: str, mod_name: str, func: str) -> set:
    out = set()
    for top in ("dexengine", "experiments", "ops", "scripts"):
        for f in (REPO / top).rglob("*.py"):
            text = f.read_text(errors="replace")
            if mod_name not in text:
                continue
            tree = ast.parse(text)
            names = {
                a.asname or a.name
                for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and n.module == module
                for a in n.names
                if a.name == mod_name
            }
            for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
                for n in ast.walk(fn):
                    if (
                        isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr == func
                        and isinstance(n.func.value, ast.Name)
                        and n.func.value.id in names
                    ):
                        out.add((str(f.relative_to(REPO)), fn.name))
    return out


def test_look_is_applied_by_the_scene_build_only():
    assert _callers("dexengine.record.looks", "look_d", "apply") == {("dexengine/rl/env_setup/scene_look.py", "apply")}
    assert _callers("dexengine.rl.env_setup", "scene_look", "apply") == {
        ("dexengine/rl/tasks/env_base.py", "event_manager")
    }
    assert _callers("dexengine.rl.env_setup", "scene_look", "require") == {
        ("dexengine/rl/tasks/env_base.py", "load_managers")
    }
