"""Record stage-1 column list (called by the rollout.recorder recorder per rollout). Field names, meanings and markers
are owned by the rollout.recorder module doc (action, joint_target, force_total, force_object, partner decomposition,
contact_sep).
channels(env, ents) -> (column list, oracle sensors, partner decomposition reader); column = dict(name, kind, width,
names, read) · read() -> [NE, width] float32 (GPU). The action column also carries dim_names (a name per dimension,
action_dim_names) and term_modes (class and reference per term, term_mode).
"""

from __future__ import annotations

from dexengine.record.rollout.recorder import (
    KIND_OBJ_PARTNER,
    KIND_OBJECT,
    KIND_PARTNER,
    KIND_SEP,
    KIND_TOTAL,
    KIND_WRIST_POSE,
    KIND_WRIST_TARGET,
    MARK,
    WRIST_DIMS,
    object_force_rows,
)
from dexengine.rl import lab_api as _lab

#: leading dimensions of the wrist IK action term (ArmIKFingersPositionAction and its wrapper ResidualArmIKAction): that
#: term's action_dim statement (action[0:3] = wrist position Δ · [3:6] = wrist rotation Δ intrinsic XYZ Euler · [6:] =
#: fingers in _finger_joint_names order). The term emits no dimension names, so the slot names live here (owner = that
#: term; remove this table once the term emits names) · the width is checked by the oracle.
WRIST_SLOTS = ("wrist_pos_x", "wrist_pos_y", "wrist_pos_z", "wrist_rot_x", "wrist_rot_y", "wrist_rot_z")


def term_dim_names(name: str, term, dim: int) -> list[str]:
    """Dimension names "<term>.<dim>" of one action term; source = the joint order that term emits: WRIST_SLOTS before
    the finger joints _finger_joint_names (find_joints preserve_order: policy order; for a residual term the inner
    term _inner's) · joint terms (_joint_names, IsaacLab JointAction kinds) use the joints as they are. A width
    different from dim or no source dies (no unnamed dimensions left silently)."""
    src = getattr(term, "_inner", None) or term
    fingers, joints = getattr(src, "_finger_joint_names", None), getattr(term, "_joint_names", None)
    if fingers is not None:
        out = [*WRIST_SLOTS, *map(str, fingers)]
    elif joints is not None:
        out = list(map(str, joints))
    else:
        raise RuntimeError(
            f"{MARK} action term {name} ({type(term).__name__}) has no dimension name source "
            "(_finger_joint_names, _joint_names)"
        )
    if len(out) != dim:
        raise RuntimeError(
            f"{MARK} action term {name}: names {len(out)} != dims {dim}: the source is not this term's order"
        )
    return [f"{name}.{d}" for d in out]


def term_mode(term) -> dict:
    """One action term's statement: class name, reference base (_reference_base), trajectory reference
    (_use_traj_ref). The store checks with it that a one-hand idle-arm hold command (residual 0) is a matching record
    (store.form.check_hold_term; no statement = an old record)."""
    return {
        "cls": type(term).__name__,
        "reference_base": bool(getattr(term, "_reference_base", False)),
        "traj_ref": bool(getattr(term, "_use_traj_ref", False)),
    }


def action_dim_names(am) -> list[str]:
    """Dimension names of the whole policy action (action column): term_dim_names chained in term (active_terms) order
    (width = total dimension)."""
    out = [
        x
        for t, d in zip(am.active_terms, am.action_term_dim, strict=True)
        for x in term_dim_names(t, am.get_term(t), int(d))
    ]
    if len(out) != int(am.total_action_dim):
        raise RuntimeError(f"{MARK} action names {len(out)} != total_action_dim {am.total_action_dim}")
    return out


def entity_key(scene, obj) -> str:
    for tbl in (scene.rigid_objects, scene.articulations):
        for k, v in tbl.items():
            if v is obj:
                return k
    raise RuntimeError(f"{MARK} scene key of the object asset not found")


def object_channels(env) -> list[dict]:
    """force_object channel per object: hand link names, sides (two for a shared object), object body glob (for the
    oracle check)."""
    from dexengine.rl.tasks.mdp import hand_object_contact as HOC

    hoc, n_env = HOC.instance(env), int(env.num_envs)
    names = hoc.link_names()
    if not names:
        raise RuntimeError(f"{MARK} no robot body matches the hand link rule: object forces cannot be recorded")
    by_obj: dict = {}
    for side, obj in env.held_object_assets():
        by_obj.setdefault(id(obj), (obj, []))[1].append(side)
    if not by_obj:
        raise RuntimeError(f"{MARK} no held object (held_object_assets): object forces cannot be recorded")
    out = []
    for obj, sides in by_obj.values():
        key = entity_key(env.scene, obj)
        out.append(
            {
                "name": f"{KIND_OBJECT}/{key}",
                "kind": KIND_OBJECT,
                "width": len(names) * 3,
                "names": list(names),
                "history": 1,
                "sides": sides,
                "object_bodies": HOC.object_globs(obj),
                "obj": obj,
                "read": lambda obj=obj: object_force_rows(hoc.link_forces(obj), n_env),
            }
        )
    return out


def extra_slot_sensors(env) -> set[str]:
    """Scene key set of the extra slot contact sensors; owner dexengine.rl.tasks.scene.extra_slots (key = SENSOR_PREFIX
    + slot index, slot count = slots_of). Scene sensors with that prefix that differ from the stated slot count die ·
    one marker line when any are left out."""
    from dexengine.rl.tasks.scene import extra_slots as XE

    want = {f"{XE.SENSOR_PREFIX}{k}" for k in range(XE.slots_of(env))}
    got = {str(k) for k in env.scene.sensors if str(k).startswith(XE.SENSOR_PREFIX)}
    if got != want:
        raise RuntimeError(f"{MARK} extra slot sensors {sorted(got)} != statement K={len(want)} {sorted(want)}")
    if got:
        print(
            f"{MARK} extra slot sensors {len(got)} left out of force_total (not hand sensors · {sorted(got)}): hand "
            f"<-> extra forces are in force_partner/<sensor>.{XE.PREFIX}<k> (partner decomposition on)",
            flush=True,
        )
    return got


def _policy_channels(out, am, ents, scene):
    """The policy action channel and one joint-target channel per robot articulation."""
    articulation = _lab.articulation_type()

    out.append(
        {
            "name": "action",
            "kind": "action",
            "width": int(am.total_action_dim),
            "names": list(am.active_terms),
            "term_dims": [int(d) for d in am.action_term_dim],
            "dim_names": action_dim_names(am),
            "term_modes": [term_mode(am.get_term(t)) for t in am.active_terms],
            "read": lambda: am.action.float(),
        }
    )
    for e in ents:
        k = e["name"]
        a = scene.articulations[k] if e["kind"] == "artic" else None
        if k.startswith("object") or not isinstance(a, articulation):
            continue
        out.append(
            {
                "name": f"joint_target/{k}",
                "kind": "joint_target",
                "width": len(a.joint_names),
                "names": list(a.joint_names),
                "read": lambda a=a: _lab.data(a).joint_pos_target.float(),
            }
        )


def wrist_terms(terms: list, floating: bool) -> list:
    """[(term name, inner term)] of the action terms that drive a free-root wrist (inner ``takes_world_wrist_target``:
    the floating-hand inner action; the outer ResidualArmIKAction passes it the world target). Rule: the floating hand
    (floating=True) needs at least one such term, one per side; an arm body must have none. Either mismatch dies (the
    body the env built is not the body DEXENGINE_ARM names)."""
    hits = [(n, getattr(t, "_inner", None) or t) for n, t in terms]
    hits = [(n, i) for n, i in hits if getattr(i, "takes_world_wrist_target", False)]
    if not floating:
        if hits:
            raise RuntimeError(f"{MARK} arm body but action terms {[n for n, _ in hits]} drive a free-root wrist")
        return []
    if not hits:
        raise RuntimeError(
            f"{MARK} floating hand: no action term drives a free-root wrist (takes_world_wrist_target) among "
            f"{[n for n, _ in terms]}: the wrist cannot be recorded"
        )
    sides = [str(getattr(i, "_side", "")) for _, i in hits]
    if len(set(sides)) != len(sides) or not set(sides) <= {"right", "left"}:
        raise RuntimeError(f"{MARK} floating hand: wrist terms {[n for n, _ in hits]} have sides {sides} (one each)")
    return hits


def wrist_channels(env, floating: bool) -> list[dict]:
    """Floating hand only (arm: []): per wrist term two channels on its hand articulation —
    wrist_pose/<entity>   the measured hand root (= wrist = EE, core.floating.root_body) pose, env-local
                          (both wrist drives: under the joint drive the articulation root is the anchor, so the state
                          columns' root pose is not the wrist)
    wrist_target/<entity> the commanded wrist world target (reference + residual, the inner term's _tgt_pos_w ·
                          _tgt_quat_w; the arm's joint_target analogue), env-local
    Columns = recorder.WRIST_DIMS. Finger joint targets stay in joint_target/<entity> (the articulation's joints)."""
    import re

    import torch

    from dexengine.core import floating as FL
    from dexengine.core.arms import active_hand_name

    am, out = env.action_manager, []
    hits = wrist_terms([(t, am.get_term(t)) for t in am.active_terms], floating)
    if not hits:
        return out
    org, hand = env.scene.env_origins, active_hand_name()
    for _n, inner in hits:
        side, asset = str(inner._side), inner._asset
        for attr in ("_tgt_pos_w", "_tgt_quat_w"):
            if not hasattr(inner, attr):
                raise RuntimeError(f"{MARK} floating wrist term {type(inner).__name__} has no {attr}: no wrist target")
        key, root = entity_key(env.scene, asset), FL.root_body(hand, side)
        ids, _nm = asset.find_bodies(re.escape(root), preserve_order=True)
        if len(ids) != 1:
            raise RuntimeError(f"{MARK} floating hand {side}: hand root {root!r} matches {len(ids)} bodies of {key}")

        def pose(a=asset, i=int(ids[0])):
            p = _lab.data(a).body_link_pose_w[:, i]
            return torch.cat([p[:, :3] - org, p[:, 3:7]], dim=-1).float()

        def target(t=inner):
            return torch.cat([t._tgt_pos_w - org, t._tgt_quat_w], dim=-1).float()

        for kind, rd in ((KIND_WRIST_POSE, pose), (KIND_WRIST_TARGET, target)):
            out.append(
                {
                    "name": f"{kind}/{key}",
                    "kind": kind,
                    "width": 7,
                    "names": list(WRIST_DIMS),
                    "side": side,
                    "body": root,
                    "read": rd,
                }
            )
        print(
            f"{MARK} floating wrist channels {side}: {KIND_WRIST_POSE}/{key} · {KIND_WRIST_TARGET}/{key} "
            f"(hand root {root})",
            flush=True,
        )
    return out


def _partner_channels(partner, out, n_env):
    """Partner channels: per link and partner class, per partner object (by class) and its link separations."""
    for d in partner.links:
        for ci, cl in enumerate(d["classes"]):
            out.append(
                {
                    "name": f"{KIND_PARTNER}/{d['key']}.{cl}",
                    "kind": KIND_PARTNER,
                    "width": len(d["names"]) * 3,
                    "names": list(d["names"]),
                    "history": 1,
                    "partner": cl,
                    "side": d["side"],
                    "read": lambda k=d["key"], ci=ci: (
                        partner.cache[("link", k)][:, :, ci, :].reshape(n_env, -1).float()
                    ),
                }
            )
    for o in partner.objs:
        out.append(
            {
                "name": f"{KIND_OBJ_PARTNER}/{o['key']}",
                "kind": KIND_OBJ_PARTNER,
                "width": len(o["classes"]) * 3,
                "names": list(o["classes"]),
                "history": 1,
                "read": lambda k=o["key"]: partner.cache[("obj", k)].reshape(n_env, -1).float(),
            }
        )
        out.append(
            {
                "name": f"{KIND_SEP}/{o['key']}",
                "kind": KIND_SEP,
                "width": len(partner.link_names),
                "names": list(partner.link_names),
                "history": 1,
                "read": lambda k=o["key"]: partner.cache[("sep", k)].reshape(n_env, -1).float(),
            }
        )


def channels(env, ents: list[dict]) -> tuple[list[dict], list]:
    """Record column list: dict(name, kind, width, names, read) · read() -> [NE, width] float32 (GPU) · second = oracle
    sensors [(sensor name, sensor, object channel name, link column)].
    The joint target articulations = the canonical recorder's entities (traj_record.scene_entities; alias keys of the
    same asset are already folded) that are not objects (no second copy of the entity rule)."""
    contact_sensor = _lab.contact_sensor_type()

    scene, out = env.scene, []
    am = env.action_manager
    _policy_channels(out, am, ents, scene)
    from dexengine.core.arms import active_arm_spec

    out += wrist_channels(env, active_arm_spec().is_floating)  # floating hand only; arm = [] (column list unchanged)
    dec = int(env.cfg.decimation)
    filtered = []
    extras = extra_slot_sensors(env)
    for k, s in scene.sensors.items():
        if not isinstance(s, contact_sensor):
            continue
        if s.cfg.filter_prim_paths_expr:
            filtered.append((k, s))
            continue
        if k in extras:  # sensor of an extra slot body: not a hand sensor (module doc force_total)
            continue
        h = _lab.data(s).net_forces_w_history
        n_hist = min(dec, int(h.shape[1])) if h is not None else 1
        if n_hist != 1:
            raise RuntimeError(
                f"{MARK} sensor {k} history window {n_hist} > 1: the object force (one last physics "
                "step) cannot follow the same time axis"
            )
        nb = int(s.num_bodies)

        def rd(s=s, n_hist=n_hist):
            hh = _lab.data(s).net_forces_w_history
            x = hh[:, :n_hist] if hh is not None else _lab.data(s).net_forces_w.unsqueeze(1)
            return x.reshape(x.shape[0], -1).float()

        out.append(
            {
                "name": f"{KIND_TOTAL}/{k}",
                "kind": KIND_TOTAL,
                "width": n_hist * nb * 3,
                "names": list(s.body_names),
                "history": n_hist,
                "read": rd,
            }
        )
    if not any(c["kind"] == KIND_TOTAL for c in out):
        raise RuntimeError(f"{MARK} the scene has no unfiltered contact sensor: total forces cannot be recorded")
    objs = object_channels(env)
    miss = sorted({n for c in out if c["kind"] == KIND_TOTAL for n in c["names"]} - set(objs[0]["names"]))
    # links with total force need object force too to subtract 'non-objects' (one-hand scenes have more object-force
    #   links)
    if miss:
        raise RuntimeError(f"{MARK} {len(miss)} total-force links outside the object-force link rule: {miss[:4]}")
    out += objs
    partner = None
    from dexengine.record.rollout import partner as CP
    from dexengine.rl.tasks.mdp import hand_object_contact as HOC

    sens = [
        (c["name"].split("/", 1)[1], scene.sensors[c["name"].split("/", 1)[1]]) for c in out if c["kind"] == KIND_TOTAL
    ]
    objk = [(c["name"].split("/", 1)[1], c["obj"]) for c in objs]
    partner = CP.PartnerReader(env, sens, objk, HOC.instance(env))
    n_env = int(env.num_envs)
    _partner_channels(partner, out, n_env)
    oracle, lines = oracle_pairs(filtered, objs)
    for ln in lines:
        print(ln, flush=True)
    return out, oracle, partner


ORACLE_FILTER = "[ORACLE_FILTER]"


def oracle_pairs(filtered: list, objs: list[dict]) -> tuple[list, list[str]]:
    """Oracle pairs (rule owner): only filtered contact sensors whose filter path set equals an object channel's
    object_bodies set; per body of that sensor (sensor key, sensor, object channel, object link index). Marker lines:
    one per pair (sensor, filter, bodies, object bodies) + a summary (filtered sensors, pairs, body list per object
    channel; printed even with 0 pairs)."""
    oracle, lines = [], []
    for k, s in filtered:
        flt = {_lab.contact_glob(e) for e in s.cfg.filter_prim_paths_expr}
        for c in objs:
            if flt == set(c["object_bodies"]):
                lines.append(
                    f"{ORACLE_FILTER} sensor {k} · filters {sorted(flt)} · bodies {list(s.body_names)} · "
                    f"object {c['name']} bodies {sorted(c['object_bodies'])}"
                )
                oracle.extend((k, s, c["name"], c["names"].index(b)) for b in s.body_names)
    paired = len({k for k, *_ in oracle})
    lines.append(
        f"{ORACLE_FILTER} filtered sensors {len(filtered)} · paired sensors {paired} · paired bodies "
        f"{len(oracle)} · object channels " + str({c["name"]: sorted(c["object_bodies"]) for c in objs})
    )
    return oracle, lines
