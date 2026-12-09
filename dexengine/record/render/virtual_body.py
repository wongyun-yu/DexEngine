"""Virtual RB-Y1 of the floating-hand record render: the head and upper body the cameras hang on, with no robot in the
stage (numpy + ElementTree; tested outside Kit).

Why: a floating-hand scene has no arm body, but its record cameras must equal the arm data's in format and viewpoint
(ego ZED Mini L/R on the head, exo front dollied so the upper body and both eyes fit). The floating hand reads the
body of ``floating.BODY_ARM`` (rby1), so an invisible RB-Y1 stands where that arm stands and supplies the
head and the upper-body points. ``render.rig.Rig`` asks this body for link and camera poses where the arm rig asks
the PhysX articulation; the pitch fit, framing, exo dolly, intrinsics and camera names are the rig's one path.

Owners read here (no number is restated):
  kinematics   the BODY_ARM combo URDF of the hand (``floating.source_urdf``): joint origins, axes, types — the
               URDF the arm body was baked from
  base         ``ArmSpec.base_pos`` of BODY_ARM (canonical generation, honours its base env) · rotation = the
               caller's (the scene's robot spawn rotation, ``Rig`` reads it from the scene cfg)
  head         ``ArmSpec.head_joint_names`` (yaw, pitch) · canonical pitch ``ArmSpec.head_drive.pitch_deg`` (the
               articulation default, rl.tasks.scene.robot._initial_state) · other joints 0
  ego eyes     ``render.cameras.zedm_rig`` (the calibrated chain on its parent link)
  head camera  the scene's head camera offset (rl.tasks.cfg.constants CAMERA_OFFSET_POS/ROT, ROS convention) on the
               prim ``ArmSpec.head_camera_prim_relpath`` (link/child link of the URDF)
  bodies       rule of the URDF importer that baked the arm body: links joined by a fixed joint merge into their
               parent, so the articulation bodies are the root's child and every child of a movable joint; the exo
               dolly keeps those whose name contains a ``cameras.EXO_UPPER_BODY_KEYS`` entry (the arm rig's rule)
Arm joints (whose link origins the dolly does not depend on: arm_0..arm_2 share the shoulder point in the URDF) take
``ArmSpec.idle_qpos`` (the idle-arm rest pose); any other non-head movable joint stays at 0.
Marker: ``[VIRTUAL_RIG]``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

MARK = "[VIRTUAL_RIG]"
#: render_meta head source of the floating rig (render.rig.Rig.head_meta; store.meta.render_head reads it)
HEAD_SOURCE = "virtual_rby1"
MOVABLE = ("revolute", "continuous", "prismatic")
#: camera keys of the rig this body answers (render.rig.CAM_KEYS minus the fixed world cameras)
HEAD_CAMS = ("collect_ego_left", "collect_ego_right", "head_camera")
#: ROS optical (z forward, y down) -> USD/OpenGL camera (-z forward, y up): R_usd = R_ros @ ROS_TO_USD (= rig.pose)
ROS_TO_USD = (1.0, -1.0, -1.0)


def _rot(axis, a: float):
    import numpy as np

    x, y, z = (float(v) for v in np.asarray(axis, float) / np.linalg.norm(axis))
    c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def _rpy(r: float, p: float, y: float):
    """URDF rpy (fixed axes X -> Y -> Z) -> R = Rz(y) Ry(p) Rx(r)."""
    return _rot((0, 0, 1), y) @ _rot((0, 1, 0), p) @ _rot((1, 0, 0), r)


def _T(R=None, t=None):
    import numpy as np

    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def quat_to_mat(q_wxyz):
    """Unit quaternion (w, x, y, z) -> rotation matrix."""
    import numpy as np

    w, x, y, z = (float(v) for v in np.asarray(q_wxyz, float) / np.linalg.norm(q_wxyz))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


class VirtualBody:
    """Kinematic RB-Y1 (head chain, upper-body bodies, head cameras) at a fixed base. Poses are env-frame 4x4 (the
    caller adds the env origin); ``q`` = {joint name: rad} for the head joints (missing = the canonical value)."""

    def __init__(self, urdf, base_pos, base_rot_wxyz, head_joints, head_canon_rad, arm_rest_rad, cam_rel):
        import numpy as np

        self.urdf = str(urdf)
        root = ET.parse(self.urdf).getroot()
        self.joints = {}
        self.parent_of = {}  # child link -> joint name
        for j in root.findall("joint"):
            typ = j.get("type")
            if typ not in (*MOVABLE, "fixed"):
                raise ValueError(f"{MARK} {self.urdf}: joint {j.get('name')} type {typ!r} — no rule for it")
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [1.0, 0.0, 0.0]
            child = j.find("child").get("link")
            self.joints[j.get("name")] = {
                "type": typ,
                "parent": j.find("parent").get("link"),
                "child": child,
                "T": _T(_rpy(*rpy), xyz),
                "axis": np.asarray(axis, float),
            }
            if child in self.parent_of:
                raise ValueError(f"{MARK} {self.urdf}: link {child} has two parent joints")
            self.parent_of[child] = j.get("name")
        roots = {jj["parent"] for jj in self.joints.values()} - set(self.parent_of)
        if len(roots) != 1:
            raise ValueError(f"{MARK} {self.urdf}: {len(roots)} root links {sorted(roots)} — must be one")
        self.root = roots.pop()
        self.head_joints = tuple(head_joints)
        if len(self.head_joints) != 2 or any(n not in self.joints for n in self.head_joints):
            raise ValueError(f"{MARK} head joints {self.head_joints}: must be two URDF joints (yaw, pitch)")
        self.canon = {n: float(head_canon_rad.get(n, 0.0)) for n in self.head_joints}
        self.rest = {k: float(v) for k, v in arm_rest_rad.items()}
        unknown = sorted(set(self.rest) - set(self.joints))
        if unknown:
            raise ValueError(f"{MARK} arm rest joints {unknown} are not in {self.urdf}")
        self.base = _T(quat_to_mat(base_rot_wxyz), np.asarray(base_pos, float))
        self.stance = None  # set_stance: the arm render's body plan for this clip's dz (torso solve)
        self.base_pos = tuple(float(v) for v in base_pos)
        self.base_rot_wxyz = tuple(float(v) for v in base_rot_wxyz)
        # camera key -> (parent link, 4x4 link -> USD camera prim)
        self.cam_rel = dict(cam_rel)
        for k, (lk, _T4) in self.cam_rel.items():
            if lk not in self.parent_of and lk != self.root:
                raise ValueError(f"{MARK} camera {k} parent link {lk} is not in {self.urdf}")

    # ── kinematics ──
    def joint_q(self, q: dict | None = None) -> dict:
        """Joint values used: canonical head + arm rest, overridden by q (head joints only; anything else dies)."""
        q = dict(q or {})
        bad = sorted(set(q) - set(self.head_joints))
        if bad:
            raise ValueError(f"{MARK} only head joints {self.head_joints} move the virtual body (got {bad})")
        return {**self.rest, **self.canon, **{k: float(v) for k, v in q.items()}}

    def link_T(self, link: str, q: dict | None = None):
        """Env-frame pose (4x4) of a URDF link."""
        import numpy as np

        qq = self.joint_q(q)
        T = np.eye(4)
        lk = link
        seen = 0
        if self.stance is not None and link in self.stance["fk"] and link != self.stance["chest"]:
            return self.stance["newbase"] @ self.stance["fk"][link]  # base and torso links of the solved torso
        while lk != self.root:
            if self.stance is not None and lk == self.stance["chest"]:
                return self.stance["T_chest"] @ T  # above the chest: the solved chest pose · the combo URDF chain
            jn = self.parent_of.get(lk)
            if jn is None:
                raise KeyError(f"{MARK} link {link} is not in {self.urdf}")
            j = self.joints[jn]
            M = j["T"].copy()
            if j["type"] in ("revolute", "continuous"):
                M = M @ _T(_rot(j["axis"], qq.get(jn, 0.0)))
            elif j["type"] == "prismatic":
                M = M @ _T(None, j["axis"] * qq.get(jn, 0.0))
            T = M @ T
            lk = j["parent"]
            seen += 1
            if seen > len(self.joints):
                raise ValueError(f"{MARK} loop in {self.urdf} above {link}")
        return self.base @ T

    def set_stance(self, plan: dict, ch: dict) -> None:
        """Stand like the arm render body for one clip: plan = render.body's plan of the clip's dz (DS.decide on the
        body arm's torso chain ch = stance_chain()): 'none' (dz 0, canonical posture) or 'torso' (the static torso
        solve: base back on the floor shifted by base_shift_m, torso pitch q, chest where the rollout root + dz put it).
        Other methods (the world moves instead) die: the virtual body stands by the torso solve only."""
        from dexengine.record.render import body as CB

        m, dz = plan.get("method"), float(plan.get("root_z_offset_m", 0.0))
        if m == "none":
            q, dx = dict(ch["q0"]), 0.0
        elif m == "torso":
            q, dx = {k: float(v) for k, v in plan["torso_rad"].items()}, float(plan["base_shift_m"][0])
        else:
            raise ValueError(f"{MARK} body plan {m!r}: the virtual body stands by the torso solve only (none|torso)")
        newbase = self.base @ _T(None, [0.0, 0.0, dz]) @ _T(None, [dx, 0.0, -dz])  # rollout root -> floor base
        fk = CB.fk(ch, q)
        chest = ch["seq"][-1]["child"]
        self.stance = {
            "method": m,
            "dz": dz,
            "torso_rad": q,
            "base_dx": dx,
            "chest": chest,
            "fk": fk,
            "newbase": newbase,
            "T_chest": newbase @ fk[chest],
        }

    def bodies(self) -> list[str]:
        """Articulation bodies by the importer's merge rule: the root's child and every child of a movable joint."""
        return [j["child"] for j in self.joints.values() if j["type"] in MOVABLE or j["parent"] == self.root]

    def upper_points(self, q: dict | None = None, keys=None):
        """(names, [N, 3] env-frame origins) of the bodies the exo dolly frames (render.cameras.EXO_UPPER_BODY_KEYS)."""
        import numpy as np

        if keys is None:
            from dexengine.record.render.cameras import EXO_UPPER_BODY_KEYS as keys  # noqa: N811
        names = [n for n in self.bodies() if any(k in n for k in keys)]
        if not names:
            raise ValueError(f"{MARK} no upper-body bodies (keys {keys}) in {self.urdf}")
        return names, np.array([self.link_T(n, q)[:3, 3] for n in names])

    def camera_T(self, key: str, q: dict | None = None):
        """Env-frame pose (4x4) of the USD camera prim (OpenGL: -z = optical axis) — what Rig.pose composes."""
        if key not in self.cam_rel:
            raise KeyError(f"{MARK} camera {key} is not on the virtual body ({sorted(self.cam_rel)})")
        lk, rel = self.cam_rel[key]
        return self.link_T(lk, q) @ rel

    # ── construction from the owners ──
    @classmethod
    def canonical(cls, hand: str, base_rot_wxyz, base_pos=None) -> VirtualBody:
        """The BODY_ARM body of `hand` at its canonical base; base rotation = the scene's robot spawn rotation
        (the caller reads it; no default). base_pos given = a measured base (the GPU parity check on an arm clip,
        whose root carries that clip's dz)."""
        from dexengine.core.arms import ARM_REGISTRY
        from dexengine.core.floating import BODY_ARM, source_urdf

        spec = ARM_REGISTRY[BODY_ARM]
        if spec is None or spec.base_pos is None or not spec.head_joint_names or spec.head_drive is None:
            raise ValueError(f"{MARK} {BODY_ARM}: needs a base_pos, head joints and a head drive")
        urdf = source_urdf(hand)
        canon = {spec.head_joint_names[-1]: math.radians(spec.head_drive.pitch_deg)}
        rest = {}
        for side, vals in spec.idle_qpos.items():
            names = spec.joint_names(side)
            if len(names) != len(vals):
                raise ValueError(f"{MARK} idle_qpos[{side}] has {len(vals)} values for {len(names)} joints")
            rest.update(zip(names, vals, strict=True))
        base = spec.base_pos if base_pos is None else base_pos
        return cls(urdf, base, base_rot_wxyz, spec.head_joint_names, canon, rest, camera_rels(spec, urdf))


def stance_chain() -> dict:
    """render.body.chain of the body arm (BODY_ARM — the arm the virtual body is): its skeleton's vendor URDF
    and canonical posture (the active arm is the floating hand, which has no skeleton)."""
    from dexengine.core.arms import ARM_REGISTRY
    from dexengine.core.floating import BODY_ARM
    from dexengine.core.paths import repo_rel_path
    from dexengine.record.render import body as CB

    sk = ARM_REGISTRY[BODY_ARM].skeleton
    return CB.chain(str(repo_rel_path(sk.vendor_urdf)), dict(sk.posture))


def _usd_cam(pos, quat_ros_wxyz):
    """Link -> USD camera prim from an offset stated in the ROS optical convention (isaaclab CameraCfg.OffsetCfg)."""
    import numpy as np

    return _T(quat_to_mat(quat_ros_wxyz) @ np.diag(ROS_TO_USD), pos)


def camera_rels(spec, urdf) -> dict:
    """{camera key: (parent link, 4x4 link -> USD camera prim)} for the head cameras: ego L/R = the calibrated chain on
    its parent link (cameras.zedm_rig) · head camera = the scene's head camera offset on the prim
    ``spec.head_camera_prim_relpath`` (``<link>/<child link>``: the child link joined to the link by a fixed joint in
    the URDF; the importer merged it as a child Xform at that joint's origin)."""
    from dexengine.record.render.cameras import zedm_rig
    from dexengine.rl.tasks.cfg.constants import CAMERA_OFFSET_POS, CAMERA_OFFSET_ROT

    rig = zedm_rig()
    out = {
        "collect_ego_left": (rig["parent"], _usd_cam(rig["left_pos"], rig["left_quat"])),
        "collect_ego_right": (rig["parent"], _usd_cam(rig["right_pos"], rig["right_quat"])),
    }
    segs = [s for s in spec.head_camera_prim_relpath.split("/") if s]
    if len(segs) != 2:
        raise ValueError(f"{MARK} head_camera_prim_relpath {spec.head_camera_prim_relpath!r}: must be <link>/<child>")
    link, child = segs
    j = [
        jj
        for jj in ET.parse(str(urdf)).getroot().findall("joint")
        if jj.find("parent").get("link") == link and jj.find("child").get("link") == child
    ]
    if len(j) != 1 or j[0].get("type") != "fixed":
        raise ValueError(f"{MARK} {urdf}: {link} -> {child} must be exactly one fixed joint ({len(j)})")
    o = j[0].find("origin")
    mount = _T(
        _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()]), [float(v) for v in o.get("xyz", "0 0 0").split()]
    )
    out["head_camera"] = (link, mount @ _usd_cam(CAMERA_OFFSET_POS, CAMERA_OFFSET_ROT))
    return out


def pose_of(T_usd) -> tuple:
    """(pos, quat_ros_wxyz, fwd, optical pitch deg) of a USD camera pose — the same formula as render.rig.Rig.pose."""
    import numpy as np

    from dexengine.robots.usd.head_camera import mat_to_quat_wxyz

    Rc = T_usd[:3, :3] / np.linalg.norm(T_usd[:3, :3], axis=0)
    fwd = -Rc[:, 2]
    q_ros = np.asarray(mat_to_quat_wxyz(Rc @ np.diag(ROS_TO_USD)), float)
    return T_usd[:3, 3].copy(), q_ros, fwd, math.degrees(math.asin(-float(fwd[2])))


class VirtualHead:
    """The floating rig's head state (render.rig.Rig delegates to it): joint values written by set (the virtual body
    has no dynamics, so the read-back is the value written), world-frame camera poses and upper-body points (env
    origin added — the desk the pitch rule compares with is in world coordinates)."""

    def __init__(self, body: VirtualBody, origin):
        import numpy as np

        self.body = body
        self.origin = np.asarray(origin, float).reshape(3).copy()
        self.q = dict(body.canon)

    def set(self, rad: dict) -> None:
        self.body.joint_q(rad)  # a non-head joint dies
        self.q.update({k: float(v) for k, v in rad.items()})

    def camera_T(self, key: str):
        T = self.body.camera_T(key, self.q)
        T[:3, 3] += self.origin
        return T

    def upper_points(self):
        names, P = self.body.upper_points(self.q)
        return names, P + self.origin

    def readback(self) -> list[float]:
        return [float(self.q[n]) for n in self.body.head_joints]

    def meta(self) -> dict:
        """Calibrate meta of the floating rig (render_meta cal.virtual_body): what the cameras hang on."""
        from pathlib import Path

        return {
            "urdf": Path(self.body.urdf).name,
            "base_pos": list(self.body.base_pos),
            "base_rot_wxyz": list(self.body.base_rot_wxyz),
            "head_joints": list(self.body.head_joints),
            "head_canon_rad": dict(self.body.canon),
            "upper_bodies": self.body.upper_points()[0],
            "visible": False,
            "stance": None
            if self.body.stance is None
            else {k: self.body.stance[k] for k in ("method", "dz", "base_dx", "torso_rad")},
        }


def scene_robot_rot() -> tuple:
    """Spawn rotation (wxyz) every combo robot takes from the scene's robot placeholder (rl.tasks.cfg.scene
    TacoEvalSceneCfg.robot — arm_ik_env passes its init_state.rot to make_combo_articulation_cfg): the rotation the
    arm data's RB-Y1 stands with. Kit process only (isaaclab)."""
    import dataclasses

    from dexengine.rl.tasks.cfg.scene import TacoEvalSceneCfg

    f = {x.name: x for x in dataclasses.fields(TacoEvalSceneCfg)}.get("robot")
    if f is None:
        raise RuntimeError(f"{MARK} TacoEvalSceneCfg has no robot placeholder: the base rotation has no owner")
    cfg = f.default if f.default is not dataclasses.MISSING else f.default_factory()
    return tuple(float(v) for v in cfg.init_state.rot)
