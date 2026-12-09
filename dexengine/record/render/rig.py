"""Record camera rig (inside Kit): fit and capture the ego ZED Mini eyes, left-eye depth and exo in a render session.

The camera prims are added to the scene cfg by render.cameras.add_collect_cameras (gym.make hook). The ZED Mini housing
mesh is already in the render USD (render body builder, dexengine/robots/usd/head_camera.py; the session does not
change meshes). This file fits those cameras with
  1. automatic head pitch (render.cameras.head_pitch_for_desk; the camera hangs on the head link, so a fixed-point
     iteration) · aerial scenes set the pitch so the clip trajectory's hand and object points are in the left-eye
     image (yaw fixed at 0: render.framing.FRAME_YAW, render.framing.frame; the desk rule is for desk scenes only)
  2. a measured stereo check (baseline, orthogonal optical axes, left eye = robot's left)
  3. the exo dolly (render.cameras.exo_dolly: upper-body keypoints inside the margin)
and reads them per frame with capture(). The stage-2 replay render (render.episode) uses this rig.
  4. the fixed per-clip session state (unused cameras off, fixed-camera check) is render.clip_session; Rig holds only
     the update list (active).
"""

from __future__ import annotations

import math

from dexengine.core.errors import InputMissingError
from dexengine.record.render import cameras as CC
from dexengine.record.render.virtual_body import MARK as VB_MARK

STILL_WARMUP = 16  # same count as the canonical RENDER_STILL_WARMUP default (RTX time accumulation)
CAM_KEYS = ("head_camera", "front_camera", "collect_ego_left", "collect_ego_right", "collect_exo_front")
# eyes drawn at render size, cropped to the calibrated window (CC.crop_ego)
EGO_KEYS = ("collect_ego_left", "collect_ego_right")
#: floating-hand rig: the head camera has no prim (no robot head); render.virtual_body answers its pose
VIRTUAL_ONLY_KEYS = ("head_camera",)
VIRTUAL_MARK = VB_MARK  # owner: render.virtual_body.MARK


#: GPU parity check of the virtual body against the arm rig (render.rig.virtual_parity): unset/0 = off (default) ·
#: 1 = run once in calibrate of an rby1 render (dies over tolerance) · other values die. Marker [VIRTUAL_RIG] parity.
PARITY_ENV = "DEXENGINE_VIRTUAL_RIG_CHECK"
PARITY_TOL_M = 1e-4  # PhysX float32 link poses vs float64 FK
PARITY_TOL_RAD = 1e-4


def parity_on() -> bool:
    import os

    v = os.environ.get(PARITY_ENV, "")
    if v not in ("", "0", "1"):
        raise ValueError(f"{PARITY_ENV}={v!r}: unset, 0 (off) or 1 (on) only")
    return v == "1"


def virtual_parity(rig) -> dict:
    """Arm rig only (BODY_ARM): the virtual body at the measured robot root (canonical base + this clip's dz)
    against PhysX for three head poses — the three head cameras (position, optical axis, ROS quaternion) and the
    upper-body points by name (the name sets must be equal: checks the importer merge rule too). Heads are restored.
    Dies over PARITY_TOL_*."""
    import numpy as np

    from dexengine.core.arms import active_arm_name, active_hand_name
    from dexengine.core.floating import BODY_ARM
    from dexengine.record.render import virtual_body as VB

    if rig.virtual is not None or active_arm_name() != BODY_ARM:
        raise SystemExit(f"{VIRTUAL_MARK} parity check needs the {BODY_ARM} arm rig (it compares with PhysX)")
    rig.robot.update(1e-6)
    origin = rig.scene.env_origins[rig.e].detach().cpu().numpy().astype(float)
    base = rig.robot.data.root_pos_w[rig.e].detach().cpu().numpy().astype(float) - origin
    rot = rig.robot.data.root_quat_w[rig.e].detach().cpu().numpy().astype(float)
    vh = VB.VirtualHead(VB.VirtualBody.canonical(active_hand_name(), rot, base_pos=base), origin)
    keep = dict(zip(rig.head_names, rig.head_readback(), strict=True))
    worst = {"pos_m": 0.0, "rot_rad": 0.0, "upper_m": 0.0}
    for yaw, pitch in ((0.0, rig.canon[rig.head_joint]), (0.3, 0.5), (-0.4, 0.9)):
        q = {rig.yaw_joint: yaw, rig.head_joint: pitch}
        rig.set_heads(q)
        rig._sync_kinematics()
        vh.set(q)
        for key in VB.HEAD_CAMS:
            p, qr, _f, _ = rig.pose(key)
            pv, qv, _fv, _ = VB.pose_of(vh.camera_T(key))
            worst["pos_m"] = max(worst["pos_m"], float(np.max(np.abs(p - pv))))
            worst["rot_rad"] = max(worst["rot_rad"], 2 * math.acos(min(1.0, abs(float(np.dot(qr, qv))))))
        names, P = rig._upper_points()
        vn, vp = vh.upper_points()
        if sorted(names) != sorted(vn):
            raise SystemExit(f"{VIRTUAL_MARK} parity: upper bodies PhysX {sorted(names)} != virtual {sorted(vn)}")
        vmap = dict(zip(vn, vp, strict=True))
        u_err = max(float(np.max(np.abs(pp - vmap[n]))) for n, pp in zip(names, P, strict=True))
        worst["upper_m"] = max(worst["upper_m"], u_err)
    rig.set_heads(keep)
    rig._sync_kinematics()
    ok = max(worst["pos_m"], worst["upper_m"]) <= PARITY_TOL_M and worst["rot_rad"] <= PARITY_TOL_RAD
    print(
        f"{VIRTUAL_MARK} parity {'OK' if ok else 'FAIL'} · base {np.round(base, 5).tolist()} · cameras max "
        f"{worst['pos_m'] * 1000:.4f} mm / {worst['rot_rad']:.2e} rad · "
        f"upper bodies max {worst['upper_m'] * 1000:.4f} mm",
        flush=True,
    )
    if not ok:
        raise SystemExit(f"{VIRTUAL_MARK} parity over tolerance {worst}")
    return worst


def cam_keys(floating: bool) -> tuple[str, ...]:
    """Camera prims of the record scene: every CAM_KEYS entry for an arm; the floating hand's scene lacks the head
    camera prim (its pose comes from render.virtual_body)."""
    return tuple(k for k in CAM_KEYS if k not in VIRTUAL_ONLY_KEYS) if floating else CAM_KEYS


#: camera tilt note stored in the render meta (data)
TILT_NOTE = (
    "intended real-robot calibration tilt — the mount rpy of the calibrated head-camera chain as is (same pose "
    "as the real robot)"
)


def collect_scene_look() -> dict:
    """Scene look of the record render = the full look D the scene build applied to this stage before physics started
    (looks.look_d.applied; the build — rl.env_setup.scene_look — also set the frame-guard token). A stage without it
    dies; the [COLLECT_LOOK] markers are checked again in the session log. Returns the look meta (render_meta
    render_look)."""
    import omni.usd

    from dexengine.record.looks import look_d as collect_look

    return collect_look.applied(omni.usd.get_context().get_stage())


def hide_markers(raw_env) -> None:
    for mn in (
        "_marker_wrist_current_frame",
        "_marker_wrist_target_frame",
        "_marker_obj_current_frame",
        "_marker_obj_target_frame",
        "_marker_wrist_current_frame_left",
        "_marker_wrist_target_frame_left",
        "_marker_obj_current_frame_left",
        "_marker_obj_target_frame_left",
    ):
        m = getattr(raw_env, mn, None)
        if m is not None:
            m.set_visibility(False)


def _fit_pitch(p, d, kz, meas, hist, joint, self, groups, canon_meas):
    """Fixed point of the head joint: the measured optical pitch meets the desk pitch rule (6 tries, else dies); then
    the head framing and pinned heads."""
    for it in range(6):
        rule = CC.head_pitch_for_desk(p[0], p[2], d["near_x"], d["far_x"], d["top_z"], kz["vfov_deg"])
        err = rule["pitch_deg"] - meas
        hist.append(
            {"iter": it, "joint_deg": joint, "measured_optical_pitch_deg": meas, "required_deg": rule["pitch_deg"]}
        )
        if abs(err) < 0.05:
            break
        joint += err
        self.set_head(joint)
        self._sync_kinematics()
        p, _q, _f, meas = self.pose("collect_ego_left")
    else:
        raise SystemExit(f"[COLLECT_CAM] pitch fixed point did not converge: {hist}")
    self.frame_head(groups, kz, joint)
    self.set_heads(self.pinned)
    self.render(2)
    p, _q, _f, meas = self.pose("collect_ego_left")
    print(
        f"[COLLECT_CAM] automatic pitch rule={rule['rule']} -> optical axis {rule['pitch_deg']:.2f}° (measured "
        f"{meas:.2f}°) · joint {self.head_joint}={joint:.2f}° (canonical {self.default_deg:.1f}° · canonical ego "
        f"optical axis {canon_meas:.2f}°) · iterations {len(hist)}",
        flush=True,
    )
    return rule


def _check_stereo(self, kz):
    """Measured stereo layout: baseline length, orthogonal optical axes, left eye on +y; the left intrinsics."""
    import numpy as np

    pl, ql, fl, _ = self.pose("collect_ego_left")
    pr, qr, _fr, _ = self.pose("collect_ego_right")
    base = pr - pl
    left_y = float(np.dot(pl - pr, np.array([0.0, 1.0, 0.0])))
    ortho = float(np.dot(base / np.linalg.norm(base), fl))
    if not (abs(np.linalg.norm(base) - kz["baseline_m"]) < 1e-3 and abs(ortho) < 1e-3 and left_y > 0):
        raise SystemExit(
            f"[COLLECT_CAM] measured stereo layout mismatch: |B|={np.linalg.norm(base):.4f} "
            f"ortho={ortho:.4f} left_y-right_y={left_y:.4f}"
        )
    K_l = self.cams["collect_ego_left"].data.intrinsic_matrices[self.e].detach().cpu().numpy().tolist()
    print(
        f"[COLLECT_CAM] measured stereo |B|={np.linalg.norm(base) * 1000:.2f} mm · optical axes orthogonal "
        f"{ortho:+.2e} · left y - right y = {left_y * 1000:+.1f} mm",
        flush=True,
    )
    return pl, ql, fl, pr, qr, K_l


def _exo_dolly(self, pl, pr, d, kz):
    """Exo front camera dolly so the upper-body links and both eyes fit; the view reference for the framing checks."""
    import numpy as np
    import torch

    import isaaclab.utils.math as mu

    fc = self.cams["front_camera"]
    c0 = fc.data.pos_w[self.e].detach().cpu().numpy().astype(float)
    q0 = fc.data.quat_w_opengl[self.e].detach().cpu().numpy().astype(float)
    R0 = mu.matrix_from_quat(torch.tensor(q0).unsqueeze(0))[0].numpy()
    fwd0 = -R0[:, 2]
    Kf = fc.data.intrinsic_matrices[self.e].detach().cpu().numpy()
    W, H = fc.cfg.width, fc.cfg.height
    names, P_up = self._upper_points()
    pads = np.array([CC.EXO_PAD_HEAD_M if ("head" in n or "camera" in n) else CC.EXO_PAD_BODY_M for n in names])
    P = np.vstack([P_up, pl, pr])
    pads = np.concatenate([pads, [CC.EXO_PAD_HEAD_M, CC.EXO_PAD_HEAD_M]])
    delta = CC.exo_dolly((R0.T @ (P - c0).T).T, pads, float(Kf[0, 0]), float(Kf[1, 1]), W, H)
    c1 = c0 - delta * fwd0
    self.cams["collect_exo_front"].set_world_poses(
        torch.tensor(c1, dtype=torch.float32, device=self.dev).unsqueeze(0),
        torch.tensor(q0, dtype=torch.float32, device=self.dev).unsqueeze(0),
        convention="opengl",
        env_ids=self.eids,
    )
    # exo world place (used by readers that skip an off camera's data)
    self.exo_pos_w = np.asarray(c1, float).copy()
    print(f"[COLLECT_CAM] exo dolly Δ={delta:.4f} m · upper-body links {len(names)} + both ZED eyes", flush=True)
    self.view_ref = {
        "upper": names,
        "P": P,
        "desk": {k: d[k] for k in ("near_x", "far_x", "top_z", "cy")},
        "framing": dict(self.framing or {}),
        "kz": kz,
        "pads": pads,
        "delta": delta,
        "c0": c0,
        "R0": R0,
        "Kf": Kf,
        "WH": (W, H),
    }
    return c0, q0, Kf, W, H, names, delta, c1


class Rig:
    def __init__(self, raw_env, args_cli, env_id: int = 0):
        import numpy as np
        import torch

        import omni.usd
        from pxr import Usd, UsdGeom

        from isaaclab.assets import Articulation

        from dexengine.core.arms import active_arm_spec
        from dexengine.rl.env_setup.objects import AERIAL_HIDDEN_Z  # owner of how far aerial scenes sink the desk

        self.env, self.scene, self.dev = raw_env, raw_env.scene, raw_env.device
        if args_cli is None:
            raise InputMissingError("[COLLECT_CAM] Rig has no args_cli: aerial scene or not (scene_aerial) is unknown")
        # work surface = desk top: when an aerial scene sinks the desk by AERIAL_HIDDEN_Z the head pitch still looks at
        # the top before sinking (otherwise the optical axis is at 86°, looking at its own torso)
        self.desk_dz = float(AERIAL_HIDDEN_Z) if int(getattr(args_cli, "scene_aerial", 0) or 0) else 0.0
        self.body = None  # body meta (read by desk)
        self.e = env_id
        self.eids = torch.tensor([env_id], device=self.dev)
        floating = active_arm_spec().is_floating
        self.cam_keys = cam_keys(floating)
        self.cams = {k: self.scene[k] for k in self.cam_keys}
        self.active = list(self.cam_keys)  # cameras render updates (after cams_off: only the cameras read)
        self.off = None  # record of cameras turned off (no calibrate after it)
        self.view_ref = None  # calibrate reference (render.clip_session.check_view)
        self.virtual = None  # floating hand: render.virtual_body.VirtualHead (the head and upper body it answers)
        if floating:
            self._init_virtual(env_id)
            return
        pj = active_arm_spec().head_joint_names[-1]
        self.robot = self.jidx = None
        for k in self.scene.keys():  # noqa: SIM118  # InteractiveScene is not a dict: iteration needs keys()
            a = self.scene[k]
            if isinstance(a, Articulation) and pj in a.joint_names:
                self.robot, self.jidx = a, a.joint_names.index(pj)
                break
        if self.robot is None:
            raise InputMissingError(f"[COLLECT_CAM] no articulation has head pitch joint {pj}")
        self.head_joint = pj
        self.default_deg = math.degrees(float(self.robot.data.default_joint_pos[env_id, self.jidx]))
        self.auto_deg = None
        # every head joint (measured) · pinned joints {name: rad} (set by calibrate; the others take trajectory values)
        self.head_names = tuple(active_arm_spec().head_joint_names)
        self.head_ids = [self.robot.joint_names.index(n) for n in self.head_names]
        self.pinned = {}
        if len(self.head_names) != 2 or self.head_names[-1] != pj:
            raise SystemExit(f"[COLLECT_CAM] head joints {self.head_names}: must be two (yaw, pitch) (render.framing)")
        self.yaw_joint = self.head_names[0]
        self.canon = {
            n: float(self.robot.data.default_joint_pos[env_id, i])
            for n, i in zip(self.head_names, self.head_ids, strict=True)
        }
        self.framing = None
        stage = omni.usd.get_context().get_stage()

        def usd_T(path):
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise InputMissingError(f"[COLLECT_CAM] USD prim missing: {path}")
            return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T

        # camera pose = PhysX link pose ∘ fixed (link -> camera prim) transform; cam.data.pos_w (USD) does not get
        # joints written without a physics step (measured).
        self.rel = {}
        for key in ("collect_ego_left", "collect_ego_right", "head_camera"):
            cp = self.cams[key].cfg.prim_path.replace("{ENV_REGEX_NS}", f"/World/envs/env_{env_id}")
            cp = cp.replace("env_.*", f"env_{env_id}")
            segs = cp.split("/")
            cand = [s for s in segs if s in self.robot.body_names]
            if not cand:
                raise InputMissingError(f"[COLLECT_CAM] no articulation link on path {cp}")
            lp = "/".join(segs[: segs.index(cand[-1]) + 1])
            self.rel[key] = (self.robot.body_names.index(cand[-1]), np.linalg.inv(usd_T(lp)) @ usd_T(cp))

    def _init_virtual(self, env_id: int) -> None:
        """Floating hand: an invisible RB-Y1 of the data-world arm at its canonical base supplies the head joints, the
        head cameras and the upper-body points (render.virtual_body); the ego prims are world prims moved by
        set_heads. The rest of the rig (pitch fit, framing, stereo check, exo dolly, capture) is the one path."""
        from dexengine.core.arms import active_hand_name
        from dexengine.record.render import virtual_body as VB

        body = VB.VirtualBody.canonical(active_hand_name(), VB.scene_robot_rot())
        self.virtual = VB.VirtualHead(body, self.scene.env_origins[env_id].detach().cpu().numpy().astype(float))
        self.robot = self.jidx = None
        self.head_names = tuple(body.head_joints)
        self.head_joint, self.yaw_joint = self.head_names[-1], self.head_names[0]
        self.head_ids = None
        self.canon = {n: float(body.canon[n]) for n in self.head_names}
        self.default_deg = math.degrees(self.canon[self.head_joint])
        self.auto_deg = None
        self.pinned = {}
        self.framing = None
        self.rel = None
        self.set_heads(self.canon)
        print(
            f"{VIRTUAL_MARK} floating hand: virtual {body.urdf.rsplit('/', 1)[-1]} base {body.base_pos} rot "
            f"{body.base_rot_wxyz} · head {self.head_names} canonical "
            f"{ {n: round(math.degrees(v), 2) for n, v in self.canon.items()} } ° · ego prims = world prims · head "
            f"camera virtual · upper bodies {body.upper_points()[0]}",
            flush=True,
        )

    def sync_stance(self) -> None:
        """Floating hand: the virtual body stands like the arm body for this clip's dz — the body plan render.body
        made (rig.body, set by render.episode after BODY.apply). No plan dies. Arm rig: nothing."""
        if self.virtual is None:
            return
        if not self.body or not self.body.get("virtual"):
            raise InputMissingError(
                f"{VIRTUAL_MARK} no floating body plan on the rig (BODY.apply runs before calibrate)"
            )
        from dexengine.record.render import virtual_body as VB

        self.virtual.body.set_stance(self.body, VB.stance_chain())
        self.set_heads(dict(self.virtual.q))
        print(
            f"{VIRTUAL_MARK} stance {self.body['method']} dz {self.body['root_z_offset_m']:+.4f} m · base x "
            f"{self.virtual.body.stance['base_dx']:+.5f} m",
            flush=True,
        )

    def set_head(self, deg: float) -> None:
        self.set_heads({self.head_joint: math.radians(deg)})

    def set_heads(self, rad: dict) -> None:
        """Write head joints {name: rad} (state and target). Floating hand: the virtual head takes the values and the
        two ego world prims move to its eyes (OpenGL convention, as the exo dolly writes)."""
        import torch

        if self.virtual is not None:
            import numpy as np

            from dexengine.robots.usd import head_camera as HC

            vkey = (
                tuple(sorted((k, float(v)) for k, v in rad.items())),
                id(getattr(self.virtual.body, "stance", None)),
            )
            if getattr(self, "_v05_vhead_key", None) == vkey:
                return
            self.virtual.set(rad)
            for key in EGO_KEYS:
                T = self.virtual.camera_T(key)
                Rc = T[:3, :3] / np.linalg.norm(T[:3, :3], axis=0)
                q = HC.mat_to_quat_wxyz(Rc)
                self.cams[key].set_world_poses(
                    torch.tensor(T[:3, 3], dtype=torch.float32, device=self.dev).unsqueeze(0),
                    torch.tensor(q, dtype=torch.float32, device=self.dev).unsqueeze(0),
                    convention="opengl",
                    env_ids=self.eids,
                )
            self._v05_vhead_key = vkey
            return

        self._v054e_clear_fresh()  # [V054E_RIG_BATCH_D2H]
        jmap = getattr(self, "_v054e_jmap", None)
        if jmap is None:
            jmap = {n: i for i, n in enumerate(self.robot.joint_names)}
            self._v054e_jmap = jmap
        rkey = tuple((n, float(v)) for n, v in rad.items())
        cached = getattr(self, "_v05_head_buf", None)
        if cached is not None and cached[0] == rkey:
            ids, pos, zeros = cached[1], cached[2], cached[3]
        else:
            ids = [jmap[n] for n in rad]
            pos = torch.tensor([[float(v) for v in rad.values()]], device=self.dev)
            zeros = torch.zeros_like(pos)
            self._v05_head_buf = (rkey, ids, pos, zeros)
        self.robot.write_joint_state_to_sim(pos, zeros, joint_ids=ids, env_ids=self.eids)
        self.robot.set_joint_position_target(pos, joint_ids=ids, env_ids=self.eids)

    def _v054e_clear_fresh(self) -> None:
        self._v054e_fresh_head = None
        self._v054e_fresh_pose = None

    def _sync_kinematics(self) -> None:
        """Push written head joints through PhysX kinematics without paying a 5-camera RTX render."""
        self._v054e_clear_fresh()
        if self.virtual is not None:
            return  # the virtual head has no PhysX state: set_heads wrote the camera prims already
        self.env.sim.physics_sim_view.update_articulations_kinematic()

    def _ego_at(self, q):
        """Left eye (pos, q_ros, fwd) of the head pose (yaw, pitch) rad: the pose_fn of render.framing."""
        self.set_heads({self.yaw_joint: q[0], self.head_joint: q[1]})
        self._sync_kinematics()
        p, qr, f, _ = self.pose("collect_ego_left")
        return p, qr, f

    def render(self, n: int = STILL_WARMUP) -> None:
        self._v054e_clear_fresh()
        for _ in range(1 + n):
            self.env.sim.render()
        for k in self.active:
            self.cams[k].update(0.0, force_recompute=True)

    @staticmethod
    def _v054e_quat_to_mat(q):  # [V054E_RIG_POSE_NUMPY] exact wxyz -> 3x3 rotation matrix (float64)
        import numpy as np

        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        n2 = w * w + x * x + y * y + z * z
        if n2 > 0.0:
            s = 2.0 / n2
        else:
            return np.eye(3, dtype=np.float64)
        wx, wy, wz = s * w * x, s * w * y, s * w * z
        xx, xy, xz = s * x * x, s * x * y, s * x * z
        yy, yz, zz = s * y * y, s * y * z, s * z * z
        return np.array(
            [
                [1.0 - (yy + zz), xy - wz, xz + wy],
                [xy + wz, 1.0 - (xx + zz), yz - wx],
                [xz - wy, yz + wx, 1.0 - (xx + yy)],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _v054e_mat_to_quat(R):
        import numpy as np

        m00, m01, m02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
        m10, m11, m12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
        m20, m21, m22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
        tr = m00 + m11 + m22
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            q = np.array([0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s], dtype=np.float64)
        elif m00 >= m11 and m00 >= m22:
            s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
            q = np.array([(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s], dtype=np.float64)
        elif m11 >= m22:
            s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
            q = np.array([(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s], dtype=np.float64)
        else:
            s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
            q = np.array([(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s], dtype=np.float64)
        n = float(np.linalg.norm(q))
        return q / n if n > 0.0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _v054e_pose_from_T(self, Tc):
        import numpy as np

        Rc = Tc[:3, :3] / np.linalg.norm(Tc[:3, :3], axis=0)
        fwd = -Rc[:, 2]
        q_ros = self._v054e_mat_to_quat(Rc * np.array([1.0, -1.0, -1.0], dtype=np.float64))
        return Tc[:3, 3].copy(), q_ros.astype(float), fwd, math.degrees(math.asin(max(-1.0, min(1.0, -float(fwd[2])))))

    def pose(self, key):
        import numpy as np
        import torch

        if self.virtual is not None:
            return self._v054e_pose_from_T(self.virtual.camera_T(key))
        li, rel_T = self.rel[key]
        fp = getattr(self, "_v054e_fresh_pose", None)
        if fp is not None and key in fp:
            pos3, quat4 = fp.pop(key)
        else:
            self.robot.update(1e-6)
            pq = (
                torch.cat((self.robot.data.body_pos_w[self.e, li], self.robot.data.body_quat_w[self.e, li]))
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            pos3, quat4 = pq[:3], pq[3:]
        Tl = np.eye(4, dtype=np.float64)
        Tl[:3, :3] = self._v054e_quat_to_mat(quat4)
        Tl[:3, 3] = pos3
        return self._v054e_pose_from_T(Tl @ rel_T)

    def rgb(self, key):
        import numpy as np

        from dexengine.record.looks import look_guard as LG

        LG.require(f"render.rig.Rig.rgb({key})")  # every record frame read passes here
        if key not in self.active:
            raise InputMissingError(f"[COLLECT_CAM] {key} is a camera that is off: it cannot be read")
        fr = self.cams[key].data.output["rgb"][self.e].detach().cpu().numpy()
        if fr.dtype != np.uint8:
            fr = (fr * 255).clip(0, 255).astype(np.uint8)
        return CC.crop_ego(fr[..., :3]) if key in EGO_KEYS else fr[..., :3]

    def depth(self, key="collect_ego_left"):
        return CC.crop_ego(
            self.cams[key].data.output["distance_to_image_plane"][self.e].detach().cpu().numpy().squeeze()
        )

    def desk(self, raw: bool = False) -> dict:
        from dexengine.core import desk as DP
        from dexengine.record.render import desk_stretch as DS

        origin = self.scene.env_origins[self.e].detach().cpu().numpy().astype(float)
        top = getattr(self.env.cfg.scene, "desk_collision_top", None)
        cx = (top.init_state.pos[0] if top is not None else DP.DESK_X_TASK) + origin[0]
        tz = (
            top.init_state.pos[2] + DP.DESK_TOP_THICK / 2 - self.desk_dz if top is not None else DP.DESK_TOP_SURFACE_Z
        ) + origin[2]
        hx, hy = DP.desk_half()
        cy = (top.init_state.pos[1] if top is not None else 0.0) + origin[1]
        d = {
            "origin": origin,
            "near_x": cx - hx,
            "far_x": cx + hx,
            "top_z": tz,
            "half_x": hx,
            "half_y": hy,
            "cy": cy,
            "aerial_desk_dz": self.desk_dz,
        }
        return d if raw else DS.desk_after(d, self.body)

    def desk_local(self, raw: bool = False) -> dict:
        """desk() in env coordinates (supporting surface of the support pillars)."""
        d, o = self.desk(raw), self.desk(raw)["origin"]
        return dict(d, near_x=d["near_x"] - o[0], far_x=d["far_x"] - o[0], cy=d["cy"] - o[1], top_z=d["top_z"] - o[2])

    def frame_head(self, groups: dict | None, kz: dict, joint: float) -> None:
        """Pinned head joints and the framing meta (head_rule). Desk scene = desk fill pitch joint (deg), yaw 0; when
        the hand or object in-frame ratio in that pose is below render.framing.DESK_FILL_MIN_IN it switches to
        trajectory framing · aerial scene = trajectory framing (render.framing.frame: pitch only, yaw canonical 0,
        starting from the desk pitch)."""
        from dexengine.record.render import framing as CF  # numpy: after AppLauncher only ([PRE_APP])

        self.auto_deg = joint
        self.pinned = {self.head_joint: math.radians(joint)}
        if groups is None:
            if self.desk_dz:
                raise InputMissingError("[COLLECT_CAM] aerial scene framing has no trajectory points (groups)")
            return
        self.set_heads(self.pinned)
        self._sync_kinematics()
        p, q, _f, _ = self.pose("collect_ego_left")
        fill = CF.stats(groups, p, q, kz)
        scene = "aerial" if self.desk_dz else "desk"
        fr = None
        if self.desk_dz or CF.needs_trajectory(fill):
            fr = CF.frame(self._ego_at, groups, kz, (self.canon[self.yaw_joint], math.radians(joint)))
        gfail = None if self.desk_dz else CF.grasp_unfit(fill, fr)
        if fr is not None and gfail is None:
            self.pinned = {self.yaw_joint: fr["yaw"], self.head_joint: fr["pitch"]}
            self.auto_deg = math.degrees(fr["pitch"])
            self.framing = dict(
                fr,
                scene=scene,
                head_rule="trajectory",
                desk_fill=fill,
                yaw_deg=math.degrees(fr["yaw"]),
                pitch_deg=self.auto_deg,
            )
        else:
            self.framing = {
                "rule": "desk",
                "scene": scene,
                "head_rule": "desk_fill",
                "before": fill,
                "after": fill,
                "yaw_deg": 0.0,
                "pitch_deg": joint,
                "grasp_fail": gfail,
            }
        print(
            f"[COLLECT_FRAME] {scene} head_rule={self.framing['head_rule']} rule={self.framing['rule']} · yaw "
            f"{'free' if self.framing.get('yaw_free') else 'fixed'} · head "
            f"{ {n: round(math.degrees(v), 2) for n, v in self.pinned.items()} } ° · in-frame desk fill {fill} -> "
            f"after {self.framing['after']}",
            flush=True,
        )

    def calibrate(self, groups: dict | None = None) -> dict:
        """In the current scene state (after the caller wrote the first frame): automatic pitch, measured stereo, exo
        dolly. Returns a meta dict. groups = the clip trajectory's points (render.framing.frame: 'all', 'core', 'hand',
        'object' in world coordinates); required for aerial scenes (they set the pitch; yaw canonical 0); for desk
        scenes only the in-frame ratios are measured."""

        if self.off is not None:
            raise SystemExit("[COLLECT_CAM] calibrate after the cameras were turned off: front_camera cannot be read")
        d, kz = self.desk(), CC.zed_intrinsics()
        if parity_on():
            virtual_parity(self)
        self.sync_stance()
        self.set_head(self.default_deg)
        self.render(2)
        _, _, _, canon_meas = self.pose("head_camera")
        p, _q, _f, meas = self.pose("collect_ego_left")
        joint, hist = self.default_deg, []
        rule = _fit_pitch(p, d, kz, meas, hist, joint, self, groups, canon_meas)
        pl, ql, fl, pr, qr, K_l = _check_stereo(self, kz)
        c0, q0, Kf, W, H, names, delta, c1 = _exo_dolly(self, pl, pr, d, kz)
        o = d["origin"]
        return {
            "zed": kz,
            "zed_mount": {k: v[0] for k, v in CC.ZEDM_MOUNT.items()},
            "zed_mount_tilt": {
                "roll_rad": CC.ZEDM_MOUNT["mount_rpy"][0][0],
                "pitch_rad": CC.ZEDM_MOUNT["mount_rpy"][0][1],
                "yaw_rad": CC.ZEDM_MOUNT["mount_rpy"][0][2],
                "note": TILT_NOTE,
            },
            "zed_rig": CC.zedm_rig(),
            "K_left_isaac_render": K_l,
            "K_left": [[kz["fx"], 0.0, kz["cx"]], [0.0, kz["fy"], kz["cy"]], [0.0, 0.0, 1.0]],
            "K_exo": Kf.tolist(),
            "exo_res": [W, H],
            "ego_left_pose": {"pos": (pl - o).tolist(), "quat_ros_wxyz": ql.tolist(), "fwd": fl.tolist()},
            "ego_right_pose": {"pos": (pr - o).tolist(), "quat_ros_wxyz": qr.tolist()},
            "head_joint": self.head_joint,
            "head_joint_canon_deg": self.default_deg,
            "canon_ego_pitch_measured_deg": canon_meas,
            "head_joint_auto_deg": self.auto_deg,
            "pitch_rule": rule,
            "head_pinned_deg": {n: math.degrees(v) for n, v in self.pinned.items()},
            "framing": self.framing,
            "pitch_iters": hist,
            "desk": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in d.items()},
            "exo": {
                "delta_m": delta,
                "canon_pos": (c0 - o).tolist(),
                "pos": (c1 - o).tolist(),
                "quat_opengl_wxyz": q0.tolist(),
                "margin_frac": CC.EXO_MARGIN_FRAC,
                "upper_links": names,
            },
            **({"virtual_body": self.virtual.meta()} if self.virtual is not None else {}),
        }

    def apply_cached_cal(self, snap: dict) -> dict:
        """[V054_CAL_CACHE] Apply exact orig_camera calibration cached in persist_kit worker RAM (0 RTX renders!)."""
        import copy

        import numpy as np
        import torch

        self.sync_stance()
        self.pinned = dict(snap["pinned"])
        self.auto_deg = snap["auto_deg"]
        self.framing = copy.deepcopy(snap["framing"])
        self.view_ref = copy.deepcopy(snap["view_ref"])
        self.exo_pos_w = np.asarray(snap["exo_pos_w"], float).copy()
        self.set_heads(self.pinned)
        self._sync_kinematics()
        c1 = snap["exo_pos_w"]
        q0 = snap["exo_q0"]
        self.cams["collect_exo_front"].set_world_poses(
            torch.tensor(c1, dtype=torch.float32, device=self.dev).unsqueeze(0),
            torch.tensor(q0, dtype=torch.float32, device=self.dev).unsqueeze(0),
            convention="opengl",
            env_ids=self.eids,
        )
        head_deg = {n: round(math.degrees(v), 2) for n, v in self.pinned.items()}
        print(
            f"[COLLECT_CAM] cached orig_camera applied · head {head_deg} "
            f"· exo Δ={snap['view_ref']['delta']:.4f} m (0 calibrate renders)",
            flush=True,
        )
        return copy.deepcopy(snap["cal"])

    def _upper_points(self):
        """Upper-body points of the exo dolly (world): robot articulation links whose name contains an
        EXO_UPPER_BODY_KEYS entry. Floating hand: the virtual body's (the same key rule on the bodies of its URDF)."""
        import numpy as np

        from isaaclab.assets import Articulation

        if self.virtual is not None:
            return self.virtual.upper_points()

        arts = [
            self.scene[k]
            for k in self.scene.keys()  # noqa: SIM118  # InteractiveScene is not a dict: iteration needs keys()
            if isinstance(self.scene[k], Articulation) and not k.startswith("object")
        ]
        names, pts = [], []
        for a in arts:
            a.update(1e-6)
            ids = [i for i, n in enumerate(a.body_names) if any(k in n for k in CC.EXO_UPPER_BODY_KEYS)]
            names += [a.body_names[i] for i in ids]
            pts.append(a.data.body_pos_w[self.e, ids].detach().cpu().numpy().astype(float))
        if not names:
            raise SystemExit(f"[COLLECT_CAM] upper-body links not found (keys {CC.EXO_UPPER_BODY_KEYS})")
        return names, np.vstack(pts)

    def head_readback(self) -> list[float]:
        """Head joint values as drawn now (rad, head_names order), read back from PhysX (measured, not commanded).
        Floating hand: the virtual head's values (no dynamics: drawn = written)."""
        if self.virtual is not None:
            return self.virtual.readback()
        fh = getattr(self, "_v054e_fresh_head", None)  # [V054E_RIG_HEAD_FAST]
        if fh is not None:
            self._v054e_fresh_head = None
            return fh
        self.robot.update(1e-6)
        q = self.robot.data.joint_pos[self.e, self.head_ids].detach().cpu().tolist()
        return [float(v) for v in q]

    def head_meta(self, frames: list) -> dict:
        """The head of render_meta: owner of the stored state's head joints (store.meta.render_head reads it). The
        floating rig marks its head as the virtual body's (no state column carries it)."""
        out = {"joints": list(self.head_names), "pinned_rad": dict(self.pinned), "frame_rad": frames}
        if self.virtual is not None:
            from dexengine.record.render.virtual_body import HEAD_SOURCE

            out["source"] = HEAD_SOURCE
        return out

    def rgb_gpu(self, key: str, *, clone: bool = True):
        """Cropped RGB uint8 tensor on GPU (clone so subsequent renders cannot alias it; 0 D2H transfer)."""
        import torch

        from dexengine.record.looks import look_guard as LG

        LG.require(f"render.rig.Rig.rgb_gpu({key})")
        if key not in self.active:
            raise InputMissingError(f"[COLLECT_CAM] {key} is a camera that is off: it cannot be read")
        fr = self.cams[key].data.output["rgb"][self.e].detach()
        if fr.dtype != torch.uint8:
            fr = (fr * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
        fr = fr[..., :3]
        out = CC.crop_ego(fr) if key in EGO_KEYS else fr
        return out.clone() if clone else out.contiguous()

    def capture_gpu(self, n: int = STILL_WARMUP, cams: tuple[str, ...] = ("egoL",)) -> dict:
        """Render n steps and return only the requested cameras as GPU uint8 tensors (no depth/unused D2H)."""
        key_of = {"egoL": "collect_ego_left", "egoR": "collect_ego_right", "exo": "collect_exo_front"}
        self.set_heads(self.pinned)
        self.render(n)
        return {c: self.rgb_gpu(key_of[c]) for c in cams}

    def capture(self, n: int = STILL_WARMUP) -> dict:
        """Draw the current state (head = automatic pitch) n more times, then capture egoL, egoR (RGB uint8), depth_m
        (left eye, float) and exo via GPU-side slice/crop + single batched async D2H sync."""
        import numpy as np  # [V054E_RIG_CAPTURE_SYNC1]
        import torch

        self.set_heads(self.pinned)
        self.render(n)
        cam_keys = [("egoL", "collect_ego_left"), ("egoR", "collect_ego_right")]
        if CC.exo_on():
            cam_keys.append(("exo", "collect_exo_front"))
        gpu_bufs = {name: self.rgb_gpu(key, clone=False) for name, key in cam_keys}
        dep = self.cams["collect_ego_left"].data.output["distance_to_image_plane"][self.e].detach().squeeze()
        gpu_bufs["depth_m"] = CC.crop_ego(dep).contiguous()

        state_c = None
        if self.virtual is None:
            self.robot.update(1e-6)
            li_ego = self.rel["collect_ego_left"][0]
            head_q_g = self.robot.data.joint_pos[self.e, self.head_ids].detach()
            ego_pq_g = torch.cat(
                (self.robot.data.body_pos_w[self.e, li_ego], self.robot.data.body_quat_w[self.e, li_ego])
            ).detach()
            state_c = torch.cat((head_q_g, ego_pq_g)).contiguous().to("cpu", non_blocking=True)

        cpu_bufs = {k: t.to("cpu", non_blocking=True) for k, t in gpu_bufs.items()}
        if str(self.dev).startswith("cuda"):
            torch.cuda.synchronize(self.dev)
        if state_c is not None:
            nh = len(self.head_ids)
            st_np = state_c.numpy().astype(np.float64)
            self._v054e_fresh_head = [float(st_np[j]) for j in range(nh)]
            self._v054e_fresh_pose = {"collect_ego_left": (st_np[nh : nh + 3].copy(), st_np[nh + 3 : nh + 7].copy())}
        return {k: t.numpy() for k, t in cpu_bufs.items()}
