"""Identified arm plant (switch ``arm_plant = real_impedance``; launch default: rl.launch.sysid_default): the arm
joints behave as the real robot's arm in impedance mode was measured to (docs/sysid.md), instead of an ideal PD drive
on the joint target.

With the switch at its default (``ideal``) nothing here runs and the arm is driven as before.

What the plant does, per physics step and arm:

1. **Command path.** The joint position target the action term wrote is taken as the command. A bridge hands the
   latest command over every ``hold_period_s`` (a command must be ``min_age_s`` old), the robot sees it ``delay_s``
   later, and its reference q_d heads for each target so as to arrive ``arrival_time_s`` after it, with a limited
   acceleration.
2. **Law.** ``tau = Kp (q_d - q) + S D(q) S (qd_d - qd) - gravity_scale * dg(q) + bias``, D from the robot's own arm
   description (``arm_plant_model.ArmModel``), S = diag(sqrt(d_scale)). The PhysX drive gains of the arm joints are
   zero; the torque is clipped at the plant's own caps.
3. **One effort write.** The action term adds this torque to its gravity compensation and writes both at once
   (``ArmFeedforwardMixin._apply_arm_plant``): a second ``set_joint_effort_target`` would replace the first.

Once, when the plant meets the articulation: armature, joint friction (static, dynamic, viscous) and the caps of the
arm joints, and, if the config says so, the mass and centre of mass beyond the last arm joint.

Values: one config file per arm, ``configs/rl/arm_plant_<arm>.yaml``. Nothing fitted lives in this module.
"""

from __future__ import annotations

import torch

from dexengine.rl import lab_api as _lab
from dexengine.rl.tasks import env_flags
from dexengine.rl.tasks import switches as rl_switches
from dexengine.rl.tasks.mdp.actions import arm_command_path as ACP
from dexengine.rl.tasks.mdp.actions.arm_command_path import (
    IDEAL,
    MARK,
    N_JOINTS,
    REAL_IMPEDANCE,
    config_path,
    load_config,
)
from dexengine.rl.tasks.mdp.actions.arm_plant_model import ArmModel

SWITCH = "DEXENGINE_ARM_PLANT"
#: Optional backend override (``warp`` | ``torch``): default ``warp`` on CUDA, ``torch`` on CPU.
BACKEND_SWITCH = "DEXENGINE_ARM_PLANT_BACKEND"
#: Smallest mass the distal correction may leave on the last arm link (a hand heavier than the robot's description).
MIN_BODY_MASS_KG = 1e-3
#: `reset` re-reads the drive gains (a GPU sync) on its first call and then once every this many calls.
DRIVE_CHECK_EVERY = 256
#: Substep cadence for checking finite output torques on the Warp backend (every 64 substeps = once per PPO iter).
FINITE_CHECK_EVERY = 64
SIDES = ("right", "left")


def backend_mode(device) -> tuple[str, str]:
    """Resolve ``(backend, source)`` for ``device``: ``warp`` default on CUDA, ``torch`` on CPU."""
    is_cuda = torch.device(device).type == "cuda"
    raw = (env_flags.get(BACKEND_SWITCH) or "").strip().lower()
    if not raw:
        return (rl_switches.ARM_PLANT_CUDA_DEFAULT_BACKEND, "default") if is_cuda else ("torch", "default")
    if raw not in ("warp", "torch"):
        raise ValueError(f"{MARK} {BACKEND_SWITCH}={raw!r}: warp | torch")
    if raw == "warp" and not is_cuda:
        raise ValueError(f"{MARK} {BACKEND_SWITCH}=warp requires a CUDA device (got {device})")
    return raw, "env"


def mode() -> str:
    """The switch value; anything but the two known words fails."""
    m = (env_flags.get(SWITCH) or IDEAL).strip().lower()
    if m not in (IDEAL, REAL_IMPEDANCE):
        raise ValueError(f"{MARK} {SWITCH}={m!r}: {IDEAL} | {REAL_IMPEDANCE}")
    return m


def enabled() -> bool:
    return mode() == REAL_IMPEDANCE


def robot_link_damping(linear: float, angular: float, arm_spec) -> tuple[float, float]:
    """Rigid-body damping of the ROBOT's links for the env cfg: unchanged with the ideal plant (``arm_spec`` is not
    read then), the plant's value with the identified one. Objects are spawned from their own cfgs and keep the
    package constant either way.

    The floating hand has no arm plant, but its hand links get exactly what they get on the arm body
    (core.floating.BODY_ARM): that arm's identified plant damping when its config accepts this hand (the condition
    under which the arm launch turns the plant on, sysid_default.identified), else unchanged. Physics parity with the
    arm version — only the arm and the wrist drive differ."""
    if getattr(arm_spec, "is_floating", False):
        return _floating_hand_link_damping(linear, angular)
    if not enabled():
        return linear, angular
    d = float(load_config(config_path(arm_spec.name))["link_damping"])
    print(f"{MARK} robot link damping {linear}/{angular} -> {d}/{d} (objects unchanged)", flush=True)
    return d, d


def _floating_hand_link_damping(linear: float, angular: float) -> tuple[float, float]:
    """Hand-link damping of the floating hand = the arm body's (BODY_ARM) for the same hand and plant profile."""
    from dexengine.core.arms import active_hand_name  # noqa: PLC0415
    from dexengine.core.floating import BODY_ARM  # noqa: PLC0415

    if enabled():
        raise ValueError(
            f"{MARK} {SWITCH}={mode()} on the floating hand: it has no arm plant (the hand links follow {BODY_ARM})"
        )
    hand = active_hand_name()
    path = config_path(BODY_ARM)
    if not (path.is_file() and ACP.hand_matches(load_config(path), hand)):
        print(
            f"{MARK} floating hand links: {BODY_ARM} runs no identified plant with {hand} — damping {linear}/{angular}",
            flush=True,
        )
        return linear, angular
    d = float(load_config(path)["link_damping"])
    print(
        f"{MARK} floating hand links: damping {linear}/{angular} -> {d}/{d} ({BODY_ARM} identified plant, {path.name})",
        flush=True,
    )
    return d, d


def check_hand(arm_spec, hand_spec) -> None:
    """With the identified plant on, the mounted hand must be accepted by ``identified_with_hand`` in the arm config.
    Nothing is read or checked with the ideal plant."""
    if not enabled():
        return
    cfg = load_config(config_path(arm_spec.name))
    if not ACP.hand_matches(cfg, hand_spec.name):
        fitted_with = cfg["identified_with_hand"]
        raise ValueError(
            f"{MARK} hand {hand_spec.name!r}: the arm plant of {arm_spec.name} was identified with {fitted_with!r} "
            f"mounted (distal mass, gravity term, gravity scale); {SWITCH}={REAL_IMPEDANCE} refuses another hand"
        )


def _quat_xyzw_to_matrix(q):
    x, y, z, w = (float(v) for v in q)
    return torch.tensor(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=torch.float64,
    )


def distal_correction(masses, coms, transforms, target_mass: float, target_com):
    """New (mass, centre of mass) of body 0 so that bodies 0..n together have ``target_mass`` and ``target_com``.

    ``masses`` (n,), ``coms`` (n, 3) in each body's frame, ``transforms`` (n, 7) world position + quaternion xyzw;
    ``target_com`` and the returned centre of mass are in body 0's frame. The added mass is a point mass."""
    masses = torch.as_tensor(masses, dtype=torch.float64)
    coms = torch.as_tensor(coms, dtype=torch.float64)
    transforms = torch.as_tensor(transforms, dtype=torch.float64)
    target_com = torch.as_tensor(target_com, dtype=torch.float64)
    world = torch.stack([t[:3] + _quat_xyzw_to_matrix(t[3:]) @ c for t, c in zip(transforms, coms, strict=True)])
    total = masses.sum()
    r0 = _quat_xyzw_to_matrix(transforms[0, 3:])
    com_now = r0.T @ ((masses[:, None] * world).sum(0) / total - transforms[0, :3])
    # Body 0 gets the mass that is missing and the first moment that is missing (no division by the added mass: a
    # hand that already has the target mass but another centre of mass is corrected too, and a second call changes
    # nothing).
    new_mass = float(masses[0] + target_mass - total)
    if not new_mass > MIN_BODY_MASS_KG:
        raise ValueError(
            f"{MARK} distal mass: the bodies beyond the last arm joint weigh {float(total):.4f} kg, the robot's "
            f"description says {target_mass:.4f} kg: the last arm link would get {new_mass:.4f} kg"
        )
    return new_mass, ((masses[0] * coms[0] + target_mass * target_com - total * com_now) / new_mass).tolist()


def _index_selector(ids: list[int], device):
    """Contiguous Python slice when ``ids`` are consecutive (zero-copy GPU view), else cached int64 GPU tensor."""
    if ids and ids == list(range(ids[0], ids[0] + len(ids))):
        return slice(ids[0], ids[0] + len(ids))
    return torch.tensor(ids, dtype=torch.long, device=device)


class CommandPath(ACP.CommandPath):
    """The command path (``arm_command_path.CommandPath``) on torch tensors of ``device``, batched over environments."""

    def __init__(
        self, num_envs: int, device, physics_dt: float, delay_s: float, cfg: dict, *, use_warp: bool | None = None
    ):
        advance_ticks = None
        want_warp = (backend_mode(device)[0] == "warp") if use_warp is None else bool(use_warp)
        if want_warp and torch.device(device).type == "cuda":
            from dexengine.rl.tasks.mdp.actions import arm_plant_kernels as APK  # noqa: PLC0415

            advance_ticks = APK.make_command_stepper()
        ops = ACP.Ops(
            lambda n: torch.zeros(n, N_JOINTS, device=device),
            torch.Tensor.clone,
            torch.sqrt,
            torch.abs,
            torch.clamp,
            advance_ticks,
        )
        super().__init__(num_envs, ops, physics_dt, delay_s, cfg)


class ArmPlant:
    """The identified plant of the arms of one articulation (module doc): both arms, or one arm when each arm is its
    own articulation (``one_side``). One object per articulation of an environment instance."""

    def __init__(self, cfg: dict, num_envs: int, device, physics_dt: float):
        if abs(physics_dt - float(cfg["physics_dt"])) > 1e-9:
            raise ValueError(
                f"{MARK} physics step {physics_dt} s, but the plant's values were identified at {cfg['physics_dt']} s"
            )
        self.cfg, self.num_envs, self.device = cfg, num_envs, device
        self.sides = [s for s in SIDES if s in cfg["sides"]]
        self.registered: list[str] = []
        self.joint_ids: dict[str, list[int]] = {}
        self.bound = False
        self._count = 0
        self._resets = 0
        self.dr_scale = 0.0
        self.dr_bias_nm = 0.0
        self._dr_frozen = False
        self.gravity_on = bool(cfg["gravity_term"]["enabled"])
        self.damping_every = int(cfg.get("damping_every_steps", 1))
        self.model, self.path, self.val, self.tau, self._d = {}, {}, {}, {}, {}

        def t(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        self._backend, self._backend_src = backend_mode(device)
        for side in self.sides:
            s = cfg["sides"][side]
            self.model[side] = ArmModel(
                s["chain"], cfg["stiffness"], s["base_gravity"], s["gravity_term"], device=device
            )
            self.path[side] = CommandPath(
                num_envs, device, physics_dt, s["delay_s"], cfg["command_path"], use_warp=(self._backend == "warp")
            )
            self.val[side] = {k: t(s[k]) for k in ACP.PER_JOINT}
            self.val[side]["sqrt_d_scale"] = torch.sqrt(self.val[side]["d_scale"])
            self.tau[side] = torch.zeros(num_envs, N_JOINTS, device=device)
            self._d[side] = None
        self.cap = t(cfg["caps"]["effort_nm"])
        limit = cfg["gravity_term"].get("max_abs_nm")
        self.gravity_limit = None if limit is None else t(limit)
        self._joint_sel: dict[str, slice | torch.Tensor] = {}
        self._joint_ids_i32: dict[str, torch.Tensor] = {}
        self._joint_ids_snap: dict[str, tuple[int, ...]] = {}
        self._out_cache: dict[tuple[int, ...], tuple] = {}
        self._warp: dict[str, object] = {}
        if self._backend == "warp":
            from dexengine.rl.tasks.mdp.actions import arm_plant_kernels as APK  # noqa: PLC0415

            for side in self.sides:
                self._warp[side] = APK.ArmModelWarpCache(self.model[side], self.val[side], self.cap, self.gravity_limit)

    def _joint_views(self, side: str) -> tuple[slice | torch.Tensor, torch.Tensor]:
        ids = self.joint_ids[side]
        snap = tuple(ids)
        if self._joint_ids_snap.get(side) != snap:
            self._joint_sel[side] = _index_selector(ids, self.device)
            self._joint_ids_i32[side] = torch.tensor(ids, dtype=torch.int32, device=self.device)
            self._joint_ids_snap[side] = snap
            self._out_cache.clear()
        return self._joint_sel[side], self._joint_ids_i32[side]

    def register(self, side: str) -> None:
        """An action term owns ``side``: that arm advances when its term asks; arms without a term advance with the
        first registered one, holding their position target."""
        if side not in self.sides:
            raise ValueError(f"{MARK} side {side!r} has no values in the plant config ({self.sides})")
        if side not in self.registered:
            self.registered.append(side)

    def bind(self, robot) -> None:
        """Once: joint ids by name, zero drive gains, armature, friction, caps, optional distal mass."""
        names = list(robot.joint_names)
        n = self.num_envs
        for side in self.sides:
            s = self.cfg["sides"][side]
            missing = [j for j in s["joints"] if j not in names]
            if missing:
                raise ValueError(f"{MARK} joints {missing} of the plant config are not in the articulation")
            ids = [names.index(j) for j in s["joints"]]
            self.joint_ids[side] = ids
            v = self.val[side]

            def rows(x):
                return x[None, :].expand(n, N_JOINTS).contiguous()

            zero = torch.zeros(n, N_JOINTS, device=self.device)
            robot.write_joint_stiffness_to_sim(zero, joint_ids=ids)
            robot.write_joint_damping_to_sim(zero, joint_ids=ids)
            robot.write_joint_armature_to_sim(rows(v["armature"]), joint_ids=ids)
            robot.write_joint_friction_coefficient_to_sim(
                rows(v["coulomb"] * v["static_ratio"]),
                joint_dynamic_friction_coeff=rows(v["coulomb"]),
                joint_viscous_friction_coeff=rows(v["viscous"]),
                joint_ids=ids,
            )
            # Effort: the law's torque is clipped by this plant at caps.effort_nm; the drive has no gain and its force
            # limit (the arm file's) does not act on a written effort, so it is left as it is. Speed: PhysX's own cap.
            robot.write_joint_velocity_limit_to_sim(
                rows(torch.as_tensor(self.cfg["caps"]["velocity_rad_s"], dtype=torch.float32, device=self.device)),
                joint_ids=ids,
            )
        if self.cfg["distal_mass"]["mode"] == "robot":
            self._write_distal_mass(robot)
        self.bound = True
        print(
            f"{MARK} bound: sides {self.sides}, backend={self._backend}({self._backend_src}), drive gains 0, armature, "
            f"friction and speed caps written, distal mass {self.cfg['distal_mass']['mode']}, gravity term "
            f"{'on' if self.gravity_on else 'off'}, command path hold {self.cfg['command_path']['hold_period_s']} s "
            f"arrival {self.cfg['command_path']['arrival_time_s']} s",
            flush=True,
        )

    def _write_distal_mass(self, robot) -> None:
        """Mass and centre of mass of the last arm link's body changed so that everything beyond the last arm joint
        has the mass and centre of mass of the robot's own description (the body's inertia tensor stays as built)."""
        view = _lab.view(robot)
        masses, coms = view.get_masses().clone(), view.get_coms().clone()
        # The hand's centre of mass is taken at the default joint pose; the state the simulation is in is put back
        # afterwards (the plant is bound in the middle of a step, with the arms wherever the episode started).
        q_now, qd_now = _lab.data(robot).joint_pos.clone(), _lab.data(robot).joint_vel.clone()
        q0 = _lab.data(robot).default_joint_pos.clone()
        robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
        robot._physics_sim_view.update_articulations_kinematic()
        transforms = view.get_link_transforms()[0].cpu().numpy()
        robot.write_joint_state_to_sim(q_now, qd_now)
        robot._physics_sim_view.update_articulations_kinematic()
        body_names = list(robot.body_names)
        for side in self.sides:
            d = self.cfg["sides"][side]["distal"]
            last = body_names.index(d["body"])
            beyond = [last] + [i for i, b in enumerate(body_names) if b.startswith(d["hand_body_prefix"]) and i != last]
            mass, com = distal_correction(
                masses[0, beyond].cpu().numpy(),
                coms[0, beyond, :3].cpu().numpy(),
                transforms[beyond],
                float(d["mass"]),
                d["com"],
            )
            masses[:, last] = mass
            coms[:, last, :3] = torch.as_tensor(com, dtype=coms.dtype)
        ids = torch.arange(self.num_envs)
        view.set_masses(masses.cpu(), ids)
        view.set_coms(coms.cpu(), ids)
        # The robot COM cache (physx_props) filled before this mid-step write: refill it from PhysX.
        from dexengine.rl.tasks.mdp import physx_props as PP  # noqa: PLC0415 — Isaac Lab at bind only

        PP.invalidate_articulation_com(robot, f"{MARK} distal mass")

    def reset(self, robot, env_ids, side: str | None = None) -> None:
        """The reference of ``env_ids`` rests at their current joint position target (the reset events write the
        reset posture there, next to the joint state); the stored torque is dropped and D(q) is taken at the new
        posture. The bridge's clock is shared by all environments and keeps running. ``side``: only that arm (a
        per-side snap moves one arm in the middle of an episode, `env_side_reset`); None = every arm of the plant.
        The drive gains are re-read on the first call and every DRIVE_CHECK_EVERY calls (a GPU sync each)."""
        if not self.bound:
            return
        if env_ids is None:
            env_ids = slice(None)
        elif not isinstance(env_ids, slice) and len(env_ids) == 0:
            return
        if self._resets % DRIVE_CHECK_EVERY == 0:
            self._check_drive_is_off(robot)
        self._resets += 1
        for s in self.sides if side is None else [side]:
            sel, ids_i32 = self._joint_views(s)
            q_tgt = (
                _lab.data(robot).joint_pos_target[env_ids, sel]
                if isinstance(sel, slice)
                else _lab.data(robot).joint_pos_target[env_ids][:, sel]
            )
            self.path[s].reset(env_ids, q_tgt)
            if self.dr_scale > 0.0 or self.dr_bias_nm > 0.0:
                from dexengine.rl.tasks.mdp.events import disturbance as _dist  # noqa: PLC0415

                _dist.reset_arm_plant_dr(self, env_ids, s)
            w = self._warp.get(s)
            if w is not None and _lab.data(robot).joint_pos.is_cuda:
                if isinstance(env_ids, slice):
                    env_i64 = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)[env_ids]
                elif isinstance(env_ids, torch.Tensor) and env_ids.dtype == torch.bool:
                    env_i64 = env_ids.nonzero(as_tuple=False).squeeze(-1).to(dtype=torch.int64, device=self.device)
                else:
                    env_i64 = torch.as_tensor(env_ids, dtype=torch.int64, device=self.device)
                if env_i64.numel() > 0:
                    env_i64 = torch.where(env_i64 < 0, env_i64 + self.num_envs, env_i64)
                    w.reset_subset(_lab.data(robot).joint_pos, ids_i32, env_i64, self._d[s], self.tau[s])
            else:
                self.tau[s][env_ids] = 0.0
                if self._d[s] is not None:  # not the previous episode's D until the next recomputation
                    q_cur = (
                        _lab.data(robot).joint_pos[env_ids, sel]
                        if isinstance(sel, slice)
                        else _lab.data(robot).joint_pos[env_ids][:, sel]
                    )
                    self._d[s][env_ids] = self.model[s].damping(q_cur).float()

    def _check_drive_is_off(self, robot) -> None:
        """The law replaces the drive: a gain written on the arm joints after ``bind`` would act on top of it."""
        for name in ("joint_stiffness", "joint_damping"):
            gains = getattr(_lab.data(robot), name, None)
            for side in self.sides:
                if gains is not None and float(gains[:, self.joint_ids[side]].abs().max()) > 0.0:
                    raise RuntimeError(
                        f"{MARK} {name} of the {side} arm joints is no longer zero: something wrote drive gains "
                        "after the plant was bound, and they would act on top of its law"
                    )

    def _advance(self, robot, side: str) -> None:
        sel, ids_i32 = self._joint_views(side)
        v, path = self.val[side], self.path[side]
        cmd = _lab.data(robot).joint_pos_target[:, sel]
        if not path.started:
            path.reset(slice(None), cmd)
        q_ref, qd_ref = path.step(cmd)
        recompute_d = self._d[side] is None or self._count % self.damping_every == 0
        w = self._warp.get(side)
        if self._backend == "warp":
            if w is None or not (_lab.data(robot).joint_pos.is_cuda and _lab.data(robot).joint_vel.is_cuda):
                raise RuntimeError(
                    f"{MARK} backend=warp expected CUDA tensors and Warp cache for side {side!r} "
                    f"(warp_cache={w is not None}, pos_cuda={_lab.data(robot).joint_pos.is_cuda})"
                )
            if self._d[side] is None:
                self._d[side] = torch.empty(self.num_envs, N_JOINTS, N_JOINTS, dtype=torch.float32, device=self.device)
                recompute_d = True
            w.step(
                _lab.data(robot).joint_pos,
                _lab.data(robot).joint_vel,
                ids_i32,
                q_ref,
                qd_ref,
                self._d[side],
                self.tau[side],
                recompute_d=recompute_d,
                gravity_on=self.gravity_on,
            )
            if self._count % FINITE_CHECK_EVERY == 0 and not bool(torch.isfinite(self.tau[side]).all()):
                raise RuntimeError(f"{MARK} non-finite torque in Warp backend for side {side!r} at step {self._count}")
            if self.dr_scale > 0.0 or self.dr_bias_nm > 0.0:
                from dexengine.rl.tasks.mdp.events import disturbance as _dist  # noqa: PLC0415

                self.tau[side] = _dist.apply_arm_plant_dr(self, side, self.tau[side], self.cap)
            return
        q, qd = _lab.data(robot).joint_pos[:, sel], _lab.data(robot).joint_vel[:, sel]
        if recompute_d:
            self._d[side] = self.model[side].damping(q).float()
        dv = (qd_ref - qd) * v["sqrt_d_scale"]
        tau = v["kp"] * (q_ref - q) + torch.einsum("nij,nj->ni", self._d[side], dv) * v["sqrt_d_scale"] + v["bias"]
        if self.gravity_on:
            dg = self.model[side].gravity_term(q).float()
            if self.gravity_limit is not None:
                dg = torch.maximum(torch.minimum(dg, self.gravity_limit), -self.gravity_limit)
            tau = tau - v["gravity_scale"] * dg
        self.tau[side] = torch.maximum(torch.minimum(tau, self.cap), -self.cap)
        if self.dr_scale > 0.0 or self.dr_bias_nm > 0.0:
            from dexengine.rl.tasks.mdp.events import disturbance as _dist  # noqa: PLC0415

            self.tau[side] = _dist.apply_arm_plant_dr(self, side, self.tau[side], self.cap)

    def effort(self, robot, side: str, all_arm_ids) -> torch.Tensor:
        """The plant's torque for the joints ``all_arm_ids`` (N, len): ``side`` advances one physics step, and with
        the first registered side every arm that no term owns. Joints of no plant side get zero. The returned tensor
        may alias the plant's internal buffer; copy if keeping across steps."""
        if not self.bound:
            self.bind(robot)
        self._advance(robot, side)
        if self.registered and side == self.registered[0]:
            for other in self.sides:
                if other != side and other not in self.registered:
                    self._advance(robot, other)
            self._count += 1
        key = tuple(all_arm_ids)
        cached = self._out_cache.get(key)
        if cached is None:
            if len(self.sides) == 1 and list(key) == self.joint_ids[self.sides[0]]:
                cached = (self.sides[0], None, ())
            else:
                where = {j: k for k, j in enumerate(key)}
                writers = []
                for s in self.sides:
                    cols = [where[j] for j in self.joint_ids[s] if j in where]
                    if len(cols) == N_JOINTS:
                        writers.append((s, _index_selector(cols, self.device)))
                out_buf = torch.zeros(self.num_envs, len(key), device=self.device)
                cached = (None, out_buf, tuple(writers))
            self._out_cache[key] = cached
        direct_side, out_buf, writers = cached
        if direct_side is not None:
            return self.tau[direct_side]
        for s, col_sel in writers:
            out_buf[:, col_sel] = self.tau[s]
        return out_buf


def one_side(cfg: dict, side: str) -> dict:
    """The plant config of one arm: what an articulation that holds only ``side``'s arm gets (one articulation per arm,
    ``split_artic``). Every shared value stays; a side the config has no values for dies."""
    if side not in cfg["sides"]:
        raise ValueError(f"{MARK} side {side!r} has no values in the plant config ({sorted(cfg['sides'])})")
    return {**cfg, "sides": {side: cfg["sides"][side]}}


def for_term(env, side: str, arm_ff: bool, arm: str | None = None):
    """The plant for an action term of ``side`` (created on first use), or None with the ideal plant (nothing else is
    evaluated then). ``arm``: the arm id, by default the active one.

    One articulation for both arms: one plant per environment (``env._arm_plant``), shared by the two terms. One
    articulation per arm (``split_artic``, the bimanual recipe): one plant per side (``env._arm_plant_<side>``) with
    that side's values only, bound to the side's own articulation by its term. The two plants step together, once per
    physics step each, so their bridge clocks keep the same phase as one plant's two paths do."""
    if not enabled():
        return None
    if not arm_ff:
        raise ValueError(f"{MARK} {SWITCH}={REAL_IMPEDANCE} needs the arm feed-forward on (its gravity compensation)")
    from dexengine.rl.tasks.scene import split_artic

    split = split_artic.enabled()
    key = f"_arm_plant_{side}" if split else "_arm_plant"
    plant = getattr(env, key, None)
    if plant is None:
        if arm is None:
            from dexengine.rl.tasks.mdp.naming import _active_arm_name

            arm = _active_arm_name()
        cfg = load_config(config_path(arm))
        plant = ArmPlant(one_side(cfg, side) if split else cfg, env.num_envs, env.device, float(env.physics_dt))
        setattr(env, key, plant)
        print(
            f"{MARK} plant {key}: sides {plant.sides} ({'one articulation per arm' if split else 'shared'})", flush=True
        )
    plant.register(side)
    return plant
