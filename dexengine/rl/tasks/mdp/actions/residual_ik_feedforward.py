"""Arm feed-forward of the residual action: gravity compensation and the reference-velocity lead, with the arm jerk
accumulator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from dexengine.rl import lab_api as _lab
from dexengine.rl.swallow import note_once

if TYPE_CHECKING:
    pass


class ArmFeedforwardMixin:
    """Methods of :class:`ResidualArmIKAction` (arm feed-forward of the residual action: gravity compensation and the
    reference-velocity lead, with the arm jerk accumulator)."""

    def _lead(self, k: int):
        """Wrist lead k (policy steps): 0 for parked envs (parked target = frame 0). Without parking, k as is (int)."""
        return k if self._parked is None else (~self._parked).long() * k

    def _accum_arm_jerk(self) -> None:
        """Accumulate ACHIEVED arm-joint jerk (rad/s^3) into env._arm_jerk_acc. Diagnostic only.

        Why: the visible tremble in the rollout videos has to be judged on
        ABSOLUTE jerk, not the achieved/reference ratio. The ratio is already known to be <= 0.46
        on every clip, i.e. the controller low-passes rather than adds tremble, so a ratio target
        cannot distinguish "smooth" from "inherits a jerky reference". Only the absolute number can.

        Reads measured joint_pos (not the target), so it reflects what the arm actually did.
        Third difference over the last 4 steps, worst joint per env, then mean/max over envs.
        rl.judge snapshot metrics drain and reset this every logging iteration.

        Cost: one (N,7) gather + two subtractions per step. Never raises - a diagnostic must not
        be able to kill a run.
        """
        try:
            side = getattr(self, "_side_rb", "right")
            ids = getattr(self._env, f"_arm_ik_joint_ids_{side}", None) or getattr(
                self._env, "_arm_ik_joint_ids_right", None
            )
            if not ids:
                return
            sel = getattr(self, "_arm_jerk_sel", None)
            if sel is None or getattr(self, "_arm_jerk_sel_ids", None) != ids:
                self._arm_jerk_sel_ids = list(ids)
                if len(ids) > 1 and all(ids[k + 1] == ids[k] + 1 for k in range(len(ids) - 1)):
                    sel = slice(int(ids[0]), int(ids[-1]) + 1)
                else:
                    sel = torch.tensor(ids, dtype=torch.long, device=self._inner._asset.device)
                self._arm_jerk_sel = sel
            q = _lab.data(self._inner._asset).joint_pos[:, sel]
            ring_attr = f"_arm_jerk_ring_{side}"
            ring = getattr(self._env, ring_attr, None)
            if ring is None or ring["buf"].shape[1:] != q.shape:
                buf = torch.empty((4, *q.shape), dtype=q.dtype, device=q.device)
                buf[0].copy_(q)
                setattr(self._env, ring_attr, {"buf": buf, "n": 1, "head": 0})
                return
            head = (ring["head"] + 1) & 3
            ring["buf"][head].copy_(q)
            ring["head"] = head
            ring["n"] += 1
            if ring["n"] < 4:
                return
            buf = ring["buf"]
            dt = float(getattr(self._env, "physics_dt", self._env.step_dt))
            d3 = (buf[head] - 3.0 * buf[(head - 1) & 3] + 3.0 * buf[(head - 2) & 3] - buf[(head - 3) & 3]).abs().amax(
                dim=-1
            ) / (dt**3)
            acc = getattr(self._env, "_arm_jerk_acc", None)
            if acc is None:
                z = torch.zeros((), dtype=d3.dtype, device=d3.device)
                acc = self._env._arm_jerk_acc = {"sum": z.clone(), "n": 0, "max": z.clone()}
            acc["sum"] = acc["sum"] + d3.mean()
            acc["n"] += 1
            acc["max"] = (
                torch.maximum(acc["max"], d3.max())
                if isinstance(acc["max"], torch.Tensor)
                else max(acc["max"], float(d3.max()))
            )
        except (AttributeError, IndexError, KeyError, RuntimeError, TypeError) as _exc:
            note_once("ARM_JERK measure", _exc)

    def _resolve_ff_cache(self):
        from dexengine.rl.tasks.scene import split_artic as _split_artic_ffb  # noqa: PLC0415

        side = getattr(self, "_side_rb", "right")
        cache_all = getattr(self._env, f"_arm_ik_cache_all_{side}", None)
        cache_len_t = getattr(self._env, f"_arm_ik_cache_all_len_{side}", None)
        src = f"_arm_ik_cache_all_{side}"
        if cache_all is None and not _split_artic_ffb.enabled():
            cache_all = getattr(self._env, "_arm_ik_cache_all_right", None)
            cache_len_t = getattr(self._env, "_arm_ik_cache_all_len_right", None)
            src = "_arm_ik_cache_all_right (legacy active-side)"
        return side, cache_all, cache_len_t, src

    def _compute_lead_dq(self, robot, qd_ref, qdd_ref) -> torch.Tensor:
        """Compute position-channel lead offset ``_dq`` (cached per step via ``_ff_lead_cache``)."""
        if self._ff_kdkp is None:
            _st = _lab.view(robot).get_dof_stiffnesses().to(qd_ref.device)[:, self._ff_vel_ids]
            _dp = _lab.view(robot).get_dof_dampings().to(qd_ref.device)[:, self._ff_vel_ids]
            self._ff_kdkp = _dp / _st.clamp(min=1e-6)
        _dq = self._ff_kdkp * qd_ref
        if self._ff_mode == "lead2":
            if self._ff_minv is None:
                _v2 = _lab.view(robot)
                _fn = getattr(_v2, "get_generalized_mass_matrices", None)
                _st2 = _v2.get_dof_stiffnesses().to(qd_ref.device)[:, self._ff_vel_ids]
                if _fn is not None:
                    _M2 = _fn().to(qd_ref.device)
                    if _M2.dim() == 2:
                        _nd2 = int(round(_M2.shape[-1] ** 0.5))
                        _M2 = _M2.view(-1, _nd2, _nd2)
                    _idx2 = torch.as_tensor(self._ff_vel_ids, dtype=torch.long, device=_M2.device)
                    _Md = _M2[:, _idx2, _idx2]
                    self._ff_minv = _Md / _st2.clamp(min=1e-6)
                    print(
                        f"[ResidualArmIKAction] lead2 inertial term: M_diag/Kp mean="
                        f"{self._ff_minv.mean().item():.5f} s^2 (M_diag mean={_Md.mean().item():.4f})",
                        flush=True,
                    )
                else:
                    self._ff_minv = torch.zeros_like(_st2)
                    print(
                        "[ResidualArmIKAction] WARNING lead2: no mass-matrix API -> velocity lead only",
                        flush=True,
                    )
            _dq = _dq + self._ff_minv * qdd_ref * self._ff_acc_scale
        return _dq

    def _compute_fused_lead_dq(self) -> torch.Tensor | None:
        """Return cached lead offset when FF joints match inner arm IK joints (fuses into 1 target write)."""
        robot = self._inner._asset
        self._resolve_ff_joint_ids(robot)
        if not self._ff_vel_ids or list(self._ff_vel_ids) != list(self._inner._arm_joint_ids):
            return None
        side, cache_all, cache_len_t, _ = self._resolve_ff_cache()
        if cache_all is None:
            return None
        qd_ref, qdd_ref, _ = self._cached_ref_derivs(cache_all, cache_len_t, side)
        vkey = self._ff_deriv_cache[0]
        lcache = getattr(self, "_ff_lead_cache", None)
        if lcache is not None and lcache[0] == vkey:
            return lcache[1]
        dq = self._compute_lead_dq(robot, qd_ref, qdd_ref)
        self._ff_lead_cache = (vkey, dq)
        return dq

    def _apply_arm_feedforward(self, *, lead_applied: bool = False) -> None:
        """Add gravity-comp effort (all arm joints) + reference-velocity target (this term's arm) on top
        of the inner arm-IK position PD. Env-var gated diagnostic (DEXENGINE_ARM_FF=1)."""
        robot = self._inner._asset
        self._resolve_ff_joint_ids(robot)
        plant = getattr(self, "_arm_plant", None)
        if plant is not None and not plant.bound:
            plant.bind(robot)  # its mass and gain writes come before this step's gravity query
        eff_ff = None
        try:
            gc = _lab.view(robot).get_gravity_compensation_forces()[:, self._ff_arm_all_ids]
            eff_ff = self._ff_grav_sign * gc
        except Exception:  # noqa: BLE001 — the PhysX query is optional; a failure turns the feedforward term off
            eff_ff = None
        if plant is not None:
            # Identified arm plant (opt-in): its law replaces the drive and the reference lead below.
            if lead_applied:
                raise RuntimeError(
                    "[ResidualArmIKAction] the reference lead was fused into the joint position target while the "
                    "identified arm plant is on: the plant reads its command from that target and takes no lead"
                )
            self._apply_arm_plant(plant, robot, eff_ff)
            return
        _sd_ff_side, cache_all, cache_len_t, _cache_src = self._resolve_ff_cache()
        if not self._ff_warned and (cache_all is None or not self._ff_vel_ids):
            self._ff_warned = True
            _ff_reason = "no all-frame IK cache" if cache_all is None else "no arm joint ids"
            print(
                f"[ResidualArmIKAction] WARNING DEXENGINE_ARM_FF=1 but the VELOCITY feedforward "
                f"CANNOT engage for side='{_sd_ff_side}' -> position-PD only "
                f"(lag = (Kd/Kp)*qdot remains). reason: "
                f"{_ff_reason}. "
                f"Gravity compensation is still applied.",
                flush=True,
            )
        if lead_applied:
            self._apply_arm_feedforward_effort(
                _cache_src, _sd_ff_side, cache_all, cache_len_t, eff_ff, robot, lead_applied=True
            )
        else:
            self._apply_arm_feedforward_effort(_cache_src, _sd_ff_side, cache_all, cache_len_t, eff_ff, robot)

    def _apply_arm_plant(self, plant, robot, eff_ff) -> None:
        """Identified arm plant: gravity compensation and the plant's torque in ONE effort write on all arm joints
        (a second set_joint_effort_target would replace the first). The plant reads this side's command from the
        joint position target the inner term has just written."""
        if eff_ff is None:
            raise RuntimeError(
                "[ResidualArmIKAction] the identified arm plant needs the gravity compensation query "
                "(get_gravity_compensation_forces failed): its drive has no stiffness to hold the arm"
            )
        tau = plant.effort(robot, getattr(self, "_side_rb", "right"), self._ff_arm_all_ids)
        robot.set_joint_effort_target(eff_ff + tau, joint_ids=self._ff_arm_all_ids)

    def _cached_ref_derivs(self, cache_all, cache_len_t, _sd_ff_side):
        """Per-step cached (qd_ref, qdd_ref, dt_frame) skipping redundant central-difference gathers."""
        tm = self._traj_mgr
        elen = self._env.episode_length_buf
        slowdown = float(getattr(tm, "_slowdown_factor", 1.0) or 1.0)
        dt_frame = max(slowdown, 1.0) * float(self._env.step_dt)
        if hasattr(tm, "_ref_version_key"):
            ref_vk, ref_refs = tm._ref_version_key(elen)
        else:
            ref_vk, ref_refs = (id(elen), elen._version), (elen,)
        parked = self._parked
        vkey = (ref_vk, self._wrist_lookahead, id(parked), parked._version if parked is not None else -1)
        cached = getattr(self, "_ff_deriv_cache", None)
        if cached is not None and cached[0] == vkey:
            return cached[1], cached[2], dt_frame
        if self._wrist_lookahead > 0:
            elen = elen + int(round(self._wrist_lookahead * slowdown))
        f0 = (
            tm.side_abs_frames(_sd_ff_side, elen, clamp=True)
            if hasattr(tm, "side_abs_frames")
            else tm._abs_frames(elen)
        )
        clip_ids = tm.clip_ids
        clen = cache_len_t[clip_ids]
        _n = self._ff_smooth
        if _n > 0:
            f_hi = torch.minimum(f0 + _n, clen - 1)
            f_lo = torch.clamp(f0 - _n, min=0)
            span = (f_hi - f_lo).clamp(min=1).to(cache_all.dtype) * dt_frame
            qd_ref = (cache_all[clip_ids, f_hi] - cache_all[clip_ids, f_lo]) / span.unsqueeze(-1)
            qdd_ref = (cache_all[clip_ids, f_hi] - 2.0 * cache_all[clip_ids, f0] + cache_all[clip_ids, f_lo]) / (
                (_n * dt_frame) ** 2
            )
        else:
            f1 = torch.minimum(f0 + 1, clen - 1)
            qd_ref = (cache_all[clip_ids, f1] - cache_all[clip_ids, f0]) / dt_frame
            qdd_ref = torch.zeros_like(qd_ref)
        qd_ref = qd_ref * self._ff_vel_scale
        qd_ref, qdd_ref = self._park_still(qd_ref, qdd_ref)
        self._ff_deriv_cache = (vkey, qd_ref, qdd_ref, parked, ref_refs)
        return qd_ref, qdd_ref, dt_frame

    def _apply_arm_feedforward_effort(
        self, _cache_src, _sd_ff_side, cache_all, cache_len_t, eff_ff, robot, *, lead_applied: bool = False
    ):
        """Reference velocity (central difference), the feedforward effort and its write."""
        if cache_all is not None and self._ff_vel_ids:
            qd_ref, qdd_ref, dt_frame = self._cached_ref_derivs(cache_all, cache_len_t, _sd_ff_side)
            _m, qd_ref, tau_ff = self._reference_derivatives(eff_ff, robot, qd_ref, qdd_ref, lead_applied=lead_applied)
            if _m in ("torque", "both", "ct"):
                if self._ff_damping is None:
                    _damp_all = _lab.view(robot).get_dof_dampings().to(qd_ref.device)
                    self._ff_damping = _damp_all[:, self._ff_vel_ids]
                    self._ff_vel_pos_in_all = [self._ff_arm_all_ids.index(j) for j in self._ff_vel_ids]
                tau_ff = self._ff_damping * qd_ref
                if eff_ff is not None:
                    eff_ff[:, self._ff_vel_pos_in_all] = eff_ff[:, self._ff_vel_pos_in_all] + tau_ff
            if not self._ff_logged:
                self._ff_logged = True
                _rb = _lab.data(robot).joint_vel_target[0, self._ff_vel_ids].abs().mean().item()
                print(
                    f"[ResidualArmIKAction] ARM_FF ENGAGED side='{_sd_ff_side}' mode={self._ff_mode} "
                    f"cache={_cache_src} shape={tuple(cache_all.shape)} ids={self._ff_ids_src} "
                    f"n_ids={len(self._ff_vel_ids)} dt_frame={dt_frame:.4f}s vel_scale={self._ff_vel_scale} "
                    f"|qd_ref| mean={qd_ref.abs().mean().item():.4f} max={qd_ref.abs().max().item():.4f} rad/s "
                    f"| vel_target READBACK |.|mean={_rb:.4f} rad/s"
                    + (
                        f" | tau_ff |.|mean={tau_ff.abs().mean().item():.3f} Nm "
                        f"(Kd={self._ff_damping.mean().item():.1f})"
                        if tau_ff is not None
                        else ""
                    )
                    + (
                        f" | lead Kd/Kp mean={self._ff_kdkp.mean().item():.4f}s -> |dq| "
                        f"mean={(self._ff_kdkp * qd_ref).abs().mean().item():.4f} rad"
                        if self._ff_kdkp is not None
                        else ""
                    ),
                    flush=True,
                )
        # Write effort scoped to this arm's joints only when multiple FF terms share one articulation (avoids the
        # second arm clobbering the first arm's tau_ff in non-split bimanual); single-term uni writes all arm joints
        # so the idle arm keeps gravity compensation.
        if eff_ff is not None:
            terms = getattr(robot, "_arm_ff_terms", None)
            if terms is None:
                terms = robot._arm_ff_terms = []
            if self not in terms:
                terms.append(self)
            if len(terms) > 1 and self._ff_vel_ids and self._ff_vel_pos_in_all is not None:
                robot.set_joint_effort_target(eff_ff[:, self._ff_vel_pos_in_all], joint_ids=self._ff_vel_ids)
            else:
                robot.set_joint_effort_target(eff_ff, joint_ids=self._ff_arm_all_ids)

    def _reference_derivatives(self, eff_ff, robot, qd_ref, qdd_ref, *, lead_applied: bool = False):
        """Dispatch cached reference derivatives through the feedforward channel + optional idff inertial term."""
        _m = self._feedforward_channel(robot, qd_ref, qdd_ref, lead_applied=lead_applied)
        if _m in ("idff", "ct"):
            # INVERSE-DYNAMICS (computed-torque) FEEDFORWARD: tau_ff = M(q)*qdd_ref + G(q),
            # delivered through the effort channel while the PD gains stay UNCHANGED, so the
            # arm generates the reference motion itself and the PD only corrects error ->
            # tracking improves without raising stiffness (i.e. without the tremble that
            # Kp400/Kp900 showed: jerk 3.9x/6.9x with residual ON).
            # G(q) is already in eff_ff (gravity comp). The mass-matrix API is probed ONCE and
            # reported; if absent this degrades to gravity-only and says so loudly.
            if not self._ff_idff_probed:
                self._ff_idff_probed = True
                _v = _lab.view(robot)
                for _nm in ("get_generalized_mass_matrices", "get_mass_matrices"):
                    if hasattr(_v, _nm):
                        self._ff_massfn = getattr(_v, _nm)
                        break
                print(
                    f"[ResidualArmIKAction] ARM_FF idff probe: mass-matrix API="
                    f"{self._ff_massfn.__name__ if self._ff_massfn else 'NONE (gravity-only)'}"
                    f" | coriolis API={'yes' if hasattr(_v, 'get_coriolis_and_centrifugal_forces') else 'no'}",
                    flush=True,
                )
            if self._ff_massfn is not None and eff_ff is not None:
                try:
                    _M = self._ff_massfn().to(qdd_ref.device)  # (N, nd, nd) or (N, nd*nd)
                    if _M.dim() == 2:
                        _nd = int(round(_M.shape[-1] ** 0.5))
                        _M = _M.view(-1, _nd, _nd)
                    _ids = torch.as_tensor(self._ff_vel_ids, dtype=torch.long, device=_M.device)
                    _Msub = _M[:, _ids][:, :, _ids]  # (N, 7, 7) arm block
                    _tau_in = torch.einsum("nij,nj->ni", _Msub, qdd_ref)
                    if self._ff_vel_pos_in_all is None:
                        self._ff_vel_pos_in_all = [self._ff_arm_all_ids.index(j) for j in self._ff_vel_ids]
                    eff_ff[:, self._ff_vel_pos_in_all] = eff_ff[:, self._ff_vel_pos_in_all] + _tau_in
                except Exception as _e:  # noqa: BLE001 — the PhysX query is optional; a failure turns the feedforward term off
                    if not self._ff_warned:
                        self._ff_warned = True
                        print(
                            f"[ResidualArmIKAction] WARNING idff inertial term FAILED ({_e}) "
                            f"-> gravity-only feedforward",
                            flush=True,
                        )
        tau_ff = None
        return _m, qd_ref, tau_ff

    def _feedforward_channel(self, robot, qd_ref, qdd_ref, *, lead_applied: bool = False):
        """Dispatch reference derivatives to velocity or position-lead channel (skips duplicate write when fused)."""
        _m = self._ff_mode
        if _m in ("vel", "both"):
            robot.set_joint_velocity_target(qd_ref, joint_ids=self._ff_vel_ids)
        if _m in ("lead", "lead2") and not lead_applied:
            q_now = _lab.data(robot).joint_pos_target[:, self._ff_vel_ids]
            _dq = self._compute_lead_dq(robot, qd_ref, qdd_ref)
            robot.set_joint_position_target(q_now + _dq, joint_ids=self._ff_vel_ids)
        return _m

    def _resolve_ff_joint_ids(self, robot):
        """Resolve (once) the arm joint ids the feedforward drives and the velocity-feedforward subset."""
        if self._ff_arm_all_ids is None:
            # GATED split-articulation eval: each residual action term's asset holds only
            # ONE arm (right term -> `robot` right view; left term -> `robot_left`), so a
            # two-sided regex would fail the strict find_joints match. Query only the
            # arm joints present in THIS term's articulation. Unset -> both regexes match
            # the shared articulation (byte-identical to the original two-sided query).
            # The arm joint regexes come from the active ArmSpec (an arm literal once killed find_joints on rby1).
            # sides=("left","right") keeps the two-side list byte-identical.
            from dexengine.core.arms import ARM_REGISTRY as _ARM_REG_FF
            from dexengine.rl.tasks.mdp.naming import _active_arm_name as _arm_name_ff
            from dexengine.rl.tasks.scene import split_artic as _split_artic_ff

            _spec_ff = _ARM_REG_FF[_arm_name_ff()]
            if _split_artic_ff.enabled():
                _side = getattr(self, "_side_rb", "right")
                _ff_regex = [_spec_ff.joint_expr(_side)]
            else:
                _ff_regex = [_spec_ff.joint_expr(s) for s in _spec_ff.sides]
            all_ids, _ = robot.find_joints(_ff_regex)
            self._ff_arm_all_ids = all_ids
            # Velocity-FF joint ids, ordered to match the IK-cache columns. mdp/events writes BOTH
            # the canonical side-suffixed name and the legacy `_arm_ik_joint_ids_right` (which has
            # always held the ACTIVE side's ids, whichever side that is — the source of the naming
            # confusion this fix removes). Prefer canonical, accept legacy, and report which.
            _sd_ids = getattr(self, "_side_rb", "right")
            self._ff_vel_ids = getattr(self._env, f"_arm_ik_joint_ids_{_sd_ids}", None)
            self._ff_ids_src = f"_arm_ik_joint_ids_{_sd_ids}"
            if not self._ff_vel_ids and not _split_artic_ff.enabled():
                self._ff_vel_ids = getattr(self._env, "_arm_ik_joint_ids_right", None)
                self._ff_ids_src = "_arm_ik_joint_ids_right (legacy active-side)"
