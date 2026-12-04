"""Physics and randomization edits of ``train_cfg_overrides``: per-reset DR, object velocity kicks, arm disturbance."""

# Per-episode physics DR
# DR ranges (training ranges of the randomization events).
PHYSICS_DR_RANGES = {
    "train": {
        "mass_scale_range": (0.7, 1.3),
        "static_friction_scale_range": (0.5, 1.5),
        "dynamic_friction_scale_range": (0.5, 1.5),
        "restitution_scale_range": (0.5, 1.5),
        "com_offset_range_m": (-0.02, 0.02),
    },
    # Narrow DR: the full train range without a curriculum collapsed training; this milder range applies
    # from iter 0.
    "train_narrow": {
        "mass_scale_range": (0.85, 1.15),  # ±15%
        "static_friction_scale_range": (0.75, 1.25),  # ±25%
        "dynamic_friction_scale_range": (0.75, 1.25),  # ±25%
        "restitution_scale_range": (0.8, 1.2),  # ±20%
        "com_offset_range_m": (-0.01, 0.01),  # ±1cm
    },
    "near_ood": {
        "mass_scale_range": (1.4, 1.6),
        "static_friction_scale_range": (0.3, 0.45),
        "dynamic_friction_scale_range": (0.3, 0.45),
        "restitution_scale_range": (1.6, 1.8),
        "com_offset_range_m": (-0.03, 0.03),
    },
    "far_ood": {
        "mass_scale_range": (1.8, 2.2),
        "static_friction_scale_range": (0.2, 0.3),
        "dynamic_friction_scale_range": (0.2, 0.3),
        "restitution_scale_range": (1.9, 2.0),
        "com_offset_range_m": (-0.05, 0.05),
    },
}


def apply_physics_overrides(*, args_cli, cfg):
    """Per-reset physics DR, object velocity kicks, arm disturbance wrenches and the additional
    contact component."""

    physics_dr_mode = args_cli.enable_physics_dr
    _b1a_ev_names = ("physics_dr_mass", "physics_dr_friction", "physics_dr_restitution", "physics_dr_com")
    _pv, _pw = _sync_left_object_dr(args_cli, cfg, _b1a_ev_names, physics_dr_mode)
    if (_pv > 0.0 or _pw > 0.0) and hasattr(cfg, "events"):
        import isaaclab.envs.mdp as _il_mdp
        from isaaclab.managers import EventTermCfg as _EventTerm
        from isaaclab.managers import SceneEntityCfg as _SEC

        cfg.events.perturb_object = _EventTerm(
            func=_il_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(1.0, 2.0),
            params={
                "asset_cfg": _SEC("object"),
                "velocity_range": {
                    "x": (-_pv, _pv),
                    "y": (-_pv, _pv),
                    "z": (-_pv, _pv),
                    "roll": (-_pw, _pw),
                    "pitch": (-_pw, _pw),
                    "yaw": (-_pw, _pw),
                },
            },
        )
        print(
            f"[train_cfg_overrides] OBJECT PERTURB enabled: |v|<={_pv} m/s "
            f"|w|<={_pw} rad/s, interval 1-2 s (basin-widening robustify)"
        )

    # Contact additional components — grasp_stability only.
    enable_additional = bool(args_cli.enable_additional_components)
    if enable_additional and hasattr(cfg, "rewards"):
        gs_rw = getattr(cfg.rewards, "grasp_stability", None)
        if gs_rw is not None:
            gs_rw.weight = 0.2
            print("[train_cfg_overrides] ADDITIONAL COMPONENTS: grasp_stability weight=0.2")
        else:
            print("[train_cfg_overrides] WARNING: grasp_stability reward not found in RewardsCfg")
    else:
        print("[train_cfg_overrides] ADDITIONAL COMPONENTS disabled (--enable_additional_components=0)")

    _apply_extra_dr_overrides(args_cli, cfg)


def _parse_range(raw: str | None) -> tuple[float, float] | None:
    if not raw:
        return None
    parts = [p.strip() for p in str(raw).split(",")]
    if len(parts) != 2:
        raise ValueError(f"expected 'lo,hi' range, got {raw!r}")
    lo, hi = float(parts[0]), float(parts[1])
    if lo > hi:
        raise ValueError(f"range lo > hi: {raw!r}")
    return (lo, hi)


def _apply_extra_dr_overrides(args_cli, cfg) -> None:
    """Wire friction band/DR, hand friction DR, wrench DR, spawn jitter, finger PD DR, and obs noise."""
    if hasattr(cfg, "events"):
        f_range = _parse_range(getattr(args_cli, "friction_dr_range", None))
        band_mode = str(getattr(args_cli, "friction_band_mode", "scale") or "scale")
        for ev_name in ("physics_dr_friction", "physics_dr_friction_left"):
            ev = getattr(cfg.events, ev_name, None)
            if ev is None or not hasattr(ev, "params"):
                continue
            if f_range is not None:
                ev.params["static_friction_scale_range"] = f_range
                ev.params["dynamic_friction_scale_range"] = f_range
            ev.params["band_mode"] = band_mode
        if f_range is not None or band_mode != "scale":
            print(f"[train_cfg_overrides] FRICTION_DR: range={f_range} band_mode={band_mode}")

        hf_dr = _parse_range(getattr(args_cli, "hand_friction_dr_range", None))
        if hf_dr is not None:
            from isaaclab.managers import EventTermCfg as _EventTerm  # noqa: PLC0415

            from dexengine.rl.tasks.mdp.events.friction_schedule import (  # noqa: PLC0415
                randomize_hand_friction_at_reset,
            )

            cfg.events.physics_dr_hand_friction = _EventTerm(
                func=randomize_hand_friction_at_reset, mode="reset", params={"scale_range": hf_dr}
            )
            print(f"[train_cfg_overrides] HAND_FRICTION_DR: scale_range={hf_dr}")

        fn = float(getattr(args_cli, "obj_disturb_force_n", 0.0) or 0.0)
        tn = float(getattr(args_cli, "obj_disturb_torque_nm", 0.0) or 0.0)
        if fn > 0.0 or tn > 0.0:
            prob = float(getattr(args_cli, "obj_disturb_prob", 0.35) or 0.35)
            for ev_name in ("gravity_ramp", "gravity_ramp_left"):
                ev = getattr(cfg.events, ev_name, None)
                if ev is not None and hasattr(ev, "params"):
                    ev.params["disturb_force_n"] = fn
                    ev.params["disturb_torque_nm"] = tn
                    ev.params["disturb_prob"] = prob
                    ev.params["disturb_warmup_steps"] = int(ev.params.get("ramp_steps", 0))
            print(f"[train_cfg_overrides] OBJ_DISTURB_WRENCH: force={fn}N torque={tn}Nm prob={prob}")

        jm = float(getattr(args_cli, "obj_spawn_jitter_m", 0.0) or 0.0)
        jd = float(getattr(args_cli, "obj_spawn_jitter_deg", 0.0) or 0.0)
        if jm > 0.0 or jd > 0.0:
            for ev_name in ("reset_object", "reset_object_left"):
                ev = getattr(cfg.events, ev_name, None)
                if ev is not None and hasattr(ev, "params"):
                    ev.params["spawn_jitter_m"] = jm
                    ev.params["spawn_jitter_deg"] = jd
            print(f"[train_cfg_overrides] OBJ_SPAWN_JITTER: xy=+-{jm}m yaw=+-{jd}deg")

        fp_dr = float(getattr(args_cli, "finger_plant_dr_scale", 0.0) or 0.0)
        if fp_dr > 0.0:
            from isaaclab.managers import EventTermCfg as _EventTerm  # noqa: PLC0415

            from dexengine.rl.tasks.mdp.events.disturbance import randomize_finger_plant_at_reset  # noqa: PLC0415

            lo, hi = max(0.2, 1.0 - fp_dr), 1.0 + fp_dr
            cfg.events.physics_dr_finger_plant = _EventTerm(
                func=randomize_finger_plant_at_reset,
                mode="reset",
                params={"stiffness_scale_range": (lo, hi), "damping_scale_range": (lo, hi)},
            )
            print(f"[train_cfg_overrides] FINGER_PLANT_DR: Kp/Kd scale=({lo:.2f}, {hi:.2f})")

    _apply_obs_noise_override(args_cli, cfg)


def _apply_obs_noise_override(args_cli, cfg) -> None:
    """Enable calibrated GPU Gaussian noise on policy observation terms when --obs_noise_scale > 0."""
    obs_ns = float(getattr(args_cli, "obs_noise_scale", 0.0) or 0.0)
    if obs_ns > 0.0 and hasattr(cfg, "observations") and getattr(cfg.observations, "policy", None) is not None:
        from isaaclab.utils.noise import AdditiveGaussianNoiseCfg as _Gauss  # noqa: PLC0415

        pol = cfg.observations.policy
        pol.enable_corruption = True
        for name, std in (
            ("right_hand", 0.01 * obs_ns),
            ("left_hand", 0.01 * obs_ns),
            ("object_state", 0.005 * obs_ns),
            ("object_state_left", 0.005 * obs_ns),
        ):
            term = getattr(pol, name, None)
            if term is not None:
                term.noise = _Gauss(mean=0.0, std=std)
        print(
            f"[train_cfg_overrides] OBS_NOISE enabled: scale={obs_ns} "
            f"(hand={0.01 * obs_ns:.4f}, obj={0.005 * obs_ns:.4f})"
        )


def _sync_left_object_dr(args_cli, cfg, _b1a_ev_names, physics_dr_mode):
    """Bimanual: also inject/strip the LEFT object's per-reset DR events so both objects share the same DR mode. Gated
    by --bimanual.
    """
    if getattr(args_cli, "bimanual", 0):
        _b1a_ev_names = _b1a_ev_names + (
            "physics_dr_mass_left",
            "physics_dr_friction_left",
            "physics_dr_restitution_left",
            "physics_dr_com_left",
        )
    if physics_dr_mode != "none" and hasattr(cfg, "events"):
        dr_ranges = PHYSICS_DR_RANGES[physics_dr_mode]
        _dr_inject = [
            ("physics_dr_mass", "mass_scale_range"),
            ("physics_dr_friction", None),  # friction has two separate params
            ("physics_dr_restitution", "restitution_scale_range"),
            ("physics_dr_com", "com_offset_range_m"),
        ]
        if getattr(args_cli, "bimanual", 0):
            _dr_inject += [
                ("physics_dr_mass_left", "mass_scale_range"),
                ("physics_dr_friction_left", None),
                ("physics_dr_restitution_left", "restitution_scale_range"),
                ("physics_dr_com_left", "com_offset_range_m"),
            ]
        # Inject ranges into the per-reset DR events (already active by default).
        for ev_name, param_key in _dr_inject:
            ev = getattr(cfg.events, ev_name, None)
            if ev is None:
                print(f"[train_cfg_overrides] WARNING: event {ev_name} not found in EventCfg")
                continue
            if ev_name in ("physics_dr_friction", "physics_dr_friction_left"):
                ev.params["static_friction_scale_range"] = dr_ranges["static_friction_scale_range"]
                ev.params["dynamic_friction_scale_range"] = dr_ranges["dynamic_friction_scale_range"]
            elif param_key is not None:
                ev.params[param_key] = dr_ranges[param_key]
        print(
            f"[train_cfg_overrides] PHYSICS DR enabled (mode='{physics_dr_mode}'): "
            f"mass={dr_ranges['mass_scale_range']} "
            f"friction_s={dr_ranges['static_friction_scale_range']} "
            f"friction_d={dr_ranges['dynamic_friction_scale_range']} "
            f"restitution={dr_ranges['restitution_scale_range']} "
            f"com_m={dr_ranges['com_offset_range_m']}"
        )
        # Removing friction_decay collapses PPO training (measured), so the friction_decay curriculum
        # (3x→1x nominal over the ramp window = --gravity_ramp_fraction × total
        # timesteps, default 10%) is load-bearing. We now PRESERVE
        # friction_decay alongside per-reset physics_dr_friction. The per-reset
        # event scales the current (decayed) friction value, so both
        # mechanisms contribute.
        print(
            "[train_cfg_overrides] PHYSICS DR: friction_decay PRESERVED (curriculum coexists with per-reset DR scaling)"
        )
    else:
        # Remove all 4 DR events for the regression baseline (P0.1)
        removed = []
        if hasattr(cfg, "events"):
            for ev_name in _b1a_ev_names:
                if getattr(cfg.events, ev_name, None) is not None:
                    setattr(cfg.events, ev_name, None)
                    removed.append(ev_name)
        print(f"[train_cfg_overrides] PHYSICS DR disabled (--enable_physics_dr=none); removed events: {removed}")

    # Basin-widening object perturbation: additive
    # random velocity kicks on the RIGHT object during training rollouts.
    # Native isaaclab mdp.push_by_setting_velocity (vel_w += uniform sample),
    # interval mode 1-2 s per env. TRAIN-ONLY: _eval_cfg_overrides never adds
    # this, so standalone evals stay nominal.
    _pv = float(getattr(args_cli, "perturb_obj_vel", 0.0) or 0.0)
    _pw = float(getattr(args_cli, "perturb_obj_angvel", 0.0) or 0.0)
    return _pv, _pw
