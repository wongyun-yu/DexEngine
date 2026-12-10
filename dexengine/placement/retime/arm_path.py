"""Retiming against the robot's own command path (opt-in, ``retime --arm-path plant:<tol>``).

The velocity retiming (`stretch`) keeps every joint under its speed limit. The identified RB-Y1 arm (switch
``arm_plant = real_impedance``, docs/sysid.md) adds what a speed limit does not cover: the robot plans its reference to
each 30 Hz target so as to arrive ``arrival_time_s`` later under an acceleration limit, behind a bridge that hands a
command over every ``hold_period_s``. A reference faster than that path can follow is not executed as recorded: the
planned reference leaves it, and no policy lead fixes the shape (a constant lag it can fix).

Measure (one definition, here): run the plant's own ``CommandPath`` (`dexengine.rl.tasks.mdp.actions.arm_command_path`,
values from ``configs/rl/arm_plant_<arm>.yaml``) on the arm reference as the policy would command it (the tree frames
interpolated to the plant's physics step), and take, per tree frame, the largest joint deviation of the planned
reference from the reference delayed by the one constant lag that fits the clip best (a lead fixes that lag). The
first 0.2 s (the path starting at rest) is left out.

Rule: while the 99th percentile of that deviation over the clip's frames (after the leading window) is above ``tol``
(rad), the intervals that caused it grow a raw path factor by GROW; the path factor k is that raw factor smoothed
upward once, and the stretch is the incoming one times k, at most MAX_ROUNDS rounds; the caller's total-stretch cap
still applies. A frame above ``tol`` at time t is caused by the reference one lag earlier (the planned reference
answers a command that old), so the interval at t minus that arm's fitted lag grows. Only k is smoothed, and from the
raw factor each round: a spike of the incoming stretch (velocity or finger floor) is never widened, a grown interval
does not spread further with every round, and k >= 1 keeps the velocity guarantee. Both arms share the time axis, so
the worse arm decides. Off (the default) nothing here runs and the retiming is unchanged.
(Measured on 300 trees at tol 0.06: growing the frame's own interval and re-smoothing k every round gave 1.31 times the
velocity-retimed length with 1 clip over the cap; this rule gives 1.19 with none. docs/sysid.md.)
"""

from __future__ import annotations

import numpy as np

MARK = "[RETIME_ARM_PATH]"
GROW = 1.2  # factor on the intervals over tol, per round
MAX_ROUNDS = 12
QUANTILE = 99.0  # the deviation percentile the tolerance bounds
SKIP_S = 0.2  # leading window left out (the path starts at rest)
LAGS_S = np.arange(0.03, 0.16, 0.01)  # constant lags tried (a lead fixes these)
SMOOTH_HALF = 3  # intervals: running max then Gaussian on the path factor, so its time map has no sharp kinks


def parse(text: str) -> float | None:
    """``off`` -> None; ``plant:<tol rad>`` -> tol. Anything else dies (no default tolerance)."""
    t = (text or "").strip()
    if t == "off":
        return None
    mode, sep, val = t.partition(":")
    if mode != "plant" or not sep:
        raise ValueError(f"{MARK} --arm-path {text!r}: off | plant:<tolerance in rad>")
    tol = float(val)
    if not (np.isfinite(tol) and tol > 0.0):
        raise ValueError(f"{MARK} --arm-path {text!r}: the tolerance must be a positive, finite number")
    return tol


def _paths(arm: str, hand: str):
    """The plant's physics step and a fresh command path factory per side, from the plant's file. The path is the
    plant's own class on NumPy arrays (`arm_command_path`): this process never loads torch. The hand must be the one
    the plant was identified with (the file's ``identified_with_hand``, the same statement the RL switch checks in
    `arm_plant.check_hand`): the path and the tolerances were measured with that hand mounted, another hand dies."""
    from dexengine.rl.tasks.mdp.actions import arm_command_path as ACP  # noqa: PLC0415 — only with the option on

    cfg = ACP.load_config(ACP.config_path(arm))
    if not ACP.hand_matches(cfg, hand):
        pub_path = ACP.config_path(arm, profile="public")
        pub_cfg = ACP.load_config(pub_path) if pub_path.is_file() else None
        if pub_cfg is not None and ACP.hand_matches(pub_cfg, hand):
            cfg = pub_cfg
        else:
            raise ValueError(
                f"{MARK} hand {hand!r}: the arm plant of {arm} was identified with {cfg['identified_with_hand']!r} "
                "mounted; --arm-path plant:<tol> refuses another hand"
            )
    physics_dt, ops = float(cfg["physics_dt"]), ACP.numpy_ops()

    def make(side):
        return ACP.CommandPath(1, ops, physics_dt, cfg["sides"][side]["delay_s"], cfg["command_path"])

    return physics_dt, make


def deviation(q: np.ndarray, make_path, frame_dt: float, physics_dt: float) -> tuple[np.ndarray, float]:
    """Per tree frame (T,): largest joint deviation of the planned reference from the reference delayed by the best
    constant lag; and that lag (s). The leading window (SKIP_S) holds zeros: it takes no part in the lag fit, and the
    caller leaves it out of the percentile."""
    T = len(q)
    step = frame_dt / physics_dt
    if abs(step - round(step)) > 1e-6:
        raise ValueError(
            f"{MARK} frame interval {frame_dt} s is not a multiple of the plant's physics step {physics_dt} s"
        )
    step = int(round(step))
    n = int(round((T - 1) * frame_dt / physics_dt)) + 1
    t = np.arange(n) * physics_dt
    c = np.stack([np.interp(t, np.arange(T) * frame_dt, q[:, j]) for j in range(q.shape[1])], 1)
    path = make_path()
    path.reset(slice(None), c[:1])
    qd = np.empty_like(c)
    for k in range(n):
        qd[k] = path.step(c[k : k + 1])[0][0]
    skip = int(round(SKIP_S / physics_dt))
    best = None
    for lag in LAGS_S:
        ref = np.stack([np.interp(t - lag, t, c[:, j]) for j in range(c.shape[1])], 1)
        e = np.abs(qd - ref).max(1)
        e[:skip] = 0.0
        rms = float(np.sqrt(np.mean(e**2)))
        if best is None or rms < best[0]:
            best = (rms, float(lag), e)
    return best[2][::step][:T], best[1]


def _smooth_up(s: np.ndarray) -> np.ndarray:
    w = SMOOTH_HALF
    pad = np.pad(s, w, mode="edge")
    m = np.max(np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1), axis=1)
    k = np.exp(-0.5 * (np.arange(-w, w + 1) / (w / 2)) ** 2)
    k /= k.sum()
    return np.maximum(np.convolve(np.pad(m, w, mode="edge"), k, mode="valid"), s)


def stretch(
    Q: dict, s: np.ndarray, frame_dt: float, arm: str, hand: str, tol: float, max_stretch: float
) -> tuple[np.ndarray, dict]:
    """Lengthen the per-interval stretch ``s`` (T-1,) until the command path follows both arms' references ``Q``
    ({side: (T, 7)}) within ``tol`` at the QUANTILE (module doc). Returns (s, report); report['ok'] False = not within
    tol after MAX_ROUNDS or past ``max_stretch``."""
    physics_dt, make = _paths(arm, hand)
    s0 = np.asarray(s, dtype=np.float64).copy()
    k_raw = np.ones_like(s0)  # grown per round; the path factor is its upward smoothing (module doc)
    s = s0.copy()
    T = len(next(iter(Q.values())))
    skip = int(np.ceil(SKIP_S / frame_dt - 1e-9))
    if T - skip < 2 or not all(np.isfinite(q).all() for q in Q.values()):
        raise ValueError(f"{MARK} the arm reference has {T} frames ({skip} skipped) or non-finite values")
    before = None
    rep = {"tol": tol, "quantile": QUANTILE, "rounds": 0, "ok": False}
    for rnd in range(MAX_ROUNDS + 1):
        tau = np.concatenate([[0.0], np.cumsum(s * frame_dt)])
        t_new = np.arange(int(np.floor(tau[-1] / frame_dt + 1e-9)) + 1) * frame_dt
        e = np.zeros(len(t_new))
        lags, cause = {}, []
        for side, q in Q.items():
            qn = np.stack([np.interp(t_new, tau, q[:, j]) for j in range(q.shape[1])], 1)
            ee, lags[side] = deviation(qn, lambda sd=side: make(sd), frame_dt, physics_dt)
            e[: len(ee)] = np.maximum(e[: len(ee)], ee)
            cause.append(np.maximum(t_new[: len(ee)][ee > tol] - lags[side], 0.0))  # the reference one lag earlier
        q99 = float(np.percentile(e[skip:], QUANTILE))
        before = q99 if before is None else before
        rep.update(
            rounds=rnd, dev_before=before, dev_after=q99, dev_max=float(e.max()), lag_s=lags, stretch=float(s.mean())
        )
        if q99 <= tol:
            rep["ok"] = float(s.mean()) <= max_stretch
            break
        if rnd == MAX_ROUNDS or s.mean() > max_stretch:
            break
        src = np.clip(np.searchsorted(tau, np.concatenate(cause), side="right") - 1, 0, T - 2)
        k_raw[np.unique(src)] *= GROW
        s = s0 * _smooth_up(k_raw)
    return s, rep


def check_option(spec: str, arm: str, hand: str) -> float | None:
    """Validate ``--arm-path`` syntax and hand compatibility through the single owner (``parse`` + ``_paths``).

    Returns None when ``spec == 'off'`` (nothing checked); raises ValueError when ``plant:<tol>`` is malformed or
    targets a hand other than the arm plant's ``identified_with_hand``."""
    tol = parse(spec)
    if tol is not None:
        _paths(arm, hand)
    return tol


def main(argv: list[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(description="Validate --retime-arm-path against the arm plant config.")
    ap.add_argument("--check", required=True, help="off | plant:<tol rad>")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--hand", required=True)
    a = ap.parse_args(argv)
    try:
        check_option(a.check, a.arm, a.hand)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
