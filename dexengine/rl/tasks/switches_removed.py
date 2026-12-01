"""Removed switches of the RL task package — one owner list (a removed switch dies, it is never ignored; stdlib only).

A removed switch is an on/off switch whose off value is the behaviour that stays. `dexengine.rl.tasks.switches` makes
it die wherever it is given: its field in `--set`, `--to-set` or a record's given list, its environment name with a
value other than '' / '0' in a launch environment (`dexengine.rl.launch.process.resolve_call`) or a trainer
environment (`switches.require_file`), its field held on in a record. A record that holds it off and does not give it
(every switches file written while it existed) loads without it and prints `[RL_SWITCHES] … dropped <field>=False`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

#: {field: (environment name, why it went)}
REMOVED: dict[str, tuple[str, str]] = {
    "physx_lite": (
        "DEXENGINE_PHYSX_LITE",
        "small PhysX GPU buffers of the drawing dumps — drawing uses the training PhysX values (physics is the same "
        "in training, judging, replay and every render)",
    ),
}
#: environment name -> field
ENV: dict[str, str] = {env: f for f, (env, _why) in REMOVED.items()}
_OFF = ("", "0", "false")


def error(fields: Iterable[str]) -> str:
    """'' when no field of `fields` is a removed switch, else the error text (each field, its name, why it went)."""
    got = sorted(set(fields) & set(REMOVED))
    return "removed switch " + " · ".join(f"{f} ({REMOVED[f][0]}): {REMOVED[f][1]}" for f in got) if got else ""


def env_error(environ: Mapping[str, str]) -> str:
    """'' when `environ` sets no removed switch's environment name to a value other than '' / '0' (off), else the
    error text."""
    return error(ENV[k] for k, v in environ.items() if k in ENV and str(v).strip().lower() not in _OFF)


def die_on_env(environ: Mapping[str, str], exc: type[BaseException], mark: str) -> None:
    """Raise `exc("<mark> <error text>")` when `environ` sets a removed switch's environment name on (env_error)."""
    if err := env_error(environ):
        raise exc(f"{mark} {err}")


def drop(vals: dict, given: list, where: str, exc: type[BaseException]) -> dict:
    """A record's values without its removed switches. One held off and not given is dropped with a marker line
    (`where` = the reader's mark and file); one given, or held at anything but False, raises `exc`."""
    bad = [f for f in REMOVED if f in given or (f in vals and vals[f] is not False)]
    if bad:
        held = ", ".join(f"{f}={vals.get(f)!r}{' given' if f in given else ''}" for f in bad)
        raise exc(f"{where}: {held} — {error(bad)}")
    for f in sorted(set(REMOVED) & set(vals)):
        print(f"{where}: dropped {f}=False (removed switch; off is the behaviour that stays)", flush=True)
    return {k: v for k, v in vals.items() if k not in REMOVED}
