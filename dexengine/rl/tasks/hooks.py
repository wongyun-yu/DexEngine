"""Extension points for experiment variants (stdlib only).

The release code never imports ``experiments``. A variant with a different structure lives in a plugin module that
registers its objects here when it is imported. The launcher names the plugins: ``load_plugins()`` imports every module
listed in the switch ``plugins`` (``DEXENGINE_PLUGINS``, comma-separated dotted module names; ``--set plugins=…`` on the
launcher, carried in the switches file). It must be set before the env cfgs are resolved
(``dexengine.rl.tasks.registry`` loads the plugins when it registers the gym ids).

The floating hand is not a plugin: it is a built-in embodiment (``DEXENGINE_ARM=floating``). ``floating_hand()`` and
``floating_hand_action()`` register the built-in body (``BUILTIN_BODY``) and its action term (``BUILTIN_ACTION``) on
first use when the active arm is the floating hand. The old plugin module named by recorded launch envs
(``experiments.ablations.floating_hand.plugin``) is a thin alias that registers the same objects (registering the same
object twice is legal).

Hook names
  ``floating_hand``  the floating-hand body module (``dexengine.rl.tasks.floating_hand.body``). It provides
                     ``active()``, ``is_floating(arm)``, ``data_world_arm(arm)``, ``nan_reset()``,
                     ``require_no_arm_gains(...)``, ``require_supported(hand)``, ``joint_drive()``, ``root_body(hand,
                     side)``, ``source_urdf(hand)``, the ``vj_*`` virtual-joint helpers, ``WRIST_GAINS``, ``MARK``,
                     ``DATA_WORLD_ARM``, ``BODY_ARM`` and ``reset_floating_hands_to_trajectory``.
  ``floating_hand.action``  the inner action class that replaces the arm-IK + finger action on the floating body.
  ``objtrace``       the object-pose trace recorder of a judge run (``DEXENGINE_E123_OBJTRACE``): ``ENV_VAR``,
                     ``launch_problems(...)`` and ``recorder_class(cls, path)``; read by ``dexengine.rl.train.startup``.
"""

from __future__ import annotations

import importlib
from typing import Any

from dexengine.rl.tasks import env_flags

PLUGINS_ENV = "DEXENGINE_PLUGINS"
FLOATING_HAND = "floating_hand"
FLOATING_HAND_ACTION = "floating_hand.action"
OBJTRACE = "objtrace"
#: the built-in floating-hand body (Isaac-free) and its action term (Isaac Lab), registered on first use
BUILTIN_BODY = "dexengine.rl.tasks.floating_hand.body"
BUILTIN_ACTION = "dexengine.rl.tasks.floating_hand.action"
#: printed once when the built-in body is registered (a floating run's log carries it)
BUILTIN_MARK = "[HOOKS] floating hand: built-in body"

_REGISTRY: dict[str, Any] = {}
_LOADED: list[str] = []


def register(name: str, obj: Any) -> None:
    """Register ``obj`` under ``name``. Registering a different object under a taken name is an error."""
    prev = _REGISTRY.get(name)
    if prev is not None and prev is not obj:
        raise RuntimeError(f"[HOOKS] {name!r} is already registered by {prev!r}")
    _REGISTRY[name] = obj


def get(name: str, default: Any = None) -> Any:
    """The object registered under ``name`` (``default`` when nothing is registered)."""
    return _REGISTRY.get(name, default)


def load_plugins(modules: str | None = None) -> list[str]:
    """Import the plugin modules (default: ``DEXENGINE_PLUGINS``); each one registers its hooks on import."""
    raw = env_flags.get(PLUGINS_ENV) if modules is None else modules
    for mod in (m.strip() for m in raw.split(",")):
        if mod and mod not in _LOADED:
            importlib.import_module(mod)
            _LOADED.append(mod)
            print(f"[HOOKS] plugin loaded: {mod}", flush=True)
    return list(_LOADED)


def _active_arm() -> str:
    return env_flags.get("DEXENGINE_ARM").strip()


def _floating_arm_active() -> bool:
    from dexengine.core.floating import is_floating  # stdlib-only identity

    return is_floating(_active_arm())


def floating_hand():
    """The floating-hand body module, or None on an arm body.

    With the floating arm active (``DEXENGINE_ARM``) the built-in body is registered on first use (no plugin needed);
    a body a plugin registered (an old launch env) is returned as it is.
    """
    fh = _REGISTRY.get(FLOATING_HAND)
    if fh is None and _floating_arm_active():
        fh = importlib.import_module(BUILTIN_BODY)
        register(FLOATING_HAND, fh)
        print(f"{BUILTIN_MARK} {BUILTIN_BODY}", flush=True)
    return fh


def floating_hand_action():
    """The inner action class of the floating hand (built-in ``BUILTIN_ACTION`` registered on first use; imports Isaac
    Lab). Asking for it on an arm body is an error."""
    act = _REGISTRY.get(FLOATING_HAND_ACTION)
    if act is None:
        if not floating_active():
            raise RuntimeError(
                f"[HOOKS] {FLOATING_HAND_ACTION!r} asked for on DEXENGINE_ARM={_active_arm()!r} — "
                "the floating-hand action belongs to the floating arm only"
            )
        act = importlib.import_module(BUILTIN_ACTION).FloatingWristFingersAction
        register(FLOATING_HAND_ACTION, act)
    return act


def floating_active() -> bool:
    """True when the run uses the floating-hand body (the body's ``active()``); False on an arm body."""
    fh = floating_hand()
    return bool(fh is not None and fh.active())


#: Start of the line printed when the reward-NaN reset is armed (cfg/arm_ik); a run log that carries it shows the
#: switch took effect.
NAN_RESET_ON = "[FH_NAN_RESET] on —"


def floating_nan_reset() -> bool:
    """The floating-hand reward-NaN reset switch (``DEXENGINE_FH_NAN_RESET``); it has no consumer on an arm body."""
    fh = floating_hand()
    if fh is not None:
        return bool(fh.nan_reset())
    raw = env_flags.get("DEXENGINE_FH_NAN_RESET")
    if raw not in ("", "0"):
        raise RuntimeError(f"[FLOATING_HAND] DEXENGINE_FH_NAN_RESET={raw!r} applies to the floating-hand body only")
    return False


def floating_palm_point(asset, side: str):
    """Palm-point offset of the floating hand (palm body frame, m), or None (``DEXENGINE_FH_PALM_POINT``).

    The floating-hand body owns the env read and its check (``palm_point_mode``); the offset math is
    ``mdp.naming.fh_palm_point_offset``. On an arm body the switch has no consumer, so a set value fails.
    """
    fh = floating_hand()
    if fh is not None:
        from dexengine.rl.tasks.mdp.naming import fh_palm_point_offset  # (Isaac-free module, lazy)

        return fh_palm_point_offset(asset, side)
    raw = env_flags.get("DEXENGINE_FH_PALM_POINT").strip()
    if raw:
        raise RuntimeError(f"[FLOATING_HAND] DEXENGINE_FH_PALM_POINT={raw!r} applies to the floating-hand body only")
    return None
