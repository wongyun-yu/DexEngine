"""The robot body a record session spawns, read from the canonical dump (stdlib only; before AppLauncher).

A record session never chooses a robot asset: it replays the canonical DUMP_ONLY dump, whose DEXENGINE_* env (the
cell's judge env) names the arm, and the RL launch builds that body (the arm combo, or for ``DEXENGINE_ARM=floating``
the per-side free-root hand pair through the floating-hand hooks). There is no throwaway robot and no second asset
path here. This module only reads the dump's statement and checks it before Kit boots:
  arm       DEXENGINE_ARM of the dump env — missing dies (the recorded robot is never assumed).
  floating  core.floating.is_floating(arm). Whether the floating-hand body is available is decided by its owner
            (dexengine.rl.tasks.hooks.floating_hand, inside the RL process); the marker names the plugins the dump
            carries (possibly none once the body lives in dexengine).
Marker (floating only; the arm path prints nothing new): ``[COLLECT_SESSION] body: floating hand …``.
"""

from __future__ import annotations

from dexengine.core import floating as FL
from dexengine.core.arms import ARM_ENV

MARK = "[COLLECT_SESSION]"
#: env keys that fix the body a dump spawns; persist_kit.app_key must never treat them as per-clip (a Kit session
#: holds one body)
BODY_ENV = (ARM_ENV, FL.WRIST_DRIVE_ENV)
PLUGINS_ENV = "DEXENGINE_PLUGINS"


def dump_body(env: dict) -> dict:
    """{arm, floating, wrist, plugins} of a dump env (``ENV::`` lines; switches file expanded). Dies when the arm is
    not stated or when an arm dump sets the floating wrist drive."""
    from dexengine.rl.tasks import switches as SW  # noqa: PLC0415 — stdlib only

    view = SW.dump_env_view(env)
    arm = view.get(ARM_ENV, "").strip()
    if not arm:
        raise SystemExit(f"{MARK} the dump env has no {ARM_ENV}: the session body is never assumed")
    fl = FL.is_floating(arm)
    plugins = [m.strip() for m in view.get(PLUGINS_ENV, "").split(",") if m.strip()]
    wrist = view.get(FL.WRIST_DRIVE_ENV, "")
    if not fl and wrist:
        raise SystemExit(
            f"{MARK} {FL.WRIST_DRIVE_ENV}={wrist!r} on the arm {arm!r}: it applies to the floating hand only"
        )
    return {"arm": arm, "floating": fl, "wrist": wrist or ("wrench" if fl else ""), "plugins": plugins}


def body_line(body: dict) -> str | None:
    """The marker line of a floating body (None for an arm: its log does not change)."""
    if not body["floating"]:
        return None
    return (
        f"{MARK} body: floating hand ({ARM_ENV}={body['arm']} · wrist drive {body['wrist']} · plugins "
        f"{','.join(body['plugins']) or 'none'}) — spawned by the RL launch, no arm combo"
    )


def announce(env: dict) -> dict:
    """dump_body + its marker line (floating only)."""
    b = dump_body(env)
    ln = body_line(b)
    if ln:
        print(ln, flush=True)
    return b
