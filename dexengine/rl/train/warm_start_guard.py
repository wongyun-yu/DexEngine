"""Warm-start donors are kept per embodiment: a floating-hand student never loads an arm donor, nor the reverse.

The policy and value of the two bodies may have the same shapes (the outer residual action is the same term), so a
shape check cannot tell them apart. The donor's embodiment is read from its run folder (the folder that holds
``checkpoints/``), by rule:
  1. ``embodiment.json`` (dexengine.rl.launch.records.EMBODIMENT_RECORD, written with every switches record) → its arm;
  2. else (runs before the record existed) the switches record ``switches.json``: a run without the old floating-hand
     plugin (``…floating_hand.plugin``) in ``plugins`` is an arm run (the floating body needed that plugin then). A run
     with it is ambiguous (the old floating job loaded the plugin on its rby1 steps too) → dies;
  3. else no record: a floating-hand student dies; an arm student goes on with a loud ``[WARM_START_EMB]`` line (donors
     written before v0.5.5 — refusing them would change the arm path).
Floating donor + arm student, or arm donor + floating student → dies. Stdlib only (called before torch.load).
"""

from __future__ import annotations

import json
from pathlib import Path

from dexengine.core.floating import is_floating
from dexengine.rl.launch.records import EMBODIMENT_FORMAT, EMBODIMENT_RECORD, SWITCHES_RECORD

MARK = "[WARM_START_EMB]"
#: the module name tail of the old floating-hand plugin (recorded in switches.json ``plugins`` of runs before v0.5.5)
OLD_FLOATING_PLUGIN_TAIL = "floating_hand.plugin"


class WarmStartEmbodimentError(RuntimeError):
    """The donor checkpoint belongs to another embodiment, or its embodiment cannot be read."""


def donor_run_dir(ckpt: str | Path) -> Path:
    """The run folder of a checkpoint: the parent of ``checkpoints/`` (else the checkpoint's own folder)."""
    p = Path(ckpt).resolve()
    return p.parent.parent if p.parent.name == "checkpoints" else p.parent


def donor_embodiment(ckpt: str | Path) -> tuple[bool | None, str]:
    """(donor is floating — None when no record exists, where that was read). Dies on a broken or ambiguous record."""
    run = donor_run_dir(ckpt)
    emb, sw = run / EMBODIMENT_RECORD, run / SWITCHES_RECORD
    if emb.is_file():
        body = json.loads(emb.read_text(encoding="utf-8"))
        if body.get("format") != EMBODIMENT_FORMAT or not body.get("arm"):
            raise WarmStartEmbodimentError(f"{MARK} {emb}: not a {EMBODIMENT_FORMAT} record with an arm")
        return is_floating(str(body["arm"])), f"{emb.name} arm={body['arm']}"
    if sw.is_file():
        plugins = str(json.loads(sw.read_text(encoding="utf-8")).get("values", {}).get("plugins", ""))
        if any(m.strip().endswith(OLD_FLOATING_PLUGIN_TAIL) for m in plugins.split(",")):
            raise WarmStartEmbodimentError(
                f"{MARK} donor {ckpt}: {sw} names the old floating-hand plugin ({plugins!r}) and there is no "
                f"{EMBODIMENT_RECORD} — the old floating job loaded that plugin on its arm steps too, so the donor's "
                f"embodiment is ambiguous. Write {EMBODIMENT_RECORD} for that run (format {EMBODIMENT_FORMAT})."
            )
        return False, f"{sw.name} plugins={plugins!r} (run before {EMBODIMENT_RECORD}; no floating plugin = arm run)"
    return None, f"no {EMBODIMENT_RECORD} or {SWITCHES_RECORD} in {run}"


def check_donor(ckpt: str | Path, live_arm: str) -> str:
    """Die unless the donor and the student are the same embodiment; return the marker line."""
    donor_floating, src = donor_embodiment(ckpt)
    live_floating = is_floating(live_arm)
    name = {True: "floating hand", False: "arm body"}
    if donor_floating is None:
        if live_floating:
            raise WarmStartEmbodimentError(
                f"{MARK} donor {ckpt}: {src} — a floating-hand student needs a donor whose run records name its "
                "embodiment"
            )
        return f"{MARK} donor {ckpt}: {src} — embodiment UNCHECKED (arm student, donor from before v0.5.5)"
    if donor_floating != live_floating:
        raise WarmStartEmbodimentError(
            f"{MARK} donor {ckpt} is a {name[donor_floating]} checkpoint ({src}); the student is a "
            f"{name[live_floating]} (DEXENGINE_ARM={live_arm}). Warm-start donors are kept per embodiment."
        )
    return f"{MARK} donor = {name[donor_floating]} ({src}) · student DEXENGINE_ARM={live_arm} — same embodiment"
