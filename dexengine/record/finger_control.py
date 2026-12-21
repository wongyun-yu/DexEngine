"""Bind replays of a policy to the free-finger controller used in its training run."""

from __future__ import annotations

import json
from pathlib import Path

from dexengine.core.atomic import write_atomic
from dexengine.rl.launch.records import SWITCHES_RECORD
from dexengine.rl.tasks import switches

FIELD = "free_finger_control"
_FILES = tuple(
    f"dexengine/rl/tasks/mdp/actions/{module}.py"
    for module in ("free_fingers", "residual_ik_term", "residual_ik_target", "residual_ik_state")
)


def provenance(folder: Path, tree: Path) -> dict:
    """An absent ledger predates this control. A present one follows the launcher's typed compatibility rules."""
    from dexengine.record.cache import code_fingerprint

    record = Path(folder) / SWITCHES_RECORD
    if not record.is_file():
        return {}
    settings, _ = switches.read(record)
    if not settings.free_finger_control:
        return {}
    mode = "coupled" if settings.free_finger_coupling else "independent"
    return {FIELD: f"{mode}-{code_fingerprint(tree, _FILES)}"}


def rollout_code(code_fp: str, control: dict) -> str:
    """Extend only enabled rollout keys. Legacy/off recordings retain their exact original key."""
    return f"{code_fp}+{FIELD}={control[FIELD]}" if FIELD in control else code_fp


def check_augment(root: Path, cells: list[dict]) -> None:
    """One bundle owns the augment work folder, including its shared checkpoint copies.

    A legacy folder has no marker. Never infer the controller of an existing rollout from the
    current switch file. A different controller or clip assignment needs a separate output root.
    """
    marker = root / "finger_control.json"
    enabled = any(FIELD in c for c in cells)
    if not enabled and not marker.exists():
        return
    owners = {}
    shadow = {}
    for cell in cells:
        key = (cell["campaign"], cell["bundle"], Path(cell["ckpt"]).parent.parent.name)
        identity = [cell["ckpt_sha256"], cell.get(FIELD)]
        if shadow.setdefault(key, identity) != identity:
            raise SystemExit(f"Conflicting controllers or checkpoints in augment shadow {key}")
        for clip in cell["clips"]:
            if clip in owners:
                raise SystemExit(f"Multiple augment owners for {clip}")
            owners[clip] = [*key, *identity]
    if marker.is_file():
        if enabled and json.loads(marker.read_text(encoding="utf-8")) == owners:
            return
    elif enabled and not (root / "clips").exists() and not (root / "shadow" / "_ckpt").exists():
        root.mkdir(parents=True, exist_ok=True)
        write_atomic(marker, json.dumps(owners, sort_keys=True) + "\n")
        return
    raise SystemExit(f"Augment controller mismatch in {root}. Use a separate --out for each controller.")
