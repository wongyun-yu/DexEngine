"""Robot embodiment of a stored dataset — arm-attached or floating hand. The one owner of: the explicit field a floating
dataset carries (info.collect and every episode line), the state schema rule (no arm or head joints in a floating
state; the wrist = the free-root SE(3) root pose + target channels plus finger joints: wrist_column · wrist_features),
the guard every arm-only reader calls, and the check that a floating final sits apart from arm finals.

Separation (no new naming rule): a final dataset lives at the data layout's collect layer under its combo id
(``paths.combo_id(arm, hand)`` — ``floating_<hand>`` for the floating hand, ``rby1_<hand>`` for the arm; record.store
.scene_layout.finals reads the same rule). check_final only verifies that the final a piece is merged into carries
the combo component of the piece's kind.

Arm datasets are unchanged: no field (absent = arm). A floating piece into an arm final (or the reverse), a merge of
the two kinds, an arm-only reader on a floating dataset, arm/head joints in a floating state and an unknown field
value all die (no silent mix). Marker: ``[STORE_EMBODIMENT]``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dexengine.core.arms import FLOATING_ARM
from dexengine.core.floating import BODY_ARM, DATA_WORLD_ARM, SUPPORTED_HANDS, is_floating

MARK = "[STORE_EMBODIMENT]"
#: info.collect / episode-line key (``env.embodiment`` in the record meta is the hand side — a different thing)
FIELD = "robot_embodiment"
FLOATING = "floating"
ARM = "arm"
#: the wrist of a floating episode: the hand articulation's free root (root pose columns), not joints
WRIST = "free_root_se3"


def die(msg: str):
    raise SystemExit(f"{MARK} ✗ {msg}")


def fields(arm: str) -> dict:
    """Fields a store of `arm` writes into info.collect and each episode line: {} for an arm (unchanged output),
    the floating record otherwise."""
    if not is_floating(arm):
        return {}
    return {
        FIELD: {
            "kind": FLOATING,
            "arm": arm,
            "data_world_arm": DATA_WORLD_ARM,
            "body_arm": BODY_ARM,
            "wrist": WRIST,
            "arm_joints": 0,
            "head": "virtual",
        }
    }


def kind_of(record: dict) -> str:
    """ARM | FLOATING of an info.collect dict or an episode line; an unknown field value dies."""
    v = record.get(FIELD)
    if v is None:
        return ARM
    if not isinstance(v, dict) or v.get("kind") != FLOATING:
        die(f"{FIELD} {v!r}: only absent (arm) or kind={FLOATING!r}")
    return FLOATING


def info_kind(info: dict) -> str:
    """kind_of a dataset's info.json (its collect block)."""
    return kind_of(info.get("collect") or {})


def floating_combos() -> tuple[str, ...]:
    """Combo ids of every floating-hand pair (paths.combo_id over floating.SUPPORTED_HANDS)."""
    from dexengine.core.paths import combo_id

    return tuple(combo_id(FLOATING_ARM, h) for h in SUPPORTED_HANDS)


def check_final(final, info: dict) -> None:
    """The final a piece (info) is merged into carries the combo of its kind: a floating piece's final has a path
    component that is a floating combo id (paths.combo_id(FLOATING_ARM, hand)); an arm piece's final has none."""
    combos = floating_combos()
    in_floating = any(part.startswith(c) for part in Path(final).parts for c in combos)
    fl = info_kind(info) == FLOATING
    if in_floating != fl:
        die(
            f"final {final} for a {'floating' if fl else 'arm'} piece: floating finals live under a "
            f"floating combo {combos} (paths.combo_id) and arm finals do not — arm and floating data are never mixed"
        )


def check_same(a: dict, b: dict, what: str) -> None:
    """Two infos of one product must be the same kind (a merge never mixes arm and floating)."""
    ka, kb = info_kind(a), info_kind(b)
    if ka != kb:
        die(f"{what}: {ka} vs {kb} — arm and floating datasets are never mixed")


def require_arm(info: dict, who: str) -> None:
    """Guard of a reader that needs arm fields (torso, arm joints, robot base, head chain on the state)."""
    if info_kind(info) == FLOATING:
        die(f"{who} reads arm fields — this is a floating dataset ({FIELD}); it has no arm, torso or head joints")


def require_arm_name(arm: str, who: str) -> None:
    """The same guard for a reader that is given the arm name instead of a dataset info."""
    if is_floating(arm):
        die(f"{who} reads arm fields (robot base, torso, head chain) — arm {arm!r} is the floating hand")


#: Store columns of the floating wrist record channels (rollout.recorder KIND_WRIST_POSE · KIND_WRIST_TARGET: the
#: hand free root, env-local, 7 dims) — column = prefix + entity; the form carries them as they are (floating only)
WRIST_POSE = "observation.wrist_pose."
WRIST_TARGET = "action.wrist_target."
WRIST_DIMS = ("x", "y", "z", "qw", "qx", "qy", "qz")


def wrist_column(c: dict) -> str | None:
    """Record channel -> its store column when it is a wrist channel, else None (the caller's other kinds/die)."""
    from dexengine.record.rollout import recorder as REC

    pre = {REC.KIND_WRIST_POSE: WRIST_POSE, REC.KIND_WRIST_TARGET: WRIST_TARGET}.get(c["kind"])
    if pre is None:
        return None
    if "/" not in c["name"] or c["hi"] - c["lo"] != len(WRIST_DIMS):
        die(f"wrist channel {c['name']!r} [{c['lo']}:{c['hi']}]: must be '<kind>/<entity>' with {len(WRIST_DIMS)} dims")
    return pre + c["name"].split("/", 1)[1]


def wrist_features(cols: dict, arm: str, where: str) -> tuple[dict, dict]:
    """Form columns and dim names of the wrist (floating): every wrist pose / target column as it is. A floating
    episode without a wrist pose column dies (fingers without the wrist are not a dataset); an arm episode with one
    dies (the arm's wrist is its joints)."""
    keys = sorted(k for k in cols if k.startswith((WRIST_POSE, WRIST_TARGET)))
    if not is_floating(arm):
        if keys:
            die(f"{where}: arm {arm!r} episode has floating wrist columns {keys}")
        return {}, {}
    if not any(k.startswith(WRIST_POSE) for k in keys):
        die(
            f"{where}: floating episode without a wrist pose column ({WRIST_POSE}<entity>) — the record lacks the wrist"
        )
    return {k: np.asarray(cols[k], dtype=np.float32) for k in keys}, {k: list(WRIST_DIMS) for k in keys}


def episode_fields(joints: list[str], arm: str, where: str) -> dict:
    """store.form.form_episode: the state joint rule, then the episode line fields of `arm` ({} for an arm)."""
    check_state_joints(joints, arm, where)
    return fields(arm)


def check_state_joints(joints: list[str], arm: str, where: str) -> None:
    """A floating state carries finger joints only: any arm or head joint of a registered arm (BODY_ARM's
    included — the virtual body's) dies. Arms: no check (unchanged)."""
    if not is_floating(arm):
        return
    from dexengine.core.arms import ARM_REGISTRY

    bad = set()
    for spec in ARM_REGISTRY.values():
        if spec is None or spec.is_floating:
            continue
        arm_j = {n for s in spec.sides for n in spec.joint_names(s)} | set(spec.head_joint_names)
        bad |= arm_j & set(joints)
    if bad:
        die(f"{where}: floating state has arm/head joints {sorted(bad)[:6]} — wrist = free root, fingers only")
