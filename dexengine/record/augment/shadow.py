"""Prepare and relocate writable placement layers without changing the canonical data root."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from dexengine.core import capacity
from dexengine.core.errors import InputMissingError

MARK = "[AUG_GEN]"


# ── shadow root ─────────────────────────────────────────────
#: shadow layer build lock, beside the shadow root (.<root name>.shadow_dir.lock; inside the root it would mix into
#: the augment pack's move list)
SHADOW_LOCK = ".{}.shadow_dir.lock"


@contextlib.contextmanager
def _locked(shadow: Path):
    """Shadow root lock (SHADOW_LOCK · flock): all three writers of the root (shadow_dir · init_shadow · relink_shadow)
    hold this one. Without it, several clip gens of one spec building the same root at once move each other's identity
    record tmp and two of them create the same sibling symlink."""
    import fcntl

    shadow.parent.mkdir(parents=True, exist_ok=True)
    with open(shadow.parent / SHADOW_LOCK.format(shadow.name), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        yield


def _link(t: Path, ch: Path) -> bool:
    """Sibling symlink t -> ch; True when created. False when a link to the same target already exists (another writer
    made it first). Anything else dies (never silently overwritten or skipped)."""
    try:
        t.symlink_to(ch)
        return True
    except FileExistsError:
        if t.is_symlink() and os.readlink(t) == str(ch):
            return False
        raise SystemExit(
            f"{MARK} ✗ shadow {t} already exists and does not point to {ch} "
            f"({os.readlink(t) if t.is_symlink() else 'a real entry'})"
        ) from None


def link_missing_entries(shadow: Path, main: Path, *, at_root: bool) -> int:
    """Fill a layer with links to missing siblings. Preserve real entries and local symlink overrides."""
    created = 0
    for ch in main.iterdir():
        if at_root and ch.name == ".git":
            continue
        t = shadow / ch.name
        if not t.exists() and not t.is_symlink():
            created += _link(t, ch)
    return created


def shadow_dir(shadow: Path, main: Path, rel: str) -> Path:
    """Makes shadow/rel a real directory (ancestors real directories too; the other siblings are symlinks to main), the
    original entries of rel symlinks. Turning a symlink into a real directory happens inside the shadow root lock
    (_locked), so unlink, mkdir and sibling symlinks of two processes building the same layer first do not cross."""
    with _locked(shadow):
        return _shadow_dir(shadow, main, rel)


def _build_layer(target: Path, main: Path | None) -> None:
    """Publish a complete layer under the root lock. A failed copy must never look ready on resume."""
    stage = target.with_name(f".layer-{uuid4().hex}")
    stage.mkdir()
    try:
        # Only this writer sees the fresh directory. Existing layers use link_missing_entries
        # to preserve local overrides. A new layer needs no per-entry remote stat calls.
        entries = list(main.iterdir()) if main is not None and main.is_dir() else []

        def link_all(paths):
            for child in paths:
                (stage / child.name).symlink_to(child)

        if len(entries) < 64:
            link_all(entries)
        else:
            with capacity.sized("dexengine.record.augment.shadow", len(entries)) as cap:
                # One slice per worker bounds the number of futures even on large datasets.
                with ThreadPoolExecutor(cap.workers) as pool:
                    list(pool.map(link_all, (entries[i :: cap.workers] for i in range(cap.workers))))
        if target.is_symlink():
            target.unlink()
        stage.rename(target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _shadow_dir(shadow: Path, main: Path, rel: str) -> Path:
    parts = Path(rel).parts
    cur_s, cur_m = shadow, main
    for p in parts:
        # cur_s must be a real directory: fill the sibling symlinks
        if not cur_s.is_dir() or cur_s.is_symlink():
            raise SystemExit(f"{MARK} shadow {cur_s} is not a real directory")
        nxt_s, nxt_m = cur_s / p, cur_m / p
        if nxt_s.is_symlink() or not nxt_s.exists():
            _build_layer(nxt_s, nxt_m)
        cur_s, cur_m = nxt_s, nxt_m
    return cur_s


def _named_layer(shadow: Path, main: Path, rel: Path) -> Path:
    """Create a writable leaf under the root lock, keeping parent layers complete."""
    target = _shadow_dir(shadow, main, str(rel.parent)) / rel.name
    if target.is_symlink() or not target.exists():
        _build_layer(target, None)
    return target


def link_pose_inputs(shadow: Path, main: Path, layers: list[str], tree: str) -> None:
    """Share only this clip's wrist, IK and placement inputs, including all sidecars.

    Baking reads these files by tree name. Other clips in the bundle add their own links
    to the same leaves under the lock. Keep existing outputs and support old full layers.
    """
    if not tree or tree in {".", ".."} or Path(tree).name != tree:
        raise ValueError(f"invalid tree name: {tree}")
    for layer in dict.fromkeys(layers):
        rel = Path(layer)
        if not rel.parts or rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"invalid clip input layer: {rel}")
        folder = main / rel
        if not folder.is_dir():
            continue
        inputs = [p for p in folder.iterdir() if p.name.startswith(tree + ".")]
        with _locked(shadow):
            target = _named_layer(shadow, main, rel)
            for child in inputs:
                _link(target / child.name, child)


def link_aliases(shadow: Path, main: Path, folder: Path, aliases: dict[str, str]) -> list[str]:
    """Install the named contact or reference inputs and their relative variant aliases.

    Baking reads these inputs by exact clip name. Keep other layers complete, including the
    registry and parent directories. The lock covers inherited links and aliases together.
    """
    rel = folder.relative_to(main)
    if (
        not rel.parts
        or ".." in rel.parts
        or any(not name or name in {".", ".."} or Path(name).name != name for pair in aliases.items() for name in pair)
    ):
        raise ValueError(f"invalid alias layer {rel}: {aliases}")
    with _locked(shadow):
        target = _named_layer(shadow, main, rel)
        made = []
        for alias, source in aliases.items():
            if not (folder / source).exists() or os.path.lexists(folder / alias):
                raise InputMissingError(f"{MARK} expected source {folder / source} and unused alias {alias}")
            _link(target / source, folder / source)
            _link(target / alias, Path(source))
            made.append(str((target / alias).relative_to(shadow)))
        return made


def relink_shadow(shadow: Path, main: Path) -> tuple[int, int]:  # noqa: V103 — used by experiments/policies/dense_render.py
    """Realigns the shadow layers to the data root main: fills missing siblings of every real directory with symlinks
    to main (a shadow received from another machine; the same layer rule as shadow_dir · init_shadow) and removes
    sibling symlinks pointing to entries deleted from main (layer = main + overwritten entries; tidying main's top
    entries leaves broken sibling links). Other entries are not touched. The identity record's base is rewritten to
    this machine's main too (data_layout.write_shadow_record).
    Retargets inherited siblings of a moved base, including links that still resolve.
    Returns (symlinks created or retargeted, broken sibling symlinks removed)."""
    with _locked(shadow):
        return _relink_shadow(shadow, main)


def _previous_base(shadow: Path, main: Path) -> Path | None:
    """A moved shadow may name a base that is no longer mounted. Only trust the exact sibling layout."""
    from dexengine.core import paths as P

    marker = shadow / P.data_layout.SHADOW_FILE
    if not marker.is_file():
        return None
    record = json.loads(marker.read_text())
    if not isinstance(record, dict) or record.get("kind") != "shadow" or record.get("purpose") != "aug_place":
        raise InputMissingError(f"{MARK} unexpected shadow identity at {marker}")
    old = Path(record.get("base") or "")
    if not old.is_absolute():
        raise InputMissingError(f"{MARK} expected an absolute shadow base at {marker}")
    return old if old != main.resolve() else None


def _relink_shadow(shadow: Path, main: Path) -> tuple[int, int]:
    from dexengine.core import paths as P
    from dexengine.core.layout.shadow import shadow_record

    shadow_record(str(main), "aug_place")  # validate the destination before touching any links
    old = _previous_base(shadow, main)
    n = gone = 0
    for root, dirs, files in os.walk(shadow):
        rp = Path(root)
        rel = rp.relative_to(shadow)
        if rel.parts and rel.parts[0] == "_ik_tmp":
            dirs[:] = []
            continue
        m = main / rel
        for nm in dirs + files:  # sibling symlink = main / rel / name; removed when its target is gone
            t = rp / nm
            if not t.is_symlink():
                continue
            target = Path(os.readlink(t))
            dest = m / nm
            inherited = old is not None and target == old / rel / nm
            if not (inherited or target == dest):
                continue  # clip-specific overrides do not belong to the layer builder
            if not dest.exists() and not dest.is_symlink():
                if inherited and target.exists():
                    raise InputMissingError(f"{MARK} missing destination for live shadow link {t}: {dest}")
                t.unlink()
                gone += 1
            elif inherited:
                tmp = rp / f".relink.{os.getpid()}.{os.urandom(4).hex()}"
                tmp.symlink_to(dest)
                try:
                    os.replace(tmp, t)
                finally:
                    tmp.unlink(missing_ok=True)
                n += 1
        dirs[:] = [d for d in dirs if not (rp / d).is_symlink()]
        if not m.is_dir():
            continue
        n += link_missing_entries(rp, m, at_root=not rel.parts)
    # Publish the new identity last so an interrupted migration is safely resumable.
    P.data_layout.write_shadow_record(str(shadow), str(main), "aug_place")
    return n, gone


def init_shadow(shadow: Path, main: Path) -> None:
    """Shadow root: links main's top entries as symlinks and writes the identity (data_layout.write_shadow_record, use
    aug_place). The data root guard accepts registered shadows only (links only to the base main; writing to base data
    dies)."""
    from dexengine.core import paths as P

    with _locked(shadow):
        shadow.mkdir(parents=True, exist_ok=True)
        if _previous_base(shadow, main) is not None:
            _relink_shadow(shadow, main)
            return
        P.data_layout.write_shadow_record(str(shadow), str(main), "aug_place")
        link_missing_entries(shadow, main, at_root=True)
