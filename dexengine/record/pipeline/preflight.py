"""Pre-launch Stage-4 Preflight Validator for multi-host & Kubernetes fleets (v0.6).

Runs deterministic static & filesystem integrity checks BEFORE scaling out to N GPUs so host
sync drift, broken symlinks, non-canonical tree paths, missing RL checkpoints, bad `user_holds.tsv`
rows, or missing `augvis_v2` textures are caught in seconds instead of hours into a run:

  1. `user_holds.tsv` schema validation (header, non-empty reasons, no duplicates).
  2. Canonical `seq_dir_identity()` path compliance for every requested `(hand, dataset)` tree.
  3. Broken symlink scan across `data/<ds>`, `precompute/<ds>`, and robot USD directories.
  4. `augvis_v2` `manifest.json` asset & texture file existence verification.
  5. RL owner ledger (`rl_clip_owner.tsv`) & owning checkpoint existence verification.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
from pathlib import Path

from dexengine.core.locations import trees as TREES
from dexengine.record.augment import cells_cond as ACC


def _row_rate(row: dict[str, str]) -> float:
    pct = (row.get("rate_pct") or "").strip()
    if pct:
        try:
            return float(pct) / 100.0
        except ValueError:
            pass
    try:
        comp = float(row.get("complete") or 0)
        tot = float(row.get("total") or 0)
    except ValueError:
        return 0.0
    return (comp / tot) if tot > 0 else 0.0


def stage4_eligible_clips(
    owner_ledger: Path,
    bundle: str,
    *,
    min_rate: float = 0.05,
    exclude_holds: bool = True,
    hold_table: Path | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Return `(eligible, skipped_low_rate, skipped_user_holds)` sorted unique clip names for `bundle`."""
    holds = ACC.hold_rows(str(hold_table)) if exclude_holds else {}
    eligible: set[str] = set()
    low_rate: set[str] = set()
    held: set[str] = set()
    with open(owner_ledger, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("bundle") != bundle or row.get("state") != "canon":
                continue
            clip = (row.get("clip") or "").strip()
            if not clip:
                continue
            if _row_rate(row) < float(min_rate):
                low_rate.add(clip)
                continue
            if clip in holds:
                held.add(clip)
                continue
            eligible.add(clip)
    return sorted(eligible), sorted(low_rate), sorted(held)


def write_f0_clip_list(
    owner_ledger: Path,
    bundle: str,
    out_path: Path,
    *,
    min_rate: float = 0.05,
    exclude_holds: bool = True,
    hold_table: Path | None = None,
) -> dict[str, int]:
    """Write Stage-4 STEP_B eligible clips to `out_path` atomically and return summary counts."""
    eligible, low_rate, held = stage4_eligible_clips(
        owner_ledger,
        bundle,
        min_rate=min_rate,
        exclude_holds=exclude_holds,
        hold_table=hold_table,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(eligible) + ("\n" if eligible else ""), encoding="utf-8")
    tmp.replace(out_path)
    return {"eligible": len(eligible), "skipped_low_rate": len(low_rate), "skipped_user_holds": len(held)}


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """Result of one preflight invariant check."""

    name: str
    ok: bool
    detail: str
    errors: tuple[str, ...] = ()


def check_user_holds(hold_table: Path | None = None) -> CheckResult:
    """Validate the official `configs/record/user_holds.tsv` schema."""
    try:
        rows = ACC.hold_rows(str(hold_table) if hold_table is not None else None)
    except SystemExit as exc:
        return CheckResult("user_holds", False, str(exc), (str(exc),))
    return CheckResult("user_holds", True, f"valid ({len(rows)} rows)")


def check_tree_identities(data_root: Path, hands: list[str], datasets: list[str], arm: str = "rby1") -> CheckResult:
    """Verify every `(hand, dataset)` resolved tree directory satisfies `seq_dir_identity()`."""
    errs: list[str] = []
    checked = 0
    for ds in datasets:
        troot = data_root / "data" / ds / "trees"
        for hand in hands:
            combo = f"{arm}_{hand}"
            cdir = troot / combo
            if not (cdir.exists() or cdir.is_symlink()):
                errs.append(f"missing combo tree dir: {cdir}")
                continue
            if not cdir.exists():
                errs.append(f"broken tree symlink: {cdir}")
                continue
            emb_dirs = sorted(p for p in cdir.iterdir() if p.is_dir() or p.is_symlink())
            if not emb_dirs:
                errs.append(f"empty combo tree dir (no emb subdirs): {cdir}")
                continue
            for ed in emb_dirs:
                checked += 1
                if not ed.exists():
                    errs.append(f"broken emb tree symlink: {ed}")
                    continue
                resolved = ed.resolve()
                try:
                    got_combo, _is_view = TREES.seq_dir_identity(resolved)
                except ValueError as exc:
                    errs.append(f"non-canonical resolved tree path: {ed} -> {resolved} ({exc})")
                    continue
                if got_combo != combo:
                    errs.append(f"combo mismatch: {ed} resolved to {got_combo!r}, expected {combo!r}")
    ok = not errs
    return CheckResult("tree_identities", ok, f"checked={checked} errors={len(errs)}", tuple(errs[:25]))


def check_no_broken_symlinks(roots: list[Path], max_depth: int = 4) -> CheckResult:
    """Detect broken symlinks up to `max_depth` under each existing root directory."""
    broken: list[str] = []
    scanned = 0
    for root in roots:
        if not root.exists():
            continue
        base_depth = len(root.parts)
        for dp, dns, fns in os.walk(root, followlinks=False):
            cur = Path(dp)
            if len(cur.parts) - base_depth >= max_depth:
                dns[:] = []
            for name in list(dns) + list(fns):
                p = cur / name
                scanned += 1
                if p.is_symlink() and not p.exists():
                    broken.append(f"{p} -> {os.readlink(p)}")
    ok = not broken
    return CheckResult("broken_symlinks", ok, f"scanned={scanned} broken={len(broken)}", tuple(broken[:25]))


_ASSET_PATH_KEYS = frozenset(
    {"path", "file", "usd", "usda", "usdc", "diffuse", "rough", "normal", "texture", "hdri"}
)


def _collect_manifest_paths(obj, out: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _ASSET_PATH_KEYS and isinstance(v, str):
                out.append(v)
            else:
                _collect_manifest_paths(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_manifest_paths(item, out)


def check_augvis_assets(augvis_root: Path) -> CheckResult:
    """Verify `augvis_v2` `manifest.json` and every referenced texture/USD/HDRI asset file exists."""
    mf = augvis_root / "manifest.json"
    if not mf.is_file():
        return CheckResult("augvis_assets", False, f"missing manifest: {mf}", (f"missing {mf}",))
    try:
        doc = json.loads(mf.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return CheckResult("augvis_assets", False, f"unreadable manifest: {exc}", (str(exc),))
    rels: list[str] = []
    _collect_manifest_paths(doc, rels)
    missing: list[str] = []
    for rel in sorted(set(rels)):
        if not rel or rel.startswith(("http://", "https://")):
            continue
        p = Path(rel) if Path(rel).is_absolute() else (augvis_root / rel)
        if not p.is_file() or p.stat().st_size <= 0:
            missing.append(str(rel))
    ok = not missing
    return CheckResult("augvis_assets", ok, f"refs={len(set(rels))} missing={len(missing)}", tuple(missing[:25]))


def check_owner_ledgers(
    data_root: Path,
    hands: list[str],
    *,
    datasets: list[str] | None = None,
    min_rate: float = 0.05,
) -> CheckResult:
    """Verify `rl_clip_owner.tsv` and every eligible owning RL checkpoint exist and are non-empty."""
    errs: list[str] = []
    ds_set = set(datasets) if datasets else None
    n_elig = 0
    ckpts: set[Path] = set()
    for hand in hands:
        ledger = data_root / "records" / "hands" / hand / "tables" / "rl_clip_owner.tsv"
        if not ledger.is_file():
            errs.append(f"missing owner ledger: {ledger}")
            continue
        with open(ledger, encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if row.get("state") != "canon":
                    continue
                if ds_set and row.get("dataset") not in ds_set:
                    continue
                if _row_rate(row) < min_rate:
                    continue
                n_elig += 1
                rel = (row.get("ckpt_rel") or "").strip()
                if not rel:
                    errs.append(f"{hand}/{row.get('bundle')}/{row.get('clip')}: empty ckpt_rel")
                else:
                    ckpts.add(data_root / rel)
    errs.extend(f"missing checkpoint: {ck}" for ck in sorted(ckpts) if not ck.is_file() or ck.stat().st_size <= 0)
    ok = not errs
    return CheckResult(
        "owner_ledgers", ok, f"eligible_clips={n_elig} ckpts={len(ckpts)} errors={len(errs)}", tuple(errs[:25])
    )


def run_preflight(
    *,
    data_root: Path,
    hands: list[str],
    datasets: list[str],
    augvis_root: Path | None = None,
    hold_table: Path | None = None,
    min_rate: float = 0.05,
    arm: str = "rby1",
) -> dict:
    """Run all Stage-4 preflight invariant checks and return a structured report."""
    checks: list[CheckResult] = [check_user_holds(hold_table)]
    if hands and datasets:
        checks.append(check_tree_identities(data_root, hands, datasets, arm=arm))
        symlink_roots = [
            *(data_root / "data" / ds for ds in datasets),
            *(data_root / "precompute" / ds for ds in datasets),
        ]
        checks.append(check_no_broken_symlinks(symlink_roots))
    if hands:
        checks.append(check_owner_ledgers(data_root, hands, datasets=datasets or None, min_rate=min_rate))
    if augvis_root is not None:
        checks.append(check_augvis_assets(augvis_root))
    failed = [dataclasses.asdict(c) for c in checks if not c.ok]
    return {"ok": not failed, "checks": [dataclasses.asdict(c) for c in checks], "failed": failed}


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True, help="Stage-4 pre_rl / main data root")
    ap.add_argument("--hands", default="", help="Comma-separated hand ids (e.g. wuji2,dg5f_s,sharpa_wave,xhand_pro)")
    ap.add_argument("--datasets", default="", help="Comma-separated datasets (e.g. hot3d,grab,taco,oakink2)")
    ap.add_argument("--augvis-root", type=Path, help="Optional augvis_v2 asset directory to verify")
    ap.add_argument("--hold-table", type=Path, help="Optional override path for user_holds.tsv")
    ap.add_argument("--min-rate", type=float, default=0.05, help="RL clip completion floor (default 0.05)")
    ap.add_argument("--arm", default="rby1", help="Arm id prefix for trees (default rby1)")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    hands = [x.strip() for x in args.hands.split(",") if x.strip()]
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    rep = run_preflight(
        data_root=args.data_root,
        hands=hands,
        datasets=datasets,
        augvis_root=args.augvis_root,
        hold_table=args.hold_table,
        min_rate=args.min_rate,
        arm=args.arm,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not rep["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
