"""Coarse path of one arm: per-frame candidates from the reach-map valleys and the DP that picks one per frame.

The DP keeps one IK branch over the whole clip: it picks the sequence of covering solutions with the least joint
motion (per-joint step relative to the velocity budget, steps over the threshold penalised), and linear
interpolation between the picks gives a configuration for every frame. The bake stage (`coarse_path.dp`) polishes
and checks the result.
"""

from __future__ import annotations

from itertools import product

import numpy as np

#: DP step cost: a per-joint step over `budget_mult` × the velocity budget costs this many times its size.
JUMP_PENALTY = 50.0
#: DP bonus per unit of joint-limit margin (normalised), subtracted from the cost of a candidate.
MARGIN_BONUS = 1e-3

_NEIGHBORS = np.asarray(list(product((0, -1, 1), repeat=3)), dtype=np.intp)


def _deduplicate(q, threshold):
    """Greedy first occurrence wins. A discarded pose must never suppress a later one."""
    if len(q) < 2:
        return q
    remaining = np.ones(len(q), dtype=bool)
    # The normal pool has at most 27 cells x 3 atoms x 4 valleys.
    # Bound quadratic storage for larger custom pools. SciPy's Chebyshev
    # distance ignores NaNs, so keep the original comparison for those.
    if 16 <= len(q) <= 512 and np.isfinite(q).all():
        from scipy.spatial.distance import pdist, squareform

        far = squareform(pdist(q, metric="chebyshev") > threshold)
        for i in range(len(q) - 1):
            if remaining[i]:
                remaining[i + 1 :] &= far[i, i + 1 :]
        return q[remaining]
    for i in range(len(q) - 1):
        if remaining[i]:
            remaining[i + 1 :] &= np.max(np.abs(q[i + 1 :] - q[i]), axis=1) > threshold
    return q[remaining]


def collect(a, T, K, VQ, VOK, gi, nx, ny, nz, aiN, _pin):
    """Per-frame candidates → (flattened candidates, per-frame (start, count)).

    Candidates = valid valleys (VOK) of the 3×3×3 cells around the target cell gi[f] for the frame's top atoms
    aiN[f], deduplicated by max joint distance > `a.dedup_deg`. With `_pin` (the judge trajectory) only candidates
    within `a.dp_pin_rad` of it are kept and the pinned pose itself is the first candidate."""
    threshold = np.deg2rad(a.dedup_deg)
    if not T:
        return [], []
    cells = np.asarray(gi, dtype=np.intp)[:T, None, :] + _NEIGHBORS
    in_bounds = np.all((cells >= 0) & (cells < (nx, ny, nz)), axis=2)
    cand_q, cand_of = [], []  # flattened candidates / per frame (start, count)
    for f in range(T):
        # nonzero keeps cell -> atom -> valley order. Process one frame
        # at a time so long clips do not materialize the whole pose pool.
        x, y, z = cells[f, in_bounds[f]].T
        atoms = np.asarray(aiN[f], dtype=np.intp)
        cell, atom, valley = np.nonzero(VOK[x[:, None], y[:, None], z[:, None], atoms, :K])
        q = VQ[x[cell], y[cell], z[cell], atoms[atom], valley].astype(np.float64, copy=False)
        if _pin is not None:
            pin = _pin[f]
            close = np.max(np.abs(q - pin), axis=1) <= a.dp_pin_rad
            q = np.concatenate((pin[None], q[close]))
        qs = _deduplicate(q, threshold)
        cand_of.append((len(cand_q), len(qs)))
        cand_q.extend(qs)
    return cand_q, cand_of


def dp_path(qp, ok, mgc, cand_of, T, BUDGET, budget_mult, n):
    """The coarse path q_dp (T, n), or None when no frame has a valid candidate.

    qp / ok / mgc = polished candidate joints, their validity and margin (flattened as in `collect`); BUDGET =
    per-joint velocity budget per frame. Cost between neighbouring picked frames = max_j |Δq_j| / BUDGET_j
    (× JUMP_PENALTY above `budget_mult`) − MARGIN_BONUS × margin. Frames without a valid candidate are skipped and
    filled by linear interpolation of the neighbouring picks (the end frames copy the nearest pick)."""
    prev_ids = None
    prev_cost = None
    choice = {}
    for f2 in range(T):
        s0, c0 = cand_of[f2]
        ids = [s0 + jj for jj in range(c0) if ok[s0 + jj]]
        if not ids:
            continue
        qs = qp[ids]
        if prev_ids is None:
            cost = -MARGIN_BONUS * mgc[ids]
            back = [-1] * len(ids)
        else:
            dq = (np.abs(qs[:, None, :] - qp[prev_ids][None, :, :]) / BUDGET).max(-1)
            pen = np.where(dq > budget_mult, dq * JUMP_PENALTY, dq)
            tot = pen + prev_cost[None, :]
            barg = tot.argmin(1)
            cost = tot[np.arange(len(ids)), barg] - MARGIN_BONUS * mgc[ids]
            back = barg.tolist()
        choice[f2] = (ids, back)
        prev_ids, prev_cost = ids, cost
    if not choice:
        return None
    # Backtrack from the minimum cost at the final frame — O(T) via sorted frame list
    frames = sorted(choice)
    pos_idx = len(frames) - 1
    ids, back = choice[frames[pos_idx]]
    j = int(np.argmin(prev_cost))
    path = {}
    while True:
        f2 = frames[pos_idx]
        ids, back = choice[f2]
        path[f2] = ids[j]
        if back[j] < 0 or pos_idx == 0:
            break
        j = back[j]
        pos_idx -= 1
    # Missing frames get linear interpolation of neighbouring picks — O(T) via searchsorted
    q_dp = np.zeros((T, n))
    known = np.array(sorted(path), dtype=np.int64)
    k_vals = np.array([qp[path[f]] for f in known])
    q_dp[known] = k_vals
    if len(known) < T:
        miss = np.setdiff1d(np.arange(T), known, assume_unique=True)
        hi_i = np.searchsorted(known, miss)
        lo_i = hi_i - 1
        for m, li, hi in zip(miss, lo_i, hi_i, strict=True):
            if li < 0:
                q_dp[m] = k_vals[hi]
            elif hi >= len(known):
                q_dp[m] = k_vals[li]
            else:
                w = (m - known[li]) / (known[hi] - known[li])
                q_dp[m] = (1.0 - w) * k_vals[li] + w * k_vals[hi]
    return q_dp
