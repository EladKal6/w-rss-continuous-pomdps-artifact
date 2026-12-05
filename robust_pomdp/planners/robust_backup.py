"""Robust expectations used by the W-RSS backup.

For an action node with K sampled child beliefs b'_1..b'_K and child values
V_1..V_K, W-RSS replaces the sample mean of the values by the worst case over
a Wasserstein ball of radius rho around the empirical distribution of the
children.  Its dual is

    G(eta) = -rho * eta + (1/K) * sum_i min_j (V_j + eta * C_ij),
    robust expectation = max over eta in [0, L] of G(eta),

where C_ij is the ground cost between children i and j and L = V_max / rho,
with V_max = (r_max - r_min) / (1 - gamma), bounds the dual variable.

* ``unit_cost_terms`` is the closed form for C_ij = 1 for every i != j.
* ``sibling_tv`` computes C_ij = TV(b'_i, b'_j) between weighted particle
  beliefs and returns ``None`` when no state carries weight in two siblings, in
  which case every off-diagonal TV is exactly 1 and the closed form applies.
* ``sibling_matched_tv`` computes C_ij = matched TV (TV between the weight
  vectors under the best pairing of particles at equal states), the metric of
  the paper; it differs from ``sibling_tv`` only when a belief holds
  several particles at one state.
* ``tv_cost_expectation`` maximises the concave, piecewise-linear G exactly.

Nothing here draws random numbers, so tree construction is unaffected.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np


def threshold_index(branching_factor: int, radius: float) -> int:
    """0-indexed position of the max{1, ceil(K (1 - rho))}-th smallest value."""
    return max(0, math.ceil(branching_factor * (1.0 - radius)) - 1)


def unit_cost_terms(values: np.ndarray, radius: float, kth: int) -> Tuple[float, float, float]:
    """Return ``(e_hat, v_min, v_thr)`` of the unit-cost closed form.

    The robust expectation is ``e_hat + radius * (v_min - v_thr)``; callers form
    ``reward + gamma * e_hat + gamma * radius * (v_min - v_thr)`` in exactly that
    order, which fixes the floating-point rounding.
    """
    k_total = values.size
    kth = min(kth, k_total - 1)
    partitioned = np.partition(values, kth)
    v_thresh = float(partitioned[kth])
    left = partitioned[: kth + 1]
    v_min = float(left.min())
    sum_hat = float(left.sum()) + v_thresh * (k_total - kth - 1)
    # At radius zero keep plain sparse sampling's summation order (tie breaking).
    e_hat = float(values.mean()) if radius == 0 else sum_hat / k_total
    return e_hat, v_min, v_thresh


def _particle_masses(beliefs: Sequence) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack positive-weight particles: rows, normalised weights, sibling index."""
    rows, weights, owner = [], [], []
    for index, belief in enumerate(beliefs):
        w = np.asarray(belief.normalized_weights, dtype=float)
        x = np.asarray(belief.particles, dtype=float).reshape(len(w), -1)
        keep = w > 0
        rows.append(x[keep])
        weights.append(w[keep])
        owner.append(np.full(int(keep.sum()), index))
    # Adding 0.0 maps -0.0 to 0.0 so both spell the same state.
    return np.concatenate(rows) + 0.0, np.concatenate(weights), np.concatenate(owner)


def sibling_tv(beliefs: Sequence) -> Optional[np.ndarray]:
    """Pairwise total variation between particle beliefs, or ``None`` if disjoint.

    TV(b_i, b_j) = 1/2 * sum over states s of |b_i(s) - b_j(s)|, where b(s) is the
    total weight of the particles equal to s (exact equality of state vectors).
    A state present in only one belief contributes its full weight; a state in
    both contributes |w_i - w_j|.
    """
    if not np.isfinite([np.asarray(b.normalized_weights, dtype=float).sum() for b in beliefs]).all():
        raise FloatingPointError("non-finite particle weights")
    rows, weights, owner = _particle_masses(beliefs)
    # Fast exit: equal states share their first coordinate, so if no first
    # coordinate is held by two different siblings the supports are disjoint.
    order = np.argsort(rows[:, 0], kind="stable")
    first, holder = rows[order, 0], owner[order]
    if not np.any((first[1:] == first[:-1]) & (holder[1:] != holder[:-1])):
        return None
    _, state = np.unique(rows, axis=0, return_inverse=True)
    state = state.ravel()
    n_states = int(state.max()) + 1
    k = len(beliefs)
    mass = np.bincount(owner * n_states + state, weights=weights, minlength=k * n_states).reshape(k, n_states)
    if not np.any((mass > 0).sum(axis=0) >= 2):
        return None
    cost = 0.5 * np.abs(mass[:, None, :] - mass[None, :, :]).sum(axis=2)
    np.fill_diagonal(cost, 0.0)
    return np.clip(cost, 0.0, 1.0)


def _group_cost(a: np.ndarray, b: np.ndarray) -> float:
    """min over pairings of sum |a_i - b_j| over pairs plus the unpaired weights.

    Leaving a particle unpaired costs its weight, i.e. pairing it with a zero-weight
    phantom, so pad the shorter list with zeros; for the cost |x - y| on the line,
    pairing the sorted lists is optimal."""
    n = max(a.size, b.size)
    a = np.sort(np.concatenate([a, np.zeros(n - a.size)]))
    b = np.sort(np.concatenate([b, np.zeros(n - b.size)]))
    return float(np.abs(a - b).sum())


def sibling_matched_tv(beliefs: Sequence) -> Optional[np.ndarray]:
    """Pairwise matched TV between particle beliefs, or ``None`` if disjoint.

    Matched TV is the total variation between the normalised weight vectors under the
    best pairing of particles at equal states (an unpaired particle costs its weight):
    the TV between the beliefs viewed as distributions over labelled particles,
    minimised over relabellings.  It equals :func:`sibling_tv` when no state carries
    two particles of the same belief, and is never smaller.  Unlike ``sibling_tv`` it
    is a metric on particle sets, under which the particle-belief MDP's values are
    Lipschitz (paper, Section 5).
    """
    base = sibling_tv(beliefs)
    if base is None:
        return None
    rows, weights, owner = _particle_masses(beliefs)
    _, state = np.unique(rows, axis=0, return_inverse=True)
    state = state.ravel()
    n_states = int(state.max()) + 1
    k = len(beliefs)
    key = owner * n_states + state
    count = np.bincount(key, minlength=k * n_states).reshape(k, n_states)
    if count.max() <= 1:
        return base
    order = np.argsort(key, kind="stable")
    sorted_key, sorted_w = key[order], weights[order]
    starts = np.searchsorted(sorted_key, np.arange(k * n_states))
    ends = np.searchsorted(sorted_key, np.arange(k * n_states), side="right")
    mass = np.bincount(key, weights=weights, minlength=k * n_states).reshape(k, n_states)
    cost = base.copy()
    shared = (count > 0).sum(axis=0) >= 2
    for i in range(k):
        for j in range(i + 1, k):
            # Only states holding particles of both beliefs, with two or more particles in one
            # of them, add to the plain TV: elsewhere the best pairing is the trivial one.
            extra_states = np.flatnonzero(shared & (count[i] > 0) & (count[j] > 0) & ((count[i] > 1) | (count[j] > 1)))
            if extra_states.size == 0:
                continue
            extra = 0.0
            for s in extra_states:
                a = sorted_w[starts[i * n_states + s]:ends[i * n_states + s]]
                b = sorted_w[starts[j * n_states + s]:ends[j * n_states + s]]
                extra += _group_cost(a, b) - abs(mass[i, s] - mass[j, s])
            cost[i, j] = cost[j, i] = min(1.0, cost[i, j] + 0.5 * extra)
    return np.clip(cost, 0.0, 1.0)


def tv_cost_expectation(values: np.ndarray, cost: np.ndarray, radius: float,
                        eta_cap: float) -> Tuple[float, float, bool]:
    """Exact ``max_{eta in [0, eta_cap]} G(eta)``; returns (value, eta, cap_binding).

    G is concave and piecewise linear in eta, so its maximum is attained at 0,
    at ``eta_cap`` or at a kink.  Every kink of G is a kink of some row
    ``min_j (V_j + eta C_ij)``, i.e. an intersection of two of that row's lines,
    so evaluating G at all such intersections in (0, eta_cap) is exact.  Ties
    resolve to the smallest eta.
    """
    values = np.asarray(values, dtype=float)
    k = values.size
    if k == 1:
        return float(values[0]), 0.0, False
    dv = values[None, :] - values[:, None]                 # dv[j, k] = V_k - V_j
    dc = cost[:, :, None] - cost[:, None, :]               # dc[i, j, k] = C_ij - C_ik
    with np.errstate(divide="ignore", invalid="ignore"):
        crossings = dv[None, :, :] / dc
    crossings = crossings[np.isfinite(crossings) & (crossings > 0) & (crossings < eta_cap)]
    etas = np.unique(np.concatenate(([0.0, eta_cap], crossings)))
    lines = values[None, None, :] + etas[:, None, None] * cost[None, :, :]
    objective = lines.min(axis=2).mean(axis=1) - radius * etas
    best = int(np.argmax(objective))
    # The cap binds when G is still increasing at eta_cap (beyond rounding noise).
    rise = objective[-1] - objective[-2] if etas.size > 1 else 0.0
    binding = best == etas.size - 1 and rise > 1e-12 * max(1.0, float(np.abs(values).max()))
    return float(objective[best]), float(etas[best]), bool(binding)
