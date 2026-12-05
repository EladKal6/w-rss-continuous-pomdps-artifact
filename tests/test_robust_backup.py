"""Exactness of the W-RSS robust expectations against independent solvers."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linprog

from robust_pomdp.planners.robust_backup import (
    sibling_tv,
    threshold_index,
    tv_cost_expectation,
    unit_cost_terms,
)

RADII = [0.0, 1e-6, 0.03, 0.2, 0.3, 0.5, 0.99, 1.0]


def lp_robust_expectation(values, cost, radius, eta_cap=None):
    """Primal: min_pi sum_ij pi_ij V_j + L * s  s.t. rows of pi sum to 1/K and
    sum_ij pi_ij C_ij <= radius + s (s = 0 when uncapped)."""
    k = len(values)
    capped = eta_cap is not None
    n = k * k + int(capped)
    objective = np.concatenate([np.tile(values, k), [eta_cap] if capped else []])
    a_eq = np.zeros((k, n))
    for i in range(k):
        a_eq[i, i * k:(i + 1) * k] = 1.0
    a_ub = np.concatenate([cost.reshape(-1), [-1.0] if capped else []])[None, :]
    result = linprog(objective, A_ub=a_ub, b_ub=[radius], A_eq=a_eq, b_eq=np.full(k, 1 / k),
                     bounds=(0, None), method="highs")
    assert result.status == 0, result.message
    return result.fun


def belief(states, weights):
    weights = np.asarray(weights, dtype=float)
    return SimpleNamespace(particles=np.asarray(states, dtype=float), normalized_weights=weights / weights.sum())


def random_discrete_beliefs(rng, k, n_states, particles, mode):
    """Siblings over a small state set; mode controls how much support is shared."""
    out = []
    shared = rng.integers(0, n_states, size=particles)
    for _ in range(k):
        if mode == "identical":
            states = shared
        elif mode == "disjoint":
            states = rng.integers(0, n_states, size=particles) + 1000 * (len(out) + 1)
        else:
            states = rng.integers(0, n_states, size=particles)
        weights = rng.random(particles) + 0.01
        out.append(belief(np.column_stack([states, states % 3]), weights))
    return out


# --- total variation between particle beliefs ---------------------------------

def test_tv_definition_hand_cases():
    a = belief([[0], [1], [2]], [0.5, 0.3, 0.2])
    b = belief([[1], [2], [3]], [0.1, 0.2, 0.7])
    # unshared states add their weight (0.5 and 0.7); shared add |w_i - w_j| (0.2 and 0.0)
    assert sibling_tv([a, b])[0, 1] == pytest.approx(0.5 * (0.5 + 0.2 + 0.0 + 0.7))
    # duplicate particles inside one belief are merged before comparing
    c = belief([[1], [1], [2]], [0.25, 0.25, 0.5])
    d = belief([[1], [2]], [0.5, 0.5])
    assert sibling_tv([c, d])[0, 1] == pytest.approx(0.0)
    # -0.0 and 0.0 are the same state; zero-weight particles are ignored
    e = belief([[-0.0], [5.0]], [1.0, 0.0])
    f = belief([[0.0]], [1.0])
    assert sibling_tv([e, f])[0, 1] == pytest.approx(0.0)
    # disjoint supports: every off-diagonal TV is 1, reported as None
    assert sibling_tv([belief([[0.1]], [1]), belief([[0.2]], [1])]) is None
    # same first coordinate but different states is still disjoint
    assert sibling_tv([belief([[1, 0]], [1]), belief([[1, 1]], [1])]) is None


def test_tv_matches_dictionary_reference():
    rng = np.random.default_rng(0)
    for mode in ("partial", "identical", "disjoint"):
        for _ in range(20):
            siblings = random_discrete_beliefs(rng, 6, 5, 12, mode)
            cost = sibling_tv(siblings)
            for i in range(6):
                for j in range(6):
                    masses = [{}, {}]
                    for slot, bel in enumerate((siblings[i], siblings[j])):
                        for row, w in zip(bel.particles.tolist(), bel.normalized_weights):
                            masses[slot][tuple(row)] = masses[slot].get(tuple(row), 0.0) + w
                    keys = set(masses[0]) | set(masses[1])
                    reference = 0.5 * sum(abs(masses[0].get(s, 0.0) - masses[1].get(s, 0.0)) for s in keys)
                    got = 1.0 if cost is None and i != j else (0.0 if cost is None else cost[i, j])
                    assert got == pytest.approx(reference, abs=1e-12)


# --- robust expectations -------------------------------------------------------

@pytest.mark.parametrize("radius", RADII)
def test_unit_closed_form_equals_lp_dual(radius):
    rng = np.random.default_rng(1)
    for k in (1, 2, 3, 6, 10):
        for _ in range(25):
            values = rng.integers(-3, 4, size=k).astype(float) if rng.random() < 0.5 else rng.normal(size=k)
            e_hat, v_min, v_thr = unit_cost_terms(values, radius, threshold_index(k, radius))
            unit = np.ones((k, k)) - np.eye(k)
            assert e_hat + radius * (v_min - v_thr) == pytest.approx(lp_robust_expectation(values, unit, radius), abs=1e-9)


@pytest.mark.parametrize("radius", RADII + [2.0])
def test_tv_expectation_equals_capped_lp_and_grid(radius):
    rng = np.random.default_rng(2)
    for mode in ("partial", "identical", "disjoint"):
        for k in (2, 3, 6, 10):
            for _ in range(10):
                values = rng.normal(scale=10, size=k)
                siblings = random_discrete_beliefs(rng, k, 4, 8, mode)
                cost = sibling_tv(siblings)
                cost = np.ones((k, k)) - np.eye(k) if cost is None else cost
                spread = np.ptp(values)
                for eta_cap in (1e-3, 0.5 * spread + 1e-3, 10 * spread + 1):
                    value, eta, binding = tv_cost_expectation(values, cost, radius, eta_cap)
                    assert 0.0 <= eta <= eta_cap
                    assert value == pytest.approx(lp_robust_expectation(values, cost, radius, eta_cap), abs=1e-9)
                    grid = np.linspace(0, eta_cap, 2001)
                    dense = (values[None, None, :] + grid[:, None, None] * cost[None]).min(2).mean(1) - radius * grid
                    assert value >= dense.max() - 1e-9
                    uncapped = lp_robust_expectation(values, cost, radius)
                    assert binding == (value < uncapped - 1e-9)


def test_tv_reduces_to_closed_form_and_is_never_larger():
    rng = np.random.default_rng(3)
    for _ in range(200):
        k = int(rng.integers(2, 11))
        radius = float(rng.choice(RADII))
        values = rng.normal(scale=5, size=k)
        e_hat, v_min, v_thr = unit_cost_terms(values, radius, threshold_index(k, radius))
        closed = e_hat + radius * (v_min - v_thr)
        unit = np.ones((k, k)) - np.eye(k)
        cap = 10 * np.ptp(values) + 1
        assert tv_cost_expectation(values, unit, radius, cap)[0] == pytest.approx(closed, abs=1e-9)
        cost = np.clip(unit * rng.random((k, k)), 0, 1)
        cost = np.minimum(cost, cost.T)
        assert tv_cost_expectation(values, cost, radius, cap)[0] <= closed + 1e-9


def test_edge_cases():
    values = np.array([3.0, -1.0, 2.0])
    identical = np.zeros((3, 3))
    for radius in (0.0, 0.1, 0.9):
        assert tv_cost_expectation(values, identical, radius, 100.0)[0] == pytest.approx(-1.0)
    unit = np.ones((3, 3)) - np.eye(3)
    assert tv_cost_expectation(values, unit, 1.0, 100.0)[0] == pytest.approx(-1.0)
    assert tv_cost_expectation(values, unit, 0.0, 100.0)[0] == pytest.approx(values.mean())
    assert tv_cost_expectation(np.array([4.0]), np.zeros((1, 1)), 0.5, 1.0) == (4.0, 0.0, False)
    # tiny distance with a large value gap: the cap binds
    close = np.array([[0.0, 1e-3], [1e-3, 0.0]])
    value, eta, binding = tv_cost_expectation(np.array([0.0, 100.0]), close, 0.0, 1000.0)
    assert binding and eta == 1000.0 and value == pytest.approx(0.5 * (0.0 + 1.0))


def test_backups_do_not_touch_random_state():
    rng = np.random.default_rng(4)
    siblings = random_discrete_beliefs(rng, 5, 3, 6, "partial")
    np_state, py_state = np.random.get_state(), random.getstate()
    cost = sibling_tv(siblings)
    tv_cost_expectation(rng.normal(size=5), cost, 0.3, 50.0)
    unit_cost_terms(rng.normal(size=5), 0.3, threshold_index(5, 0.3))
    after = np.random.get_state()
    assert all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b for a, b in zip(np_state, after))
    assert random.getstate() == py_state
