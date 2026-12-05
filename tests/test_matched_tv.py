"""Matched TV between sibling particle beliefs (``ground_cost="tv_match"``)."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from robust_pomdp.planners.robust_backup import sibling_matched_tv, sibling_tv


def belief(states, weights):
    weights = np.asarray(weights, dtype=float)
    states = np.asarray(states, dtype=float).reshape(len(weights), -1)
    return SimpleNamespace(particles=states, normalized_weights=weights / weights.sum())


def brute_force(x, y):
    """min over permutations of the index-coupled TV; both beliefs padded to equal size with zero weights."""
    (sx, wx), (sy, wy) = x, y
    n = max(len(wx), len(wy))
    sx = list(map(tuple, sx)) + [("pad-x", i) for i in range(n - len(wx))]
    sy = list(map(tuple, sy)) + [("pad-y", i) for i in range(n - len(wy))]
    wx = list(wx) + [0.0] * (n - len(wx))
    wy = list(wy) + [0.0] * (n - len(wy))
    best = np.inf
    for perm in itertools.permutations(range(n)):
        total = 0.0
        for i, j in enumerate(perm):
            total += abs(wx[i] - wy[j]) if sx[i] == sy[j] else wx[i] + wy[j]
        best = min(best, total / 2)
    return best


def as_pair(b):
    w = np.asarray(b.normalized_weights, dtype=float)
    return np.asarray(b.particles, dtype=float).reshape(len(w), -1), w


def test_example_from_the_paper():
    # X = {(A,1/2),(D,1/4),(D,1/4)}, Y = {(A,1/4),(A,1/4),(D,1/2)}: same distribution, matched TV 1/2.
    x = belief([[0], [1], [1]], [0.5, 0.25, 0.25])
    y = belief([[0], [0], [1]], [0.25, 0.25, 0.5])
    plain = sibling_tv([x, y])
    matched = sibling_matched_tv([x, y])
    assert plain[0, 1] == pytest.approx(0.0, abs=1e-12)
    assert matched[0, 1] == pytest.approx(0.5)


def test_disjoint_siblings_return_none():
    x = belief([[0], [1]], [0.5, 0.5])
    y = belief([[2], [3]], [0.3, 0.7])
    assert sibling_matched_tv([x, y]) is None


def test_equals_plain_tv_without_repeated_states():
    rng = np.random.default_rng(0)
    for _ in range(200):
        k = rng.integers(2, 6)
        sibs = []
        for _ in range(k):
            states = rng.choice(12, size=rng.integers(1, 7), replace=False)
            sibs.append(belief(states[:, None], rng.random(states.size) + 0.01))
        plain, matched = sibling_tv(sibs), sibling_matched_tv(sibs)
        if plain is None:
            assert matched is None
        else:
            np.testing.assert_allclose(matched, plain, atol=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_matches_brute_force_and_is_a_metric(seed):
    rng = np.random.default_rng(seed)
    for _ in range(60):
        k = 3
        sibs = []
        for _ in range(k):
            c = rng.integers(1, 6)
            states = rng.integers(0, 3, size=c)                      # few states: many repeats
            w = rng.random(c) + 0.01
            if rng.random() < 0.3:
                w = np.ones(c)                                       # equal weights
            sibs.append(belief(states[:, None], w))
        matched = sibling_matched_tv(sibs)
        plain = sibling_tv(sibs)
        if matched is None:
            assert plain is None
            continue
        pairs = [as_pair(b) for b in sibs]
        for i in range(k):
            assert matched[i, i] == 0.0
            for j in range(k):
                assert matched[i, j] == pytest.approx(matched[j, i])
                if i != j:
                    assert matched[i, j] == pytest.approx(brute_force(pairs[i], pairs[j]), abs=1e-12)
                    assert matched[i, j] >= plain[i, j] - 1e-12
                for m in range(k):
                    assert matched[i, m] <= matched[i, j] + matched[j, m] + 1e-12


def test_multidimensional_states_and_weight_normalisation():
    x = belief([[0.5, 1.0], [0.5, 1.0], [2.0, -0.0]], [2, 2, 4])
    y = belief([[0.5, 1.0], [2.0, 0.0], [2.0, 0.0]], [1, 1, 2])
    # x: state u with weights (1/4, 1/4), state v with 1/2; y: u with 1/4, v with (1/4, 1/2).
    # Best pairing: u: 1/4-1/4 (0) + unpaired 1/4; v: 1/2-1/2 (0) + unpaired 1/4; total 1/2 -> 1/4,
    # equal to the plain TV between (1/2, 1/2) and (1/4, 3/4); -0.0 and 0.0 are the same state.
    assert sibling_matched_tv([x, y])[0, 1] == pytest.approx(0.25)
    assert sibling_tv([x, y])[0, 1] == pytest.approx(0.25)
