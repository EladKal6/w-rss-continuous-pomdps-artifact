"""Consistency of the racetrack tables: radius, normalisation, sampling, rewards, sensor, start, metrics."""

import numpy as np
import pytest

from robust_pomdp.envs import racetrack as rt
from robust_pomdp.study.environments import build_pair

@pytest.fixture(scope="module")
def pair():
    return build_pair("racetrack", {"delta_t": 0.36}, "w", reward_shift=False)


def test_radius_equals_the_maximum_over_dense_rows(pair):
    true, nominal = pair.true, pair.nominal
    rng = np.random.default_rng(0)
    states = np.concatenate([rng.choice(true.n_states, 1500, replace=False), np.arange(true.crash_base, true.n_states)])
    largest = 0.0
    for s in states:
        for a in range(9):
            tv = 0.5 * np.abs(true.transition_probabilities(s, a) - nominal.transition_probabilities(s, a)).sum()
            assert tv == pytest.approx(0.36 * float(true.intended[s, a] != true.failed[s]), abs=1e-12)
            largest = max(largest, tv)
    assert largest == pytest.approx(pair.calibration.rho_transition, abs=1e-12)


def test_rows_are_normalised_and_crashes_restart_uniformly(pair):
    env = pair.true
    rng = np.random.default_rng(1)
    for s in rng.choice(env.n_states, 300, replace=False):
        for a in range(9):
            row = env.transition_probabilities(s, a)
            assert row.sum() == pytest.approx(1.0, abs=1e-12)
            if env.intended[s, a] == rt.CRASH and env.failed[s] != rt.CRASH:
                assert np.allclose(row[env.crash_base:env.finished], (1 - 0.46) / 6)
    finished = env.finished
    assert all(env.intended[finished] == finished) and env.failed[finished] == finished
    assert env.is_terminal(np.array([finished])) and env.absorbing_reward(np.array([finished])) == 0.0


def test_sampling_matches_the_probabilities(pair):
    env = pair.true
    layout = env.layout
    cell = (2, 10)  # moving right at speed 3: success lands on (2, 14) at speed 4, failure on (2, 13)
    s = layout.cells.index(cell) * 25 + 3 * 5 + 0
    action = rt.ACTIONS.index((1, 0))
    np.random.seed(3)
    samples = env.sample_next_state_batch(np.full((20000, 1), float(s)), action)[:, 0].astype(int)
    row = env.transition_probabilities(s, action)
    for target in np.flatnonzero(row):
        assert np.mean(samples == target) == pytest.approx(row[target], abs=0.015)


def test_rewards_and_sensor(pair):
    env = pair.true
    layout = env.layout
    for s in (0, 1234, env.crash_base, env.crash_base + 5):
        cell = layout.cells[env.cell[s]]
        assert env.R[s] == pytest.approx(-1 - 0.2 * layout.distance[cell])
    assert pair.reward_bounds == (-1 - 0.2 * 39, 0.0)
    assert np.allclose(env.Z.sum(axis=1), 1.0)
    row = env.Z[15 * 17 + 4]
    assert row[15 * 17 + 4] == pytest.approx(0.95) and row[14 * 17 + 4] == pytest.approx(0.0125)
    corner = env.Z[31 * 17 + 3]  # bottom row: the neighbour below is reported as the own cell
    assert corner[31 * 17 + 3] == pytest.approx(0.9625)
    assert np.array_equal(pair.true.Z, pair.nominal.Z) and np.array_equal(pair.true.R, pair.nominal.R)


def test_initial_state_is_the_start_line(pair):
    env = pair.true
    states = env.initial_state_dist().sample(120)[:, 0].astype(int)
    cells = {env.layout.cells[env.cell[s]] for s in states}
    assert cells == set(env.layout.start) and not env.velocity[states].any() and not env.is_crash[states].any()


def test_episode_metrics_count_crashes_and_finish(pair):
    from types import SimpleNamespace
    env = pair.true
    start = env.initial_state_dist().sample(1)[0]
    crash, done = np.array([float(env.crash_base + 2)]), np.array([float(env.finished)])
    steps = [SimpleNamespace(state=None, action=None, next_state=start),
             SimpleNamespace(state=start, action=4, next_state=crash),
             SimpleNamespace(state=crash, action=4, next_state=crash),
             SimpleNamespace(state=crash, action=4, next_state=done)]
    metrics = env.episode_metrics(SimpleNamespace(history=steps))
    assert metrics == {"catastrophe_rate": 1.0, "catastrophe_count": 2, "success_rate": 1.0}
