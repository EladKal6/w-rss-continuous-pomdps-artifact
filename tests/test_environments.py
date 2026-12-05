"""Model laws of the six benchmarks: shared rewards, bounds, shift, likelihoods."""

import json
import pickle

import numpy as np
import pytest

from POMDPPlanners.core.belief import get_initial_belief
from robust_pomdp.study.environments import build_pair
from tests.conftest import STRESS


def rollout_states(env, episodes=30, steps=40, seed=0):
    """States visited by random-action rollouts of ``env`` (includes payout/absorbing states)."""
    np.random.seed(seed)
    states = []
    for _ in range(episodes):
        state = np.asarray(env.initial_state_dist().sample(1))[0]
        for _ in range(steps):
            states.append(np.asarray(state, dtype=float))
            action = int(np.random.randint(len(env.get_actions())))
            state = env.sample_next_state(state, action)
    return np.asarray(states)


def test_rewards_are_shared_and_bounded(env_key):
    pair = build_pair(env_key, STRESS[env_key], "world", reward_shift=False)
    states = rollout_states(pair.true)
    low, high = pair.reward_bounds
    for action in pair.true.get_actions():
        # Library rewards may be stochastic (e.g. obstacle hits); compare under identical draws.
        np.random.seed(11)
        rewards = pair.true.reward_batch(states, action)
        np.random.seed(11)
        assert np.array_equal(rewards, pair.nominal.reward_batch(states, action))
        np.random.seed(11)
        assert np.allclose(rewards[:50], [pair.true.reward(s, action) for s in states[:50]], rtol=0, atol=1e-12)
        assert np.all(rewards >= low - 1e-9) and np.all(rewards <= high + 1e-9)
        terminal = np.array([pair.true.is_terminal(s) for s in states])
        absorbing = getattr(pair.true, "absorbing_reward", lambda state: 0.0)
        expected = np.array([absorbing(s) for s in states[terminal]])
        assert np.array_equal(rewards[terminal], expected), "post-terminal reward must be the absorbing reward"


def test_reward_shift_is_an_exact_constant(env_key):
    plain = build_pair(env_key, STRESS[env_key], "world", reward_shift=False)
    shifted = build_pair(env_key, STRESS[env_key], "world", reward_shift=True)
    assert shifted.reward_offset == -plain.reward_bounds[0] and plain.reward_offset == 0.0
    states = rollout_states(plain.true)
    for action in plain.true.get_actions():
        np.random.seed(12)
        base = plain.true.reward_batch(states, action)
        np.random.seed(12)
        assert np.allclose(shifted.true.reward_batch(states, action), base + shifted.reward_offset, rtol=0, atol=1e-12)
        assert np.all(shifted.nominal.reward_batch(states, action) >= -1e-12)
        np.random.seed(12)
        assert shifted.true.reward(states[0], action) == pytest.approx(base[0] + shifted.reward_offset, abs=1e-12)
    assert shifted.true.reward_range[0] == pytest.approx(0.0)


def test_true_model_does_not_depend_on_the_level(env_key):
    """The Oracle is run once per environment; this is valid only if the true model is level free."""
    first = build_pair(env_key, {}, "world", reward_shift=True).true
    stress = build_pair(env_key, STRESS[env_key], "world", reward_shift=True).true
    states = rollout_states(first, episodes=5)
    for action in first.get_actions():
        np.random.seed(3)
        expected = first.sample_next_state_batch(states, action)
        observation = first.sample_observation(expected[0], action)
        np.random.seed(3)
        assert np.array_equal(expected, stress.sample_next_state_batch(states, action))
        assert np.array_equal(np.asarray(observation), np.asarray(stress.sample_observation(expected[0], action)))
        np.random.seed(4)
        rewards = first.reward_batch(states, action)
        np.random.seed(4)
        assert np.array_equal(rewards, stress.reward_batch(states, action))


def test_likelihoods_and_belief_updates_are_consistent(env_key):
    pair = build_pair(env_key, STRESS[env_key], "world", reward_shift=False)
    np.random.seed(0)
    belief = get_initial_belief(pair.true, n_particles=32)
    for env in (pair.true, pair.nominal):
        np.random.seed(5)
        next_states = env.sample_next_state_batch(np.asarray(belief.particles), 1)
        observation = env.sample_observation(next_states[0], 1)
        per_state = env.observation_log_probability_per_state(next_states, 1, observation)
        single = [env.observation_log_probability_single(s, 1, observation) for s in next_states]
        assert np.allclose(per_state, single)
        assert np.isfinite(per_state).any()
        updated = belief.update(1, observation, env)
        assert np.isclose(np.sum(updated.normalized_weights), 1.0)


def test_pickle_round_trip_preserves_sampling(env_key):
    pair = build_pair(env_key, STRESS[env_key], "world", reward_shift=True)
    states = rollout_states(pair.nominal, episodes=3)
    for env in (pair.true, pair.nominal):
        clone = pickle.loads(pickle.dumps(env))
        assert clone.config_id == env.config_id
        json.dumps(env.to_dict(), default=str)
        np.random.seed(31)
        expected = env.sample_next_state_batch(states, 1)
        np.random.seed(31)
        assert np.array_equal(expected, clone.sample_next_state_batch(states, 1))
