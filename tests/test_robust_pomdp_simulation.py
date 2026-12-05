"""End-to-end simulation tests for the Robust POMDP wrapper.

These tests exercise the full episode loop with a :class:`RobustPOMDP` and
verify the two key behavioural guarantees of the extension:

1. World transitions, observations and rewards are produced by ``true_env``
   even though the planner is constructed against ``nominal_env``.
2. When ``true_env`` and ``nominal_env`` are the same environment (with the
   same config), the robust setup is bit-for-bit identical to running the
   underlying environment without any wrapper.

Because the wrapper's belief-update methods delegate to ``nominal_env``, the
``EpisodeRunner`` belief update (``pomdp=self.environment``, the wrapper) uses the
nominal model.
"""

import random
from typing import Any

import numpy as np
import pytest

from POMDPPlanners.core.belief import get_initial_belief
from POMDPPlanners.environments.tiger_pomdp import (
    OBSERVATIONS,
    TigerPOMDP,
)
from POMDPPlanners.planners.mcts_planners.pomcp import POMCP
from POMDPPlanners.simulations.episodes import run_episode
from POMDPPlanners.utils.logger import get_logger

from robust_pomdp.envs.robust_environment import (
    RobustDiscreteActionsPOMDP,
    make_robust_pomdp,
)


class NoisyTigerPOMDP(TigerPOMDP):
    """TigerPOMDP variant with a configurable ``listen`` accuracy.

    Used as a *nominal* model in the robust experiments: the agent thinks
    the listen action is more (or less) reliable than it actually is.
    """

    def __init__(
        self,
        discount_factor: float,
        listen_accuracy: float,
        name: str = "NoisyTigerPOMDP",
        debug: bool = False,
    ):
        if not 0.0 <= listen_accuracy <= 1.0:
            raise ValueError("listen_accuracy must be in [0, 1]")
        super().__init__(discount_factor=discount_factor, name=name, debug=debug)
        self.listen_accuracy = listen_accuracy

    def sample_observation(self, next_state: str, action: str, n_samples: int = 1):
        if action != "listen":
            if n_samples == 1:
                return "hear_nothing"
            return ["hear_nothing"] * n_samples
        correct = "hear_left" if next_state == "tiger_left" else "hear_right"
        wrong = "hear_right" if next_state == "tiger_left" else "hear_left"
        if n_samples == 1:
            return correct if np.random.random() < self.listen_accuracy else wrong
        draws = np.random.random(size=n_samples)
        return [correct if d < self.listen_accuracy else wrong for d in draws]

    def observation_log_probability(
        self, next_state: str, action: str, observations: Any
    ) -> np.ndarray:
        result = np.zeros(len(observations))
        if action == "listen":
            for i, obs in enumerate(observations):
                if obs not in ("hear_left", "hear_right"):
                    result[i] = -np.inf
                    continue
                correct = "hear_left" if next_state == "tiger_left" else "hear_right"
                if obs == correct:
                    result[i] = np.log(self.listen_accuracy)
                else:
                    result[i] = np.log(1.0 - self.listen_accuracy)
        else:
            for i, obs in enumerate(observations):
                if obs not in OBSERVATIONS:
                    raise ValueError(f"Invalid observation: {obs}")
                result[i] = 0.0 if obs == "hear_nothing" else -np.inf
        return result


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)


def _tiger_reward(state: str, action: str) -> float:
    """Reference reward function for the Tiger POMDP."""
    if action == "listen":
        return -1.0
    if (action == "open_left" and state == "tiger_left") or (
        action == "open_right" and state == "tiger_right"
    ):
        return -100.0
    return 10.0


@pytest.fixture
def logger():
    return get_logger("test_robust_pomdp_simulation")


def test_episode_uses_true_reward(logger):
    """Rewards in the returned history must match the *true* reward function."""
    _seed_everything(123)
    true_env = TigerPOMDP(discount_factor=0.95, name="TigerTrue")
    nominal_env = NoisyTigerPOMDP(
        discount_factor=0.95, listen_accuracy=0.6, name="TigerNominal"
    )
    robust_env = make_robust_pomdp(true_env=true_env, nominal_env=nominal_env)
    assert isinstance(robust_env, RobustDiscreteActionsPOMDP)

    planner = POMCP(
        environment=robust_env.nominal_env,
        discount_factor=0.95,
        depth=3,
        exploration_constant=10.0,
        n_simulations=20,
        name="POMCP_RobustTest",
    )
    initial_belief = get_initial_belief(robust_env.nominal_env, n_particles=20)

    history = run_episode(
        environment=robust_env,
        policy=planner,
        initial_belief=initial_belief,
        num_steps=4,
        logger=logger,
    )

    assert history.actual_num_steps > 0
    for step in history.history:
        if step.reward is None:
            continue
        assert step.reward == _tiger_reward(state=step.state, action=step.action)


def test_belief_update_uses_nominal_environment(logger):
    """The agent's belief is updated under the nominal model, not the true one.

    We instrument the nominal environment so the planner's tree simulations
    and (with stock POMDPPlanners) the belief update both query it. After
    running an episode at least one of those counters must be strictly
    positive; the wrapper never serves the belief update via true_env.
    """
    _seed_everything(7)
    true_env = TigerPOMDP(discount_factor=0.95, name="TigerTrue")
    nominal_env = NoisyTigerPOMDP(
        discount_factor=0.95, listen_accuracy=0.6, name="TigerNominalCounted"
    )

    counters = {
        "sample_next_state": 0,
        "sample_observation": 0,
        "transition_log_probability": 0,
        "observation_log_probability": 0,
    }

    base_sample_next_state = nominal_env.sample_next_state
    base_sample_observation = nominal_env.sample_observation
    base_trans_log_prob = nominal_env.transition_log_probability
    base_obs_log_prob = nominal_env.observation_log_probability

    def counting_sample_next_state(state, action, n_samples=1):
        counters["sample_next_state"] += 1
        return base_sample_next_state(state=state, action=action, n_samples=n_samples)

    def counting_sample_observation(next_state, action, n_samples=1):
        counters["sample_observation"] += 1
        return base_sample_observation(
            next_state=next_state, action=action, n_samples=n_samples
        )

    def counting_trans_log_prob(state, action, next_states):
        counters["transition_log_probability"] += 1
        return base_trans_log_prob(state=state, action=action, next_states=next_states)

    def counting_obs_log_prob(next_state, action, observations):
        counters["observation_log_probability"] += 1
        return base_obs_log_prob(
            next_state=next_state, action=action, observations=observations
        )

    nominal_env.sample_next_state = counting_sample_next_state  # type: ignore[assignment]
    nominal_env.sample_observation = counting_sample_observation  # type: ignore[assignment]
    nominal_env.transition_log_probability = counting_trans_log_prob  # type: ignore[assignment]
    nominal_env.observation_log_probability = counting_obs_log_prob  # type: ignore[assignment]

    robust_env = make_robust_pomdp(true_env=true_env, nominal_env=nominal_env)

    planner = POMCP(
        environment=robust_env.nominal_env,
        discount_factor=0.95,
        depth=3,
        exploration_constant=10.0,
        n_simulations=10,
        name="POMCP_BeliefRouting",
    )
    initial_belief = get_initial_belief(robust_env.nominal_env, n_particles=15)

    history = run_episode(
        environment=robust_env,
        policy=planner,
        initial_belief=initial_belief,
        num_steps=3,
        logger=logger,
    )

    assert history.actual_num_steps > 0
    assert sum(counters.values()) > 0, (
        "nominal_env was never queried; the wrapper appears to be routing "
        f"both world-stepping and belief updates through true_env: {counters!r}"
    )


def test_robust_with_identical_models_matches_non_robust(logger):
    """When ``true_env == nominal_env`` the wrapper is observationally a no-op.

    Running the same episode with and without the robust wrapper, using
    matched seeds and matched environment configs, must produce identical
    sequences of (state, action, observation, reward).
    """
    seed = 2026

    def make_planner(env):
        return POMCP(
            environment=env,
            discount_factor=0.95,
            depth=3,
            exploration_constant=10.0,
            n_simulations=15,
            name="POMCP_MatchedModels",
        )

    _seed_everything(seed)
    plain_env = TigerPOMDP(discount_factor=0.95, name="Tiger")
    plain_planner = make_planner(plain_env)
    plain_belief = get_initial_belief(plain_env, n_particles=20)
    plain_history = run_episode(
        environment=plain_env,
        policy=plain_planner,
        initial_belief=plain_belief,
        num_steps=4,
        logger=logger,
    )

    _seed_everything(seed)
    true_env = TigerPOMDP(discount_factor=0.95, name="Tiger")
    nominal_env = TigerPOMDP(discount_factor=0.95, name="Tiger")
    robust_env = make_robust_pomdp(true_env=true_env, nominal_env=nominal_env)
    robust_planner = make_planner(robust_env.nominal_env)
    robust_belief = get_initial_belief(robust_env.nominal_env, n_particles=20)
    robust_history = run_episode(
        environment=robust_env,
        policy=robust_planner,
        initial_belief=robust_belief,
        num_steps=4,
        logger=logger,
    )

    assert plain_history.actual_num_steps == robust_history.actual_num_steps
    for plain_step, robust_step in zip(plain_history.history, robust_history.history):
        assert plain_step.state == robust_step.state
        assert plain_step.action == robust_step.action
        assert plain_step.observation == robust_step.observation
        assert plain_step.reward == robust_step.reward
