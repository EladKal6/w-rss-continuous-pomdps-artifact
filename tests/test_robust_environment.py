"""Tests for the RobustPOMDP wrapper environments.

These tests cover:
- Construction validation (type and consistency checks)
- **Split** delegation: world-stepping methods -> ``true_env`` and
  belief-update methods -> ``nominal_env``
- Exposure of ``nominal_env`` as a regular attribute
- ``to_dict``/``from_dict`` round-trip
- Factory dispatch between the generic and discrete-actions wrappers
"""

import random
from collections.abc import Hashable
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pytest

from POMDPPlanners.core.distributions import Distribution
from POMDPPlanners.core.environment import (
    DiscreteActionsEnvironment,
    Environment,
    SpaceInfo,
    SpaceType,
)
from POMDPPlanners.environments.tiger_pomdp import TigerPOMDP

from robust_pomdp.envs.robust_environment import (
    RobustDiscreteActionsPOMDP,
    RobustPOMDP,
    make_robust_pomdp,
)

np.random.seed(42)
random.seed(42)


class _FixedDist(Distribution):
    def __init__(self, value):
        self.value = value

    def sample(self, n_samples: int = 1):
        return [self.value] * n_samples

    def probability(self, values):
        return np.array([1.0 if v == self.value else 0.0 for v in values])


class _MockEnv(DiscreteActionsEnvironment):
    """Minimal discrete-actions environment whose models are tagged.

    Each ``_MockEnv`` instance returns an ``observation`` and ``next_state``
    that include its own ``tag`` so tests can verify which sub-environment
    a delegated call hits.
    """

    def __init__(
        self,
        tag: str,
        discount_factor: float = 0.95,
        action_space: SpaceType = SpaceType.DISCRETE,
        observation_space: SpaceType = SpaceType.DISCRETE,
        reward_value: float = 1.0,
        reward_range: Optional[tuple] = (-1.0, 1.0),
        terminal: bool = False,
        output_dir: Optional[Path] = None,
        debug: bool = False,
    ):
        space_info = SpaceInfo(action_space=action_space, observation_space=observation_space)
        super().__init__(
            discount_factor=discount_factor,
            name=f"MockEnv_{tag}",
            space_info=space_info,
            reward_range=reward_range,
            output_dir=output_dir,
            debug=debug,
        )
        self.tag = tag
        self.reward_value = reward_value
        self.terminal = terminal

    def sample_next_state(self, state: Any, action: Any, n_samples: int = 1):
        next_state = f"{self.tag}_next"
        if n_samples == 1:
            return next_state
        return [next_state] * n_samples

    def sample_observation(self, next_state: Any, action: Any, n_samples: int = 1):
        observation = f"{self.tag}_obs"
        if n_samples == 1:
            return observation
        return [observation] * n_samples

    def sample_next_state_batch(self, states: Any, action: Any):
        return [f"{self.tag}_next" for _ in range(len(states))]

    def transition_log_probability(self, state: Any, action: Any, next_states: Any) -> np.ndarray:
        target = f"{self.tag}_next"
        return np.array(
            [0.0 if ns == target else -np.inf for ns in next_states], dtype=float
        )

    def observation_log_probability(
        self, next_state: Any, action: Any, observations: Any
    ) -> np.ndarray:
        target = f"{self.tag}_obs"
        return np.array(
            [0.0 if o == target else -np.inf for o in observations], dtype=float
        )

    def reward(self, state, action) -> float:
        return self.reward_value

    def is_terminal(self, state) -> bool:
        return self.terminal

    def initial_state_dist(self) -> Distribution:
        return _FixedDist(f"{self.tag}_initial_state")

    def initial_observation_dist(self) -> Distribution:
        return _FixedDist(f"{self.tag}_initial_obs")

    def is_equal_observation(self, observation1, observation2) -> bool:
        return observation1 == observation2

    def hash_action(self, action: Any) -> Hashable:
        return action

    def get_actions(self) -> List[Any]:
        return [f"{self.tag}_a", f"{self.tag}_b"]


def test_constructor_rejects_non_environment():
    """Passing non-Environment arguments raises TypeError."""
    env = _MockEnv("E")
    with pytest.raises(TypeError):
        RobustPOMDP(true_env="not_an_env", nominal_env=env)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        RobustPOMDP(true_env=env, nominal_env=42)  # type: ignore[arg-type]


def test_constructor_rejects_mismatched_space_info():
    """Mismatched action/observation space types raise ValueError."""
    true_env = _MockEnv("T", action_space=SpaceType.DISCRETE)
    nominal_env = _MockEnv("N", action_space=SpaceType.CONTINUOUS)
    with pytest.raises(ValueError):
        RobustPOMDP(true_env=true_env, nominal_env=nominal_env)


def test_constructor_rejects_mismatched_discount_factor():
    """Mismatched discount factors raise ValueError."""
    true_env = _MockEnv("T", discount_factor=0.9)
    nominal_env = _MockEnv("N", discount_factor=0.99)
    with pytest.raises(ValueError):
        RobustPOMDP(true_env=true_env, nominal_env=nominal_env)


def test_world_stepping_delegates_to_true_env():
    """World-stepping methods delegate to ``true_env``, not ``nominal_env``."""
    true_env = _MockEnv("T", reward_value=7.0, terminal=True)
    nominal_env = _MockEnv("N", reward_value=-3.0, terminal=False)
    robust = RobustPOMDP(true_env=true_env, nominal_env=nominal_env)

    assert robust.sample_next_state(state="s", action="a") == "T_next"
    assert robust.sample_observation(next_state="s", action="a") == "T_obs"
    assert robust.reward(state="s", action="a") == 7.0
    assert robust.is_terminal(state="s") is True
    assert robust.initial_state_dist().sample()[0] == "T_initial_state"
    assert robust.initial_observation_dist().sample()[0] == "T_initial_obs"


def test_multi_sample_next_state_delegates_to_true_env():
    """``sample_next_state`` with ``n_samples > 1`` is a world method -> true_env."""
    true_env = _MockEnv("T")
    nominal_env = _MockEnv("N")
    robust = RobustPOMDP(true_env=true_env, nominal_env=nominal_env)

    samples = robust.sample_next_state(state="s", action="a", n_samples=3)
    assert samples == ["T_next", "T_next", "T_next"]


def test_reward_batch_delegates_to_true_env():
    """``reward_batch`` is a world method -> true_env."""
    true_env = _MockEnv("T", reward_value=2.5)
    nominal_env = _MockEnv("N", reward_value=-1.5)
    robust = RobustPOMDP(true_env=true_env, nominal_env=nominal_env)
    rewards = robust.reward_batch(states=["s1", "s2", "s3"], action="a")
    assert np.allclose(rewards, [2.5, 2.5, 2.5])


def test_belief_update_methods_delegate_to_nominal_env():
    """The belief-update method set delegates to ``nominal_env``.

    This is the core of the patch-free design: ``sample_next_state_batch``
    and the log-probability methods (what ``belief.update`` calls) must hit
    the *nominal* model, while the world-stepping methods hit the true one.
    """
    true_env = _MockEnv("T")
    nominal_env = _MockEnv("N")
    robust = RobustPOMDP(true_env=true_env, nominal_env=nominal_env)

    # Particle-filter propagation -> nominal.
    assert robust.sample_next_state_batch(states=["s1", "s2"], action="a") == [
        "N_next",
        "N_next",
    ]

    # transition_log_probability -> nominal: only "N_next" has log-prob 0.
    trans_logp = robust.transition_log_probability(
        state="s", action="a", next_states=["T_next", "N_next"]
    )
    assert trans_logp[0] == -np.inf
    assert trans_logp[1] == 0.0

    # observation_log_probability -> nominal: only "N_obs" has log-prob 0.
    obs_logp = robust.observation_log_probability(
        next_state="ns", action="a", observations=["T_obs", "N_obs"]
    )
    assert obs_logp[0] == -np.inf
    assert obs_logp[1] == 0.0


def test_hash_action_and_observation_delegate_to_true_env():
    """The wrapper inherits ``hash_action`` / ``hash_observation`` from ``true_env``."""
    true_env = _MockEnv("T")
    nominal_env = _MockEnv("N")
    robust = RobustPOMDP(true_env=true_env, nominal_env=nominal_env)
    assert robust.hash_action("listen") == "listen"
    assert robust.hash_observation("hear_left") == "hear_left"


def test_nominal_env_is_exposed_as_attribute():
    """``true_env`` and ``nominal_env`` are the exact instances supplied."""
    true_env = _MockEnv("T")
    nominal_env = _MockEnv("N")
    robust = RobustPOMDP(true_env=true_env, nominal_env=nominal_env)
    assert robust.true_env is true_env
    assert robust.nominal_env is nominal_env


def test_space_info_and_discount_match_true_env():
    """The wrapper inherits ``space_info``, ``discount_factor`` and ``reward_range``."""
    true_env = _MockEnv("T", discount_factor=0.95, reward_range=(-5.0, 5.0))
    nominal_env = _MockEnv("N", discount_factor=0.95, reward_range=(-5.0, 5.0))
    robust = RobustPOMDP(true_env=true_env, nominal_env=nominal_env)
    assert robust.space_info == true_env.space_info
    assert robust.discount_factor == 0.95
    assert robust.reward_range == (-5.0, 5.0)


def test_factory_returns_discrete_subclass_for_discrete_envs():
    """``make_robust_pomdp`` selects the discrete wrapper when applicable."""
    true_env = _MockEnv("T")
    nominal_env = _MockEnv("N")
    robust = make_robust_pomdp(true_env=true_env, nominal_env=nominal_env)
    assert isinstance(robust, RobustDiscreteActionsPOMDP)
    assert isinstance(robust, RobustPOMDP)
    assert robust.get_actions() == ["T_a", "T_b"]


def test_factory_returns_generic_for_non_discrete_actions_env():
    """When neither env is a DiscreteActionsEnvironment the generic wrapper is used."""

    class _GenericEnv(Environment):
        def __init__(self, tag):
            super().__init__(
                discount_factor=0.9,
                name=f"Generic_{tag}",
                space_info=SpaceInfo(
                    action_space=SpaceType.CONTINUOUS,
                    observation_space=SpaceType.CONTINUOUS,
                ),
            )
            self.tag = tag

        def sample_next_state(self, state, action, n_samples=1):
            ns = f"{self.tag}_next"
            return ns if n_samples == 1 else [ns] * n_samples

        def sample_observation(self, next_state, action, n_samples=1):
            o = f"{self.tag}_obs"
            return o if n_samples == 1 else [o] * n_samples

        def transition_log_probability(self, state, action, next_states):
            return np.zeros(len(next_states))

        def observation_log_probability(self, next_state, action, observations):
            return np.zeros(len(observations))

        def reward(self, state, action):
            return 0.0

        def is_terminal(self, state):
            return False

        def initial_state_dist(self):
            return _FixedDist(f"{self.tag}_init")

        def initial_observation_dist(self):
            return _FixedDist(f"{self.tag}_init_obs")

        def is_equal_observation(self, observation1, observation2):
            return observation1 == observation2

        def hash_action(self, action):
            return action

    robust = make_robust_pomdp(true_env=_GenericEnv("T"), nominal_env=_GenericEnv("N"))
    assert isinstance(robust, RobustPOMDP)
    assert not isinstance(robust, RobustDiscreteActionsPOMDP)


def test_discrete_subclass_validates_inputs():
    """RobustDiscreteActionsPOMDP rejects non-discrete-action envs."""

    class _ContEnv(Environment):
        def __init__(self):
            super().__init__(
                discount_factor=0.95,
                name="ContEnv",
                space_info=SpaceInfo(
                    action_space=SpaceType.CONTINUOUS,
                    observation_space=SpaceType.CONTINUOUS,
                ),
            )

        def sample_next_state(self, state, action, n_samples=1):
            raise NotImplementedError

        def sample_observation(self, next_state, action, n_samples=1):
            raise NotImplementedError

        def transition_log_probability(self, state, action, next_states):
            raise NotImplementedError

        def observation_log_probability(self, next_state, action, observations):
            raise NotImplementedError

        def reward(self, state, action):
            return 0.0

        def is_terminal(self, state):
            return False

        def initial_state_dist(self):
            raise NotImplementedError

        def initial_observation_dist(self):
            raise NotImplementedError

        def is_equal_observation(self, observation1, observation2):
            return False

        def hash_action(self, action):
            return tuple(action) if hasattr(action, "__iter__") else action

    cont_env = _ContEnv()
    discrete_env = _MockEnv("D")
    with pytest.raises(TypeError):
        RobustDiscreteActionsPOMDP(true_env=cont_env, nominal_env=discrete_env)  # type: ignore[arg-type]


def test_round_trip_serialization_with_tiger():
    """``to_dict``/``from_dict`` preserves both sub-environments."""
    true_env = TigerPOMDP(discount_factor=0.95, name="TigerTrue")
    nominal_env = TigerPOMDP(discount_factor=0.95, name="TigerNominal")
    robust = make_robust_pomdp(true_env=true_env, nominal_env=nominal_env, name="TigerRobust")

    data = robust.to_dict()
    assert data["params"]["true_env"]["params"]["name"] == "TigerTrue"
    assert data["params"]["nominal_env"]["params"]["name"] == "TigerNominal"

    restored = RobustPOMDP.from_dict(data)
    assert isinstance(restored, RobustDiscreteActionsPOMDP)
    assert restored.true_env.name == "TigerTrue"
    assert restored.nominal_env.name == "TigerNominal"
    assert restored.discount_factor == 0.95
    assert restored.config_id == robust.config_id


def test_config_id_is_stable_and_distinguishes_robust_from_true():
    """The config_id is deterministic and includes the nominal env."""
    true_env = TigerPOMDP(discount_factor=0.95, name="TigerTrue")
    nominal_env_a = TigerPOMDP(discount_factor=0.95, name="TigerNominal")
    nominal_env_b = TigerPOMDP(discount_factor=0.95, name="OtherNominal")

    robust_a = make_robust_pomdp(true_env=true_env, nominal_env=nominal_env_a)
    robust_a_again = make_robust_pomdp(true_env=true_env, nominal_env=nominal_env_a)
    robust_b = make_robust_pomdp(true_env=true_env, nominal_env=nominal_env_b)

    assert robust_a.config_id == robust_a_again.config_id
    assert robust_a.config_id != robust_b.config_id
    assert robust_a.config_id != true_env.config_id
