"""Shared base for the finite benchmarks (CliffWalking and Racetrack).

They draw every random number from the global NumPy stream, which the simulator
seeds per episode, so no native generator has to be reseeded.

Conventions shared with the other benchmarks:

* integer actions ``0 .. n_actions - 1``;
* rewards are shared exactly by the true and the nominal model and shifted by a
  constant ``reward_offset``;
* once ``is_terminal`` holds, the state is absorbing. Absorbing states pay
  ``absorbing_reward(state)`` (unshifted) at every remaining step; the
  harness pads finished episodes to the full horizon with that value.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Tuple

import numpy as np

from POMDPPlanners.core.environment import DiscreteActionsEnvironment, SpaceInfo, SpaceType
from robust_pomdp.envs._benchmark_common import PursuitMetricsMixin
from robust_pomdp.envs.native_adapter import add_offset

__all__ = ["LibraryAdapter", "add_offset"]


class LibraryAdapter(PursuitMetricsMixin, DiscreteActionsEnvironment):
    """Integer-action benchmark with an analytic reward range and an offset.

    Args:
        name: environment name; it enters the simulator's per-episode seed.
        specification: JSON-compatible parameters, used only for identity.
        discount_factor: discount of the benchmark.
        reward_bounds: analytic ``(min, max)`` of the unshifted reward.
        reward_offset: constant added to every reward.
        observation_space: ``SpaceType`` of the observations.
    """

    n_actions: int = 0

    def __init__(self, name: str, specification: dict, discount_factor: float,
                 reward_bounds: Tuple[float, float], reward_offset: float, observation_space: SpaceType):
        self.specification = dict(specification)
        self.reward_offset = float(reward_offset)
        self.reward_bounds = (float(reward_bounds[0]), float(reward_bounds[1]))
        super().__init__(discount_factor=float(discount_factor), name=name,
                         space_info=SpaceInfo(action_space=SpaceType.DISCRETE, observation_space=observation_space),
                         reward_range=(self.reward_bounds[0] + self.reward_offset,
                                       self.reward_bounds[1] + self.reward_offset))

    # --- identity ----------------------------------------------------------------

    @property
    def config_id(self):
        payload = {"class": f"{type(self).__module__}.{type(self).__name__}", "name": self.name,
                   "specification": self.specification, "reward_offset": self.reward_offset}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def to_dict(self):
        return {"class": f"{type(self).__module__}.{type(self).__name__}", "module": type(self).__module__,
                "params": {"specification": self.specification, "name": self.name,
                           "reward_offset": self.reward_offset},
                "config_id": self.config_id}

    # --- actions and observations --------------------------------------------------

    def get_actions(self):
        return list(range(self.n_actions))

    def hash_action(self, action):
        return int(action)

    def hash_observation(self, observation):
        return tuple(np.asarray(observation, dtype=float).ravel().tolist())

    def is_equal_observation(self, left, right):
        return np.array_equal(np.asarray(left), np.asarray(right))

    # --- single-sample helpers built on the batch methods --------------------------

    def sample_next_state(self, state, action, n_samples=1):
        result = self.sample_next_state_batch(np.repeat(np.asarray(state, dtype=float)[None, :], n_samples, axis=0),
                                              action)
        return result[0] if n_samples == 1 else result

    def reward(self, state, action):
        return float(self.reward_batch(np.asarray(state, dtype=float)[None, :], action)[0])

    def observation_log_probability(self, next_state, action, observations):
        state = np.asarray(next_state, dtype=float)[None, :]
        return np.array([self.observation_log_probability_per_state(state, action, o)[0]
                         for o in self._observation_rows(observations)])

    def observation_log_probability_single(self, next_state, action, observation):
        return float(self.observation_log_probability_per_state(
            np.asarray(next_state, dtype=float)[None, :], action, observation)[0])

    def _observation_rows(self, observations) -> list[Any]:
        return list(observations)

    # --- absorbing states -------------------------------------------------------------

    def absorbing_reward(self, state) -> float:
        """Unshifted reward paid at every step after the episode stopped in ``state``."""
        return 0.0
