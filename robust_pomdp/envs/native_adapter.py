"""Discrete-action adapter around POMDPPlanners environments with C++ kernels.

The compiled SafetyAnt kernel owns a private random generator. Before every
native sampling call the adapter draws one seed from the episode's NumPy stream
and hands it to the kernel, so a run is reproducible from the episode seed and
the outer NumPy stream advances identically for every planner.
"""

from __future__ import annotations

import hashlib
import importlib
import json

import numpy as np

from POMDPPlanners.core.environment import DiscreteActionsEnvironment
from robust_pomdp.envs._benchmark_common import PursuitMetricsMixin


def add_offset(values, offset: float):
    """Shift rewards by a constant; a zero offset leaves values untouched (bit for bit)."""
    return values + offset if offset else values


class NativeAdapter(PursuitMetricsMixin, DiscreteActionsEnvironment):
    """Integer actions over a native environment ``base``.

    Args:
        base: the wrapped POMDPPlanners environment (true or nominal model).
        name: environment name; it enters the simulator's per-episode seed.
        specification: JSON-compatible parameters, used only for identity.
        reward_offset: constant added to every reward.
    """

    native_module: str = ""

    def __init__(self, base, name: str, specification: dict, reward_offset: float = 0.0):
        self._base = base
        self.specification = dict(specification)
        self.reward_offset = float(reward_offset)
        self._actions = base.get_actions()
        super().__init__(discount_factor=base.discount_factor, name=name,
                         space_info=base.space_info, reward_range=base.reward_range)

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

    def _seed_native(self):
        importlib.import_module(self.native_module).set_seed(int(np.random.randint(0, 2**32, dtype=np.uint32)))

    def get_actions(self):
        return list(range(len(self._actions)))

    def hash_action(self, action):
        return int(action)

    def hash_observation(self, observation):
        return tuple(np.asarray(observation).tolist())

    def is_equal_observation(self, left, right):
        return np.array_equal(left, right)

    def initial_observation_dist(self):
        return self._base.initial_observation_dist()

    def sample_next_state_batch(self, states, action):
        self._seed_native()
        return self._base.sample_next_state_batch(states, self._actions[action])

    def sample_observation(self, next_state, action, n_samples=1):
        self._seed_native()
        return self._base.sample_observation(np.asarray(next_state), self._actions[action], n_samples)

    def observation_log_probability_single(self, next_state, action, observation):
        return float(self.observation_log_probability(next_state, action, [observation])[0])

    def reward(self, state, action):
        return float(self.reward_batch(np.asarray(state)[None, :], action)[0])
