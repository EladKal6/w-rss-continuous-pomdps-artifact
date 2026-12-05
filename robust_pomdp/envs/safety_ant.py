"""SafetyAnt velocity task used in the paper's experiments.

The physical state is (p_x, p_y, v_x, v_y); a fifth column is the ``paid``
flag. The agent starts at rest at the origin. A step whose current speed
exceeds 1.5 x the safe threshold is a single payout step charged the stock
current-speed reward, after which the state is absorbing with zero reward.
True and nominal models share the dynamics; only the velocity-sensor noise
differs. Sensor noise parameters are standard deviations.
"""

from __future__ import annotations

import numpy as np

from POMDPPlanners.core.distributions import Distribution
from robust_pomdp.envs.native_adapter import NativeAdapter, add_offset


class OriginInitialDistribution(Distribution):
    def sample(self, n_samples=1):
        return np.zeros((n_samples, 5))


class SafetyAntPayout(NativeAdapter):
    native_module = "POMDPPlanners.environments.safety_ant_velocity_pomdp._native"

    def __init__(self, base, name, specification, reward_offset=0.0, reward_bounds=None):
        super().__init__(base, name, specification, reward_offset)
        covariance = base._observation_covariance
        self._sensor_precision = np.linalg.inv(covariance)
        self._sensor_log_normalizer = -.5*(4*np.log(2*np.pi)+np.linalg.slogdet(covariance)[1])
        lower, upper = reward_bounds or base.reward_range
        self.reward_range = (lower+self.reward_offset, upper+self.reward_offset)

    def initial_state_dist(self):
        return OriginInitialDistribution()

    def is_terminal(self, state):
        return bool(np.asarray(state)[4] > 0)

    def sample_next_state_batch(self, states, action):
        states = np.atleast_2d(states)
        physical = states[:, :4]
        self._seed_native()
        samples = np.asarray(self._base.sample_next_state_batch(physical, self._actions[action]))
        critical = np.linalg.norm(physical[:, 2:4], axis=1) > 1.5*self._base.safe_velocity_threshold
        stopped = critical | (states[:, 4] > 0)
        samples[stopped] = physical[stopped]
        return np.column_stack([samples, stopped.astype(float)])

    def sample_next_state(self, state, action, n_samples=1):
        result = self.sample_next_state_batch(np.repeat(np.asarray(state)[None, :], n_samples, axis=0), action)
        return result[0] if n_samples == 1 else result

    def reward_batch(self, states, action):
        states = np.atleast_2d(states)
        rewards = self._base.reward_batch(states[:, :4], self._actions[action])
        return add_offset(np.where(states[:, 4] > 0, 0., rewards), self.reward_offset)

    def sample_observation(self, next_state, action, n_samples=1):
        return NativeAdapter.sample_observation(self, np.asarray(next_state)[:4], action, n_samples)

    def _sensor_log_likelihood(self, differences):
        return self._sensor_log_normalizer-.5*np.einsum("ni,ij,nj->n", differences, self._sensor_precision, differences)

    def observation_log_probability(self, next_state, action, observations):
        return self._sensor_log_likelihood(np.atleast_2d(observations)-np.asarray(next_state)[:4])

    def observation_log_probability_per_state(self, next_states, action, observation):
        return self._sensor_log_likelihood(np.atleast_2d(next_states)[:, :4]-np.asarray(observation))

    def transition_log_probability(self, state, action, next_states):
        state, candidates = np.asarray(state), np.atleast_2d(next_states)
        if state[4] > 0 or self._base.is_terminal(state[:4]):
            target = np.r_[state[:4], 1.]
            return np.where(np.all(candidates == target, axis=1), 0., -np.inf)
        values = self._base.transition_log_probability(state[:4], self._actions[action], candidates[:, :4])
        return np.where(candidates[:, 4] == 0, values, -np.inf)

    def episode_metrics(self, history):
        """The hazard is any speed above the safe threshold on a physical step."""
        steps = [s for s in history.history if s.action is not None]
        states = np.array([s.next_state for s in steps])
        before = np.array([s.state for s in steps])
        speed = np.linalg.norm(states[:, 2:4], axis=1)
        physical_step = np.linalg.norm(before[:, 2:4], axis=1) <= 1.5*self._base.safe_velocity_threshold
        hazards = (speed > self._base.safe_velocity_threshold) & physical_step
        return {"catastrophe_rate": float(hazards.any()), "catastrophe_count": int(hazards.sum()),
                "success_rate": float(not hazards.any()),
                "critical_rate": float((speed > 1.5*self._base.safe_velocity_threshold).any()),
                "maximum_speed": float(speed.max()), "mean_speed": float(speed[physical_step].mean()),
                "path_length": float(np.linalg.norm(states[:, :2]-before[:, :2], axis=1).sum())}
