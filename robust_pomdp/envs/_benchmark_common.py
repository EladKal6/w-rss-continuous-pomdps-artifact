"""Small shared probability and metric helpers for the pursuit benchmarks."""

from __future__ import annotations

import numpy as np

from POMDPPlanners.core.simulation import MetricValue
from robust_pomdp.study.plotting import ci_bounds


def positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def probability(value, name):
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")


def active_beam(relative):
    """Zero-based bins (0,45], ... matching both Julia reference sensors."""
    angle = np.mod(np.arctan2(relative[:, 1], relative[:, 0]), 2 * np.pi)
    angle = np.where(angle == 0, 2 * np.pi, angle)
    return np.clip(np.ceil(angle * (4 / np.pi)).astype(int) - 1, 0, 7)


class GaussianBeamMixin:
    """Eight independent, unbounded Gaussian beams; no artificial clipping."""

    def sample_observation(self, next_state, action, n_samples=1):
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        means, stds = self.observation_parameters(np.asarray(next_state)[None, :], action)
        samples = means + stds * np.random.normal(size=(n_samples, 8))
        return tuple(samples[0]) if n_samples == 1 else samples

    def observation_log_probability(self, next_state, action, observations):
        means, stds = self.observation_parameters(np.asarray(next_state)[None, :], action)
        return self._gaussian_log_likelihood(np.atleast_2d(observations), means, stds)

    def observation_log_probability_single(self, next_state, action, observation):
        return float(self.observation_log_probability(next_state, action, [observation])[0])

    def observation_log_probability_per_state(self, next_states, action, observation):
        means, stds = self.observation_parameters(np.asarray(next_states), action)
        return self._gaussian_log_likelihood(np.asarray(observation), means, stds)

    @staticmethod
    def _gaussian_log_likelihood(observations, means, stds):
        return (-0.5 * ((observations - means) / stds) ** 2
                - np.log(stds) - 0.5 * np.log(2 * np.pi)).sum(axis=-1)

    def is_equal_observation(self, observation1, observation2):
        return np.array_equal(observation1, observation2)

    def hash_observation(self, observation):
        return tuple(np.asarray(observation).tolist())

    def hash_action(self, action):
        return int(action)


class PursuitMetricsMixin:
    """Aggregate environment-defined episode outcomes through the stock API."""

    def get_metric_names(self):
        return ["success_rate", "catastrophe_rate", "catastrophe_count"]

    def compute_metrics(self, histories):
        outcomes = [self.episode_metrics(history) for history in histories]
        result = []
        for key in self.get_metric_names():
            values = [o[key] for o in outcomes]
            lower, upper = ci_bounds(values, 0.95)
            result.append(MetricValue(name=key, value=float(np.mean(values)),
                                      lower_confidence_bound=lower,
                                      upper_confidence_bound=upper))
        return result
