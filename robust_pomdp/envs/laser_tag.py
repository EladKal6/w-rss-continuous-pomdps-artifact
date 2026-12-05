"""Paper-compatible adapter around the pinned LaserTag environment.

Reuses upstream geometry, directional move probabilities, rewards, and initial
distribution. Rounded Gaussian beams and a shared finite transition table
make scalar simulation and particle filtering describe exactly the same laws.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import log_ndtr

from POMDPPlanners.environments.laser_tag_pomdp.laser_tag_pomdp import LaserTagPOMDP
from POMDPPlanners.core.environment import SpaceInfo, SpaceType
from robust_pomdp.envs._benchmark_common import PursuitMetricsMixin, positive
from robust_pomdp.envs.native_adapter import add_offset

_RAYS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def rounded_normal_logmass(means, std, observations):
    """Log masses of max(0, floor(N(means,std²)+.5)), including the zero bin."""
    obs = np.asarray(observations)
    low, high = (obs-.5-means)/std, (obs+.5-means)/std
    # Use survival functions for positive tails to avoid 1-1 cancellation.
    a = np.where(low > 0, log_ndtr(-low), log_ndtr(high))
    b = np.where(low > 0, log_ndtr(-high), log_ndtr(low))
    with np.errstate(divide="ignore", invalid="ignore"):
        value = a+np.log(-np.expm1(b-a))
    value = np.where(obs == 0, log_ndtr(high), value)
    return np.where((obs >= 0) & (obs == np.floor(obs)), value, -np.inf)


class CalibratedLaserTag(PursuitMetricsMixin, LaserTagPOMDP):
    def __init__(self, discount_factor=0.95, name="LaserTag", floor_shape=(7, 11),
                 walls=(), tag_reward=10.0, tag_penalty=10.0, step_cost=1.0,
                 measurement_noise=2.5, dangerous_areas=(), dangerous_area_radius=0.0,
                 dangerous_area_penalty=0.0, initial_state=None, transition_error_prob=0.0,
                 evading=True, tracking_reward=0.0, hazard_occupancy_penalty=0.0,
                 reward_offset=0.0, output_dir=None, debug=False, use_queue_logger=False):
        positive(measurement_noise, "measurement_noise")
        floor_shape = tuple(map(int, floor_shape))
        walls = set(tuple(map(int, c)) for c in walls)
        self.evading = bool(evading)
        self.tracking_reward = float(tracking_reward)
        self.hazard_occupancy_penalty = float(hazard_occupancy_penalty)
        self.reward_offset = float(reward_offset)
        super().__init__(discount_factor=discount_factor, name=name, floor_shape=floor_shape,
                         walls=walls, tag_reward=tag_reward, tag_penalty=tag_penalty,
                         step_cost=step_cost, measurement_noise=measurement_noise,
                         dangerous_areas=set(tuple(c) for c in dangerous_areas),
                         dangerous_area_radius=dangerous_area_radius,
                         dangerous_area_penalty=dangerous_area_penalty,
                         initial_state=None if initial_state is None else np.asarray(initial_state, dtype=float),
                         transition_error_prob=transition_error_prob,
                         output_dir=output_dir, debug=debug, use_queue_logger=use_queue_logger)
        self.space_info = SpaceInfo(SpaceType.DISCRETE, SpaceType.DISCRETE)
        # Upstream config_id falls back to str(set), whose iteration order can
        # change across serialization. A sorted tuple also supports membership.
        self.walls = tuple(sorted(walls))
        self.dangerous_areas = sorted(self.dangerous_areas)
        self.reward_range = (-max(tag_penalty, step_cost)-dangerous_area_penalty-hazard_occupancy_penalty
                             + self.reward_offset, tag_reward+abs(tracking_reward)+self.reward_offset)
        self._cells = np.array([(r, c) for r in range(floor_shape[0]) for c in range(floor_shape[1])
                                if (r, c) not in walls], dtype=int)
        self._cell_ids = np.full(floor_shape, -1, dtype=int)
        self._cell_ids[self._cells[:, 0], self._cells[:, 1]] = np.arange(len(self._cells))
        self._states = np.array([[*r, *o, flag] for flag in (0, 1) for r in self._cells for o in self._cells], dtype=float)
        self._next_ids, self._probabilities, self._ranges = _laser_tables(
            floor_shape, tuple(sorted(walls)), float(transition_error_prob), self.evading)
        self._cdf = np.cumsum(self._probabilities, axis=-1)
        self._cdf[..., -1] = 1.0

    def _indices(self, states):
        s = np.atleast_2d(states).astype(int)
        n = len(self._cells)
        return self._cell_ids[s[:, 0], s[:, 1]]*n+self._cell_ids[s[:, 2], s[:, 3]]+s[:, 4]*n*n

    def sample_next_state_batch(self, states, action):
        ids = self._indices(states)
        base = ids % (len(self._cells)**2)
        draw = np.random.random((len(ids), 1))
        index = (draw >= self._cdf[base, action]).sum(axis=1)
        next_ids = self._next_ids[base, action, index]
        next_ids = np.where(ids >= len(self._cells)**2, ids, next_ids)
        return self._states[next_ids].copy()

    def sample_next_state(self, state, action, n_samples=1):
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        out = self.sample_next_state_batch(np.repeat(np.asarray(state)[None, :], n_samples, axis=0), action)
        return out[0] if n_samples == 1 else out

    def transition_log_probability(self, state, action, next_states):
        index = self._indices([state])[0]
        candidates = self._indices(next_states)
        if state[4]:
            return np.where(candidates == index, 0.0, -np.inf)
        probs = (candidates[:, None] == self._next_ids[index, action]) @ self._probabilities[index, action]
        with np.errstate(divide="ignore"):
            return np.log(probs)

    def sample_observation(self, next_state, action, n_samples=1):
        del action
        means = self._ranges[self._indices([next_state])[0] % len(self._ranges)]
        obs = np.maximum(0, np.floor(means+np.random.normal(0, self.measurement_noise, (n_samples, 8))+.5))
        return tuple(obs[0]) if n_samples == 1 else obs

    def observation_log_probability(self, next_state, action, observations):
        del action
        means = self._ranges[self._indices([next_state])[0] % len(self._ranges)]
        return rounded_normal_logmass(means, self.measurement_noise, np.atleast_2d(observations)).sum(axis=-1)

    def observation_log_probability_single(self, next_state, action, observation):
        return float(self.observation_log_probability(next_state, action, [observation])[0])

    def observation_log_probability_per_state(self, next_states, action, observation):
        del action
        means = self._ranges[self._indices(next_states) % len(self._ranges)]
        return rounded_normal_logmass(means, self.measurement_noise, observation).sum(axis=-1)

    def episode_metrics(self, history):
        steps = [s for s in history.history if s.action is not None]
        success = any(s.next_state[4] for s in steps)
        # Wrong tags and hazardous contacts are counted separately in the trace;
        # the primary catastrophe is entry into a configured dangerous region.
        count = sum(self._is_in_dangerous_area(tuple(s.next_state[:2])) for s in steps)
        return {"success_rate": float(success), "catastrophe_rate": float(count > 0),
                "catastrophe_count": float(count),
                "failed_tags": float(sum(s.action == 4 and not np.array_equal(s.state[:2], s.state[2:4]) for s in steps))}

    def reward_batch(self, states, action):
        rewards = super().reward_batch(states, action)
        if self.tracking_reward or self.hazard_occupancy_penalty:
            s = np.atleast_2d(states)
            distance = np.linalg.norm(s[:, :2]-s[:, 2:4], axis=1)
            addition = self.tracking_reward/(1+distance)
            if self.hazard_occupancy_penalty:
                hit = self._compute_danger_mask(s[:, 0], s[:, 1])
                addition -= self.hazard_occupancy_penalty*hit
            rewards = rewards+np.where(s[:, 4] == 0, addition, 0)
        return add_offset(rewards, self.reward_offset)

    def reward(self, state, action):
        if self.tracking_reward == 0 and self.hazard_occupancy_penalty == 0 and not self.reward_offset:
            return super().reward(state, action)
        return float(self.reward_batch([state], action)[0])


@lru_cache(maxsize=32)
def _laser_tables(shape, walls, error, evading):
    """Compile upstream local move distributions; no dependency code is copied."""
    base = LaserTagPOMDP(discount_factor=.95, floor_shape=shape, walls=set(walls), dangerous_areas=set())
    cells = [(r, c) for r in range(shape[0]) for c in range(shape[1]) if (r, c) not in walls]
    cell_id = {cell: i for i, cell in enumerate(cells)}
    n = len(cells)
    next_ids = np.zeros((n*n, 5, 20), dtype=int)
    weights = np.zeros((n*n, 5, 20))
    ranges = np.zeros((n*n, 8))
    for ri, robot in enumerate(cells):
        for oi, opponent in enumerate(cells):
            row = ri*n+oi
            s = np.array([*robot, *opponent, 0.0])
            ranges[row] = [base._laser_distance_inline(robot, d, opponent) for d in _RAYS]
            for action in range(5):
                aggregated = {}
                if action == 4 and robot == opponent:
                    aggregated[row+n*n] = 1.0
                else:
                    for actual in ([4] if action == 4 else range(4)):
                        p = 1.0 if action == 4 else (1-error if actual == action else error/3)
                        dr, dc = base._action_directions[actual]
                        candidate = (robot[0]+dr, robot[1]+dc)
                        rn = candidate if base._is_valid_position_inline(candidate) else robot
                        reference = (2*opponent[0]-rn[0], 2*opponent[1]-rn[1]) if evading else rn
                        for on, q in base._opponent_move_probabilities_inline(s, reference):
                            dest = cell_id[rn]*n+cell_id[on]
                            aggregated[dest] = aggregated.get(dest, 0.0)+p*q
                for i, (dest, p) in enumerate(aggregated.items()):
                    next_ids[row, action, i] = dest
                    weights[row, action, i] = p
    if not np.allclose(weights.sum(axis=-1), 1, atol=1e-12):
        raise ValueError("invalid LaserTag transition rows")
    for arr in (next_ids, weights, ranges):
        arr.flags.writeable = False
    return next_ids, weights, ranges
