"""SubHunt from the PFT paper, with explicit optional robust-study hazards.

State: own x/y, target x/y, goal direction, awareness, outcome.
Outcome 0 is active, +1/-1/-3 is a capture/escape/shoal payout state,
and +2/-2/-4 is absorbing. The payout step adapts the reference's R(s,a,s')
to the pinned simulator's R(s,a), without making rewards model-dependent.
"""

from __future__ import annotations

import numpy as np

from POMDPPlanners.core.distributions import DiscreteDistribution
from POMDPPlanners.core.environment import DiscreteActionsEnvironment, SpaceInfo, SpaceType
from robust_pomdp.envs._benchmark_common import (
    GaussianBeamMixin, PursuitMetricsMixin, active_beam, positive, probability,
)
from robust_pomdp.envs._pursuit_kernels import state_rewards
from robust_pomdp.envs.native_adapter import add_offset

_DIRECTIONS = np.array([[0, 1], [1, 0], [0, -1], [-1, 0]])


class SubHuntPOMDP(GaussianBeamMixin, PursuitMetricsMixin, DiscreteActionsEnvironment):
    def __init__(self, discount_factor=0.99, size=20, own_speed=3,
                 kill_radius=2.0, aware_kill_probability=0.6,
                 forward_probability=0.5, movement_error=0.0,
                 passive_detect_radius=3.0, passive_std=5.0,
                 passive_detected_std=0.5, active_std=0.5,
                 observation_scale=1.0, capture_reward=100.0,
                 step_cost=0.0, ping_cost=0.0, engage_cost=0.0,
                 escape_penalty=0.0, hazard_penalty=100.0,
                 tracking_reward=0.0, hazards=(), initial_states=None, reward_offset=0.0,
                 name="SubHunt", output_dir=None, debug=False, use_queue_logger=False):
        for value, label in ((aware_kill_probability, "aware_kill_probability"),
                             (forward_probability, "forward_probability"),
                             (movement_error, "movement_error")):
            probability(value, label)
        for value, label in ((passive_std, "passive_std"),
                             (passive_detected_std, "passive_detected_std"),
                             (active_std, "active_std"), (observation_scale, "observation_scale"),
                             (kill_radius, "kill_radius")):
            positive(value, label)
        if int(size) != size or size < 4 or int(own_speed) != own_speed or own_speed < 1:
            raise ValueError("size >= 4 and own_speed >= 1 must be integers")
        self.size, self.own_speed = int(size), int(own_speed)
        self.kill_radius = float(kill_radius)
        self.aware_kill_probability = float(aware_kill_probability)
        self.forward_probability = float(forward_probability)
        self.movement_error = float(movement_error)
        self.passive_detect_radius = float(passive_detect_radius)
        self.passive_std, self.passive_detected_std = float(passive_std), float(passive_detected_std)
        self.active_std, self.observation_scale = float(active_std), float(observation_scale)
        self.capture_reward, self.step_cost = float(capture_reward), float(step_cost)
        self.ping_cost, self.engage_cost = float(ping_cost), float(engage_cost)
        self.escape_penalty, self.hazard_penalty = float(escape_penalty), float(hazard_penalty)
        self.tracking_reward = float(tracking_reward)
        self.reward_offset = float(reward_offset)
        self.hazards = tuple(tuple(map(int, h)) for h in hazards)
        if any(len(h) != 2 or min(h) < 1 or max(h) > size for h in self.hazards):
            raise ValueError("hazards must be grid cells")
        self.initial_states = None if initial_states is None else np.asarray(initial_states, dtype=float)
        super().__init__(discount_factor=discount_factor, name=name,
                         space_info=SpaceInfo(SpaceType.DISCRETE, SpaceType.CONTINUOUS),
                         reward_range=(-max(hazard_penalty, escape_penalty, step_cost+ping_cost+engage_cost)
                                       + self.reward_offset, capture_reward+abs(tracking_reward)+self.reward_offset),
                         output_dir=output_dir, debug=debug, use_queue_logger=use_queue_logger)

    def get_actions(self):
        return list(range(6))  # N, E, S, W, ping, engage

    def initial_state_dist(self):
        if self.initial_states is not None:
            states = self.initial_states
        else:
            states = []
            mid = round(self.size / 2)
            for goal, direction in enumerate(_DIRECTIONS):
                for start in range(1, self.size + 1):
                    target = ([start, 1 if direction[1] > 0 else self.size]
                              if direction[0] == 0 else
                              [1 if direction[0] > 0 else self.size, start])
                    states.append([mid, mid, *target, goal, 0, 0])
            states = np.asarray(states, dtype=float)
        return DiscreteDistribution(values=list(states), probs=np.full(len(states), 1/len(states)))

    def initial_observation_dist(self):
        return DiscreteDistribution(values=[np.full(8, self.passive_detect_radius)], probs=np.ones(1))

    def transition_outcomes(self, states, action):
        """Finite rows, including boundary duplicates, used by every T method."""
        s = np.atleast_2d(np.asarray(states, dtype=float))
        if action not in range(6):
            raise ValueError("unknown SubHunt action")
        n = len(s)
        goal = s[:, 4].astype(int)
        moves = np.stack((2*_DIRECTIONS[goal], _DIRECTIONS[goal]+_DIRECTIONS[(goal-1)%4],
                          _DIRECTIONS[goal]+_DIRECTIONS[(goal+1)%4]), axis=1)
        target = np.clip(s[:, None, 2:4]+moves, 1, self.size)
        target_weights = np.array([self.forward_probability, (1-self.forward_probability)/2,
                                   (1-self.forward_probability)/2])
        # Four executed movement directions x three target moves, plus capture.
        out = np.repeat(s[:, None, :], 13, axis=1)
        weights = np.zeros((n, 13))
        robot_weights = np.full(4, self.movement_error/3)
        if action < 4:
            robot_weights[action] = 1-self.movement_error
        else:
            robot_weights[:] = [1, 0, 0, 0]
        for j in range(4):
            sl = slice(3*j, 3*j+3)
            own = np.clip(s[:, :2]+self.own_speed*_DIRECTIONS[j], 1, self.size) if action < 4 else s[:, :2]
            out[:, sl, :2] = own[:, None, :]
            out[:, sl, 2:4] = target
            out[:, sl, 5] = 1 if action == 4 else s[:, 5, None]
            weights[:, sl] = robot_weights[j]*target_weights
        distance = np.linalg.norm(s[:, :2]-s[:, 2:4], axis=1)
        kill = np.where((action == 5) & (distance <= self.kill_radius),
                        np.where(s[:, 5] > 0, self.aware_kill_probability, 1.0), 0.0)
        weights[:, :12] *= (1-kill[:, None])
        weights[:, 12] = kill
        out[:, 12, 6] = 1
        progress = np.sum(out[:, :12, 2:4]*_DIRECTIONS[goal, None, :], axis=2)
        boundary = np.where(_DIRECTIONS[goal].sum(axis=1) > 0, self.size, -1)
        out[:, :12, 6] = np.where(progress == boundary[:, None], -1, 0)
        for cell in self.hazards:
            hit = np.all(out[:, :12, :2] == cell, axis=2)
            out[:, :12, 6] = np.where(hit, -3, out[:, :12, 6])
        inactive = s[:, 6] != 0
        out[inactive] = s[inactive, None, :]
        out[inactive, :, 6] = np.where(s[inactive, 6, None] == 1, 2,
                                      np.where(s[inactive, 6, None] == -1, -2,
                                               np.where(s[inactive, 6, None] == -3, -4, s[inactive, 6, None])))
        weights[inactive] = 0
        weights[inactive, 0] = 1
        return out, weights

    def sample_next_state_batch(self, states, action):
        outcomes, weights = self.transition_outcomes(states, action)
        cdf = np.cumsum(weights, axis=1)
        cdf[:, -1] = 1.0
        index = (np.random.random((len(outcomes), 1)) >= cdf).sum(axis=1)
        return outcomes[np.arange(len(outcomes)), index]

    def sample_next_state(self, state, action, n_samples=1):
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        samples = self.sample_next_state_batch(np.repeat(np.asarray(state)[None, :], n_samples, axis=0), action)
        return samples[0] if n_samples == 1 else samples

    def transition_log_probability(self, state, action, next_states):
        outcomes, weights = self.transition_outcomes([state], action)
        matches = np.all(np.asarray(next_states)[:, None, :] == outcomes[0], axis=-1)
        with np.errstate(divide="ignore"):
            return np.log(matches @ weights[0])

    def observation_parameters(self, states, action):
        relative = states[:, 2:4]-states[:, :2]
        distance = np.linalg.norm(relative, axis=1)
        beams = active_beam(relative)
        n = len(states)
        if action == 4:
            means = np.full((n, 8), float(self.size))
            stds = np.full((n, 8), self.active_std)
            means[np.arange(n), beams] = distance
        else:
            means = np.full((n, 8), self.passive_detect_radius)
            stds = np.full((n, 8), self.passive_std)
            detected = np.flatnonzero(distance <= self.passive_detect_radius)
            means[detected, beams[detected]] = distance[detected]
            stds[detected, beams[detected]] = self.passive_detected_std
        return means, stds*self.observation_scale

    def reward_batch(self, states, action):
        rewards = state_rewards(np.atleast_2d(np.asarray(states, dtype=float)), 6,
                                self.capture_reward, self.escape_penalty, self.hazard_penalty,
                                self.tracking_reward, self.step_cost,
                                self.ping_cost*(action == 4)+self.engage_cost*(action == 5))
        return add_offset(rewards, self.reward_offset)

    def reward(self, state, action):
        return float(self.reward_batch([state], action)[0])

    def is_terminal(self, state):
        return int(state[6]) in (2, -2, -4)

    def episode_metrics(self, history):
        outcomes = [int(step.next_state[6]) for step in history.history if step.next_state is not None]
        success = any(v > 0 for v in outcomes)
        escaped = any(v in (-1, -2) for v in outcomes)
        shoal = any(v in (-3, -4) for v in outcomes)
        catastrophe = shoal if self.hazards else escaped
        return {"success_rate": float(success), "catastrophe_rate": float(catastrophe),
                "catastrophe_count": float(catastrophe), "escape_rate": float(escaped),
                "shoal_collision_rate": float(shoal)}
