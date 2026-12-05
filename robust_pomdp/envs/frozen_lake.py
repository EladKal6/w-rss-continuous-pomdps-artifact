"""Fixed 8x8 partially observable FrozenLake environment.

Both stochastic kernels are built and validated once, then shared by scalar
simulation and vectorized particle-filter operations.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from POMDPPlanners.core.distributions import DiscreteDistribution
from POMDPPlanners.core.environment import (
    DiscreteActionsEnvironment,
    SpaceInfo,
    SpaceType,
)
from POMDPPlanners.core.simulation import MetricValue
from POMDPPlanners.utils.statistics_utils import confidence_interval


Cell = Tuple[int, int]
Observation = Union[Cell, str]

MAP = (
    "SFFFFFFF",
    "FFFFFFFF",
    "FFFHFFFF",
    "FFFFFHFF",
    "FFFHFFFF",
    "FHHFFFHF",
    "FHFFHFHF",
    "FFFHFFFG",
)
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
HOLE_TERMINAL = "HOLE_TERMINAL"
GOAL_TERMINAL = "GOAL_TERMINAL"
START: Cell = (0, 0)
GOAL: Cell = (7, 7)

EXPECTED_HOLES = frozenset(
    {
        (2, 3), (3, 5), (4, 3), (5, 1), (5, 2),
        (5, 6), (6, 1), (6, 4), (6, 6), (7, 3),
    }
)
EXPECTED_UNCERTAIN_CELLS = frozenset(
    {
        (1, 3),
        (2, 2), (2, 4), (2, 5),
        (3, 3), (3, 4), (3, 6),
        (4, 1), (4, 2), (4, 4), (4, 5), (4, 6),
        (5, 0), (5, 3), (5, 4), (5, 5), (5, 7),
        (6, 0), (6, 2), (6, 3), (6, 5), (6, 7),
        (7, 1), (7, 2), (7, 4), (7, 6),
    }
)

_DIRECTIONS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}
_PERPENDICULAR = {
    "UP": ("LEFT", "RIGHT"),
    "DOWN": ("LEFT", "RIGHT"),
    "LEFT": ("UP", "DOWN"),
    "RIGHT": ("UP", "DOWN"),
}
_LIKELIHOOD_FLOOR = 1e-300


class FrozenLakeMetrics(str, Enum):
    """Environment metrics exposed to the shared simulator."""

    SUCCESS_RATE = "success_rate"
    HOLE_RATE = "hole_rate"


def _derive_holes() -> frozenset[Cell]:
    return frozenset(
        (row, column)
        for row, line in enumerate(MAP)
        for column, tile in enumerate(line)
        if tile == "H"
    )


def _cardinal_neighbors(cell: Cell) -> Tuple[Cell, ...]:
    row, column = cell
    neighbors = []
    for delta_row, delta_column in _DIRECTIONS.values():
        new_row = row + delta_row
        new_column = column + delta_column
        if 0 <= new_row < 8 and 0 <= new_column < 8:
            neighbors.append((new_row, new_column))
    return tuple(neighbors)


HOLES = _derive_holes()
UNCERTAIN_CELLS = frozenset(
    neighbor
    for hole in HOLES
    for neighbor in _cardinal_neighbors(hole)
    if neighbor not in HOLES and neighbor != GOAL
)

assert HOLES == EXPECTED_HOLES
assert UNCERTAIN_CELLS == EXPECTED_UNCERTAIN_CELLS


class FrozenLakePOMDP(DiscreteActionsEnvironment):
    """A table-backed, particle-filter-friendly robust FrozenLake POMDP."""

    grid_size = 8
    num_states = 64
    num_observations = 66

    def __init__(
        self,
        discount_factor: float = 0.99,
        intended_probability: float = 0.4,
        uncertain_intended_probability: float = 0.4,
        safe_observation_accuracy: float = 0.95,
        uncertain_observation_accuracy: float = 0.70,
        name: str = "FrozenLakePOMDP",
        output_dir: Optional[Path] = None,
        debug: bool = False,
        use_queue_logger: bool = False,
    ) -> None:
        for value, label in (
            (intended_probability, "intended_probability"),
            (uncertain_intended_probability, "uncertain_intended_probability"),
            (safe_observation_accuracy, "safe_observation_accuracy"),
            (uncertain_observation_accuracy, "uncertain_observation_accuracy"),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{label} must lie in [0, 1]")

        self.intended_probability = float(intended_probability)
        self.uncertain_intended_probability = float(uncertain_intended_probability)
        self.safe_observation_accuracy = float(safe_observation_accuracy)
        self.uncertain_observation_accuracy = float(uncertain_observation_accuracy)

        super().__init__(
            discount_factor=discount_factor,
            name=name,
            space_info=SpaceInfo(
                action_space=SpaceType.DISCRETE,
                observation_space=SpaceType.DISCRETE,
            ),
            reward_range=(0.0, 1.0),
            output_dir=output_dir,
            debug=debug,
            use_queue_logger=use_queue_logger,
        )

        self._action_to_index = {action: index for index, action in enumerate(ACTIONS)}
        self._coordinate_observations = tuple(
            (row, column) for row in range(8) for column in range(8)
        )
        self._transition_table = self._build_transition_table()
        self._observation_table = self._build_observation_table()
        self._validate_probability_table(
            self._transition_table, (64, 4, 64), "transition"
        )
        self._validate_probability_table(
            self._observation_table, (64, 66), "observation"
        )
        self._transition_cdf = np.cumsum(self._transition_table, axis=-1)
        self._observation_cdf = np.cumsum(self._observation_table, axis=-1)
        self._transition_cdf[..., -1] = 1.0
        self._observation_cdf[..., -1] = 1.0
        self._state_rewards = self._build_state_rewards()
        self._expected_rewards = np.einsum(
            "sak,k->sa", self._transition_table, self._state_rewards
        )
        self._pending_transition: Optional[Tuple[int, str, int]] = None

    @property
    def transition_table(self) -> np.ndarray:
        """Read-only view of ``T[state, action, next_state]``."""
        view = self._transition_table.view()
        view.flags.writeable = False
        return view

    @property
    def observation_table(self) -> np.ndarray:
        """Read-only view of ``Z[state, observation]``."""
        view = self._observation_table.view()
        view.flags.writeable = False
        return view

    @staticmethod
    def state_index(state: Any) -> int:
        arr = np.asarray(state).reshape(-1)
        if arr.size != 2:
            raise ValueError("FrozenLake state must contain (row, column)")
        row, column = int(arr[0]), int(arr[1])
        if (
            row != arr[0]
            or column != arr[1]
            or not (0 <= row < 8 and 0 <= column < 8)
        ):
            raise ValueError(f"invalid FrozenLake state {state!r}")
        return row * 8 + column

    @staticmethod
    def index_state(index: int) -> Cell:
        if not 0 <= int(index) < 64:
            raise ValueError(f"invalid FrozenLake state index {index}")
        return divmod(int(index), 8)

    @staticmethod
    def tile(state: Any) -> str:
        row, column = FrozenLakePOMDP.index_state(FrozenLakePOMDP.state_index(state))
        return MAP[row][column]

    @staticmethod
    def _move(cell: Cell, direction: str) -> Cell:
        delta_row, delta_column = _DIRECTIONS[direction]
        return (
            min(max(cell[0] + delta_row, 0), 7),
            min(max(cell[1] + delta_column, 0), 7),
        )

    def _build_transition_table(self) -> np.ndarray:
        table = np.zeros((64, 4, 64), dtype=float)
        terminals = HOLES | {GOAL}
        for state_index in range(64):
            state = self.index_state(state_index)
            if state in terminals:
                table[state_index, :, state_index] = 1.0
                continue
            intended_probability = (
                self.uncertain_intended_probability
                if state in UNCERTAIN_CELLS
                else self.intended_probability
            )
            perpendicular_probability = (1.0 - intended_probability) / 2.0
            for action_index, action in enumerate(ACTIONS):
                directions = (action,) + _PERPENDICULAR[action]
                probabilities = (
                    intended_probability,
                    perpendicular_probability,
                    perpendicular_probability,
                )
                for direction, probability in zip(directions, probabilities):
                    next_index = self.state_index(self._move(state, direction))
                    table[state_index, action_index, next_index] += probability
        return table

    def _build_observation_table(self) -> np.ndarray:
        table = np.zeros((64, 66), dtype=float)
        for state_index in range(64):
            state = self.index_state(state_index)
            if state in HOLES:
                table[state_index, 64] = 1.0
                continue
            if state == GOAL:
                table[state_index, 65] = 1.0
                continue
            accuracy = (
                self.uncertain_observation_accuracy
                if state in UNCERTAIN_CELLS
                else self.safe_observation_accuracy
            )
            table[state_index, state_index] = accuracy
            neighbors = _cardinal_neighbors(state)
            neighbor_probability = (1.0 - accuracy) / len(neighbors)
            for neighbor in neighbors:
                table[state_index, self.state_index(neighbor)] += neighbor_probability
        return table

    @staticmethod
    def _validate_probability_table(
        table: np.ndarray, expected_shape: Tuple[int, ...], label: str
    ) -> None:
        if table.shape != expected_shape:
            raise ValueError(
                f"{label} table has shape {table.shape}, expected {expected_shape}"
            )
        if not np.all(np.isfinite(table)):
            raise ValueError(f"{label} table contains non-finite values")
        if np.any(table < 0.0):
            raise ValueError(f"{label} table contains negative probabilities")
        if not np.allclose(table.sum(axis=-1), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError(f"{label} table rows must sum to one")

    @staticmethod
    def _build_state_rewards() -> np.ndarray:
        rewards = np.empty(64, dtype=float)
        for index in range(64):
            state = FrozenLakePOMDP.index_state(index)
            if state == GOAL:
                rewards[index] = 1.0
            elif state in HOLES:
                rewards[index] = 0.0
            else:
                distance = abs(state[0] - GOAL[0]) + abs(state[1] - GOAL[1])
                rewards[index] = 1.0 / (distance + 1) ** 3
        return rewards

    def _action_index(self, action: str) -> int:
        try:
            return self._action_to_index[action]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"unknown FrozenLake action {action!r}") from exc

    def _observation_index(self, observation: Observation) -> int:
        if isinstance(observation, str):
            if observation == HOLE_TERMINAL:
                return 64
            if observation == GOAL_TERMINAL:
                return 65
            raise ValueError(f"unknown FrozenLake observation {observation!r}")
        if isinstance(observation, np.ndarray):
            observation = observation.reshape(-1)
        elif isinstance(observation, list):
            observation = np.asarray(observation)
        try:
            return self.state_index(observation)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unknown FrozenLake observation {observation!r}") from exc

    @staticmethod
    def _batch_state_indices(states: Any) -> np.ndarray:
        states_array = np.asarray(states)
        if states_array.ndim != 2 or states_array.shape[1] != 2:
            raise ValueError("FrozenLake state batch must have shape (N, 2)")
        integer_states = states_array.astype(np.int64)
        if not np.array_equal(states_array, integer_states):
            raise ValueError("FrozenLake state coordinates must be integers")
        if np.any(integer_states < 0) or np.any(integer_states >= 8):
            raise ValueError("FrozenLake state coordinates must lie in [0, 7]")
        return integer_states[:, 0] * 8 + integer_states[:, 1]

    def get_actions(self) -> List[str]:
        return list(ACTIONS)

    def hash_action(self, action: Any) -> str:
        self._action_index(action)
        return action

    def is_equal_observation(self, observation1: Any, observation2: Any) -> bool:
        return self.hash_observation(observation1) == self.hash_observation(observation2)

    def hash_observation(self, observation: Any) -> Observation:
        index = self._observation_index(observation)
        if index < 64:
            return self._coordinate_observations[index]
        return HOLE_TERMINAL if index == 64 else GOAL_TERMINAL

    def initial_state_dist(self) -> DiscreteDistribution:
        return DiscreteDistribution(values=[START], probs=np.array([1.0]))

    def initial_observation_dist(self) -> DiscreteDistribution:
        return DiscreteDistribution(values=[START], probs=np.array([1.0]))

    def is_terminal(self, state: Any) -> bool:
        cell = self.index_state(self.state_index(state))
        return cell in HOLES or cell == GOAL

    def _sample_next_index(self, state_index: int, action_index: int) -> int:
        return int(
            np.searchsorted(
                self._transition_cdf[state_index, action_index],
                np.random.random(),
                side="right",
            )
        )

    def sample_next_state(self, state: Any, action: Any, n_samples: int = 1) -> Any:
        state_index = self.state_index(state)
        action_index = self._action_index(action)
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if n_samples == 1:
            pending = self._pending_transition
            if pending is not None and pending[:2] == (state_index, action):
                self._pending_transition = None
                return self.index_state(pending[2])
            self._pending_transition = None
            return self.index_state(self._sample_next_index(state_index, action_index))
        draws = np.random.random(n_samples)
        indices = np.searchsorted(
            self._transition_cdf[state_index, action_index], draws, side="right"
        )
        return np.column_stack(np.divmod(indices, 8)).astype(np.int64)

    def sample_next_state_batch(self, states: Any, action: Any) -> np.ndarray:
        state_indices = self._batch_state_indices(states)
        action_index = self._action_index(action)
        cdfs = self._transition_cdf[state_indices, action_index]
        draws = np.random.random(len(state_indices))
        next_indices = np.sum(draws[:, None] > cdfs, axis=1)
        return np.column_stack(np.divmod(next_indices, 8)).astype(np.int64)

    def sample_observation(
        self, next_state: Any, action: Any, n_samples: int = 1
    ) -> Any:
        self._action_index(action)
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        state_index = self.state_index(next_state)
        draws = np.random.random(n_samples)
        indices = np.searchsorted(
            self._observation_cdf[state_index], draws, side="right"
        )
        observations = [
            self._coordinate_observations[index]
            if index < 64
            else (HOLE_TERMINAL if index == 64 else GOAL_TERMINAL)
            for index in np.atleast_1d(indices)
        ]
        return observations[0] if n_samples == 1 else observations

    @staticmethod
    def _exact_log(probabilities: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.log(probabilities)

    def transition_log_probability(
        self, state: Any, action: Any, next_states: Any
    ) -> np.ndarray:
        state_index = self.state_index(state)
        action_index = self._action_index(action)
        candidate_indices = self._batch_state_indices(next_states)
        return self._exact_log(
            self._transition_table[state_index, action_index, candidate_indices]
        )

    def observation_log_probability(
        self, next_state: Any, action: Any, observations: Any
    ) -> np.ndarray:
        state_index = self.state_index(next_state)
        self._action_index(action)
        observation_indices = np.fromiter(
            (self._observation_index(observation) for observation in observations),
            dtype=np.int64,
        )
        return self._exact_log(
            self._observation_table[state_index, observation_indices]
        )

    def observation_log_probability_single(
        self, next_state: Any, action: Any, observation: Any
    ) -> float:
        return float(
            self.observation_log_probability(next_state, action, [observation])[0]
        )

    def observation_log_probability_per_state(
        self, next_states: Any, action: Any, observation: Any
    ) -> np.ndarray:
        state_indices = self._batch_state_indices(next_states)
        self._action_index(action)
        observation_index = self._observation_index(observation)
        probabilities = self._observation_table[state_indices, observation_index]
        return np.log(np.maximum(probabilities, _LIKELIHOOD_FLOOR))

    def reward(self, state: Any, action: Any) -> float:
        state_index = self.state_index(state)
        action_index = self._action_index(action)
        next_index = self._sample_next_index(state_index, action_index)
        self._pending_transition = (state_index, action, next_index)
        return float(self._state_rewards[next_index])

    def reward_batch(
        self, states: Union[np.ndarray, Sequence[Any]], action: Any
    ) -> np.ndarray:
        state_indices = self._batch_state_indices(states)
        action_index = self._action_index(action)
        return self._expected_rewards[state_indices, action_index].copy()

    def sample_next_step(self, state: Any, action: Any) -> Tuple[Any, Any, float]:
        next_state = self.sample_next_state(state, action)
        observation = self.sample_observation(next_state, action)
        reward = float(self._state_rewards[self.state_index(next_state)])
        return next_state, observation, reward

    def get_metric_names(self) -> List[str]:
        return [metric.value for metric in FrozenLakeMetrics]

    def compute_metrics(self, histories) -> List[MetricValue]:
        success = []
        holes = []
        for history in histories:
            visited = [
                self.index_state(self.state_index(step.next_state))
                for step in history.history
                if step.next_state is not None
            ]
            success.append(float(GOAL in visited))
            holes.append(float(any(cell in HOLES for cell in visited)))

        metrics = []
        for metric, values in (
            (FrozenLakeMetrics.SUCCESS_RATE, success),
            (FrozenLakeMetrics.HOLE_RATE, holes),
        ):
            lower, upper = confidence_interval(values, confidence=0.95)
            metrics.append(
                MetricValue(
                    name=metric.value,
                    value=float(np.mean(values)) if values else 0.0,
                    lower_confidence_bound=float(lower),
                    upper_confidence_bound=float(upper),
                )
            )
        return metrics

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_pending_transition"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._pending_transition = None


# ---------------------------------------------------------------------------
# Experiment model: integer actions, payout terminal and shaped tile rewards.
# ---------------------------------------------------------------------------

import hashlib  # noqa: E402
import json  # noqa: E402

from POMDPPlanners.core.distributions import Distribution  # noqa: E402
from robust_pomdp.envs._benchmark_common import PursuitMetricsMixin  # noqa: E402
from robust_pomdp.envs.native_adapter import add_offset  # noqa: E402

GOAL_INDEX = 63


class FrozenInitialDistribution(Distribution):
    def sample(self, n_samples=1):
        return np.zeros((n_samples, 3), dtype=int)


class FrozenLakePayout(PursuitMetricsMixin, DiscreteActionsEnvironment):
    """FrozenLake with state ``(row, column, paid)`` and integer actions.

    The reward is evaluated at the current tile: ``goal_reward`` at the goal,
    ``hole_reward`` in a hole, otherwise ``-distance_cost * (14 - row - column)
    - step_cost``. Arriving in a hole or at the goal triggers one payout step,
    after which the state is absorbing with zero reward. Only the movement and
    observation tables differ between the true and nominal models.
    """

    def __init__(self, base: FrozenLakePOMDP, name: str, specification: dict, reward_offset: float = 0.0,
                 goal_reward: float = 100.0, hole_reward: float = -100.0,
                 distance_cost: float = 0.2, step_cost: float = 0.1):
        if not (goal_reward >= 0 >= hole_reward and min(distance_cost, step_cost) >= 0):
            raise ValueError("FrozenLake rewards need goal >= 0 >= hole and non-negative costs")
        self._base = base
        self._actions = base.get_actions()
        self.specification = dict(specification)
        self.reward_offset = float(reward_offset)
        self.goal_reward, self.hole_reward = float(goal_reward), float(hole_reward)
        self.distance_cost, self.step_cost = float(distance_cost), float(step_cost)
        self._hole_indices = np.array([i for i in range(64) if base.tile(base.index_state(i)) == "H"])
        lower = min(self.hole_reward, -14*self.distance_cost-self.step_cost)
        super().__init__(discount_factor=base.discount_factor, name=name, space_info=base.space_info,
                         reward_range=(lower+self.reward_offset, self.goal_reward+self.reward_offset))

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

    def get_actions(self):
        return list(range(len(self._actions)))

    def hash_action(self, action):
        return int(action)

    def hash_observation(self, observation):
        return int(observation)

    def is_equal_observation(self, left, right):
        return np.array_equal(left, right)

    def initial_state_dist(self):
        return FrozenInitialDistribution()

    def initial_observation_dist(self):
        return DiscreteDistribution(values=[0], probs=np.ones(1))

    def is_terminal(self, state):
        return bool(np.asarray(state)[2] > 0)

    def sample_next_state_batch(self, states, action):
        states = np.atleast_2d(states).astype(int)
        coordinates = states[:, :2]
        samples = self._base.sample_next_state_batch(coordinates, self._actions[action])
        indices = self._base._batch_state_indices(coordinates)
        payout = np.isin(indices, self._hole_indices) | (indices == GOAL_INDEX) | (states[:, 2] > 0)
        samples[payout] = coordinates[payout]
        return np.column_stack([samples, payout.astype(int)])

    def sample_next_state(self, state, action, n_samples=1):
        result = self.sample_next_state_batch(np.repeat(np.asarray(state)[None, :], n_samples, axis=0), action)
        return result[0] if n_samples == 1 else result

    def reward_batch(self, states, action):
        states = np.atleast_2d(states)
        indices = self._base._batch_state_indices(states[:, :2])
        values = -self.distance_cost*(14-states[:, :2].sum(axis=1))-self.step_cost
        values = np.where(np.isin(indices, self._hole_indices), self.hole_reward, values)
        values = np.where(indices == GOAL_INDEX, self.goal_reward, values)
        return add_offset(np.where(states[:, 2] > 0, 0., values), self.reward_offset)

    def reward(self, state, action):
        return float(self.reward_batch(np.asarray(state)[None, :], action)[0])

    def sample_observation(self, next_state, action, n_samples=1):
        row = self._base._observation_cdf[self._base.state_index(np.asarray(next_state)[:2])]
        samples = np.searchsorted(row, np.random.random(n_samples), side="right")
        return int(samples[0]) if n_samples == 1 else samples

    def observation_log_probability(self, next_state, action, observations):
        with np.errstate(divide="ignore"):
            return np.log(self._base._observation_table[self._base.state_index(np.asarray(next_state)[:2]),
                                                         np.atleast_1d(observations).astype(int)])

    def observation_log_probability_single(self, next_state, action, observation):
        return float(self.observation_log_probability(next_state, action, [observation])[0])

    def observation_log_probability_per_state(self, next_states, action, observation):
        indices = self._base._batch_state_indices(np.atleast_2d(next_states)[:, :2])
        with np.errstate(divide="ignore"):
            return np.log(self._base._observation_table[indices, int(observation)])

    def transition_log_probability(self, state, action, next_states):
        state, candidates = np.asarray(state), np.atleast_2d(next_states)
        if state[2] > 0 or self._base.is_terminal(state[:2]):
            target = np.r_[state[:2], 1]
            return np.where(np.all(candidates == target, axis=1), 0., -np.inf)
        values = self._base.transition_log_probability(state[:2], self._actions[action], candidates[:, :2])
        return np.where(candidates[:, 2] == 0, values, -np.inf)

    def episode_metrics(self, history):
        """Hazard: arriving in a hole (counted once per episode); success: reaching the goal."""
        steps = [s for s in history.history if s.action is not None]
        indices = self._base._batch_state_indices(np.asarray([s.next_state for s in steps])[:, :2])
        holes = np.isin(indices, self._hole_indices)
        return {"catastrophe_rate": float(holes.any()), "catastrophe_count": int(holes.any()),
                "success_rate": float((indices == GOAL_INDEX).any())}
