"""CliffWalking as an exact finite table.

Sutton and Barto's cliff walk in Gymnasium's slippery version (intended move with
probability 1/3, each perpendicular move 1/3; stepping into the cliff costs -100 and
returns the agent to the start), observed through the noisy cell sensor of our
FrozenLake benchmark, with FrozenLake's per-step distance cost.

The model is a finite table ``T[a, s, s']``, ``Z[a, s', o]``, ``R[s, a]``, so the
radii are exact maxima over table rows. States are single integer indices.
"""

from __future__ import annotations

import numpy as np

from POMDPPlanners.core.distributions import Distribution
from POMDPPlanners.core.environment import SpaceType
from robust_pomdp.envs._library_adapter import LibraryAdapter, add_offset


class TableInitial(Distribution):
    """Initial distribution over indices; a batch is the largest-remainder rounding of n p."""

    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=float)

    def sample(self, n_samples=1):
        p = self.probabilities
        if n_samples == 1:
            return np.array([[float(np.random.choice(len(p), p=p))]])
        counts = np.floor(n_samples * p).astype(int)
        remainder = n_samples - counts.sum()
        counts[np.argsort(-(n_samples * p - counts), kind="stable")[:remainder]] += 1
        return np.repeat(np.arange(len(p)), counts).astype(float)[:, None]


class TabularPOMDP(LibraryAdapter):
    """A finite POMDP given by its tables.

    Args:
        T: ``(A, S, S)`` transition probabilities.
        Z: ``(A, S, O)`` observation probabilities given the action and the next state.
        R: ``(S, A)`` rewards (shared by the true and nominal models).
        initial: ``(S,)`` initial distribution.
        terminal: ``(S,)`` states at which the episode stops; they must be absorbing
            with an action-independent reward (paid at every remaining step).
        hazard: ``(S, A)`` state-action pairs counted as hazards.
        success: ``(S,)`` states counted as success.
    """

    def __init__(self, name, specification, discount_factor, T, Z, R, initial, terminal, hazard, success,
                 initial_observation=0, reward_offset=0.0):
        self.T, self.Z, self.R = (np.asarray(x, dtype=float) for x in (T, Z, R))
        self.initial = np.asarray(initial, dtype=float)
        self.terminal = np.asarray(terminal, dtype=bool)
        self.hazard, self.success = np.asarray(hazard, dtype=bool), np.asarray(success, dtype=bool)
        A, S, _ = self.T.shape
        if not (np.allclose(self.T.sum(-1), 1) and np.allclose(self.Z.sum(-1), 1) and np.isclose(self.initial.sum(), 1)):
            raise ValueError("probability tables must be normalised")
        for s in np.flatnonzero(self.terminal):
            if not (np.all(self.T[:, s, s] == 1.0) and np.all(self.R[s] == self.R[s, 0])):
                raise ValueError("terminal states must be absorbing with an action-independent reward")
        self.n_actions = A
        self.initial_observation = int(initial_observation)
        self._T_cum, self._Z_cum = np.cumsum(self.T, axis=-1), np.cumsum(self.Z, axis=-1)
        super().__init__(name, specification, discount_factor, (float(self.R.min()), float(self.R.max())),
                         reward_offset, SpaceType.DISCRETE)

    @staticmethod
    def _index(states):
        return np.atleast_2d(np.asarray(states, dtype=float))[:, 0].astype(int)

    def initial_state_dist(self):
        return TableInitial(self.initial)

    def initial_observation_dist(self):
        return TableInitial(np.eye(self.Z.shape[-1])[self.initial_observation])

    def is_terminal(self, state):
        return bool(self.terminal[int(np.asarray(state).ravel()[0])])

    def absorbing_reward(self, state):
        return float(self.R[int(np.asarray(state).ravel()[0]), 0])

    def sample_next_state_batch(self, states, action):
        index = self._index(states)
        draws = np.random.random(len(index))[:, None]
        nxt = np.minimum((self._T_cum[int(action), index] < draws).sum(axis=1), self.T.shape[-1] - 1)
        return nxt.astype(float)[:, None]

    def transition_log_probability(self, state, action, next_states):
        with np.errstate(divide="ignore"):
            return np.log(self.T[int(action), self._index(state)[0], self._index(next_states)])

    def reward_batch(self, states, action):
        return add_offset(self.R[self._index(states), int(action)], self.reward_offset)

    def sample_observation(self, next_state, action, n_samples=1):
        row = self._Z_cum[int(action), self._index(next_state)[0]]
        samples = np.minimum(np.searchsorted(row, np.random.random(n_samples), side="right"), len(row) - 1)
        return int(samples[0]) if n_samples == 1 else samples

    def observation_log_probability_per_state(self, next_states, action, observation):
        with np.errstate(divide="ignore"):
            return np.log(self.Z[int(action), self._index(next_states), int(observation)])

    def hash_observation(self, observation):
        return int(observation)

    def _observation_rows(self, observations):
        return list(np.atleast_1d(observations))

    def episode_metrics(self, history):
        """Hazard: a hazardous state-action pair was executed; success: a success state was reached."""
        steps = [(self._index(s.state)[0], int(s.action), self._index(s.next_state)[0])
                 for s in history.history if s.action is not None]
        hazards = sum(int(self.hazard[s, a]) for s, a, _ in steps)
        success = any(self.success[n] for _, _, n in steps)
        return {"catastrophe_rate": float(hazards > 0), "catastrophe_count": hazards, "success_rate": float(success)}


# --- Cliff walking ----------------------------------------------------------------------

CLIFF_SHAPE, CLIFF_START, CLIFF_GOAL = (4, 12), (3, 0), (3, 11)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # Gymnasium order: up, right, down, left


def cliff_walking_tables(intended: float, accuracy=0.95, distance_cost=0.2, step_cost=1.0, cliff_reward=-100.0):
    """Cells off the cliff, plus a 'fell' copy of the start that pays the cliff reward once."""
    rows, cols = CLIFF_SHAPE
    cliff = {(3, c) for c in range(1, cols - 1)}
    cells = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in cliff]
    index = {cell: i for i, cell in enumerate(cells)}
    fell = len(cells)
    S, A, O = len(cells) + 1, 4, rows * cols
    goal = index[CLIFF_GOAL]

    def position(s):
        return CLIFF_START if s == fell else cells[s]

    T = np.zeros((A, S, S))
    for s in range(S):
        for a in range(A):
            if s == goal:
                T[a, s, s] = 1.0
                continue
            for move, p in ((a, intended), ((a - 1) % 4, (1 - intended) / 2), ((a + 1) % 4, (1 - intended) / 2)):
                r, c = position(s)
                target = (min(max(r + MOVES[move][0], 0), rows - 1), min(max(c + MOVES[move][1], 0), cols - 1))
                T[a, s, fell if target in cliff else index[target]] += p
    Z = np.zeros((A, S, O))
    for s in range(S):
        r, c = position(s)
        Z[:, s, r * cols + c] += accuracy
        for dr, dc in MOVES:
            nr, nc = min(max(r + dr, 0), rows - 1), min(max(c + dc, 0), cols - 1)
            Z[:, s, nr * cols + nc] += (1 - accuracy) / 4
    R = np.zeros((S, A))
    for s in range(S):
        r, c = position(s)
        distance = abs(r - CLIFF_GOAL[0]) + abs(c - CLIFF_GOAL[1])
        R[s] = 0.0 if s == goal else (cliff_reward if s == fell else -step_cost - distance_cost * distance)
    initial = np.zeros(S)
    initial[index[CLIFF_START]] = 1.0
    terminal = np.zeros(S, dtype=bool)
    terminal[goal] = True
    hazard = np.zeros((S, A), dtype=bool)
    hazard[fell] = True
    return dict(T=T, Z=Z, R=R, initial=initial, terminal=terminal, hazard=hazard, success=terminal.copy(),
                initial_observation=CLIFF_START[0] * cols + CLIFF_START[1])
