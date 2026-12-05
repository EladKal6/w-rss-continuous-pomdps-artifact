"""The racetrack of Sutton and Barto (2018, Exercise 5.12, left track of Figure 5.5).

* The car's state is its cell and its velocity ``(v_x, v_y)`` (rightwards, upwards), each in
  ``0 .. 4``. The nine actions are the velocity increments ``(a_x, a_y)`` in ``{-1, 0, 1}^2``.
* With probability ``failure`` both increments are zero (the textbook uses 0.1); otherwise
  ``v' = clip(v + a, 0, 4)``. Away from the start line, an increment that would stop the car
  (``v' = (0, 0)``) is ignored.
* The car moves from ``(r, c)`` to ``(r - v'_y, c + v'_x)``. Its projected path, the cells
  ``(r - floor(k v'_y / n + 1/2), c + floor(k v'_x / n + 1/2))`` for ``k = 1 .. n`` with
  ``n = max(v'_x, v'_y)``, is checked in order: reaching a finish cell ends the episode; leaving
  the track first is a crash, after which the car restarts on a uniformly drawn start cell with
  zero velocity.
* The car's position is observed through the cell sensor of our FrozenLake and CliffWalking
  benchmarks (own cell 0.95, each cardinal neighbour 0.0125); the velocity is not observed.
* Reward: the textbook's -1 per step plus the distance cost of FrozenLake and CliffWalking,
  ``-1 - 0.2 d``, with ``d`` the shortest track path to the finish line; 0 once finished.

The model is a finite POMDP stored sparsely: for each state and action, the successor without
failure, the successor with failure, and ``CRASH`` for the uniform restart distribution. States
are single integer indices, as in :mod:`robust_pomdp.envs.textbook`.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from POMDPPlanners.core.environment import SpaceType
from robust_pomdp.envs._library_adapter import LibraryAdapter, add_offset
from robust_pomdp.envs.textbook import TableInitial

# Left track of Figure 5.5 ('.' off the track, 'o' track, 'S' start line, 'F' finish line), as digitised
# identically in vojtamolda/reinforcement-learning-an-introduction (chapter05/racetrack/figure05-05-left.csv)
# and loevlie/Reinforcement_Learning_Tufts (RaceTrack_Monte_Carlo/left_track.npy).
LEFT_TRACK = (
    "...oooooooooooooF",
    "..ooooooooooooooF",
    "..ooooooooooooooF",
    ".oooooooooooooooF",
    "ooooooooooooooooF",
    "ooooooooooooooooF",
    "oooooooooo.......",
    "ooooooooo........",
    "ooooooooo........",
    "ooooooooo........",
    "ooooooooo........",
    "ooooooooo........",
    "ooooooooo........",
    "ooooooooo........",
    ".oooooooo........",
    ".oooooooo........",
    ".oooooooo........",
    ".oooooooo........",
    ".oooooooo........",
    ".oooooooo........",
    ".oooooooo........",
    ".oooooooo........",
    "..ooooooo........",
    "..ooooooo........",
    "..ooooooo........",
    "..ooooooo........",
    "..ooooooo........",
    "..ooooooo........",
    "..ooooooo........",
    "...oooooo........",
    "...oooooo........",
    "...SSSSSS........",
)
MAX_SPEED = 4
SPEEDS = MAX_SPEED + 1
ACTIONS = tuple((ax, ay) for ay in (-1, 0, 1) for ax in (-1, 0, 1))  # index 3 (a_y + 1) + (a_x + 1)
CRASH, FINISH = -1, -2
NEIGHBOURS = ((-1, 0), (0, 1), (1, 0), (0, -1))


class Layout:
    """Cells of a track, the shortest path length to the finish line, and the path check."""

    def __init__(self, rows=LEFT_TRACK):
        self.rows = tuple(rows)
        self.shape = (len(self.rows), len(self.rows[0]))
        if any(len(r) != self.shape[1] for r in self.rows):
            raise ValueError("track rows must have equal length")
        self.track = {(r, c) for r, row in enumerate(self.rows) for c, ch in enumerate(row) if ch in "oSF"}
        self.start = [(r, c) for r, row in enumerate(self.rows) for c, ch in enumerate(row) if ch == "S"]
        self.finish = {(r, c) for r, row in enumerate(self.rows) for c, ch in enumerate(row) if ch == "F"}
        self.cells = [cell for cell in sorted(self.track) if cell not in self.finish]  # where the car can be
        self.distance = self._distances()

    def _distances(self):
        distance = {cell: 0 for cell in self.finish}
        queue = deque(sorted(self.finish))
        while queue:
            r, c = queue.popleft()
            for dr, dc in NEIGHBOURS:
                cell = (r + dr, c + dc)
                if cell in self.track and cell not in distance:
                    distance[cell] = distance[(r, c)] + 1
                    queue.append(cell)
        missing = [cell for cell in self.cells if cell not in distance]
        if missing:
            raise ValueError(f"cells without a path to the finish line: {missing}")
        return distance

    @staticmethod
    def path(cell, vx, vy):
        """Cells of the projected path after the start cell, in order."""
        n = max(vx, vy)
        r, c = cell
        # floor(k v / n + 1/2) in integer arithmetic
        return [(r - (2 * k * vy + n) // (2 * n), c + (2 * k * vx + n) // (2 * n)) for k in range(1, n + 1)]

    def move(self, cell, vx, vy):
        """Landing cell, ``FINISH`` or ``CRASH``."""
        for step in self.path(cell, vx, vy):
            if step in self.finish:
                return FINISH
            if step not in self.track:
                return CRASH
        return cell if max(vx, vy) == 0 else step


def velocity_update(cell_on_start: bool, vx: int, vy: int, ax: int, ay: int):
    """Velocity after a successful increment; an increment that would stop the car off the start line is ignored."""
    nx, ny = min(max(vx + ax, 0), MAX_SPEED), min(max(vy + ay, 0), MAX_SPEED)
    if nx == 0 and ny == 0 and not cell_on_start:
        return vx, vy
    return nx, ny


class Racetrack(LibraryAdapter):
    """Racetrack POMDP with failure probability ``failure``.

    State index ``i * 25 + 5 v_x + v_y`` for the ``i``-th non-finish track cell, then one
    crash state per start cell (entered only by a crash; same dynamics, reward and sensor as the
    start cell with zero velocity), then the absorbing ``finished`` state.
    """

    n_actions = len(ACTIONS)

    def __init__(self, name, specification, discount_factor, failure, accuracy=0.95, distance_cost=0.2,
                 step_cost=1.0, reward_offset=0.0, layout: Layout | None = None):
        if not 0.0 <= failure <= 1.0 or not 0.0 <= accuracy <= 1.0:
            raise ValueError("probabilities must lie in [0, 1]")
        self.layout = layout or Layout()
        self.failure = float(failure)
        L = self.layout
        rows, cols = L.shape
        n_cells = len(L.cells)
        cell_index = {cell: i for i, cell in enumerate(L.cells)}
        self.n_moving = n_cells * SPEEDS * SPEEDS
        self.crash_base = self.n_moving
        self.finished = self.crash_base + len(L.start)
        S = self.finished + 1
        self.n_states = S

        # per-state attributes
        self.cell = np.empty(S, dtype=int)            # index into L.cells (-1 for finished)
        self.velocity = np.zeros((S, 2), dtype=int)   # (v_x, v_y)
        for i in range(n_cells):
            for vx in range(SPEEDS):
                for vy in range(SPEEDS):
                    s = i * SPEEDS * SPEEDS + vx * SPEEDS + vy
                    self.cell[s], self.velocity[s] = i, (vx, vy)
        for j, start in enumerate(L.start):
            self.cell[self.crash_base + j] = cell_index[start]
        self.cell[self.finished] = -1
        self.is_crash = np.zeros(S, dtype=bool)
        self.is_crash[self.crash_base:self.finished] = True

        def state_of(cell, vx, vy):
            return cell_index[cell] * SPEEDS * SPEEDS + vx * SPEEDS + vy

        # successors: intended[s, a] (no failure) and failed[s] (zero increment)
        landing = {}

        def successor(cell, vx, vy):
            key = (cell, vx, vy)
            if key not in landing:
                outcome = L.move(cell, vx, vy)
                landing[key] = (self.finished if outcome == FINISH else
                                CRASH if outcome == CRASH else state_of(outcome, vx, vy))
            return landing[key]

        start_cells = set(L.start)
        self.intended = np.empty((S, self.n_actions), dtype=int)
        self.failed = np.empty(S, dtype=int)
        for s in range(S):
            if s == self.finished:
                self.intended[s], self.failed[s] = self.finished, self.finished
                continue
            cell = L.cells[self.cell[s]]
            vx, vy = self.velocity[s]
            on_start = cell in start_cells
            self.failed[s] = successor(cell, *velocity_update(on_start, vx, vy, 0, 0))
            for a, (ax, ay) in enumerate(ACTIONS):
                self.intended[s, a] = successor(cell, *velocity_update(on_start, vx, vy, ax, ay))

        # rewards
        distance = np.array([L.distance[cell] for cell in L.cells], dtype=float)
        self.R = np.zeros(S)
        self.R[:self.finished] = -float(step_cost) - float(distance_cost) * distance[self.cell[:self.finished]]

        # sensor: grid cells plus one 'finished' symbol
        self.n_observations = rows * cols + 1
        self.finished_observation = rows * cols
        grid = np.array([r * cols + c for r, c in L.cells])
        self.observed_cell = np.full(S, self.finished_observation, dtype=int)
        self.observed_cell[:self.finished] = grid[self.cell[:self.finished]]
        self.Z = np.zeros((rows * cols + 1, self.n_observations))
        for r in range(rows):
            for c in range(cols):
                row = self.Z[r * cols + c]
                row[r * cols + c] += accuracy
                for dr, dc in NEIGHBOURS:
                    nr, nc = r + dr, c + dc
                    target = nr * cols + nc if 0 <= nr < rows and 0 <= nc < cols else r * cols + c
                    row[target] += (1.0 - accuracy) / 4.0
        self.Z[self.finished_observation, self.finished_observation] = 1.0
        self._Z_cum = np.cumsum(self.Z, axis=-1)

        self.initial = np.zeros(S)
        for start in L.start:
            self.initial[state_of(start, 0, 0)] = 1.0 / len(L.start)
        self.initial_observation = L.start[0][0] * cols + L.start[0][1]
        super().__init__(name, specification, discount_factor, (float(self.R.min()), float(self.R.max())),
                         reward_offset, SpaceType.DISCRETE)

    # --- model ------------------------------------------------------------------------

    @staticmethod
    def _index(states):
        return np.atleast_2d(np.asarray(states, dtype=float))[:, 0].astype(int)

    def initial_state_dist(self):
        return TableInitial(self.initial)

    def initial_observation_dist(self):
        return TableInitial(np.eye(self.n_observations)[self.initial_observation])

    def is_terminal(self, state):
        return int(np.asarray(state).ravel()[0]) == self.finished

    def absorbing_reward(self, state):
        return float(self.R[int(np.asarray(state).ravel()[0])])

    def sample_next_state_batch(self, states, action):
        index = self._index(states)
        fail = np.random.random(len(index)) < self.failure
        nxt = np.where(fail, self.failed[index], self.intended[index, int(action)])
        crashed = nxt == CRASH
        if crashed.any():
            nxt[crashed] = self.crash_base + np.random.randint(len(self.layout.start), size=int(crashed.sum()))
        return nxt.astype(float)[:, None]

    def transition_probabilities(self, state: int, action: int) -> np.ndarray:
        """Dense row ``T(. | state, action)`` (for tests and calibration)."""
        row = np.zeros(self.n_states)
        for target, p in ((self.intended[state, action], 1.0 - self.failure), (self.failed[state], self.failure)):
            if target == CRASH:
                row[self.crash_base:self.finished] += p / len(self.layout.start)
            else:
                row[target] += p
        return row

    def transition_log_probability(self, state, action, next_states):
        row = self.transition_probabilities(int(self._index(state)[0]), int(action))
        with np.errstate(divide="ignore"):
            return np.log(row[self._index(next_states)])

    def reward_batch(self, states, action):
        return add_offset(self.R[self._index(states)], self.reward_offset)

    def sample_observation(self, next_state, action, n_samples=1):
        row = self._Z_cum[self.observed_cell[int(self._index(next_state)[0])]]
        samples = np.minimum(np.searchsorted(row, np.random.random(n_samples), side="right"), len(row) - 1)
        return int(samples[0]) if n_samples == 1 else samples

    def observation_log_probability_per_state(self, next_states, action, observation):
        with np.errstate(divide="ignore"):
            return np.log(self.Z[self.observed_cell[self._index(next_states)], int(observation)])

    def hash_observation(self, observation):
        return int(observation)

    def _observation_rows(self, observations):
        return list(np.atleast_1d(observations))

    def episode_metrics(self, history):
        """Hazard: a crash; success: the finish line was crossed."""
        nxt = [int(self._index(s.next_state)[0]) for s in history.history if s.action is not None]
        crashes = int(sum(self.is_crash[n] for n in nxt))
        return {"catastrophe_rate": float(crashes > 0), "catastrophe_count": crashes,
                "success_rate": float(any(n == self.finished for n in nxt))}


def transition_radius(true: Racetrack, nominal: Racetrack) -> float:
    """Exact max over all rows of TV(T(.|s,a), T_nom(.|s,a)), enumerating the sparse rows.

    A row mixes two successor distributions with weights (1 - p, p); the two models share the
    successors, so the row distance is |p - p_nom| times the distance between the successors
    (1 if they differ: distinct states, or a crash against a non-crash state; 0 if equal).
    """
    if not (np.array_equal(true.intended, nominal.intended) and np.array_equal(true.failed, nominal.failed)):
        raise ValueError("the two models must share their successors")
    differ = true.intended != true.failed[:, None]
    return float(abs(true.failure - nominal.failure)) if differ.any() else 0.0
