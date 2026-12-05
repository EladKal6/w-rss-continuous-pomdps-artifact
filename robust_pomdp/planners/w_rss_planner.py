"""W-RSS: robust sparse sampling over weighted particle beliefs.

For an action node with K sampled child beliefs and child values V_1..V_K the
robust backup is

    Q(b, a) = R(b, a) + gamma * max_{eta in [0, L]} [ -rho * eta
                                  + (1/K) sum_i min_j (V_j + eta * C_ij) ],

the dual of the worst case over a Wasserstein ball of radius ``rho`` around
the K sampled children (see :mod:`robust_pomdp.planners.robust_backup`).

The ground cost C_ij between sibling beliefs is ``"tv_match"`` (matched TV, the
paper's metric), ``"tv"`` (TV between the represented distributions) or ``"unit"``
(C_ij = 1 for i != j). When no state carries weight in two siblings, all three are
1 off the diagonal and the closed form of the unit cost is used.

Tree construction is inherited from the POMDPPlanners sparse-sampling base and
draws exactly the same random numbers as the non-robust planner, so seeded runs
of both planners stay aligned until a decision differs. ``depth = D`` expands D
sampled levels and scores the deepest action nodes by their immediate expected
reward, i.e. the paper's horizon H = D + 1.
"""

from __future__ import annotations

from array import array
from typing import Any, Iterator, List, Tuple

import numpy as np

from POMDPPlanners.core.belief import Belief
from POMDPPlanners.core.cost import belief_expectation_reward
from POMDPPlanners.core.environment import DiscreteActionsEnvironment
from POMDPPlanners.core.policy import PolicyInfoVariable, PolicyRunData
from POMDPPlanners.core.tree import (
    ActionNode,
    BeliefNode,
    get_optimal_action_reward_setting,
)
from POMDPPlanners.planners.sparse_sampling_planners.sparse_sampling import (
    BaseSparseSamplingDiscreteActionsPlanner,
)

from robust_pomdp.planners._debug import RootDebugMixin
from robust_pomdp.planners.robust_backup import (
    sibling_matched_tv,
    sibling_tv,
    threshold_index,
    tv_cost_expectation,
    unit_cost_terms,
)

GROUND_COSTS = ("unit", "tv", "tv_match")
SIBLING_COSTS = {"tv": sibling_tv, "tv_match": sibling_matched_tv}
DIAGNOSTICS = ("tv_backups", "overlapping_fraction", "cap_binding_fraction", "mean_min_tv", "mean_eta_over_cap")


_BELIEF = 0
_ACTION = 1


class _CompactTree:
    """Column store for the planning tree: parent/child links, values, visit counts
    and the belief/action payload. Much lighter than anytree nodes, with the same
    random draws."""

    def __init__(self) -> None:
        self.kind = bytearray()
        self.parent = array("i")
        self.first_child = array("i")
        self.last_child = array("i")
        self.next_sibling = array("i")
        self.visit_count = array("q")
        self.value = array("d")
        self.immediate_reward = array("d")
        self.payload: List[Any] = []

    def add(self, kind: int, payload: Any, parent: int = -1) -> int:
        node_id = len(self.kind)
        self.kind.append(kind)
        self.parent.append(parent)
        self.first_child.append(-1)
        self.last_child.append(-1)
        self.next_sibling.append(-1)
        self.visit_count.append(0)
        self.value.append(0.0)
        self.immediate_reward.append(float("nan"))
        self.payload.append(payload)

        if parent >= 0:
            previous = self.last_child[parent]
            if previous < 0:
                self.first_child[parent] = node_id
            else:
                self.next_sibling[previous] = node_id
            self.last_child[parent] = node_id
        return node_id

    def children(self, node_id: int) -> Iterator[int]:
        child = self.first_child[node_id]
        while child >= 0:
            yield child
            child = self.next_sibling[child]


class WRSSPlanner(RootDebugMixin, BaseSparseSamplingDiscreteActionsPlanner):
    """W-RSS over weighted particle beliefs.

    Args:
        environment: the planning model (nominal, or true for an oracle).
        branching_factor: K, sampled child beliefs per action node.
        depth: D sampled levels; leaf actions are scored by R(b, a) (paper H = D + 1).
        uncertainty_radius: rho_B in [0, 1].
        ground_cost: ``"tv_match"``, ``"tv"`` or ``"unit"`` (see the module docstring).
        eta_cap: upper bound L of the dual variable; defaults to V_max / rho_B, with
            V_max = (r_max - r_min) / (1 - gamma) from ``environment.reward_range``
            (V_max when rho_B = 0).
        tree_backend: ``"arena"`` (compact, same random draws) or ``"anytree"``.
    """

    def __init__(
        self,
        environment: DiscreteActionsEnvironment,
        branching_factor: int,
        depth: int,
        uncertainty_radius: float,
        *,
        ground_cost: str,
        eta_cap: float | None = None,
        name: str = "WRSSPlanner",
        debug: bool = False,
        tree_backend: str = "anytree",
    ):
        if not isinstance(uncertainty_radius, (int, float)):
            raise TypeError("uncertainty_radius must be a float")
        if not 0.0 <= float(uncertainty_radius) <= 1.0:
            raise ValueError("uncertainty_radius must be in [0, 1]")
        if tree_backend not in {"anytree", "arena"}:
            raise ValueError("tree_backend must be 'anytree' or 'arena'")
        if ground_cost not in GROUND_COSTS:
            raise ValueError(f"ground_cost must be one of {GROUND_COSTS}")

        super().__init__(
            environment=environment,
            branching_factor=branching_factor,
            depth=depth,
            name=name,
        )

        self.uncertainty_radius = float(uncertainty_radius)
        self.ground_cost = ground_cost
        if eta_cap is None:
            low, high = environment.reward_range
            eta_cap = (high - low) / (1.0 - environment.discount_factor)
            if self.uncertainty_radius > 0:
                eta_cap /= self.uncertainty_radius
        if not np.isfinite(eta_cap) or eta_cap <= 0:
            raise ValueError("eta_cap must be finite and positive")
        self.eta_cap = float(eta_cap)
        self.tree_backend = tree_backend
        self._init_root_debug(debug)
        # Per-node robust-backup internals, keyed by ``id(node)``. Populated
        # only while debugging and reset at the start of each ``action`` call.
        self._node_backup_details: dict = {}
        self._stats = self._empty_stats()
        self._thresh_kth = threshold_index(branching_factor, self.uncertainty_radius)

    @classmethod
    def get_info_variable_names(cls) -> List[str]:
        return list(DIAGNOSTICS)

    @staticmethod
    def _empty_stats() -> dict:
        return {"backups": 0, "overlapping": 0, "cap_binding": 0, "min_tv": 0.0, "eta_over_cap": 0.0}

    def _robust_value(self, reward: float, children_q: np.ndarray, beliefs) -> tuple[float, dict]:
        """Q(b, a) from the immediate reward, child values and child beliefs."""
        gamma = self.environment.discount_factor
        radius = self.uncertainty_radius
        sibling_cost = SIBLING_COSTS.get(self.ground_cost)
        cost = sibling_cost(beliefs()) if sibling_cost is not None else None
        self._stats["backups"] += 1
        if cost is None:
            e_hat, v_min, v_thresh = unit_cost_terms(children_q, radius, self._thresh_kth)
            if self.ground_cost == "unit" or v_thresh - v_min <= self.eta_cap:
                value = reward + gamma * e_hat + gamma * radius * (v_min - v_thresh)
                if self.ground_cost != "unit":
                    self._stats["min_tv"] += 1.0
                    self._stats["eta_over_cap"] += (v_thresh - v_min) / self.eta_cap
                return value, {"e_hat": e_hat, "v_min": v_min, "v_thr": v_thresh, "K": float(children_q.size)}
            cost = np.ones((children_q.size, children_q.size)) - np.eye(children_q.size)
        else:
            self._stats["overlapping"] += 1
        robust, eta, binding = tv_cost_expectation(children_q, cost, radius, self.eta_cap)
        off_diagonal = cost[~np.eye(children_q.size, dtype=bool)]
        self._stats["cap_binding"] += int(binding)
        self._stats["min_tv"] += float(off_diagonal.min()) if off_diagonal.size else 1.0
        self._stats["eta_over_cap"] += eta / self.eta_cap
        return reward + gamma * robust, {"robust_expectation": robust, "eta": eta, "K": float(children_q.size)}

    def _run_data(self) -> PolicyRunData:
        if self.ground_cost == "unit":
            return PolicyRunData(info_variables=[])
        n = max(self._stats["backups"], 1)
        values = (self._stats["backups"], self._stats["overlapping"] / n, self._stats["cap_binding"] / n,
                  self._stats["min_tv"] / n, self._stats["eta_over_cap"] / n)
        return PolicyRunData(info_variables=[PolicyInfoVariable(k, float(v)) for k, v in zip(DIAGNOSTICS, values)])

    def _build_tree(self, belief_node: BeliefNode, current_depth: int):
        if current_depth == self.depth:
            self._set_last_belief_node(belief_node)
            return

        for action in self.environment.get_actions():  # type: ignore[attr-defined]
            child = ActionNode(action=action, parent=belief_node, children=tuple(), data=None)

            for _ in range(self.branching_factor):
                state = belief_node.belief.sample()
                next_state = self.environment.sample_next_state(state, action)
                next_observation = self.environment.sample_observation(next_state, action)

                next_belief = belief_node.belief.update(
                    action=action, observation=next_observation, pomdp=self.environment
                )
                next_belief_node = BeliefNode(
                    belief=next_belief, parent=child, children=tuple(), data=None
                )

                self._build_tree(belief_node=next_belief_node, current_depth=current_depth + 1)

    def action(self, belief: Belief) -> Tuple[List[Any], PolicyRunData]:
        if not isinstance(belief, Belief):
            raise TypeError("belief must be a Belief instance")

        self._stats = self._empty_stats()
        if self.tree_backend == "arena":
            return self._action_arena(belief)

        self._node_backup_details = {}
        tree = self._learn_belief_tree(belief)
        chosen = get_optimal_action_reward_setting(tree)

        # Surface only the *root* actions' robust-backup internals.
        root_details = {
            child.action: self._node_backup_details[id(child)]
            for child in tree.children
            if id(child) in self._node_backup_details
        }
        self._record_root(tree, chosen, backup_details=root_details)
        return [chosen], self._run_data()

    def _action_arena(self, belief: Belief) -> Tuple[List[Any], PolicyRunData]:
        """Plan with the compact tree, in the same operation order as the anytree backend."""

        tree, root_id, postorder = self._build_compact_tree(belief)
        backup_details: dict[int, dict[str, float]] = {}
        for node_id in postorder:
            if tree.kind[node_id] == _ACTION:
                if tree.first_child[node_id] < 0:
                    self._update_arena_leaf(tree, node_id)
                else:
                    detail = self._update_arena_non_leaf(tree, node_id)
                    if self.debug:
                        backup_details[node_id] = detail
            else:
                children = tree.children(node_id)
                tree.visit_count[node_id] = sum(
                    tree.visit_count[child_id] for child_id in children
                )
                tree.value[node_id] = max(
                    tree.value[child_id] for child_id in tree.children(node_id)
                )

        root_actions = list(tree.children(root_id))
        actions = [tree.payload[node_id] for node_id in root_actions]
        q_values = [tree.value[node_id] for node_id in root_actions]
        chosen = actions[int(np.argmax(q_values))]

        self._last_root_q_values = dict(zip(actions, q_values))
        self._last_root_immediate_rewards = {
            tree.payload[node_id]: float(tree.immediate_reward[node_id])
            for node_id in root_actions
        }
        self._last_chosen_action = chosen
        self._last_root_backup_details = {
            tree.payload[node_id]: backup_details[node_id]
            for node_id in root_actions
            if node_id in backup_details
        }
        if self.debug:
            print(self._format_root_debug())
        return [chosen], self._run_data()

    def _build_compact_tree(
        self, belief: Belief
    ) -> Tuple[_CompactTree, int, array]:
        tree = _CompactTree()
        postorder = array("i")
        root_id = tree.add(_BELIEF, belief)

        def build_belief(belief_id: int, current_depth: int) -> None:
            if current_depth == self.depth:
                # This matches _set_last_belief_node followed by PostOrderIter:
                # all leaf action nodes, then their belief parent.
                for action in self.environment.get_actions():  # type: ignore[attr-defined]
                    postorder.append(tree.add(_ACTION, action, belief_id))
                postorder.append(belief_id)
                return

            current_belief = tree.payload[belief_id]
            for action in self.environment.get_actions():  # type: ignore[attr-defined]
                action_id = tree.add(_ACTION, action, belief_id)
                for _ in range(self.branching_factor):
                    state = current_belief.sample()
                    next_state = self.environment.sample_next_state(state, action)
                    next_observation = self.environment.sample_observation(
                        next_state, action
                    )
                    next_belief = current_belief.update(
                        action=action,
                        observation=next_observation,
                        pomdp=self.environment,
                    )
                    next_belief_id = tree.add(_BELIEF, next_belief, action_id)
                    build_belief(next_belief_id, current_depth + 1)
                postorder.append(action_id)
            postorder.append(belief_id)

        build_belief(root_id, 0)
        return tree, root_id, postorder

    def _update_arena_leaf(self, tree: _CompactTree, node_id: int) -> None:
        parent_id = tree.parent[node_id]
        reward = belief_expectation_reward(
            belief=tree.payload[parent_id],
            action=tree.payload[node_id],
            env=self.environment,
        )
        tree.immediate_reward[node_id] = reward
        tree.value[node_id] = reward
        tree.visit_count[node_id] = 1

    def _update_arena_non_leaf(
        self, tree: _CompactTree, node_id: int
    ) -> dict[str, float]:
        parent_id = tree.parent[node_id]
        reward = belief_expectation_reward(
            belief=tree.payload[parent_id],
            action=tree.payload[node_id],
            env=self.environment,
        )
        tree.immediate_reward[node_id] = reward
        children = list(tree.children(node_id))
        children_q = np.fromiter((tree.value[c] for c in children), dtype=float, count=self.branching_factor)
        value, detail = self._robust_value(reward, children_q, lambda: [tree.payload[c] for c in children])
        tree.value[node_id] = value
        tree.visit_count[node_id] += 1
        return detail

    def _update_leaf_node_q_value(self, node: ActionNode):
        node.immediate_reward = belief_expectation_reward(
            belief=node.parent.belief, action=node.action, env=self.environment  # type: ignore
        )
        node.q_value = node.immediate_reward

    def _update_non_leaf_action_node_q_value(self, node: ActionNode):
        if node.immediate_reward is None:
            node.immediate_reward = belief_expectation_reward(
                belief=node.parent.belief, action=node.action, env=self.environment  # type: ignore
            )
        children_q = np.fromiter(
            (child.v_value for child in node.children),
            dtype=float,
            count=len(node.children),
        )
        node.q_value, detail = self._robust_value(
            node.immediate_reward, children_q, lambda: [child.belief for child in node.children]
        )
        if self.debug:
            self._node_backup_details[id(node)] = detail

    def _update_belief_node_v_value(self, node: BeliefNode):
        node.v_value = max(child.q_value for child in node.children)
