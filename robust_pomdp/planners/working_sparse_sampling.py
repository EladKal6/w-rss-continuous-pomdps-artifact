"""Sparse sampling (Oracle SS and Nominal SS).

POMDPPlanners' ``BaseSparseSamplingDiscreteActionsPlanner`` stores
``branching_factor`` but expands one belief child per action node; this planner
samples ``branching_factor`` outcomes per action node, the usual sparse-sampling
definition. It is reward-maximising:

- leaf action-node Q uses immediate expected reward
- non-leaf action-node Q uses immediate expected reward + ``gamma`` * mean(child V)
- belief-node V is max over action Q
"""

from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from POMDPPlanners.core.belief import Belief
from POMDPPlanners.core.cost import belief_expectation_reward
from POMDPPlanners.core.environment import DiscreteActionsEnvironment
from POMDPPlanners.core.policy import PolicyRunData
from POMDPPlanners.core.tree import (
    ActionNode,
    BeliefNode,
    get_optimal_action_reward_setting,
)
from POMDPPlanners.planners.sparse_sampling_planners.sparse_sampling import (
    BaseSparseSamplingDiscreteActionsPlanner,
)

from robust_pomdp.planners._debug import RootDebugMixin


class WorkingSparseSamplingDiscreteActionsPlanner(
    RootDebugMixin, BaseSparseSamplingDiscreteActionsPlanner
):
    """Sparse sampling that actually uses ``branching_factor`` during expansion."""

    def __init__(
        self,
        environment: DiscreteActionsEnvironment,
        branching_factor: int,
        depth: int,
        name: str = "WorkingSparseSamplingDiscreteActionsPlanner",
        debug: bool = False,
    ):
        super().__init__(
            environment=environment,
            branching_factor=branching_factor,
            depth=depth,
            name=name,
        )
        self._init_root_debug(debug)

    def action(self, belief: Belief) -> Tuple[List[Any], PolicyRunData]:
        if not isinstance(belief, Belief):
            raise TypeError("belief must be a Belief instance")

        tree = self._learn_belief_tree(belief)
        action = get_optimal_action_reward_setting(tree)
        self._record_root(tree, action)
        return [action], PolicyRunData(info_variables=[])

    def _build_tree(self, belief_node: BeliefNode, current_depth: int):
        if current_depth == self.depth:
            self._set_last_belief_node(belief_node)
            return

        for action in self.environment.get_actions():  # type: ignore[attr-defined]
            action_node = ActionNode(
                action=action, parent=belief_node, children=tuple(), data=None
            )

            for _ in range(self.branching_factor):
                state = belief_node.belief.sample()
                next_state = self.environment.sample_next_state(state, action)
                next_observation = self.environment.sample_observation(next_state, action)

                next_belief = belief_node.belief.update(
                    action=action, observation=next_observation, pomdp=self.environment
                )
                next_belief_node = BeliefNode(
                    belief=next_belief, parent=action_node, children=tuple(), data=None
                )

                self._build_tree(
                    belief_node=next_belief_node, current_depth=current_depth + 1
                )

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

        children_v = np.fromiter(
            (child.v_value for child in node.children),
            dtype=float,
            count=len(node.children),
        )
        node.q_value = node.immediate_reward + self.environment.discount_factor * float(
            children_v.mean()
        )

    def _update_belief_node_v_value(self, node: BeliefNode):
        node.v_value = max(child.q_value for child in node.children)
