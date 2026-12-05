"""Root statistics of the last planning call, for debugging.

On every ``action`` call the planners record the immediate reward and backed-up Q
of each root action (and W-RSS its backup internals); ``debug=True`` prints them.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from POMDPPlanners.core.tree import ActionNode, BeliefNode


class RootDebugMixin:
    """Records and prints the root action statistics of the last planning call.

    The state lives in underscore attributes: ``Policy.config_id`` (the cache key)
    serialises every public attribute, and these per-call dicts must not enter it.
    """

    def _init_root_debug(self, debug: bool) -> None:
        # ``debug`` is the base ``Policy`` attribute; it also enables the library's debug logs.
        self.debug = bool(debug)
        self._last_root_q_values: Dict[Any, float] = {}
        self._last_root_immediate_rewards: Dict[Any, float] = {}
        self._last_chosen_action: Any = None
        # Planner-specific extras keyed by action (W-RSS backup internals).
        self._last_root_backup_details: Dict[Any, Dict[str, float]] = {}

    @property
    def last_root_q_values(self) -> Dict[Any, float]:
        """Backed-up Q-value of each root action from the last plan."""
        return self._last_root_q_values

    @property
    def last_root_immediate_rewards(self) -> Dict[Any, float]:
        """Immediate expected reward of each root action from the last plan."""
        return self._last_root_immediate_rewards

    @property
    def last_chosen_action(self) -> Any:
        """The action selected at the root by the last plan."""
        return self._last_chosen_action

    @property
    def last_root_backup_details(self) -> Dict[Any, Dict[str, float]]:
        """Planner-specific robust-backup internals per root action."""
        return self._last_root_backup_details

    def _record_root(
        self,
        tree: BeliefNode,
        chosen: Any,
        backup_details: Optional[Dict[Any, Dict[str, float]]] = None,
    ) -> None:
        q_values: Dict[Any, float] = {}
        immediate: Dict[Any, float] = {}
        for child in tree.children:
            if not isinstance(child, ActionNode):
                continue
            q_values[child.action] = float(child.q_value)
            immediate[child.action] = (
                float(child.immediate_reward)
                if child.immediate_reward is not None
                else float("nan")
            )
        self._last_root_q_values = q_values
        self._last_root_immediate_rewards = immediate
        self._last_chosen_action = chosen
        self._last_root_backup_details = backup_details or {}

        if self.debug:
            print(self._format_root_debug())

    def _format_root_debug(self) -> str:
        name = getattr(self, "name", type(self).__name__)
        lines = [f"[{name}] root action values (chosen -> {self.last_chosen_action!r}):"]
        for action, q in sorted(
            self.last_root_q_values.items(), key=lambda kv: kv[1], reverse=True
        ):
            marker = "  <== chosen" if action == self.last_chosen_action else ""
            reward = self.last_root_immediate_rewards.get(action, float("nan"))
            detail = self.last_root_backup_details.get(action)
            detail_str = ""
            if detail:
                detail_str = "  " + " ".join(
                    f"{key}={value:.3f}" for key, value in detail.items()
                )
            lines.append(
                f"    action={action!r:<18} R={reward:8.3f}  Q={q:9.3f}"
                f"{detail_str}{marker}"
            )
        return "\n".join(lines)
