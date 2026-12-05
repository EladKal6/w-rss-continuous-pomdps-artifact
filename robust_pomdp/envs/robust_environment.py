"""Robust POMDP wrapper: the world follows the true model, the belief the nominal one.

The same problem is described by two environments with different transition and
observation models:

- ``true_env`` drives the world: the simulator samples next states and
  observations and collects rewards through it.
- ``nominal_env`` is the agent's model: planners are built on it and the episode
  belief is updated with it.

A ``WeightedParticleBelief`` update calls only ``sample_next_state_batch`` and
``observation_log_probability_per_state``, which the simulator never uses to step
the world. The wrapper therefore sends the belief-update methods to
``nominal_env`` and the world-stepping methods (``reward``, ``sample_next_state``,
``sample_observation``, ``is_terminal``, the initial distributions) to
``true_env``. POMDPPlanners' ``EpisodeRunner`` updates the belief through the
wrapper, so the update uses the nominal model without any change to the library.
When both environments are the same model, the wrapper changes nothing.
"""

from collections.abc import Hashable
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from POMDPPlanners.core.distributions import Distribution
from POMDPPlanners.core.environment import (
    DiscreteActionsEnvironment,
    Environment,
)
from POMDPPlanners.core.serialization import serialize_value as serialize_value_base
from POMDPPlanners.utils.config_to_id import config_to_id


class RobustPOMDP(Environment):
    """Robust POMDP over a *true* and a *nominal* environment.

    World-stepping methods (``reward``, ``reward_batch``, ``sample_next_state``,
    ``sample_observation``, ``is_terminal``, the initial distributions and the
    metric hooks) use ``true_env``; belief-update methods
    (``sample_next_state_batch`` and the transition and observation log
    probabilities) use ``nominal_env``. The two environments must share
    ``space_info`` and ``discount_factor``; the reward range is the true one.

    Attributes:
        true_env: the model that rolls out the world.
        nominal_env: the model the agent plans and updates beliefs with.
    """

    def __init__(
        self,
        true_env: Environment,
        nominal_env: Environment,
        name: str = "RobustPOMDP",
        output_dir: Optional[Path] = None,
        debug: bool = False,
        use_queue_logger: bool = False,
    ):
        if not isinstance(true_env, Environment):
            raise TypeError(
                f"true_env must be an Environment instance, got {type(true_env).__name__}"
            )
        if not isinstance(nominal_env, Environment):
            raise TypeError(
                f"nominal_env must be an Environment instance, got {type(nominal_env).__name__}"
            )
        if true_env.space_info != nominal_env.space_info:
            raise ValueError(
                "true_env and nominal_env must share the same space_info, "
                f"got true={true_env.space_info} and nominal={nominal_env.space_info}"
            )
        if true_env.discount_factor != nominal_env.discount_factor:
            raise ValueError(
                "true_env and nominal_env must share the same discount_factor, "
                f"got true={true_env.discount_factor} and nominal={nominal_env.discount_factor}"
            )

        super().__init__(
            discount_factor=true_env.discount_factor,
            name=name,
            space_info=true_env.space_info,
            reward_range=true_env.reward_range,
            output_dir=output_dir,
            debug=debug,
            use_queue_logger=use_queue_logger,
        )

        self.true_env = true_env
        self.nominal_env = nominal_env

        if true_env.reward_range != nominal_env.reward_range:
            self.logger.warning(
                "true_env.reward_range=%s differs from nominal_env.reward_range=%s; "
                "the wrapper exposes the true reward_range.",
                true_env.reward_range,
                nominal_env.reward_range,
            )

    # ── World stepping (simulator) -> true_env ──────────────────────

    def sample_next_state(self, state: Any, action: Any, n_samples: int = 1) -> Any:
        return self.true_env.sample_next_state(state=state, action=action, n_samples=n_samples)

    def sample_observation(self, next_state: Any, action: Any, n_samples: int = 1) -> Any:
        return self.true_env.sample_observation(
            next_state=next_state, action=action, n_samples=n_samples
        )

    def reward(self, state: Any, action: Any) -> float:
        return self.true_env.reward(state=state, action=action)

    def reward_batch(
        self, states: Union[np.ndarray, Sequence[Any]], action: Any
    ) -> np.ndarray:
        return self.true_env.reward_batch(states=states, action=action)

    def is_terminal(self, state: Any) -> bool:
        return self.true_env.is_terminal(state=state)

    def initial_state_dist(self) -> Distribution:
        return self.true_env.initial_state_dist()

    def initial_observation_dist(self) -> Distribution:
        return self.true_env.initial_observation_dist()

    # ── Belief update (agent) -> nominal_env ─────────────────────────

    def sample_next_state_batch(self, states: Any, action: Any) -> Any:
        return self.nominal_env.sample_next_state_batch(states=states, action=action)

    def observation_log_probability_per_state(
        self, next_states: Any, action: Any, observation: Any
    ) -> np.ndarray:
        return self.nominal_env.observation_log_probability_per_state(
            next_states=next_states, action=action, observation=observation
        )

    def transition_log_probability(
        self, state: Any, action: Any, next_states: Any
    ) -> np.ndarray:
        return self.nominal_env.transition_log_probability(
            state=state, action=action, next_states=next_states
        )

    def observation_log_probability(
        self, next_state: Any, action: Any, observations: Any
    ) -> np.ndarray:
        return self.nominal_env.observation_log_probability(
            next_state=next_state, action=action, observations=observations
        )

    def observation_log_probability_single(
        self, next_state: Any, action: Any, observation: Any
    ) -> float:
        return self.nominal_env.observation_log_probability_single(
            next_state=next_state, action=action, observation=observation
        )

    # ── Equality and hashing (shared spaces) ─────────────────────────

    def is_equal_observation(self, observation1: Any, observation2: Any) -> bool:
        return self.true_env.is_equal_observation(
            observation1=observation1, observation2=observation2
        )

    def hash_action(self, action: Any) -> Hashable:
        return self.true_env.hash_action(action=action)

    def hash_observation(self, observation: Any) -> Hashable:
        return self.true_env.hash_observation(observation=observation)

    # ── Visualization / metrics ─────────────────────────────────────

    def cache_visualization(self, history, cache_path: Path) -> None:
        self.true_env.cache_visualization(history=history, cache_path=cache_path)

    def get_metric_names(self) -> List[str]:
        return self.true_env.get_metric_names()

    def compute_metrics(self, histories):
        return self.true_env.compute_metrics(histories=histories)

    # ── Identity / serialization ────────────────────────────────────

    @property
    def config_id(self) -> str:
        """Stable identifier combining the ids of both environments."""
        return config_to_id(
            {
                "wrapper_class": f"{self.__class__.__module__}.{self.__class__.__name__}",
                "name": self.name,
                "true_env": self.true_env.config_id,
                "nominal_env": self.nominal_env.config_id,
            }
        )

    def __hash__(self) -> int:
        return hash(self.config_id)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise both environments (the default serializer cannot)."""
        return {
            "class": f"{self.__class__.__module__}.{self.__class__.__name__}",
            "module": self.__class__.__module__,
            "params": {
                "true_env": self.true_env.to_dict(),
                "nominal_env": self.nominal_env.to_dict(),
                "name": self.name,
                "output_dir": serialize_value_base(self.output_dir),
                "debug": self.debug,
                "use_queue_logger": self.use_queue_logger,
            },
            "config_id": self.config_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RobustPOMDP":
        """Inverse of :meth:`to_dict`."""
        if "class" not in data or "params" not in data:
            raise ValueError("RobustPOMDP data missing required fields: class or params")

        params = dict(data["params"])
        params["true_env"] = Environment.from_dict(params["true_env"])
        params["nominal_env"] = Environment.from_dict(params["nominal_env"])
        output_dir = params.get("output_dir")
        if isinstance(output_dir, dict) and output_dir.get("__type__") == "Path":
            params["output_dir"] = Path(output_dir["value"])
        elif isinstance(output_dir, str):
            params["output_dir"] = Path(output_dir)

        target_cls: type = cls
        class_path = data["class"]
        if class_path != f"{cls.__module__}.{cls.__name__}":
            module_name = ".".join(class_path.split(".")[:-1])
            class_name = class_path.split(".")[-1]
            import importlib  # pylint: disable=import-outside-toplevel

            module = importlib.import_module(module_name)
            target_cls = getattr(module, class_name)

        return target_cls(**params)


class RobustDiscreteActionsPOMDP(RobustPOMDP, DiscreteActionsEnvironment):
    """Robust wrapper for discrete action spaces; adds :meth:`get_actions`."""

    def __init__(
        self,
        true_env: DiscreteActionsEnvironment,
        nominal_env: DiscreteActionsEnvironment,
        name: str = "RobustDiscreteActionsPOMDP",
        output_dir: Optional[Path] = None,
        debug: bool = False,
        use_queue_logger: bool = False,
    ):
        if not isinstance(true_env, DiscreteActionsEnvironment):
            raise TypeError(
                "true_env must be a DiscreteActionsEnvironment instance, "
                f"got {type(true_env).__name__}"
            )
        if not isinstance(nominal_env, DiscreteActionsEnvironment):
            raise TypeError(
                "nominal_env must be a DiscreteActionsEnvironment instance, "
                f"got {type(nominal_env).__name__}"
            )
        super().__init__(
            true_env=true_env,
            nominal_env=nominal_env,
            name=name,
            output_dir=output_dir,
            debug=debug,
            use_queue_logger=use_queue_logger,
        )

    def get_actions(self) -> List[Any]:
        return self.true_env.get_actions()  # type: ignore[attr-defined]


def make_robust_pomdp(
    true_env: Environment,
    nominal_env: Environment,
    name: Optional[str] = None,
    output_dir: Optional[Path] = None,
    debug: bool = False,
    use_queue_logger: bool = False,
) -> RobustPOMDP:
    """A :class:`RobustDiscreteActionsPOMDP` when both environments have discrete
    actions, otherwise a :class:`RobustPOMDP`."""
    if isinstance(true_env, DiscreteActionsEnvironment) and isinstance(
        nominal_env, DiscreteActionsEnvironment
    ):
        return RobustDiscreteActionsPOMDP(
            true_env=true_env,
            nominal_env=nominal_env,
            name=name if name is not None else "RobustDiscreteActionsPOMDP",
            output_dir=output_dir,
            debug=debug,
            use_queue_logger=use_queue_logger,
        )
    return RobustPOMDP(
        true_env=true_env,
        nominal_env=nominal_env,
        name=name if name is not None else "RobustPOMDP",
        output_dir=output_dir,
        debug=debug,
        use_queue_logger=use_queue_logger,
    )
