"""True/nominal model pairs for the six benchmarks, built from explicit parameters.

Each builder receives the parameters of one mismatch level (merged over the
benchmark defaults below), constructs the true model and the nominal model,
computes their total-variation radii and returns them as an
:class:`EnvironmentPair`. Rewards are shared exactly by the two models; only
transition and observation parameters differ.

Defaults are the values used in the paper. Parameter meanings:

* ``safety_ant``: ``velocity_noise_scale`` multiplies the nominal velocity-sensor
  standard deviation (true 0.25); physics is shared.
* ``laser_tag`` / ``sub_hunt``: ``true_model`` and ``nominal_model`` hold the only
  parameters allowed to differ (movement error, sensor noise std or scale).
* ``frozen_lake``: ``delta_t`` raises the nominal intended-move probability on
  the uncertain tiles; ``delta_q`` raises their nominal observation accuracy.
* ``cliff_walking``: ``delta_t`` raises the nominal intended-move probability
  (true 1/3).
* ``racetrack``: the nominal probability that a velocity change fails is
  ``true_failure - delta_t``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Tuple

import numpy as np

from POMDPPlanners.core.environment import Environment
from POMDPPlanners.environments.safety_ant_velocity_pomdp.safety_ant_velocity_pomdp import (
    SafeAntVelocityPOMDP,
)
from robust_pomdp.calibration import TVCalibration
from robust_pomdp.envs import racetrack as racetrack_module
from robust_pomdp.envs import textbook
from robust_pomdp.envs.frozen_lake import FrozenLakePayout, FrozenLakePOMDP
from robust_pomdp.envs.laser_tag import CalibratedLaserTag
from robust_pomdp.envs.safety_ant import SafetyAntPayout
from robust_pomdp.envs.sub_hunt import SubHuntPOMDP


@dataclass
class EnvironmentPair:
    key: str
    true: Environment
    nominal: Environment
    calibration: TVCalibration
    reward_bounds: Tuple[float, float]  # analytic bounds of the unshifted reward
    reward_offset: float                # constant added to every reward
    parameters: Dict[str, Any]          # resolved parameters of this level


SAFETY_ANT = dict(
    discount_factor=0.95, safe_velocity_threshold=1.5, dt=0.15, position_noise=0.10,
    safety_violation_penalty=-100.0, movement_reward_scale=1.0, max_force=4.0, mass=0.75,
    damping=0.3, velocity_noise=0.25, velocity_noise_scale=1.0,
    mass_scale=1.0, damping_scale=1.0, max_force_scale=1.0,
)

LASER_TAG = dict(
    discount_factor=0.95,
    environment_kwargs=dict(
        floor_shape=[5, 9], walls=[], dangerous_areas=[[1, 3], [1, 4], [1, 5], [3, 3], [3, 4], [3, 5]],
        dangerous_area_radius=0.0, dangerous_area_penalty=0.0, hazard_occupancy_penalty=70.0,
        tracking_reward=15.0, tag_reward=60.0, initial_state=[2, 0, 2, 8, 0], evading=True),
    true_model=dict(transition_error_prob=0.3, measurement_noise=1.25),
    nominal_model=dict(transition_error_prob=0.3, measurement_noise=1.25),
)

SUB_HUNT = dict(
    discount_factor=0.99,
    environment_kwargs=dict(
        size=20, own_speed=3, hazards=[[7, 7], [4, 10]], initial_states=[[7, 10, 10, 7, 0, 0, 0]],
        hazard_penalty=600.0, capture_reward=100.0, escape_penalty=10.0, step_cost=1.0,
        engage_cost=1.0, ping_cost=0.5, tracking_reward=3.0, kill_radius=3.3),
    true_model=dict(movement_error=0.3, forward_probability=0.5, aware_kill_probability=0.6, observation_scale=1.0),
    nominal_model=dict(movement_error=0.3, forward_probability=0.5, aware_kill_probability=0.6, observation_scale=1.0),
)

FROZEN_LAKE = dict(
    discount_factor=0.99, intended_probability=0.4, safe_observation_accuracy=0.95,
    uncertain_observation_accuracy=0.70, delta_t=0.0, delta_q=0.0,
    goal_reward=100.0, hole_reward=-100.0, distance_cost=0.2, step_cost=0.1,
)

CLIFF_WALKING = dict(discount_factor=0.99, true_intended=1.0 / 3.0, accuracy=0.95, distance_cost=0.2, delta_t=0.0)
RACETRACK = dict(discount_factor=0.99, true_failure=0.46, accuracy=0.95, distance_cost=0.2, delta_t=0.0)

# Parameters that only shape the nominal model; they are left out of the true model's identity.
NOMINAL_ONLY = {"cliff_walking": ("delta_t",), "racetrack": ("delta_t",)}


def _merge(defaults: dict, overrides: dict) -> dict:
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    merged = dict(defaults)
    for key, value in overrides.items():
        merged[key] = float(value) if isinstance(defaults[key], float) else value
    return merged


def _offset(bounds: Tuple[float, float], shift: bool) -> float:
    return 0.0 - float(bounds[0]) if shift else 0.0  # 0.0 - x == -x exactly, but never yields -0.0


def safety_ant(params: dict, world_name: str, shift: bool) -> EnvironmentPair:
    p = _merge(SAFETY_ANT, params)
    shared = dict(discount_factor=p["discount_factor"], safe_velocity_threshold=p["safe_velocity_threshold"],
                  dt=p["dt"], position_noise=p["position_noise"], safety_violation_penalty=p["safety_violation_penalty"],
                  movement_reward_scale=p["movement_reward_scale"])
    true = SafeAntVelocityPOMDP(**shared, max_force=p["max_force"], mass=p["mass"], damping=p["damping"],
                                velocity_noise=p["velocity_noise"], name="TrueSafeAntVelocityPOMDP")
    nominal = SafeAntVelocityPOMDP(**shared, max_force=p["max_force"] * p["max_force_scale"],
                                   mass=p["mass"] * p["mass_scale"], damping=p["damping"] * p["damping_scale"],
                                   velocity_noise=p["velocity_noise"] * p["velocity_noise_scale"],
                                   name="NominalSafeAntVelocityPOMDP")
    calibration = TVCalibration.safety_ant(
        true_mass=p["mass"], nominal_mass=p["mass"] * p["mass_scale"],
        true_damping=p["damping"], nominal_damping=p["damping"] * p["damping_scale"],
        true_max_force=p["max_force"], nominal_max_force=p["max_force"] * p["max_force_scale"],
        true_position_noise=p["position_noise"], nominal_position_noise=p["position_noise"],
        true_velocity_noise=p["velocity_noise"], nominal_velocity_noise=p["velocity_noise"] * p["velocity_noise_scale"])
    # Reward = speed * scale, minus the penalty above the threshold: infimum just above the
    # threshold, maximum at the threshold.
    top = p["safe_velocity_threshold"] * p["movement_reward_scale"]
    bounds = (top + p["safety_violation_penalty"], top)
    offset = _offset(bounds, shift)
    return EnvironmentPair("safety_ant", SafetyAntPayout(true, world_name, p, offset, bounds),
                           SafetyAntPayout(nominal, "safety_ant_nominal", p, offset, bounds),
                           calibration, bounds, offset, p)


def _pursuit(key: str, defaults: dict, env_class, calibrate: Callable, params: dict,
             world_name: str, shift: bool) -> EnvironmentPair:
    p = _merge(defaults, params)
    allowed = set(defaults["true_model"])
    if set(p["true_model"]) - allowed or set(p["nominal_model"]) - allowed:
        raise ValueError(f"{key}: only {sorted(allowed)} may differ between the models")

    def build(offset: float):
        shared = dict(p["environment_kwargs"], discount_factor=p["discount_factor"], reward_offset=offset)
        return (env_class(**shared, **p["true_model"], name=f"{key}_true"),
                env_class(**shared, **p["nominal_model"], name=f"{key}_nominal"))

    true, nominal = build(0.0)
    bounds = tuple(map(float, true.reward_range))
    offset = _offset(bounds, shift)
    if offset:
        true, nominal = build(offset)
    calibration = calibrate(true, nominal)
    true.name = world_name
    return EnvironmentPair(key, true, nominal, calibration, bounds, offset, p)


def laser_tag(params: dict, world_name: str, shift: bool) -> EnvironmentPair:
    return _pursuit("laser_tag", LASER_TAG, CalibratedLaserTag, TVCalibration.laser_tag, params, world_name, shift)


def sub_hunt(params: dict, world_name: str, shift: bool) -> EnvironmentPair:
    return _pursuit("sub_hunt", SUB_HUNT, SubHuntPOMDP, TVCalibration.sub_hunt, params, world_name, shift)


def frozen_lake(params: dict, world_name: str, shift: bool) -> EnvironmentPair:
    p = _merge(FROZEN_LAKE, params)

    def base(delta_t: float, delta_q: float, name: str) -> FrozenLakePOMDP:
        return FrozenLakePOMDP(discount_factor=p["discount_factor"], intended_probability=p["intended_probability"],
                               uncertain_intended_probability=p["intended_probability"] + delta_t,
                               safe_observation_accuracy=p["safe_observation_accuracy"],
                               uncertain_observation_accuracy=p["uncertain_observation_accuracy"] + delta_q, name=name)

    true, nominal = base(0.0, 0.0, "TrueFrozenLakePOMDP"), base(p["delta_t"], p["delta_q"], "NominalFrozenLakePOMDP")
    calibration = TVCalibration.tabular(
        environment="FrozenLake", true_transition_table=true.transition_table,
        nominal_transition_table=nominal.transition_table, true_observation_table=true.observation_table,
        nominal_observation_table=nominal.observation_table)
    rewards = {k: p[k] for k in ("goal_reward", "hole_reward", "distance_cost", "step_cost")}
    bounds = (min(p["hole_reward"], -14 * p["distance_cost"] - p["step_cost"]), p["goal_reward"])
    offset = _offset(bounds, shift)
    return EnvironmentPair("frozen_lake", FrozenLakePayout(true, world_name, p, offset, **rewards),
                           FrozenLakePayout(nominal, "frozen_lake_nominal", p, offset, **rewards),
                           calibration, bounds, offset, p)


def _true_specification(key: str, p: dict) -> dict:
    return {k: v for k, v in p.items() if k not in NOMINAL_ONLY[key]}


def _tabular(key: str, defaults: dict, tables: Callable[[dict, bool], dict], params: dict, world_name: str,
             shift: bool) -> EnvironmentPair:
    p = _merge(defaults, params)
    if p["delta_t"] < 0:
        raise ValueError(f"{key}: the nominal model may only be more confident than the truth")

    def build(offset):
        true_tables, nominal_tables = tables(p, False), tables(p, True)
        return (textbook.TabularPOMDP(world_name, _true_specification(key, p), p["discount_factor"],
                                      reward_offset=offset, **true_tables),
                textbook.TabularPOMDP(f"{key}_nominal", p, p["discount_factor"], reward_offset=offset,
                                      **nominal_tables))

    true, nominal = build(0.0)
    if not np.array_equal(true.R, nominal.R):
        raise ValueError(f"{key}: rewards must be shared")
    bounds = true.reward_bounds
    offset = _offset(bounds, shift)
    if offset:
        true, nominal = build(offset)
    A, S, O = true.Z.shape
    calibration = TVCalibration.tabular(
        environment=key, true_transition_table=true.T.reshape(A * S, S),
        nominal_transition_table=nominal.T.reshape(A * S, S),
        true_observation_table=true.Z.reshape(A * S, O), nominal_observation_table=nominal.Z.reshape(A * S, O))
    return EnvironmentPair(key, true, nominal, calibration, bounds, offset, p)


def cliff_walking(params, world_name, shift):
    return _tabular("cliff_walking", CLIFF_WALKING, lambda p, nominal: textbook.cliff_walking_tables(
        p["true_intended"] + (p["delta_t"] if nominal else 0.0), accuracy=p["accuracy"],
        distance_cost=p["distance_cost"]), params, world_name, shift)


def racetrack(params: dict, world_name: str, shift: bool) -> EnvironmentPair:
    p = _merge(RACETRACK, params)
    if p["delta_t"] < 0 or p["delta_t"] > p["true_failure"]:
        raise ValueError("racetrack: the nominal failure probability must lie in [0, true_failure]")

    def build(offset):
        common = dict(accuracy=p["accuracy"], distance_cost=p["distance_cost"], reward_offset=offset)
        return (racetrack_module.Racetrack(world_name, _true_specification("racetrack", p), p["discount_factor"],
                                           p["true_failure"], **common),
                racetrack_module.Racetrack("racetrack_nominal", p, p["discount_factor"],
                                           p["true_failure"] - p["delta_t"], **common))

    true, nominal = build(0.0)
    bounds = true.reward_bounds
    offset = _offset(bounds, shift)
    if offset:
        true, nominal = build(offset)
    if not np.array_equal(true.Z, nominal.Z):
        raise ValueError("racetrack: the two models share the sensor")
    calibration = TVCalibration.from_radii(
        environment="racetrack", rho_transition=racetrack_module.transition_radius(true, nominal),
        rho_observation=0.0, clip_for_planner=False)
    return EnvironmentPair("racetrack", true, nominal, calibration, bounds, offset, p)


BUILDERS: Dict[str, Callable[[dict, str, bool], EnvironmentPair]] = {
    "safety_ant": safety_ant, "laser_tag": laser_tag, "sub_hunt": sub_hunt, "frozen_lake": frozen_lake,
    "cliff_walking": cliff_walking, "racetrack": racetrack,
}


def build_pair(key: str, params: dict, world_name: str, reward_shift: bool) -> EnvironmentPair:
    if key not in BUILDERS:
        raise ValueError(f"unknown environment {key!r}; choose from {sorted(BUILDERS)}")
    return BUILDERS[key](params, world_name, reward_shift)
