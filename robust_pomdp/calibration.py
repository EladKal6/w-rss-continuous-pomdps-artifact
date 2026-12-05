"""Total-variation radii of the true/nominal model pairs and the W-RSS radius.

For transition kernels T, T° and observation kernels Z, Z° the paper's
rectangular uncertainty sets use

    rho_T = sup_{s,a} TV(T(.|s,a), T°(.|s,a)),
    rho_Z = sup_{s}   TV(Z(.|s),   Z°(.|s)),
    rho_B = 1.5 (rho_T + rho_Z)            (Corollary 1),

with TV(P, Q) = 1/2 * integral |p - q|. Every radius below is either an exact
value or a proved uniform upper bound; nothing is estimated by sampling, and
``rho_B`` is passed to the planner unclipped (configurations with rho_B >= 1 are
rejected by the experiment builders).

Closed forms used:

* Equal-mean Gaussians with covariances S and cS in even dimension d:
  TV = |F_d(r / c) - F_d(r)|, r = -d c log(c) / (1 - c), F_d the chi-square CDF.
* Finite kernels: the maximum over rows of 1/2 sum |P - Q|.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict

import numpy as np


@dataclass(frozen=True)
class TVCalibration:
    """Kernel radii, the derived belief radius and how each radius was obtained."""

    environment: str
    rho_transition: float
    rho_observation: float
    rho_b_raw: float
    rho_b: float
    clipped: bool
    paper_condition_satisfied: bool
    observation_radius_kind: str = "exact"
    transition_radius_kind: str = "exact"

    # --- environment-specific radii ------------------------------------------

    @classmethod
    def safety_ant(cls, *, true_mass: float, nominal_mass: float, true_damping: float,
                   nominal_damping: float, true_max_force: float, nominal_max_force: float,
                   true_position_noise: float, nominal_position_noise: float,
                   true_velocity_noise: float, nominal_velocity_noise: float,
                   clip_for_planner: bool = True) -> "TVCalibration":
        """Identical physics gives rho_T = 0; any physics change moves the support of
        the force-ring transition and gives rho_T = 1. Position and velocity sensors
        are independent 2-D Gaussians (noise parameters are standard deviations)."""
        same_physics = all(math.isclose(a, b, rel_tol=0.0, abs_tol=1e-14) for a, b in (
            (true_mass, nominal_mass), (true_damping, nominal_damping), (true_max_force, nominal_max_force)))
        rho_position = proportional_covariance_gaussian_tv((nominal_position_noise / true_position_noise) ** 2, 2)
        rho_velocity = proportional_covariance_gaussian_tv((nominal_velocity_noise / true_velocity_noise) ** 2, 2)
        position_same = math.isclose(rho_position, 0.0, rel_tol=0.0, abs_tol=1e-15)
        velocity_same = math.isclose(rho_velocity, 0.0, rel_tol=0.0, abs_tol=1e-15)
        if position_same:
            rho_observation = rho_velocity
        elif velocity_same:
            rho_observation = rho_position
        else:  # independent channels: TV of the product is at most 1 - (1 - a)(1 - b)
            rho_observation = 1.0 - (1.0 - rho_position) * (1.0 - rho_velocity)
        return cls.from_radii(
            environment="Safety-Ant",
            rho_transition=0.0 if same_physics else 1.0,
            rho_observation=rho_observation,
            clip_for_planner=clip_for_planner,
            observation_radius_kind="exact" if position_same or velocity_same else "rigorous upper bound",
        )

    @classmethod
    def tabular(cls, *, environment: str, true_transition_table: np.ndarray,
                nominal_transition_table: np.ndarray, true_observation_table: np.ndarray,
                nominal_observation_table: np.ndarray, clip_for_planner: bool = False) -> "TVCalibration":
        """Exact maxima over the rows of finite transition/observation tables."""
        tables = [_probability_table(t, label) for t, label in (
            (true_transition_table, "true_transition_table"), (nominal_transition_table, "nominal_transition_table"),
            (true_observation_table, "true_observation_table"), (nominal_observation_table, "nominal_observation_table"))]
        true_t, nominal_t, true_z, nominal_z = tables
        if true_t.shape != nominal_t.shape or true_z.shape != nominal_z.shape:
            raise ValueError("true and nominal tables must have aligned shapes")
        return cls.from_radii(
            environment=environment,
            rho_transition=float(np.max(0.5 * np.abs(true_t - nominal_t).sum(axis=-1))),
            rho_observation=float(np.max(0.5 * np.abs(true_z - nominal_z).sum(axis=-1))),
            clip_for_planner=clip_for_planner,
        )

    @classmethod
    def laser_tag(cls, true, nominal) -> "TVCalibration":
        """Exact transition maximum over the finite rows; the observation radius is
        the 8-beam Gaussian TV, an upper bound after the shared rounding map."""
        if not np.array_equal(true._next_ids, nominal._next_ids):
            raise ValueError("LaserTag transition tables must share their outcome layout")
        rho_t = float(np.max(.5 * np.abs(true._probabilities - nominal._probabilities).sum(axis=-1)))
        scale = (nominal.measurement_noise / true.measurement_noise) ** 2
        return cls.pursuit_bounds(
            environment="laser_tag", rho_transition=rho_t,
            rho_observation=proportional_covariance_gaussian_tv(scale, 8),
            transition_kind="exact finite transition rows",
            observation_kind="uniform Gaussian bound after rounding and clipping (data processing)")

    @classmethod
    def sub_hunt(cls, true, nominal) -> "TVCalibration":
        """Movement error, target branch and aware engagement are independent
        latent choices; maximal couplings bound the transition TV by
        1 - prod(1 - |difference|). Every sonar channel's std is scaled by the same
        factor, so the observation TV is exact."""
        differences = [abs(getattr(true, k) - getattr(nominal, k)) for k in
                       ("movement_error", "forward_probability", "aware_kill_probability")]
        scale = (nominal.observation_scale / true.observation_scale) ** 2
        return cls.pursuit_bounds(
            environment="sub_hunt", rho_transition=float(1 - np.prod(1 - np.asarray(differences))),
            rho_observation=proportional_covariance_gaussian_tv(scale, 8),
            transition_kind="uniform independent latent-variable coupling bound",
            observation_kind="exact proportional 8-dimensional Gaussian covariance TV")

    @classmethod
    def pursuit_bounds(cls, *, environment: str, rho_transition: float, rho_observation: float,
                       transition_kind: str = "exact", observation_kind: str = "exact") -> "TVCalibration":
        for value, label in ((rho_transition, "rho_transition"), (rho_observation, "rho_observation")):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{label} must lie in [0, 1]")
        if 1.5 * (rho_transition + rho_observation) >= 1.0:
            raise ValueError("rho_B must be below one; radii are never clipped")
        result = cls.from_radii(environment=environment, rho_transition=rho_transition,
                                rho_observation=rho_observation, clip_for_planner=False,
                                observation_radius_kind=observation_kind)
        return replace(result, transition_radius_kind=transition_kind)

    # --- shared construction and reporting -------------------------------------

    @classmethod
    def from_radii(cls, *, environment: str, rho_transition: float, rho_observation: float,
                   clip_for_planner: bool, observation_radius_kind: str = "exact") -> "TVCalibration":
        rho_t, rho_z = float(rho_transition), float(rho_observation)
        rho_b_raw = 1.5 * (rho_t + rho_z)
        rho_b = float(np.clip(rho_b_raw, 0.0, 1.0)) if clip_for_planner else float(rho_b_raw)
        return cls(
            environment=environment, rho_transition=rho_t, rho_observation=rho_z,
            rho_b_raw=float(rho_b_raw), rho_b=rho_b,
            clipped=not math.isclose(rho_b, rho_b_raw, rel_tol=0.0, abs_tol=1e-15),
            paper_condition_satisfied=(rho_t + rho_z) <= (2.0 / 3.0),
            observation_radius_kind=observation_radius_kind,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "environment": self.environment,
            "rho_transition": self.rho_transition,
            "rho_observation": self.rho_observation,
            "rho_b_raw": self.rho_b_raw,
            "rho_uncertainty_radius": self.rho_b,
            "clipped": self.clipped,
            "paper_condition_satisfied": self.paper_condition_satisfied,
            "observation_radius_kind": self.observation_radius_kind,
            "transition_radius_kind": self.transition_radius_kind,
        }


def proportional_covariance_gaussian_tv(covariance_scale: float, dimension: int) -> float:
    """TV between N(0, S) and N(0, c S) in an even dimension d."""
    scale = float(covariance_scale)
    if scale <= 0.0:
        raise ValueError("covariance scale must be positive")
    if dimension <= 0 or dimension % 2:
        raise ValueError("dimension must be a positive even integer")
    if math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-14):
        return 0.0
    crossing_radius_sq = -dimension * scale * math.log(scale) / (1.0 - scale)
    return abs(_chi_square_cdf_even(crossing_radius_sq / scale, dimension)
               - _chi_square_cdf_even(crossing_radius_sq, dimension))


def _chi_square_cdf_even(value: float, degrees_of_freedom: int) -> float:
    if value <= 0.0:
        return 0.0
    half_value = 0.5 * value
    terms = sum(half_value ** index / math.factorial(index) for index in range(degrees_of_freedom // 2))
    return 1.0 - math.exp(-half_value) * terms


def _probability_table(table: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(table, dtype=float)
    if array.ndim < 2 or not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError(f"{label} must be a finite non-negative table")
    if not np.allclose(array.sum(axis=-1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(f"{label} rows must sum to one")
    return array
