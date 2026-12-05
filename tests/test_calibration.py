"""Calibrated radii of the paper's levels (Table 2)."""

from pathlib import Path

import pytest

from robust_pomdp.calibration import proportional_covariance_gaussian_tv
from robust_pomdp.study.config import load_study
from robust_pomdp.study.environments import build_pair

TABLE_2_RHO_B = {
    "safety_ant": [0.022295, 0.178576, 0.540370, 0.888739],
    "laser_tag": [0.038560, 0.215597, 0.515192, 0.811670],
    "sub_hunt": [0.026751, 0.272350, 0.584578, 0.768304],
    "frozen_lake": [0.045, 0.2025, 0.495, 0.81],
    "cliff_walking": [0.03, 0.135, 0.33, 0.54],
    "racetrack": [0.03, 0.135, 0.33, 0.54],
}
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("config", ["suite_a", "cliff_walking_suite_a", "racetrack_suite_a"])
def test_suite_radii_match_table_2(config):
    study = load_study(ROOT / f"configs/paper/{config}.json")
    for experiment in study.experiments:
        if experiment.level is None:
            continue
        pair = build_pair(experiment.env, experiment.params, "w", reward_shift=False)
        assert pair.calibration.rho_b_raw == pytest.approx(TABLE_2_RHO_B[experiment.env][experiment.level - 1], abs=5e-7)
        assert 0 <= pair.calibration.rho_b_raw < 1 and not pair.calibration.clipped


def test_frozen_lake_radii_are_the_parameter_shifts():
    pair = build_pair("frozen_lake", {"delta_t": 0.22, "delta_q": 0.11}, "w", reward_shift=False)
    assert pair.calibration.rho_transition == pytest.approx(0.22)
    assert pair.calibration.rho_observation == pytest.approx(0.11)


def test_proportional_gaussian_tv_limits():
    assert proportional_covariance_gaussian_tv(1.0, 2) == 0.0
    assert proportional_covariance_gaussian_tv(0.16, 2) == pytest.approx(0.592493, abs=1e-6)
    with pytest.raises(ValueError):
        proportional_covariance_gaussian_tv(0.5, 3)

