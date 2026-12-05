"""Shared fixtures: one strongest-mismatch level per benchmark."""

import os

import pytest

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

STRESS = {
    "safety_ant": {"velocity_noise_scale": 0.40},
    "laser_tag": {"nominal_model": {"transition_error_prob": 0.04, "measurement_noise": 1.04}},
    "sub_hunt": {"nominal_model": {"movement_error": 0.02, "forward_probability": 0.5,
                                   "aware_kill_probability": 0.6, "observation_scale": 0.86}},
    "frozen_lake": {"delta_t": 0.36, "delta_q": 0.18},
    "cliff_walking": {"delta_t": 0.36},
    "racetrack": {"delta_t": 0.36},
}


@pytest.fixture(params=sorted(STRESS))
def env_key(request):
    return request.param
