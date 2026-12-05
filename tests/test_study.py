"""Study files, model routing, pairing between suites, resume guard and a tiny end-to-end run."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from robust_pomdp.envs.robust_environment import RobustPOMDP
from robust_pomdp.study import provenance, runner
from robust_pomdp.study.build import build_environment, build_setups
from robust_pomdp.study.config import load_study

ROOT = Path(__file__).resolve().parents[1]
SUITE_A, SUITE_B = ROOT / "configs/paper/suite_a.json", ROOT / "configs/paper/suite_b.json"


def test_suite_structure_and_pairing():
    a, b = load_study(SUITE_A), load_study(SUITE_B)
    assert (len(a.experiments), sum(len(e.setups) for e in a.experiments)) == (20, 36)
    assert (len(b.experiments), sum(len(e.setups) for e in b.experiments)) == (16, 32)
    assert {e.id for e in a.experiments if e.level is None} == {f"{k}-oracle" for k in
                                                               ("safety_ant", "laser_tag", "sub_hunt", "frozen_lake")}
    levels_a = {e.id: e for e in a.experiments if e.level is not None}
    for experiment in b.experiments:
        twin = levels_a[experiment.id]
        same = ("env", "level", "params", "steps", "episodes", "depth", "branching", "particles", "seed",
                "world_name", "policy_name", "ground_cost", "tree_backend", "reward_shift")
        assert all(getattr(experiment, k) == getattr(twin, k) for k in same)
        assert [s.label for s in experiment.setups] == [s.label for s in twin.setups]
        assert all(s.planning == "nominal" and s.inference == "true" for s in experiment.setups)
        assert all(s.planning == "nominal" and s.inference == "nominal" for s in twin.setups)
    for experiment in a.experiments:
        assert (experiment.depth, experiment.branching, experiment.particles, experiment.episodes) == (2, 10, 128, 1000)


class Counter:
    def __init__(self, env, names):
        self.calls = {n: 0 for n in names}
        for name in names:
            original = getattr(env, name)

            def wrapped(*args, _name=name, _original=original, **kwargs):
                self.calls[_name] += 1
                return _original(*args, **kwargs)
            setattr(env, name, wrapped)


@pytest.mark.parametrize("config, inference", [(SUITE_A, "nominal"), (SUITE_B, "true")])
def test_model_routing_follows_the_roles(config, inference):
    experiment = next(e for e in load_study(config, only={"sub_hunt"}).experiments if e.level == 4)
    experiment.particles = 8
    pair = build_environment(experiment)
    setups = build_setups(experiment, pair)
    for setup in setups:
        assert setup.policy.environment is pair.nominal
        assert setup.roles == {"planning": "nominal", "inference": inference, "world": "true"}
        assert (setup.environment is pair.true) == (inference == "true")
        assert isinstance(setup.environment, RobustPOMDP) == (inference == "nominal")
    simulator = setups[0].environment
    state = np.asarray(setups[0].belief.particles[0])
    observation = simulator.sample_observation(simulator.sample_next_state(state, 0), 0)  # world step
    names = ("sample_next_state_batch", "observation_log_probability_per_state")
    true_calls, nominal_calls = Counter(pair.true, names), Counter(pair.nominal, names)
    setups[0].belief.update(action=0, observation=observation, pomdp=simulator)  # episode belief update
    used, unused = (true_calls, nominal_calls) if inference == "true" else (nominal_calls, true_calls)
    assert all(v == 1 for v in used.calls.values()) and all(v == 0 for v in unused.calls.values())


def test_resume_guard_rejects_changes():
    record = {"configuration_sha256": "a", "environment": provenance.environment_record()}
    provenance.assert_resumable(record, copy.deepcopy(record))
    changed = copy.deepcopy(record)
    changed["environment"]["source"]["package_sha256"] = "different"
    changed["environment"]["source"]["files"]["robust_pomdp/cli.py"] = "edited"
    with pytest.raises(RuntimeError, match="package source"):
        provenance.assert_resumable(record, changed)
    with pytest.raises(RuntimeError, match="configuration"):
        provenance.assert_resumable(record, dict(copy.deepcopy(record), configuration_sha256="b"))


def test_tiny_suite_runs_checks_and_resumes(tmp_path):
    study = load_study(ROOT / "configs/smoke/suite_a.json", output=tmp_path / "a", only={"frozen_lake"}, jobs=1)
    runner.execute(study)
    assert runner.check_complete(study) == []
    run = runner.run_dir(study, study.experiments[-1])
    episodes = pd.read_csv(run / "episodes_w-rss.csv")
    assert {"discounted_return_unshifted", "inference_model", "reward_offset"} <= set(episodes.columns)
    assert (run / "diagnostics_w-rss.csv").exists()
    status = json.loads((study.output / "status.json").read_text())["experiments"]
    assert set(status.values()) == {"complete"}
    runner.execute(load_study(ROOT / "configs/smoke/suite_a.json", output=tmp_path / "a", only={"frozen_lake"},
                              jobs=1), resume=True)
    with pytest.raises(FileExistsError):
        runner.execute(load_study(ROOT / "configs/smoke/suite_a.json", output=tmp_path / "a",
                                  only={"frozen_lake"}, jobs=1))


def test_queue_failure_leaves_second_suite_pending(tmp_path, monkeypatch):
    from robust_pomdp import cli

    calls = []

    def failing_execute(study, resume=False):
        calls.append(study.name)
        raise RuntimeError("simulated crash")
    monkeypatch.setattr(runner, "execute", failing_execute)
    state = tmp_path / "queue_state.json"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["queue", str(ROOT / "configs/smoke/suite_a.json"), str(ROOT / "configs/smoke/suite_b.json"),
                  "--output", str(tmp_path), "--state", str(state)])
    assert exit_info.value.code == 1 and calls == ["smoke-suite-A"]
    record = json.loads(state.read_text())
    assert record["status"] == "first_failed" and "simulated crash" in record["events"][-1]["error"]


def test_analysis_runs_on_a_finished_study(tmp_path):
    from robust_pomdp.study import analysis
    study = load_study(ROOT / "configs/smoke/suite_a.json", output=tmp_path / "a", only={"frozen_lake"}, jobs=1)
    runner.execute(study)
    analysis.main([study], tmp_path / "analysis")
    summary = pd.read_csv(tmp_path / "analysis" / "summary.csv")
    assert set(summary["label"]) == {"Oracle SS", "Nominal SS", "W-RSS"} and len(summary) == 9
    assert (tmp_path / "analysis" / "returns.pdf").exists() and (tmp_path / "analysis" / "radii.tex").exists()
