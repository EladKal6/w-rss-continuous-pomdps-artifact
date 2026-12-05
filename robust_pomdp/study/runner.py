"""Run, resume and verify whole studies.

Each study directory contains ``study.json`` (resolved experiments, a hash of
them and the code/dependency identity), ``status.json`` (per-experiment state)
and one run directory per experiment under ``<env>/runs/<study>-<index>-<id>``.
Run identifiers are deterministic, so ``resume`` continues an interrupted
experiment from the episode cache in its run directory, but only after
:func:`provenance.assert_resumable` confirms the code and configuration match.

Creating a file named ``STOP`` in the study directory stops the run after the
setup currently simulating finishes; ``resume`` picks up from there.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from robust_pomdp.study import build, harness, provenance
from robust_pomdp.study.config import Study


StopRequested = harness.StopRequested


def run_id(study: Study, experiment) -> str:
    return f"{study.name}-{experiment.index:03d}-{experiment.id}"


def run_dir(study: Study, experiment) -> Path:
    return experiment.output_dir / "runs" / run_id(study, experiment)


def study_record(study: Study) -> Dict:
    experiments = [e.describe() for e in study.experiments]
    return {"name": study.name, "config_path": str(study.path),
            "config_sha256": hashlib.sha256(study.path.read_bytes()).hexdigest(),
            # Worker count does not affect results (per-episode seeding), so it may change on resume.
            "experiments": experiments,
            "configuration_sha256": provenance.digest([{k: v for k, v in e.items() if k != "jobs"}
                                                       for e in experiments]),
            "environment": provenance.environment_record(),
            "created_at_utc": datetime.now(timezone.utc).isoformat()}


def _write_status(study: Study, status: Dict[str, str]) -> None:
    path = study.output / "status.json"
    path.write_text(json.dumps({"updated_at_utc": datetime.now(timezone.utc).isoformat(), "experiments": status},
                               indent=2) + "\n")


def execute(study: Study, *, resume: bool = False) -> None:
    """Run every experiment of ``study`` (or the unfinished ones when resuming)."""
    study.output.mkdir(parents=True, exist_ok=True)
    record_path = study.output / "study.json"
    record = study_record(study)
    if record_path.exists():
        if not resume:
            raise FileExistsError(f"{record_path} exists; use 'resume' to continue this study")
        provenance.assert_resumable(json.loads(record_path.read_text()), record)
    elif resume:
        raise FileNotFoundError(f"nothing to resume: {record_path} does not exist")
    else:
        record_path.write_text(json.dumps(record, indent=2) + "\n")
    stop_file = study.output / "STOP"
    status = {e.id: ("complete" if (run_dir(study, e) / "summary.csv").exists() else "pending")
              for e in study.experiments}
    _write_status(study, status)
    for experiment in study.experiments:
        if status[experiment.id] == "complete":
            print(f"[study] {experiment.id}: already complete, skipped", flush=True)
            continue
        if stop_file.exists():
            raise StopRequested(f"STOP file found before {experiment.id}")
        status[experiment.id] = "running"
        _write_status(study, status)
        print(f"[study] {experiment.index}/{len(study.experiments)} {experiment.id} -> {run_dir(study, experiment)}",
              flush=True)
        config = build.build_experiment(experiment, run_id(study, experiment), record["environment"])
        harness.run_robust_experiment(config, stop_file=stop_file)
        status[experiment.id] = "complete"
        _write_status(study, status)


def describe(study: Study) -> List[str]:
    """Human-readable dry run: resolved settings, radii, roles and seeds."""
    lines = [f"study {study.name}: {len(study.experiments)} experiments, "
             f"{sum(len(e.setups) for e in study.experiments)} setups, "
             f"{sum(len(e.setups) * e.episodes for e in study.experiments)} episodes -> {study.output}"]
    for experiment in study.experiments:
        pair = build.build_environment(experiment)
        calibration = pair.calibration
        seeds = [int(hashlib.md5(f"{experiment.world_name}_{experiment.policy_name}_{i}".encode()).hexdigest(), 16)
                 % 2**32 for i in range(3)]
        v_max = (pair.true.reward_range[1] - pair.true.reward_range[0]) / (1 - pair.true.discount_factor)
        cap = v_max / calibration.rho_b_raw if calibration.rho_b_raw > 0 else v_max
        lines.append(
            f"  {experiment.index:03d} {experiment.id}: depth={experiment.depth} (paper H={experiment.depth + 1}) "
            f"K={experiment.branching} C={experiment.particles} steps={experiment.steps} N={experiment.episodes} "
            f"jobs={experiment.jobs} rho_T={calibration.rho_transition:.6f} rho_Z={calibration.rho_observation:.6f} "
            f"rho_B={calibration.rho_b_raw:.6f} ground_cost={experiment.ground_cost} eta_cap={cap:.1f} "
            f"reward_offset={pair.reward_offset:g} world={experiment.world_name} seeds[0:3]={seeds}")
        for spec in experiment.setups:
            lines.append(f"        {spec.label:<12} planner={spec.planner:<8} planning={spec.planning:<8} "
                         f"belief update={spec.inference:<8} world=true")
    return lines


def check_complete(study: Study, reference: Optional[Study] = None) -> List[str]:
    """Problems that prevent treating ``study`` as finished (empty list = complete)."""
    problems: List[str] = []
    current = provenance.environment_record()["source"]["package_sha256"]
    for experiment in study.experiments:
        directory = run_dir(study, experiment)
        if not (directory / "summary.csv").exists():
            problems.append(f"{experiment.id}: missing summary.csv in {directory}")
            continue
        resolved = json.loads((directory / "resolved_config.json").read_text())
        if resolved["provenance"]["source"]["package_sha256"] != current:
            problems.append(f"{experiment.id}: produced by different package source")
        for spec in experiment.setups:
            slug = spec.label.lower().replace(" ", "_")
            episodes = directory / f"episodes_{slug}.csv"
            steps = directory / f"steps_{slug}.csv"
            if not episodes.exists() or not steps.exists():
                problems.append(f"{experiment.id}/{spec.label}: missing episode or step records")
                continue
            frame = pd.read_csv(episodes)
            if list(frame["episode"]) != list(range(experiment.episodes)):
                problems.append(f"{experiment.id}/{spec.label}: episodes are not 0..{experiment.episodes - 1}")
            if frame["discounted_return"].isna().any():
                problems.append(f"{experiment.id}/{spec.label}: missing returns")
            expected = [int(hashlib.md5(f"{experiment.world_name}_{experiment.policy_name}_{i}".encode()).hexdigest(), 16)
                        % 2**32 for i in range(experiment.episodes)]
            if list(frame["seed"]) != expected:
                problems.append(f"{experiment.id}/{spec.label}: seeds differ from the shared episode seeds")
            step_frame = pd.read_csv(steps, usecols=["episode", "belief_weight_sum"])
            if set(step_frame["episode"]) != set(range(experiment.episodes)):
                problems.append(f"{experiment.id}/{spec.label}: step records missing for some episodes")
            if not np.allclose(step_frame["belief_weight_sum"], 1.0):
                problems.append(f"{experiment.id}/{spec.label}: unnormalised beliefs in step records")
            if spec.planner == "w_rss" and experiment.ground_cost in ("tv", "tv_match") \
                    and not (directory / f"diagnostics_{slug}.csv").exists():
                problems.append(f"{experiment.id}/{spec.label}: missing backup diagnostics")
    if reference is not None:
        # Pairing: every environment must use the same world name, planner name and episode
        # count as in the reference suite, hence the same per-episode seeds.
        keys = {e.env: (e.world_name, e.policy_name, e.episodes) for e in reference.experiments}
        for experiment in study.experiments:
            if keys.get(experiment.env) != (experiment.world_name, experiment.policy_name, experiment.episodes):
                problems.append(f"{experiment.id}: seeds are not paired with {reference.name}")
    return problems
