"""Run the setups of one experiment and write their per-episode records.

An experiment is a list of :class:`ExperimentSetup` objects sharing one true
world, one initial belief and one per-episode seed sequence. Each setup pairs

* the environment the simulator steps (the true model, or a ``RobustPOMDP``
  wrapper whose belief-update methods use the nominal model), with
* a planner built on its planning model.

Per-episode seeds are ``md5(f"{environment.name}_{policy.name}_{episode}")``
(POMDPPlanners' simulator), so setups that share the world name and planner
name receive identical seeds.

Outputs in ``<output_dir>/runs/<run_id>/``: ``resolved_config.json``,
``summary.csv``, ``episodes_<setup>.csv``, ``steps_<setup>.csv``, optional
``diagnostics_<setup>.csv`` and two figures.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from POMDPPlanners.core.belief import Belief
from POMDPPlanners.core.environment import Environment
from POMDPPlanners.core.policy import Policy
from POMDPPlanners.core.simulation import EnvironmentRunParams, History
from POMDPPlanners.simulations.simulator import POMDPSimulator

from robust_pomdp._parallel import configure_thread_limits, resolve_n_jobs
from robust_pomdp.study._completion_joblib import CompletionAwareJoblibConfig
from robust_pomdp.study.plotting import (
    ci_bounds,
    episode_average_return,
    episode_cumulative_undiscounted_curve,
    episode_discounted_return,
    plot_cumulative_reward_curve,
    plot_total_return_bar,
)
from robust_pomdp.study.provenance import jsonable


class StopRequested(RuntimeError):
    """A STOP file asked the run to end at a setup boundary."""


@dataclass
class ExperimentSetup:
    """One planner in one experiment.

    Attributes:
        label: name of the setup; its slug names the output files.
        environment: what the simulator steps and updates the belief with.
        policy: the planner (built on its planning model).
        belief: initial belief; setups of an experiment share one instance.
        roles: models used for planning, the episode belief update and the world.
    """

    label: str
    environment: Environment
    policy: Policy
    belief: Belief
    roles: Dict[str, str] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return self.label.lower().replace(" ", "_")


@dataclass
class RobustExperimentConfig:
    experiment_name: str
    output_dir: Path
    run_id: str
    setups: Sequence[ExperimentSetup]
    num_episodes: int
    num_steps: int
    bar_title: str
    curve_title: str
    n_jobs: int = -1
    seed: int = 0
    confidence_level: float = 0.95
    alpha_ci: float = 0.05
    extra_summary: Dict[str, object] = field(default_factory=dict)
    reward_offset: float = 0.0
    extended_export: bool = False  # unshifted returns, model roles and W-RSS diagnostics
    provenance: Optional[Dict[str, object]] = None


@dataclass
class ExperimentResult:
    run_dir: Path
    histories_by_label: Dict[str, List[History]]
    setup_returns: Dict[str, List[float]]
    summary_path: Path
    setup_runtime_stats: Dict[str, Dict[str, object]] = field(default_factory=dict)


def _resolved_metadata(config: RobustExperimentConfig) -> dict:
    metadata = dict(config.extra_summary)
    metadata["num_episodes"] = config.num_episodes
    metadata["num_steps"] = config.num_steps
    metadata["run_id"] = config.run_id
    metadata["command"] = [sys.executable, *sys.argv]
    metadata["reward_offset"] = config.reward_offset
    metadata["provenance"] = config.provenance
    metadata["initial_beliefs"] = [
        {"label": setup.label, "class": type(setup.belief).__name__, "config_id": setup.belief.config_id,
         "particles": np.asarray(setup.belief.particles),
         "normalized_weights": np.asarray(setup.belief.normalized_weights)}
        for setup in config.setups
    ]
    metadata["planners"] = [
        {"label": setup.label, "class": type(setup.policy).__name__, "name": setup.policy.name,
         "config_id": setup.policy.config_id, "depth": setup.policy.depth,
         "branching_factor": setup.policy.branching_factor,
         "tree_backend": getattr(setup.policy, "tree_backend", "anytree"),
         "uncertainty_radius": getattr(setup.policy, "uncertainty_radius", 0.0),
         "ground_cost": getattr(setup.policy, "ground_cost", None),
         "eta_cap": getattr(setup.policy, "eta_cap", None),
         "planning_environment": setup.policy.environment.name,
         "simulator_environment": setup.environment.name,
         "roles": setup.roles}
        for setup in config.setups
    ]
    return metadata


def run_robust_experiment(config: RobustExperimentConfig, stop_file: Optional[Path] = None) -> ExperimentResult:
    """Run every setup, write per-episode records, ``summary.csv`` and figures.

    If ``stop_file`` exists before a setup starts, raise :class:`StopRequested`;
    completed episodes stay in the run's cache and ``resume`` reuses them.
    """
    # MLflow keeps its file store in the disposable intermediates directory.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")

    # One single-threaded worker process per core; no BLAS oversubscription.
    configure_thread_limits(threads_per_worker=1)
    n_workers = resolve_n_jobs(config.n_jobs)
    print(f"[parallel] {n_workers} worker process(es) x 1 thread each (joblib/loky), "
          f"{config.num_episodes} episodes/setup.", flush=True)

    run_dir = config.output_dir / "runs" / config.run_id
    if (run_dir / "summary.csv").exists():
        raise FileExistsError(f"Refusing to overwrite completed results: {run_dir}")
    intermediates_dir = run_dir / "intermediates"
    intermediates_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = run_dir / "resolved_config.json"
    metadata = jsonable(_resolved_metadata(config))
    if resolved_path.exists():
        previous = json.loads(resolved_path.read_text())
        stable = lambda m: {k: v for k, v in m.items() if k not in ("command", "provenance")}  # noqa: E731
        if stable(previous) != stable(metadata):
            raise RuntimeError(f"{resolved_path} describes a different experiment; refusing to resume")
    else:
        resolved_path.write_text(json.dumps(metadata, indent=2) + "\n")

    task_manager_config = CompletionAwareJoblibConfig(n_jobs=config.n_jobs, clear_cache_on_start=False)
    histories_by_label: Dict[str, List[History]] = {}
    stats_dfs: List[pd.DataFrame] = []
    setup_runtime_stats: Dict[str, Dict[str, object]] = {}

    for setup in config.setups:
        if stop_file is not None and stop_file.exists():
            raise StopRequested(f"STOP file found before setup {setup.label!r} of {config.run_id}")
        # Re-seed the parent RNG before each setup (per-episode seeds are set in the workers).
        np.random.seed(config.seed)
        random.seed(config.seed)
        env_run_params = EnvironmentRunParams(environment=setup.environment, belief=setup.belief,
                                              policies=[setup.policy], num_episodes=config.num_episodes,
                                              num_steps=config.num_steps)
        started = time.perf_counter()
        with POMDPSimulator(task_manager_config=task_manager_config, cache_dir_path=intermediates_dir,
                            experiment_name=config.experiment_name, debug=False,
                            enable_profiling=False) as simulator:
            results, stats_df = simulator.compare_multiple_environments_policies(
                environment_run_params=[env_run_params], alpha=config.alpha_ci,
                confidence_interval_level=config.confidence_level, n_jobs=config.n_jobs,
                cache_visualizations=False)
        wall_time = time.perf_counter() - started

        histories = list(results[setup.environment.name][setup.policy.name])
        # The simulator drops episodes whose task raised; never accept a short run.
        if len(histories) != config.num_episodes:
            raise RuntimeError(f"Expected {config.num_episodes} episodes for {setup.label}, got {len(histories)}")
        histories_by_label[setup.label] = histories
        _export_episode_records(config, setup, histories, run_dir)
        stats_dfs.append(stats_df)
        total_steps = sum(h.actual_num_steps for h in histories)
        action_time = sum(h.average_action_time * h.actual_num_steps for h in histories)
        setup_runtime_stats[setup.label] = {
            "setup_wall_time_seconds": float(wall_time),
            "worker_count": n_workers,
            "mean_planner_action_time_seconds": float(action_time / total_steps if total_steps else float("nan")),
            "mean_episode_length_steps": float(np.mean([h.actual_num_steps for h in histories])),
            "completed_episode_throughput_per_second": float(len(histories) / wall_time),
            "completed_episodes": len(histories),
        }
        stats = setup_runtime_stats[setup.label]
        print(f"[runtime] {setup.label}: wall={wall_time:.2f}s, workers={n_workers}, "
              f"action_mean={stats['mean_planner_action_time_seconds']:.4f}s, "
              f"episode_length_mean={stats['mean_episode_length_steps']:.2f}", flush=True)

    setup_returns = {label: [episode_average_return(h) for h in hs] for label, hs in histories_by_label.items()}
    setup_curves = {label: np.stack([episode_cumulative_undiscounted_curve(h, config.num_steps) for h in hs])
                    for label, hs in histories_by_label.items()}
    enriched = []
    for setup, stats_df in zip(config.setups, stats_dfs):
        cumulative = setup_curves[setup.label][:, -1].tolist()
        lower, upper = ci_bounds(cumulative, config.confidence_level)
        frame = stats_df.copy()
        frame["setup_label"] = setup.label
        frame["mean_undiscounted_cumulative_reward"] = float(np.mean(cumulative))
        frame["mean_undiscounted_cumulative_reward_ci_lower"] = lower
        frame["mean_undiscounted_cumulative_reward_ci_upper"] = upper
        for key, value in setup_runtime_stats[setup.label].items():
            frame[key] = value
        enriched.append(frame)
    summary_path = run_dir / "summary.csv"
    pd.concat(enriched, ignore_index=True).to_csv(summary_path, index=False)
    plot_total_return_bar(setup_returns, run_dir / "total_return_bar.png", title=config.bar_title,
                          num_episodes=config.num_episodes, confidence=config.confidence_level)
    plot_cumulative_reward_curve(setup_curves, run_dir / "cumulative_reward_curve.png",
                                 num_steps=config.num_steps, title=config.curve_title,
                                 num_episodes=config.num_episodes, confidence=config.confidence_level)
    print(f"Results written to {run_dir}", flush=True)
    return ExperimentResult(run_dir, histories_by_label, setup_returns, summary_path, setup_runtime_stats)


def _export_episode_records(config, setup, histories, run_dir):
    """Per-episode outcomes and per-step true-world traces, keyed by the episode seed."""
    true = getattr(setup.environment, "true_env", setup.environment)
    calibration = config.extra_summary.get("tv_calibration") or {}
    radii = {"rho_T": calibration.get("rho_transition", np.nan), "rho_Z": calibration.get("rho_observation", np.nan),
             "rho_B": calibration.get("rho_b_raw", np.nan)}
    offset, horizon = config.reward_offset, config.num_steps
    rows, steps, diagnostics = [], [], []
    for episode, history in enumerate(histories):
        seed_text = f"{setup.environment.name}_{setup.policy.name}_{episode}"
        seed = int(hashlib.md5(seed_text.encode()).hexdigest(), 16) % 2**32
        discounted = episode_discounted_return(history)
        total = sum(s.reward for s in history.history if s.reward is not None)
        row = {"label": setup.label, "episode": episode, "seed": seed, "discounted_return": discounted,
               "total_return": total, "steps": history.actual_num_steps, **true.episode_metrics(history), **radii}
        if config.extended_export:
            executed = history.actual_num_steps
            gamma = history.discount_factor
            executed_weight = sum(gamma**t for t in range(executed))
            # Post-terminal steps are absorbing with reward 0 + offset: pad to the full horizon.
            row["discounted_return"] = discounted + offset * sum(gamma**t for t in range(executed, horizon))
            row["total_return"] = total + offset * (horizon - executed)
            row["discounted_return_unshifted"] = discounted - offset * executed_weight
            row["total_return_unshifted"] = total - offset * executed
            # Absorbing states that keep paying a non-zero (unshifted) reward (none of the six
            # benchmarks has one).
            final = [s.next_state for s in history.history if s.action is not None]
            absorbing = getattr(true, "absorbing_reward", None)
            pad = float(absorbing(np.asarray(final[-1]))) if absorbing and final and executed < horizon else 0.0
            if pad:
                tail = sum(gamma**t for t in range(executed, horizon))
                row["discounted_return"] += pad * tail
                row["total_return"] += pad * (horizon - executed)
                row["discounted_return_unshifted"] += pad * tail
                row["total_return_unshifted"] += pad * (horizon - executed)
            if absorbing:
                row["absorbing_padding"] = pad
            row["reward_offset"] = offset
            row["planning_model"] = setup.roles.get("planning")
            row["inference_model"] = setup.roles.get("inference")
        rows.append(row)
        decisions = iter(history.policy_run_data)
        for i, step in enumerate(history.history):
            if step.action is None:
                continue
            weights = np.asarray(step.belief.normalized_weights)
            steps.append({"label": setup.label, "episode": episode, "seed": seed, "step": i,
                          "action": int(step.action), "reward": step.reward,
                          "state": json.dumps(np.asarray(step.state).tolist()),
                          "next_state": json.dumps(np.asarray(step.next_state).tolist()),
                          "observation": json.dumps(np.asarray(step.observation).tolist()),
                          "belief_weight_sum": float(weights.sum()),
                          "belief_ess": float(1/np.sum(weights**2))})
            run_data = next(decisions, None)
            if config.extended_export and run_data is not None and run_data.info_variables:
                diagnostics.append({"label": setup.label, "episode": episode, "step": i,
                                    **{v.name: v.value for v in run_data.info_variables}})
    pd.DataFrame(rows).to_csv(run_dir / f"episodes_{setup.slug}.csv", index=False)
    pd.DataFrame(steps).to_csv(run_dir / f"steps_{setup.slug}.csv", index=False)
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(run_dir / f"diagnostics_{setup.slug}.csv", index=False)
