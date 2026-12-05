"""Pre-specified, outcome-agnostic analysis of finished studies.

Reads every episode record of the given studies (Suite A first) and writes, for
every environment, level and planner, regardless of the results:

* ``episodes.csv``   all episode records with suite/env/level columns;
* ``summary.csv``    mean full-horizon discounted return with a 95 % Student-t
                     interval, and hazard/success rates with Wilson intervals;
* ``paired.csv``     paired differences on identical episode seeds:
                     W-RSS - Nominal SS (within a suite), Suite B - Suite A
                     (per planner) and Oracle SS - planner;
* ``diagnostics.csv`` mean W-RSS backup diagnostics per level;
* ``runtime.csv``    planner time per decision and wall time per setup;
* ``parameters.tex``, ``radii.tex``  the paper's Tables 1 and 2;
* ``returns.pdf/png`` mean return against mismatch level (Oracle drawn at every
  level from its single run).

Nothing here filters runs or conditions on outcomes. Returns are the shifted,
horizon-padded returns; differences equal those of the original rewards.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from scipy import stats

from robust_pomdp.study.config import Study
from robust_pomdp.study import environments
from robust_pomdp.study.runner import run_dir

DEFAULTS = {"safety_ant": environments.SAFETY_ANT, "laser_tag": environments.LASER_TAG,
            "sub_hunt": environments.SUB_HUNT, "frozen_lake": environments.FROZEN_LAKE,
            "cliff_walking": environments.CLIFF_WALKING, "racetrack": environments.RACETRACK}

LEVEL_NAMES = {1: "Very slight", 2: "Mild", 3: "Strong", 4: "Stress"}
ENV_NAMES = {"safety_ant": "SafetyAnt", "laser_tag": "LaserTag", "sub_hunt": "SubHunt",
             "frozen_lake": "FrozenLake", "cliff_walking": "CliffWalking", "racetrack": "Racetrack"}


def t_interval(values: np.ndarray, confidence: float = 0.95):
    values = np.asarray(values, dtype=float)
    n = values.size
    mean = float(values.mean())
    if n < 2:
        return mean, np.nan, np.nan
    half = stats.t.ppf((1 + confidence) / 2, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return mean, mean - half, mean + half


def wilson(successes: float, n: int, confidence: float = 0.95):
    z = stats.norm.ppf((1 + confidence) / 2)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def load_episodes(studies: List[Study]) -> pd.DataFrame:
    frames = []
    for study in studies:
        for experiment in study.experiments:
            directory = run_dir(study, experiment)
            for spec in experiment.setups:
                frame = pd.read_csv(directory / f"episodes_{spec.label.lower().replace(' ', '_')}.csv")
                frame.insert(0, "suite", study.name)
                frame.insert(1, "env", experiment.env)
                frame.insert(2, "level", experiment.level if experiment.level is not None else 0)
                frame["planning"], frame["inference"] = spec.planning, spec.inference
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarise(episodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (suite, env, level, label), group in episodes.groupby(["suite", "env", "level", "label"], sort=True):
        mean, low, high = t_interval(group["discounted_return"])
        n = len(group)
        hazard, success = group["catastrophe_rate"].sum(), group["success_rate"].sum()
        rows.append({"suite": suite, "env": env, "level": level, "label": label, "n": n,
                     "mean_return": mean, "ci_low": low, "ci_high": high,
                     "mean_return_unshifted": group["discounted_return_unshifted"].mean(),
                     "hazard_rate": hazard / n, "hazard_ci": wilson(hazard, n),
                     "success_rate": success / n, "success_ci": wilson(success, n),
                     "mean_steps": group["steps"].mean()})
    return pd.DataFrame(rows)


def _paired(left: pd.DataFrame, right: pd.DataFrame, **keys) -> dict:
    merged = left.merge(right, on="seed", suffixes=("_l", "_r"))
    if len(merged) != len(left) or len(left) != len(right):
        raise ValueError(f"episodes are not paired for {keys}")
    diff = merged["discounted_return_l"] - merged["discounted_return_r"]
    hazard = merged["catastrophe_rate_l"] - merged["catastrophe_rate_r"]
    mean, low, high = t_interval(diff)
    h_mean, h_low, h_high = t_interval(hazard)
    return {**keys, "n": len(merged), "return_difference": mean, "ci_low": low, "ci_high": high,
            "hazard_difference": h_mean, "hazard_ci_low": h_low, "hazard_ci_high": h_high}


def paired(episodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    get = lambda suite, env, level, label: episodes[(episodes.suite == suite) & (episodes.env == env)  # noqa: E731
                                                    & (episodes.level == level) & (episodes.label == label)]
    suites = list(dict.fromkeys(episodes["suite"]))
    for env in dict.fromkeys(episodes["env"]):
        oracle = get(suites[0], env, 0, "Oracle SS")
        for level in sorted(set(episodes[(episodes.env == env) & (episodes.level > 0)]["level"])):
            for suite in suites:
                rss, nominal = get(suite, env, level, "W-RSS"), get(suite, env, level, "Nominal SS")
                rows.append(_paired(rss, nominal, contrast="W-RSS - Nominal SS", suite=suite, env=env, level=level))
                if len(oracle):
                    for label, frame in (("W-RSS", rss), ("Nominal SS", nominal)):
                        rows.append(_paired(oracle, frame, contrast=f"Oracle SS - {label}", suite=suite,
                                            env=env, level=level))
            if len(suites) > 1:
                for label in ("Nominal SS", "W-RSS"):
                    rows.append(_paired(get(suites[1], env, level, label), get(suites[0], env, level, label),
                                        contrast=f"{suites[1]} - {suites[0]}: {label}", suite="both", env=env,
                                        level=level))
    return pd.DataFrame(rows)


def diagnostics(studies: List[Study]) -> pd.DataFrame:
    rows = []
    for study in studies:
        for experiment in study.experiments:
            path = run_dir(study, experiment) / "diagnostics_w-rss.csv"
            if path.exists():
                frame = pd.read_csv(path)
                rows.append({"suite": study.name, "env": experiment.env, "level": experiment.level,
                             **frame.drop(columns=["label", "episode", "step"]).mean().to_dict()})
    return pd.DataFrame(rows)


def runtime(studies: List[Study]) -> pd.DataFrame:
    rows = []
    for study in studies:
        for experiment in study.experiments:
            summary = pd.read_csv(run_dir(study, experiment) / "summary.csv")
            for _, row in summary.iterrows():
                rows.append({"suite": study.name, "experiment": experiment.id, "label": row["setup_label"],
                             "seconds_per_decision": row["mean_planner_action_time_seconds"],
                             "setup_wall_hours": row["setup_wall_time_seconds"] / 3600,
                             "mean_episode_steps": row["mean_episode_length_steps"], "workers": row["worker_count"]})
    return pd.DataFrame(rows)


def tables(study: Study, destination: Path) -> None:
    lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
             "Benchmark & Particles & $H$ & $K$ & $\\gamma$ & Steps & $N$ \\\\", "\\midrule"]
    radii = ["\\begin{tabular}{llrrr}", "\\toprule",
             "Benchmark & Mismatch & $\\rho_T$ & $\\rho_Z$ & $\\rho_{\\B}$ \\\\", "\\midrule"]
    seen = set()
    for experiment in study.experiments:
        resolved = json.loads((run_dir(study, experiment) / "resolved_config.json").read_text())
        if experiment.env not in seen:
            seen.add(experiment.env)
            gamma = {**DEFAULTS[experiment.env], **experiment.params}["discount_factor"]
            lines.append(f"{ENV_NAMES[experiment.env]} & {experiment.particles} & {experiment.depth + 1} & "
                         f"{experiment.branching} & {gamma} & {experiment.steps} & {experiment.episodes} \\\\")
        if experiment.level is not None:
            c = resolved["tv_calibration"]
            radii.append(f"{ENV_NAMES[experiment.env]} & {LEVEL_NAMES[experiment.level]} & {c['rho_transition']:.6f} & "
                         f"{c['rho_observation']:.6f} & {c['rho_b_raw']:.6f} \\\\")
    for name, body in (("parameters.tex", lines), ("radii.tex", radii)):
        (destination / name).write_text("% Generated by robust_pomdp.study.analysis\n"
                                        + "\n".join(body + ["\\bottomrule", "\\end{tabular}"]) + "\n")


def figure(summary: pd.DataFrame, destination: Path) -> None:
    import matplotlib.pyplot as plt
    envs = list(dict.fromkeys(summary["env"]))
    suites = list(dict.fromkeys(summary["suite"]))
    fig, axes = plt.subplots(1, len(envs), figsize=(3.2 * len(envs), 3.0), squeeze=False)
    styles = {"Oracle SS": ("#2a9d8f", "o"), "Nominal SS": ("#e76f51", "s"), "W-RSS": ("#264653", "^")}
    for ax, env in zip(axes[0], envs):
        part = summary[summary.env == env]
        levels = sorted(set(part[part.level > 0]["level"]))
        for suite_index, suite in enumerate(suites):
            for label, (colour, marker) in styles.items():
                rows = part[(part.suite == suite) & (part.label == label)]
                if rows.empty:
                    continue
                if label == "Oracle SS":
                    rows = pd.concat([rows] * len(levels))
                    rows = rows.assign(level=levels)
                rows = rows.sort_values("level")
                ax.errorbar(rows["level"], rows["mean_return"],
                            yerr=[rows["mean_return"] - rows["ci_low"], rows["ci_high"] - rows["mean_return"]],
                            color=colour, marker=marker, capsize=3, linestyle="-" if suite_index == 0 else "--",
                            label=f"{label}" + ("" if suite_index == 0 else " (true-model belief update)"))
        ax.set_title(ENV_NAMES.get(env, env))
        ax.set_xticks(levels, [LEVEL_NAMES[level] for level in levels], rotation=30, fontsize=7)
        ax.set_ylabel("Mean discounted return (95% CI)", fontsize=7)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for suffix in ("pdf", "png"):
        fig.savefig(destination / f"returns.{suffix}", dpi=200)
    plt.close(fig)


def main(studies: List[Study], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    episodes = load_episodes(studies)
    episodes.to_csv(destination / "episodes.csv", index=False)
    summary = summarise(episodes)
    summary.to_csv(destination / "summary.csv", index=False)
    paired(episodes).to_csv(destination / "paired.csv", index=False)
    diagnostics(studies).to_csv(destination / "diagnostics.csv", index=False)
    runtime(studies).to_csv(destination / "runtime.csv", index=False)
    tables(studies[0], destination)
    figure(summary, destination)
    print(f"analysis written to {destination}")
