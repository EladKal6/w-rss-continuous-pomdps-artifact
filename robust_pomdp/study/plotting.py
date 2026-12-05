"""Episode returns, confidence intervals and the two figures written for every run."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from POMDPPlanners.core.simulation import History
from POMDPPlanners.utils.statistics_utils import confidence_interval

# Stable fallback palette (seaborn "deep"-ish) cycled by setup index so
# legends stay consistent across the bar chart and the curve plot.
_FALLBACK_PALETTE: List[str] = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
]


def episode_discounted_return(history: History) -> float:
    """Total discounted return (matches simulation_statistics.AVERAGE_RETURN)."""
    discount = history.discount_factor
    return float(
        sum(
            step.reward * discount**j
            for j, step in enumerate(history.history)
            if step.reward is not None
        )
    )


def episode_average_return(history: History) -> float:
    """Mean (undiscounted) reward per step, excluding terminal (rewardless) steps."""
    rewards = [float(step.reward) for step in history.history if step.reward is not None]
    if not rewards:
        return 0.0
    return float(np.mean(rewards))


def episode_cumulative_undiscounted_curve(history: History, num_steps: int) -> np.ndarray:
    """Cumulative (undiscounted) reward as a function of step.

    Returns an array of length ``num_steps``. If the episode terminates
    early, the curve is padded with the last cumulative-reward value so
    episodes of different lengths can be averaged step-wise.
    """
    rewards: List[float] = []
    for step in history.history:
        rewards.append(0.0 if step.reward is None else float(step.reward))

    if not rewards:
        return np.zeros(num_steps, dtype=float)

    cumulative = np.cumsum(rewards)
    if cumulative.size >= num_steps:
        return cumulative[:num_steps].astype(float)

    padded = np.full(num_steps, fill_value=cumulative[-1], dtype=float)
    padded[: cumulative.size] = cumulative
    return padded


def ci_bounds(samples: Sequence[float], confidence: float) -> Tuple[float, float]:
    """Confidence interval; falls back to the point itself with <2 samples."""
    arr = np.asarray(samples, dtype=float)
    if arr.size < 2:
        v = float(arr[0]) if arr.size == 1 else 0.0
        return v, v
    return confidence_interval(data=arr.tolist(), confidence=confidence)


def _setup_colour(idx: int) -> str:
    return _FALLBACK_PALETTE[idx % len(_FALLBACK_PALETTE)]


def plot_total_return_bar(
    setup_returns: Dict[str, List[float]],
    output_path: Path,
    *,
    title: str,
    num_episodes: int,
    confidence: float,
) -> None:
    """Bar chart of mean average return per setup with CI error bars."""
    labels = list(setup_returns.keys())
    means = [float(np.mean(setup_returns[label])) for label in labels]
    cis = [ci_bounds(setup_returns[label], confidence) for label in labels]
    lower_err = [m - lo for m, (lo, _) in zip(means, cis)]
    upper_err = [hi - m for m, (_, hi) in zip(means, cis)]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x_positions = np.arange(len(labels))
    colours = [_setup_colour(i) for i in range(len(labels))]
    ax.bar(
        x_positions,
        means,
        yerr=[lower_err, upper_err],
        capsize=8,
        color=colours,
        edgecolor="black",
    )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(f"Mean average return ({int(confidence * 100)}% CI, n={num_episodes})")
    ax.set_title(title)
    ax.axhline(0.0, color="grey", linewidth=0.7, linestyle="--")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_cumulative_reward_curve(
    setup_curves: Dict[str, np.ndarray],
    output_path: Path,
    *,
    num_steps: int,
    title: str,
    num_episodes: int,
    confidence: float,
) -> None:
    """``setup_curves`` maps label -> array of shape (num_episodes, num_steps)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    steps = np.arange(1, num_steps + 1)
    for i, (label, curves) in enumerate(setup_curves.items()):
        means = curves.mean(axis=0)
        lowers = np.empty(num_steps)
        uppers = np.empty(num_steps)
        for t in range(num_steps):
            lo, hi = ci_bounds(curves[:, t].tolist(), confidence)
            lowers[t] = lo
            uppers[t] = hi
        colour = _setup_colour(i)
        ax.plot(steps, means, label=label, color=colour, linewidth=2)
        ax.fill_between(steps, lowers, uppers, color=colour, alpha=0.2)

    ax.set_xlabel("Step")
    ax.set_ylabel(f"Cumulative reward (mean, {int(confidence * 100)}% CI, n={num_episodes})")
    ax.set_title(title)
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
