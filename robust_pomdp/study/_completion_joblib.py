"""Completion-aware joblib task manager for episode simulations.

The upstream manager wraps the input iterator in tqdm, so its bar advances
when tasks are submitted.  This local drop-in streams completed results from
joblib, advances the bar only after a result arrives, and then restores the
original deterministic episode order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

from joblib import Parallel, delayed
from tqdm import tqdm

from POMDPPlanners.core.simulation import SimulationTask, TaskManager
from POMDPPlanners.simulations.simulations_deployment.cache_dbs import DiskCacheDB
from POMDPPlanners.simulations.simulations_deployment.task_manager_configs import (
    TaskManagerConfig,
)
from POMDPPlanners.simulations.simulations_deployment.task_managers import (
    JoblibTaskManager,
)


def _run_indexed(index: int, runner: Any, task: SimulationTask) -> Tuple[int, Any]:
    """Return an input index with its result for unordered completion streaming."""

    return index, runner(task)


class CompletionAwareJoblibTaskManager(JoblibTaskManager):
    """Joblib manager whose progress count means completed tasks."""

    completed_task_count: int = 0

    def _execute_tasks_parallel(self, tasks, start_time):  # noqa: ANN001
        del start_time
        ordered_results = [None] * len(tasks)
        self.completed_task_count = 0
        completed = Parallel(
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            return_as="generator_unordered",
        )(
            delayed(_run_indexed)(index, self._cached_run, task)
            for index, task in enumerate(tasks)
        )
        description = (
            "Completed episodes"
            if all(type(task).__name__ == "EpisodeSimulationTask" for task in tasks)
            else "Completed tasks"
        )
        with tqdm(
            total=len(tasks),
            desc=description,
            disable=self.no_logs,
        ) as progress:
            for index, result in completed:
                ordered_results[index] = result
                self.completed_task_count += 1
                progress.update(1)
        return ordered_results


@dataclass
class CompletionAwareJoblibConfig(TaskManagerConfig):
    """Configuration matching upstream JoblibConfig with corrected progress."""

    n_jobs: int = -1
    cache_size: int = int(2e9)
    eviction_policy: str = "least-recently-used"
    verbose: int = 0
    clear_cache_on_start: bool = False
    console_output: bool = True
    no_logs: bool = False

    def create_task_manager(self, cache_dir: Optional[str] = None) -> TaskManager:
        configured_cache_dir = cache_dir or "./cache"
        cache_db = DiskCacheDB(
            cache_dir=configured_cache_dir,
            size_limit=self.cache_size,
            eviction_policy=self.eviction_policy,
        )
        return CompletionAwareJoblibTaskManager(
            cache_db=cache_db,
            n_jobs=self.n_jobs,
            cache_dir=configured_cache_dir,
            clear_cache_on_start=self.clear_cache_on_start,
            verbose=self.verbose,
            console_output=self.console_output,
            no_logs=self.no_logs,
        )
