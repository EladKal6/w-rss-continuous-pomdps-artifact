"""Process-level parallelism helpers.

Episodes run in parallel worker processes (joblib, loky backend). Each worker's
BLAS/OpenMP pools are limited to one thread, so N workers use N cores instead of
N * N threads.
"""

from __future__ import annotations

import os

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def configure_thread_limits(threads_per_worker: int = 1) -> None:
    """Limit the math-library thread pools of worker processes started afterwards.

    Loky workers read these variables when they import NumPy; variables the user
    has already set are kept.
    """
    value = str(int(threads_per_worker))
    for var in _THREAD_ENV_VARS:
        os.environ.setdefault(var, value)


def resolve_n_jobs(n_jobs: int) -> int:
    """Resolve joblib's ``n_jobs`` convention to a concrete worker count."""
    cpu_count = os.cpu_count() or 1
    if n_jobs < 0:
        return max(1, cpu_count + 1 + n_jobs)
    return max(1, n_jobs)
