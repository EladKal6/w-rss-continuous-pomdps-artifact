"""Reproducible seeding across the Python and C++ layers.

The stack draws randomness from two independent places:

1. **Python** -- ``random`` and ``numpy.random`` (belief updates, the finite
   benchmarks, per-episode seeds in the harness, ...).
2. **C++** -- every compiled environment extension owns a private
   ``std::mt19937_64`` RNG. Because of ODR on the inline function-static, each
   ``.so`` has its *own* generator, so they must be seeded individually via the
   module's ``set_seed``. The shared ``core`` module has ``set_default_seed``.

Seeding NumPy alone therefore does **not** make a run deterministic: the
native ``sample`` / ``sample_next_state`` / ``sample_observation`` kernels keep
advancing their own stream. :func:`seed_everything` sets every layer at once so
a debug run is byte-for-byte repeatable.
"""

from __future__ import annotations

import importlib
import random
from typing import List

import numpy as np

# Native extensions of the library environments the benchmarks build on; each
# exposes ``set_seed(int)``. Modules that fail to import are skipped.
_ENV_NATIVE_MODULES = (
    "POMDPPlanners.environments.laser_tag_pomdp._native",
    "POMDPPlanners.environments.safety_ant_velocity_pomdp._native",
)


def seed_everything(seed: int, *, verbose: bool = False) -> List[str]:
    """Seed Python and every reachable native C++ RNG with ``seed``.

    Args:
        seed: The seed applied to every generator.
        verbose: If ``True``, print exactly which layers were seeded.

    Returns:
        Human-readable names of the layers that were successfully seeded.
    """
    seeded: List[str] = []

    random.seed(seed)
    np.random.seed(seed)
    seeded += ["python:random", "python:numpy"]

    try:
        core_native = importlib.import_module("POMDPPlanners.core._native")
        core_native.set_default_seed(int(seed))
        seeded.append("cpp:core")
    except (ImportError, AttributeError):
        pass

    for module_path in _ENV_NATIVE_MODULES:
        try:
            native = importlib.import_module(module_path)
        except ImportError:
            continue
        set_seed = getattr(native, "set_seed", None)
        if set_seed is None:
            continue
        set_seed(int(seed))
        seeded.append("cpp:" + module_path.split(".")[-2])

    if verbose:
        print(f"[seed] seed={seed} -> " + ", ".join(seeded))
    return seeded
