"""W-RSS: online robust planning for POMDPs with particle beliefs.

Subpackages:
    envs: the six benchmarks (true/nominal model pairs) and the ``RobustPOMDP``
        wrapper that steps the world with the true model while updating the
        belief with the nominal model.
    planners: reward-maximising sparse sampling and W-RSS, plus the exact
        robust backups (``robust_backup``).
    study: configuration files, experiment construction, the experiment
        harness, provenance, queueing and analysis.

Entry point: ``python -m robust_pomdp`` (see :mod:`robust_pomdp.cli`).
POMDPPlanners is used unmodified (revision 033c5399, shipped in ``third_party/``).
"""

import warnings

# The pinned POMDPPlanners revision imports pkg_resources (setuptools < 81).
warnings.filterwarnings("ignore", message=r"pkg_resources is deprecated as an API\..*",
                        category=UserWarning, module=r"POMDPPlanners\.core\.policy")

from robust_pomdp._parallel import configure_thread_limits, resolve_n_jobs  # noqa: E402
from robust_pomdp.seeding import seed_everything  # noqa: E402

__all__ = ["configure_thread_limits", "resolve_n_jobs", "seed_everything"]
