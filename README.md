# W-RSS: online robust planning for POMDPs with particle beliefs

Code and experiments for the paper *Online Planning for Continuous Robust POMDPs with Formal Guarantees*.
Paper: [Online Planning for Continuous Robust POMDPs with Formal Guarantees](https://arxiv.org/abs/2612.05173).

W-RSS (Wasserstein Robust Sparse Sampling) plans online over weighted particle beliefs. It builds a
sparse-sampling tree with the nominal model and, at every action node, replaces the average over the K
sampled child beliefs by the worst case over a Wasserstein ball of radius ρ_B around them. The ground metric
is the matched total variation between sibling particle beliefs, and the worst case is computed exactly
through its one-dimensional dual.

## Install

Linux, Python 3.12 and a C++17 compiler (POMDPPlanners builds C++ extensions; on Ubuntu
`sudo apt install build-essential python3.12-dev python3.12-venv`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt   # the exact versions of the paper's runs
pip install --no-deps -e .
```

The lock file installs POMDPPlanners from `third_party/`, a source snapshot of
[POMDPPlanners](https://github.com/yaacovpariente/POMDPPlanners) (MIT licence) at revision
`033c5399bdca61891f76c7ca09c872337d1a6c03`, used unmodified. It also pulls the CPU build of PyTorch, a
POMDPPlanners dependency.

## Quick check (about 10 minutes)

```bash
pytest
python -m robust_pomdp dry-run configs/paper/suite_a.json     # settings, radii and seeds; runs nothing
python -m robust_pomdp queue configs/smoke/suite_a.json configs/smoke/suite_b.json --jobs 4 --output /tmp/w-rss-smoke
```

The smoke studies run every benchmark for one 3-step episode with a tiny budget.

## Reproducing the paper

Each study file in `configs/paper/` is one experiment: `suite_{a,b}.json` covers SafetyAnt, LaserTag, SubHunt
and FrozenLake, the other two CliffWalking and Racetrack. `queue A B` runs study A, checks that it is complete
and consistently seeded, and only then runs study B. Results go to `results/<study name>/`.

```bash
python -m robust_pomdp queue configs/paper/suite_a.json configs/paper/suite_b.json
python -m robust_pomdp queue configs/paper/cliff_walking_suite_a.json configs/paper/cliff_walking_suite_b.json
python -m robust_pomdp queue configs/paper/racetrack_suite_a.json configs/paper/racetrack_suite_b.json
```

Suite A updates the episode belief with the nominal model (the main results); Suite B updates it with the
true model. Every study runs 1000 episodes per planner and mismatch level with 20 worker processes (`--jobs`
changes this; results do not depend on it). With 20 workers on an Intel Core i9-12900K the three queues take
about 46, 5 and 33 hours.

Summary statistics, paired differences, Tables 1 and 2 (LaTeX) and a returns figure for finished studies
(Suite A first):

```bash
python -m robust_pomdp analyze configs/paper/suite_a.json configs/paper/suite_b.json --destination analysis/
```

## Commands

| Command | |
|---|---|
| `dry-run CONFIG` | print the resolved settings, radii, model roles and seeds |
| `run CONFIG` | run a study into a new output directory |
| `resume CONFIG` | continue an interrupted study (only with the same code, configuration and dependencies) |
| `check CONFIG` | verify that a finished study is complete and consistently seeded |
| `queue A B` | run A, check it, then run B |
| `analyze A [B ...]` | tables and figure from finished studies |

Options: `--only safety_ant,sub_hunt` restricts the benchmarks, `--episodes`, `--jobs` and `--output`
override the study file (for `queue` and `analyze`, `--output` is a root holding one folder per study).
A file named `STOP` in a study directory ends the run after the current setup; `resume` continues it.

## Study files

* `setups`: each planner names its **planning** model (inside the tree) and its **inference** model (to
  update the episode belief after each real observation); the world is always the true model. Oracle SS
  uses the true model for both and runs once per benchmark (`"once": true`).
* `budget`: `depth` is the code depth D, i.e. the paper's horizon H = D + 1; `branching` is K and
  `particles` is C.
* `reward_shift`: every reward is shifted by −r_min, so rewards are non-negative. Returns are evaluated over
  the full horizon, so differences between planners are unchanged.
* `seed`: per-episode seeds are `md5("<world name>_<planner name>_<episode>")`. The world names built from
  `seed` (for example `racetrack_round5_20261116`) and the planner name `MatchedSS` are seed identifiers;
  changing them changes every episode.
* The radii ρ_T, ρ_Z and ρ_B = 1.5 (ρ_T + ρ_Z) are computed from the level parameters; levels with ρ_B ≥ 1
  are rejected.

## Outputs

`results/<study>/` holds `study.json` (resolved experiments, code and dependency identity), `status.json` and,
per benchmark and level, `<env>/runs/<run id>/` with:

* `episodes_<planner>.csv`: one row per episode (seed, discounted return, unshifted return, hazard and
  success indicators, radii);
* `steps_<planner>.csv`: true states, actions, observations and rewards per step;
* `diagnostics_w-rss.csv`: W-RSS backup statistics per decision;
* `resolved_config.json` and `summary.csv`.

## Files

| Path | Contents |
|---|---|
| `robust_pomdp/planners/w_rss_planner.py` | W-RSS |
| `robust_pomdp/planners/robust_backup.py` | TV and matched TV between sibling beliefs; exact maximisation of the dual |
| `robust_pomdp/planners/working_sparse_sampling.py` | sparse sampling (Oracle SS and Nominal SS) |
| `robust_pomdp/envs/` | the six benchmarks with true and nominal models; `RobustPOMDP`, which steps the world with the true model and updates the belief with the nominal one |
| `robust_pomdp/calibration.py` | TV radii of every mismatch level |
| `robust_pomdp/study/` | study files, benchmark parameters, experiment construction, runner, provenance and analysis |
| `robust_pomdp/cli.py` | command line, `python -m robust_pomdp` |
| `configs/paper/` | the paper's experiments |
| `configs/smoke/` | tiny versions for a quick end-to-end check |
| `tests/` | tests |
| `third_party/` | POMDPPlanners source snapshot |

## Licence

MIT, see `LICENSE`. POMDPPlanners has its own MIT licence, included in its snapshot.
