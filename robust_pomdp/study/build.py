"""Turn a resolved :class:`Experiment` into simulator setups.

Model routing per setup (the world is always the true model):

* the planner is built on the ``planning`` model;
* the simulator receives the raw true environment when ``inference`` is true,
  so belief updates after real observations use the true model; otherwise it
  receives a ``RobustPOMDP`` wrapper that steps the world with the true model
  and updates the belief with the nominal model.

Every setup shares the initial belief (drawn from the true model's initial
distribution), the world name and the planner name, hence the same per-episode
seeds.
"""

from __future__ import annotations

from POMDPPlanners.core.belief import get_initial_belief

from robust_pomdp.envs.robust_environment import make_robust_pomdp
from robust_pomdp.planners.w_rss_planner import WRSSPlanner
from robust_pomdp.planners.working_sparse_sampling import WorkingSparseSamplingDiscreteActionsPlanner
from robust_pomdp.seeding import seed_everything
from robust_pomdp.study.config import Experiment
from robust_pomdp.study.environments import EnvironmentPair, build_pair
from robust_pomdp.study.harness import ExperimentSetup, RobustExperimentConfig


def build_environment(experiment: Experiment) -> EnvironmentPair:
    pair = build_pair(experiment.env, experiment.params, experiment.world_name, experiment.reward_shift)
    uses_nominal = any("nominal" in (s.planning, s.inference) for s in experiment.setups)
    if uses_nominal and (not 0 <= pair.calibration.rho_b_raw < 1 or pair.calibration.clipped):
        raise ValueError(f"{experiment.id}: rho_B = {pair.calibration.rho_b_raw} must be in [0, 1) and unclipped")
    return pair


def build_setups(experiment: Experiment, pair: EnvironmentPair) -> list[ExperimentSetup]:
    wrapped = make_robust_pomdp(pair.true, pair.nominal, name=experiment.world_name)
    seed_everything(experiment.seed)
    belief = get_initial_belief(pair.true, n_particles=experiment.particles)
    models = {"true": pair.true, "nominal": pair.nominal}
    budget = dict(depth=experiment.depth, branching_factor=experiment.branching, name=experiment.policy_name)
    setups = []
    for spec in experiment.setups:
        planning_model = models[spec.planning]
        if spec.planner == "ss":
            planner = WorkingSparseSamplingDiscreteActionsPlanner(environment=planning_model, **budget)
        else:
            planner = WRSSPlanner(environment=planning_model, uncertainty_radius=pair.calibration.rho_b_raw,
                                  ground_cost=experiment.ground_cost, tree_backend=experiment.tree_backend,
                                  **budget)
        simulator_environment = pair.true if spec.inference == "true" else wrapped
        setups.append(ExperimentSetup(spec.label, simulator_environment, planner, belief, spec.roles))
    return setups


def build_experiment(experiment: Experiment, run_id: str, provenance: dict | None = None) -> RobustExperimentConfig:
    pair = build_environment(experiment)
    setups = build_setups(experiment, pair)
    level_dependent = any("nominal" in (s.planning, s.inference) for s in experiment.setups)
    calibration = pair.calibration.to_dict() if level_dependent else None
    return RobustExperimentConfig(
        experiment_name=f"{experiment.study}-{experiment.env}", output_dir=experiment.output_dir,
        run_id=run_id, setups=setups, num_episodes=experiment.episodes, num_steps=experiment.steps,
        n_jobs=experiment.jobs, seed=experiment.seed, confidence_level=.95, alpha_ci=.05,
        bar_title=experiment.id, curve_title=experiment.id,
        extra_summary={"export_episodes": True, "tv_calibration": calibration, "study": experiment.describe(),
                       "true_environment": pair.true.to_dict(), "nominal_environment": pair.nominal.to_dict(),
                       "reward_bounds": list(pair.reward_bounds)},
        reward_offset=pair.reward_offset, extended_export=experiment.reward_shift or experiment.ground_cost in ("tv", "tv_match"),
        provenance=provenance)
