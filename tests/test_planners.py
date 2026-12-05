"""W-RSS against sparse sampling: alignment, exact backup, shift invariance."""

import random

import numpy as np
import pytest

from POMDPPlanners.core.belief import get_initial_belief
from robust_pomdp.planners.w_rss_planner import WRSSPlanner
from robust_pomdp.planners.working_sparse_sampling import WorkingSparseSamplingDiscreteActionsPlanner
from robust_pomdp.study.environments import build_pair
from tests.conftest import STRESS

BUDGET = dict(depth=1, branching_factor=4, name="MatchedSS")


def plan(planner, belief, seed=11):
    np.random.seed(seed)
    random.seed(seed)
    action = planner.action(belief)[0][0]
    return action, dict(planner.last_root_q_values), np.random.random(4)


def setup(env_key, shift=False):
    pair = build_pair(env_key, STRESS[env_key], "world", reward_shift=shift)
    np.random.seed(0)
    return pair, get_initial_belief(pair.true, n_particles=16)


def test_tv_backup_consumes_no_extra_randomness_and_is_more_pessimistic(env_key):
    pair, belief = setup(env_key)
    radius = pair.calibration.rho_b_raw
    unit = WRSSPlanner(pair.nominal, uncertainty_radius=radius, ground_cost="unit", tree_backend="arena", **BUDGET)
    tv = WRSSPlanner(pair.nominal, uncertainty_radius=radius, ground_cost="tv", tree_backend="arena", **BUDGET)
    _, q_unit, draws_unit = plan(unit, belief)
    _, q_tv, draws_tv = plan(tv, belief)
    assert np.array_equal(draws_unit, draws_tv), "tree construction must draw the same random numbers"
    for action in q_unit:
        assert q_tv[action] <= q_unit[action] + 1e-9


def test_backends_agree_in_tv_mode(env_key):
    pair, belief = setup(env_key)
    kwargs = dict(uncertainty_radius=pair.calibration.rho_b_raw, ground_cost="tv", **BUDGET)
    arena = plan(WRSSPlanner(pair.nominal, tree_backend="arena", **kwargs), belief)
    tree = plan(WRSSPlanner(pair.nominal, tree_backend="anytree", **kwargs), belief)
    assert arena[0] == tree[0] and arena[1] == tree[1]


def test_zero_radius_unit_cost_is_sparse_sampling(env_key):
    pair, belief = setup(env_key)
    ss = plan(WorkingSparseSamplingDiscreteActionsPlanner(pair.nominal, **BUDGET), belief)
    rss = plan(WRSSPlanner(pair.nominal, uncertainty_radius=0.0, ground_cost="unit", tree_backend="arena", **BUDGET),
               belief)
    assert ss[0] == rss[0] and ss[1] == rss[1] and np.array_equal(ss[2], rss[2])


def test_reward_shift_moves_every_root_value_by_the_same_constant(env_key):
    plain, belief = setup(env_key, shift=False)
    shifted, _ = setup(env_key, shift=True)
    gamma = plain.nominal.discount_factor
    constant = shifted.reward_offset * sum(gamma**k for k in range(BUDGET["depth"] + 1))
    for cls_kwargs in ({"uncertainty_radius": plain.calibration.rho_b_raw, "ground_cost": "tv", "tree_backend": "arena"},
                       None):
        make = (lambda env: WRSSPlanner(env, **cls_kwargs, **BUDGET)) if cls_kwargs else \
            (lambda env: WorkingSparseSamplingDiscreteActionsPlanner(env, **BUDGET))
        action_a, q_a, _ = plan(make(plain.nominal), belief)
        action_b, q_b, _ = plan(make(shifted.nominal), belief)
        # Exact ties (e.g. symmetric start beliefs) may be broken differently after the shift.
        assert action_a == action_b or abs(q_a[action_a] - q_a[action_b]) < 1e-9
        for action in q_a:
            assert q_b[action] == pytest.approx(q_a[action] + constant, abs=1e-8)


def test_ground_cost_is_required_and_cap_defaults_to_v_max_over_radius():
    pair, _ = setup("sub_hunt")
    with pytest.raises(TypeError):
        WRSSPlanner(pair.nominal, uncertainty_radius=0.1, **BUDGET)
    planner = WRSSPlanner(pair.nominal, uncertainty_radius=0.1, ground_cost="tv", **BUDGET)
    assert planner.eta_cap == pytest.approx(703.0 / 0.01 / 0.1)


def test_matched_tv_backup_draws_the_same_numbers_and_lies_between_tv_and_unit(env_key):
    # Matched TV >= TV between the represented distributions and <= 1, and the robust
    # expectation is monotone in the ground cost, so the root Q-values are ordered.
    pair, belief = setup(env_key)
    radius = pair.calibration.rho_b_raw
    make = lambda cost: WRSSPlanner(pair.nominal, uncertainty_radius=radius, ground_cost=cost,
                                    tree_backend="arena", **BUDGET)
    _, q_tv, draws_tv = plan(make("tv"), belief)
    _, q_match, draws_match = plan(make("tv_match"), belief)
    _, q_unit, _ = plan(make("unit"), belief)
    assert np.array_equal(draws_tv, draws_match), "tree construction must draw the same random numbers"
    for action in q_tv:
        assert q_tv[action] <= q_match[action] + 1e-9
        assert q_match[action] <= q_unit[action] + 1e-9
    planner = make("tv_match")
    plan(planner, belief)
    assert [v.name for v in planner._run_data().info_variables] == list(WRSSPlanner.get_info_variable_names())
