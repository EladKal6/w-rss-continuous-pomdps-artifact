"""Small compiled numerical loops; no planner or dependency code is duplicated."""

import math

import numpy as np
from numba import njit


@njit(cache=True)
def state_rewards(states, flag_column, capture_reward, negative_payout,
                  hazard_payout, tracking_reward, step_cost, action_cost):
    rewards = np.empty(len(states))
    for i in range(len(states)):
        flag = states[i, flag_column]
        if flag == 0:
            dx = states[i, 0]-states[i, 2]
            dy = states[i, 1]-states[i, 3]
            distance = math.sqrt(dx*dx+dy*dy)
            rewards[i] = tracking_reward/(1+distance)-step_cost-action_cost
        elif flag == 1:
            rewards[i] = capture_reward
        elif flag == -1:
            rewards[i] = -negative_payout
        elif flag == -3:
            rewards[i] = -hazard_payout
        else:
            rewards[i] = 0.
    return rewards
