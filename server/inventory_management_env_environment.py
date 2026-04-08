# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
from openenv.core.env_server.interfaces import Environment

try:
    from ..models import InventoryObservation, InventoryAction, InventoryState
    from ..tasks import TASKS
    from ..graders import compute_reward
except ImportError:
    from models import InventoryObservation, InventoryAction, InventoryState
    from tasks import TASKS
    from graders import compute_reward


class InventoryManagementEnv(Environment):

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        self.task_index = 0
        self.task = None
        self._state = None

    def reset(self, seed=None, episode_id=None, **kwargs):

        if seed:
            np.random.seed(seed)

        self.task = TASKS[self.task_index]
        self.task_index = (self.task_index + 1) % len(TASKS)

        self.period = 0
        self.inventory = self.task.initial_inventory
        self.pipeline = [0] * self.task.lead_time

        self._state = InventoryState(
            period=self.period,
            inventory=self.inventory,
            pipeline=self.pipeline,
        )

        return InventoryObservation(
            period=self.period,
            inventory=self.inventory,
            pipeline=self.pipeline,
            demand_mean=self.task.demand_mean,
        )

    def step(self, action: InventoryAction, **kwargs):

        order = max(0, action.order_qty)

        arriving = self.pipeline.pop(0)
        self.inventory += arriving

        demand = np.random.poisson(self.task.demand_mean)

        sales = min(self.inventory, demand)
        lost = max(0, demand - self.inventory)

        leftover = max(0, self.inventory - demand)

        revenue = sales * self.task.price
        order_cost = order * self.task.cost
        holding_cost = leftover * self.task.hold_cost
        lost_cost = lost * self.task.lost_cost

        reward = compute_reward(
            revenue,
            order_cost,
            holding_cost,
            lost_cost
        )

        self.inventory = leftover
        self.pipeline.append(order)

        self.period += 1

        done = self.period >= self.task.max_periods

        self._state = InventoryState(
            period=self.period,
            inventory=self.inventory,
            pipeline=self.pipeline,
        )

        return InventoryObservation(
            period=self.period,
            inventory=self.inventory,
            pipeline=self.pipeline,
            demand_mean=self.task.demand_mean,
            reward=reward,
            done=done,
        )

    @property
    def state(self):
        return self._state
