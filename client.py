# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Inventory Management Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from .models import InventoryAction, InventoryObservation, InventoryState


class InventoryManagementEnvClient(
    EnvClient[InventoryAction, InventoryObservation, InventoryState]
):
    """
    Client for the Inventory Management Environment.

    Example:
        >>> with InventoryManagementEnvClient(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.inventory)
        ...
        ...     result = client.step(InventoryAction(order_qty=10))
        ...     print(result.observation.period, result.observation.reward)
    """

    def _step_payload(self, action: InventoryAction) -> Dict:
        return {
            "order_qty": action.order_qty,
        }

    def _parse_result(self, payload: Dict) -> StepResult[InventoryObservation]:
        obs_data = payload.get("observation", {})
        observation = InventoryObservation(
            period=obs_data.get("period", 0),
            inventory=obs_data.get("inventory", 0),
            pipeline=obs_data.get("pipeline", []),
            demand_mean=obs_data.get("demand_mean", 0.0),
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> InventoryState:
        return InventoryState(
            period=payload.get("period", 0),
            inventory=payload.get("inventory", 0),
            pipeline=payload.get("pipeline", []),
        )
