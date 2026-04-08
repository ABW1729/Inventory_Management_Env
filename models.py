# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Inventory Management Env Environment.

These models are lightweight Pydantic schemas used by the
`InventoryManagementEnv` implementation.
"""

from pydantic import BaseModel
from typing import List, Optional


class InventoryObservation(BaseModel):
    period: int
    inventory: int
    pipeline: List[int]
    demand_mean: float
    reward: Optional[float] = None
    done: bool = False


class InventoryAction(BaseModel):
    order_qty: int


class InventoryState(BaseModel):
    period: int
    inventory: int
    pipeline: List[int]
