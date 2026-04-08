from dataclasses import dataclass


@dataclass
class InventoryTask:
    name: str
    demand_mean: int
    lead_time: int
    initial_inventory: int
    max_periods: int
    price: float
    cost: float
    hold_cost: float
    lost_cost: float


TASKS = [
    InventoryTask(
        name="easy",
        demand_mean=15,
        lead_time=1,
        initial_inventory=50,
        max_periods=20,
        price=10,
        cost=4,
        hold_cost=1,
        lost_cost=3,
    ),
    InventoryTask(
        name="medium",
        demand_mean=20,
        lead_time=3,
        initial_inventory=50,
        max_periods=20,
        price=10,
        cost=4,
        hold_cost=1,
        lost_cost=5,
    ),
    InventoryTask(
        name="hard",
        demand_mean=25,
        lead_time=5,
        initial_inventory=40,
        max_periods=20,
        price=10,
        cost=4,
        hold_cost=2,
        lost_cost=8,
    ),
]
