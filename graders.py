def compute_reward(
    sales,
    order_cost,
    holding_cost,
    lost_cost,
    max_profit=200
):

    profit = sales - order_cost - holding_cost - lost_cost

    reward = profit / max_profit

    return max(0.0, min(reward, 1.0))
