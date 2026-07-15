"""Day-by-day, single-SKU inventory simulation engine.

Deterministic given its inputs: the only randomness in this project comes
from the real M5 demand data itself, not from the simulator. Costs are
computed as a separate post-processing step over the tracked daily state
(on-hand inventory, lost sales), so re-pricing a scenario (e.g. a stockout-
cost sensitivity sweep) never requires re-running the day-by-day loop.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SimState:
    """Everything a policy is allowed to see when it makes an order decision.

    Deliberately excludes today's or any future actual demand — only
    already-realized inventory state and trailing actual demand up to and
    including today, plus whatever forecast the caller passes in separately.
    """
    day: int
    on_hand: float
    pipeline: dict
    inventory_position: float
    recent_demand: np.ndarray


def simulate_sku(demand, forecast, policy, params, initial_inventory,
                  lead_time=7, review_period=7, recent_window=28):
    """Simulate one SKU day by day over `demand` (actual M5 sales as the demand realization).

    Each day: (1) receive any orders arriving today, (2) observe demand,
    (3) fill from on-hand inventory (unmet demand is lost, not backordered),
    (4) on review days, ask the policy for an order quantity, (5) record state.

    demand, forecast: arrays of equal length, one entry per simulated day.
    initial_inventory: must be computed by the caller from history (never
        from `demand` itself, to avoid the simulator peeking at the future).
    Returns a per-day DataFrame.
    """
    n_days = len(demand)
    on_hand = float(initial_inventory)
    pipeline = {}
    records = []

    for day in range(n_days):
        arrived = pipeline.pop(day, 0)
        on_hand += arrived

        today_demand = demand[day]
        sold = min(on_hand, today_demand)
        lost = today_demand - sold
        on_hand -= sold

        order_qty = 0.0
        if day % review_period == 0:
            inventory_position = on_hand + sum(pipeline.values())
            recent_demand = demand[max(0, day - recent_window + 1): day + 1]
            state = SimState(
                day=day, on_hand=on_hand, pipeline=dict(pipeline),
                inventory_position=inventory_position, recent_demand=recent_demand,
            )
            forecast_window = forecast[day:]
            order_qty = max(0.0, policy.decide(state, forecast_window, params))
            if order_qty > 0:
                arrival_day = day + lead_time
                pipeline[arrival_day] = pipeline.get(arrival_day, 0) + order_qty

        records.append({
            "day": day, "demand": today_demand, "sold": sold, "lost_sales": lost,
            "on_hand_end": on_hand, "order_qty": order_qty,
            "pipeline_qty": sum(pipeline.values()),
        })

    return pd.DataFrame(records)


def compute_costs(sim_df, price, holding_rate_annual=0.20, stockout_cost_multiplier=1.0):
    """Post-process a simulation run into holding/stockout costs and service metrics.

    holding cost = (holding_rate_annual / 365) * price * on_hand_end, per day
    stockout cost = stockout_cost_multiplier * price * lost_sales, per day
    """
    daily_holding_rate = holding_rate_annual / 365
    holding_cost = daily_holding_rate * price * sim_df["on_hand_end"]
    stockout_cost = stockout_cost_multiplier * price * sim_df["lost_sales"]

    total_demand = sim_df["demand"].sum()
    total_sold = sim_df["sold"].sum()
    days_no_stockout = (sim_df["lost_sales"] == 0).sum()
    avg_inventory = sim_df["on_hand_end"].mean()
    annualization_factor = 365 / len(sim_df)

    return {
        "holding_cost": holding_cost.sum(),
        "stockout_cost": stockout_cost.sum(),
        "total_cost": holding_cost.sum() + stockout_cost.sum(),
        "fill_rate": total_sold / total_demand if total_demand > 0 else np.nan,
        "cycle_service_level": days_no_stockout / len(sim_df),
        "avg_inventory": avg_inventory,
        "inventory_turns_annualized": (total_sold * annualization_factor) / avg_inventory if avg_inventory > 0 else np.nan,
    }
