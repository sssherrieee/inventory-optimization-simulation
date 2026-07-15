"""Replenishment policies, each implementing a common interface:

    order_qty = policy.decide(state, forecast_window, params)

`state` is a `simulator.SimState` (inventory position, pipeline, trailing
actual demand). `forecast_window` is the demand forecast starting at the
current day, generated walk-forward in `01_demand_and_forecast.ipynb` — it
never contains information the model didn't have at forecast time.
`params` is a plain dict; each policy reads only the keys it needs, so
adding a new policy never requires changing the simulator or the others.
"""

import numpy as np


def _expected_demand(forecast_window, horizon):
    """Sum of the next `horizon` days of forecast demand, extrapolating from
    the available mean if the forecast window runs short near the end of
    the simulation."""
    window = np.asarray(forecast_window)
    if len(window) >= horizon:
        return window[:horizon].sum()
    if len(window) == 0:
        return 0.0
    return window.mean() * horizon


class NaiveFixedOrderPolicy:
    """The "no analytics" baseline: order trailing 28-day mean demand x review period."""

    def decide(self, state, forecast_window, params):
        """Order trailing mean demand x review period, ignoring current inventory position."""
        review_period = params["review_period"]
        trailing_mean = np.mean(state.recent_demand)
        return trailing_mean * review_period


class BaseStockPolicy:
    """Order-up-to policy: S = forecast demand over (lead time + review period)
    + z * sigma_error * sqrt(lead time + review period); order = S - inventory position.

    `params` needs: lead_time, review_period, z, sigma_error (per-SKU forecast
    residual std, from data/processed/sigma_error.csv).
    """

    def decide(self, state, forecast_window, params):
        """Order up to S, net of current inventory position."""
        vulnerability_period = params["lead_time"] + params["review_period"]
        expected = _expected_demand(forecast_window, vulnerability_period)
        safety_stock = params["z"] * params["sigma_error"] * np.sqrt(vulnerability_period)
        order_up_to = expected + safety_stock
        return order_up_to - state.inventory_position


class SSPolicy:
    """(s, S) policy under periodic (weekly) review: reorder point
    s = demand over (lead time + review period) + safety stock over that
    same window; order-up-to level S = s + a simple 2-week-mean-demand batch
    (an EOQ-style simplification — a full deterministic EOQ needs order and
    holding cost rates per unit, which is more machinery than this project's
    other policies use; a fixed 2-week batch keeps the comparison
    apples-to-apples and is stated here explicitly as a simplification).

    s uses (lead time + review period), not lead time alone: since inventory
    position is only checked every `review_period` days, an order placed at
    the review point where position first drops below s still won't arrive
    for another `lead_time` days, so the true vulnerability window between
    one review's order and its arrival is lead_time + review_period — the
    same window BaseStockPolicy protects. Sizing s on lead time alone would
    under-protect by a full review period and cause chronic stockouts.

    Orders (S - inventory position) whenever position < s, on review days.
    `params` needs: lead_time, review_period, z, sigma_error.
    """

    def decide(self, state, forecast_window, params):
        """Order up to S only when inventory position has dropped below s."""
        vulnerability_period = params["lead_time"] + params["review_period"]
        expected = _expected_demand(forecast_window, vulnerability_period)
        safety_stock = params["z"] * params["sigma_error"] * np.sqrt(vulnerability_period)
        s = expected + safety_stock

        batch = _expected_demand(forecast_window, 14)
        S = s + batch

        if state.inventory_position < s:
            return S - state.inventory_position
        return 0.0
