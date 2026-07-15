# Inventory Optimization Simulation (M5 / Walmart)

A discrete-time inventory replenishment simulation on real retail demand data: three policies (naive fixed-order, base-stock at three service levels, and (s,S)) are compared on total cost, fill rate, and service level, with sensitivity analysis on cost assumptions and lead time. This is an **operations research / supply chain** project — forecasting is only an input; the modeling focus is the replenishment policy layer.

Standalone companion to a separate demand-forecasting repo (same M5 data, different scope) — this repo makes no assumptions about that project's outputs.

## Problem Statement

A demand planning team must decide weekly order quantities under uncertain demand and a fixed lead time. Order too little and lost sales follow; order too much and cash sits idle in inventory. This project quantifies that trade-off directly: it simulates several replenishment policies against real M5 retail demand, prices out the holding-cost/stockout-cost trade-off for each, and identifies which policy — and which service level — actually minimizes total cost, rather than assuming more safety stock is always better or worse.

## Scope & Data

- **Scope**: top 50 SKUs (by total unit sales) in category `FOODS_3`, store `CA_1`, 2013-01-01 onward — 61,900 store-item-day observations, zero missing dates across all 50 series.
- **Timeline split**: 2013-01-01 to 2015-11-24 (1,058 days) is **history**, used for forecasting and parameter estimation; 2015-11-25 to 2016-05-22 (180 days) is the **simulation period**, where actual M5 sales are replayed as the demand realization.
- **Data**: `sales_train_evaluation.csv` (daily units), `calendar.csv` (weekday, month, events, SNAP), `sell_prices.csv` (weekly price). Built by `src/data_prep.py` into `data/processed/modeling_table.parquet`.

## Method

**1. Forecast** (`src/forecast.py`, `01_demand_and_forecast.ipynb`) — a deliberately simple XGBoost model (lags 7/14/28, rolling means, day-of-week, month, SNAP, price; no rolling std, no hyperparameter search) refit monthly and forecast recursively over the 180-day simulation period. Validation-slice WAPE ~0.49. Forecast quality is intentionally "good enough," not tuned — the project's focus is the policy layer that consumes the forecast, not the forecast itself. A 90-day validation slice immediately preceding the simulation period also produces each SKU's forecast-error std (`sigma_error`), which feeds every policy's safety-stock term.

**2. Simulation engine** (`src/simulator.py`) — a transparent, deterministic day-by-day loop per SKU:

```
each day:
  1. receive orders arriving today (placed lead_time days ago)
  2. observe demand (actual M5 sales)
  3. fill from on-hand inventory; unmet demand is lost, not backordered
  4. on review days (every 7 days): order_qty = policy.decide(state, forecast, params)
  5. record on-hand, pipeline, lost sales, orders placed
```

Costs are computed as a separate post-processing step over the recorded daily state, so re-pricing a scenario (e.g. a different stockout-cost assumption) never requires re-running the simulation. The engine is verified against two hand-traced examples in `02_simulation.ipynb` before any real policy touches it.

**3. Policies compared** (`src/policies.py`), all behind a common `policy.decide(state, forecast_window, params)` interface:
- **Naive fixed-order**: order trailing 28-day mean demand × review period. The "no analytics" baseline.
- **Base-stock (order-up-to)**, at 90/95/99% service levels: `S = forecast demand over (lead time + review period) + z·σ_error·√(L+R)`; order = S − inventory position.
- **(s,S)**: reorder point `s` sized on the same (L+R) vulnerability window as base-stock (not lead time alone — see the assumptions table), order-up-to `S = s +` a fixed 2-week-mean-demand batch (an explicit EOQ-style simplification).

## Assumptions

| Assumption | Value | Notes |
|---|---|---|
| Lead time | 7 days, deterministic | Sensitivity tested at 3/7/14 days in Phase 5 |
| Review period | 7 days (weekly) | Orders can only be placed on review days |
| Holding cost | 20% of unit price, annualized → daily rate | `0.20 / 365 × price × on_hand` per day |
| Stockout cost | 1× unit price per lost unit (base case) | Price used as a margin proxy, not true COGS/margin data; sensitivity tested at 0.5×/2× |
| Demand model | Lost sales, not backordered | Unmet demand is gone, not fulfilled later |
| Initial inventory | 2 weeks of trailing 90-day historical average demand, per SKU | Computed from history only, never from the simulated demand itself |
| Demand realization | Actual M5 sales | **Censored-demand caveat**: M5 sales already reflect whatever stockouts occurred historically at the real Walmart stores — true unconstrained demand may be somewhat higher than recorded sales, especially for volatile SKUs |
| (s,S) batch | Fixed 2-week mean forecast demand | Simplification in place of a true EOQ, which needs per-unit order and holding cost rates this project doesn't model |

## Results

Total cost summed across all 50 SKUs over the 180-day simulation; fill rate, service level, inventory, and turns averaged per SKU:

| Policy | Total Cost | Holding Cost | Stockout Cost | Fill Rate | Cycle Service Level | Avg Inventory | Turns (annualized) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive | $6,687 | $2,296 | $4,391 | 0.964 | 0.975 | 236.5 | 29.6 |
| Base-Stock @90% | $7,998 | $1,200 | $6,798 | 0.983 | 0.981 | 122.9 | 42.5 |
| Base-Stock @95% | $6,057 | $1,300 | $4,757 | 0.988 | 0.986 | 133.2 | 39.4 |
| Base-Stock @99% | $3,625 | $1,489 | $2,137 | 0.994 | 0.993 | 152.7 | 34.6 |
| **(s,S)** | **$3,283** | $2,669 | $614 | **0.998** | **0.998** | 265.6 | 18.9 |

**(s,S) wins outright** — lowest total cost and best service, because it protects the full lead-time-plus-review-period window *and* carries a batch on top. The more interesting result: **Base-Stock @90% costs more than the Naive baseline**, despite being the "smarter" policy — Naive's blind trailing-mean order doesn't net against current inventory, so it structurally holds more buffer (avg inventory 236 vs. 123), which happens to pay off given how punishing a 1× price stockout cost is. A 90% service-level target simply isn't aggressive enough for this cost structure.

<p align="center">
  <img src="figures/03_cost_service_frontier.png" width="70%" alt="Cost vs service level frontier">
</p>

Cost falls **monotonically** from 90% through 99% service level — there's no visible point yet where extra service stops paying for itself.

## Sensitivity Findings

Full analysis in [`notebooks/03_results_analysis.ipynb`](notebooks/03_results_analysis.ipynb).

- **Stockout-cost sensitivity (0.5×/1×/2×)**: 99% remains the cost-minimizing service level within the tested range at *every* multiplier, even at half the base assumption. This means the true optimum lies **above** 99%, not that 99% is precisely right — the daily holding-cost rate (≈0.055% of price) is tiny next to losing a full unit of price on a single stockout.
- **Lead-time sensitivity (3/7/14 days)**: the 99%-wins ranking doesn't change, but total cost at 99% roughly doubles for every added week of lead time (2,490 → 3,625 → 6,309). Lead-time reduction is a lever independent of policy choice.
- **Segment analysis (stable vs. volatile, CV split)**: the winning policy differs by segment, but **not** in the textbook direction. `(s,S)` wins for **stable** SKUs (cost 1,685 vs. Base-Stock @99%'s 2,207); `Base-Stock @99%` wins for **volatile** SKUs (cost 1,418 vs. `(s,S)`'s 1,598) — the opposite of the usual assumption that base-stock suits stable demand. Likely reason: `(s,S)`'s batch is a *fixed* 2-week quantity that doesn't scale with volatility, while base-stock's `z·σ_error` safety-stock term scales directly with each SKU's own demand variability.

<p align="center">
  <img src="figures/07_segment_policy_comparison.png" width="70%" alt="Total cost by policy and segment">
</p>

## Recommendations

1. **Assign policy by segment, not one blanket choice.** Route stable SKUs to `(s,S)` and volatile SKUs to `Base-Stock @99%` — this beats using either policy alone across all 50 SKUs.
2. **Raise the service-level target.** Total cost at 90% ($7,998) is more than double the cost at 99% ($3,625) under the base cost assumptions, and this doesn't change even at half the stockout-cost assumption.
3. **Test service levels above 99%** before committing budget — cost keeps falling through the entire tested range, so 99% isn't confirmed as the actual optimum, just the best of what was tried.
4. **Treat lead-time reduction as an independent lever.** It roughly halves total cost at every service level tested; worth comparing directly against any policy change.

## Limitations & Next Steps

- **Deterministic, single lead time.** Real lead times vary; a stochastic lead-time model (even a simple distribution) would likely widen the safety-stock gap between policies further.
- **Lost sales, not backorders.** Assumes a customer who can't buy today simply doesn't buy — no backorder or substitution behavior modeled.
- **Censored historical demand.** M5 sales already reflect whatever stockouts happened at the real stores; true demand may run higher, especially for the volatile segment, understating the value of higher service levels.
- **Single store, single category, 50 SKUs.** Results may not generalize to other categories, store formats, or a full assortment without re-validation.
- **No multi-echelon or capacity constraints.** Each SKU is optimized independently; a real network has shared warehouse capacity, joint replenishment opportunities across SKUs, and upstream constraints this project doesn't model.
- **(s,S) batch is a fixed simplification.** Scaling the batch with each SKU's own demand variability (rather than a flat 2-week mean) might close its gap in the volatile segment — a natural next experiment.
- **Stockout cost uses price as a margin proxy**, not true margin/COGS data — a real deployment should replace this with actual unit economics.

## Reproduce

```bash
git clone <this-repo>
cd inventory-optimization-simulation

python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# macOS only: XGBoost needs the OpenMP runtime
brew install libomp

# Place the raw M5 files in data/raw/:
#   calendar.csv, sales_train_evaluation.csv, sell_prices.csv
# (download from https://www.kaggle.com/competitions/m5-forecasting-accuracy)

python src/data_prep.py

jupyter nbconvert --to notebook --execute --inplace notebooks/01_demand_and_forecast.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_simulation.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_results_analysis.ipynb
```

Total runtime: well under a minute of actual computation (the simulator is fast — 250 SKU-policy simulations run in well under a second) — most of the wall-clock time is XGBoost/Jupyter startup overhead.

## Repo Structure

```
inventory-optimization-simulation/
├── data/
│   ├── raw/          (gitignored — place M5 CSVs here)
│   └── processed/    (gitignored — generated by src/data_prep.py and the notebooks)
├── notebooks/
│   ├── 01_demand_and_forecast.ipynb
│   ├── 02_simulation.ipynb
│   └── 03_results_analysis.ipynb
├── src/
│   ├── data_prep.py
│   ├── forecast.py
│   ├── policies.py
│   ├── simulator.py
│   └── metrics.py
├── figures/
├── requirements.txt
└── README.md
```

---

**Resume bullet:** Built a discrete-time inventory simulation on real retail demand data comparing base-stock and (s,S) replenishment policies across 50 SKUs; identified the cost-minimizing policy, reducing total inventory cost 50.9% vs. a naive baseline while achieving a 99.8% fill rate.
