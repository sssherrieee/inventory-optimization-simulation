"""A deliberately simple demand forecast: XGBoost with lag/rolling/calendar/price
features, refit monthly and forecast recursively over a walk-forward horizon.

Forecast quality here is "good enough," not tuned — this project's focus is
the inventory policy layer, not forecasting. The forecast only exists to
drive the simulator's demand expectation and to estimate per-SKU forecast
error (which feeds safety stock).
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

LAGS = [7, 14, 28]
ROLL_WINDOWS = [7, 28]
MAX_WINDOW = max(LAGS + ROLL_WINDOWS)

FEATURE_COLS = [
    "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_mean_28",
    "wday", "month", "snap", "price", "item_enc",
]

DEFAULT_PARAMS = {"max_depth": 5, "learning_rate": 0.1, "n_estimators": 150}


def add_lag_rolling_features(df):
    """Add lag and rolling mean sales features per item series."""
    df = df.sort_values(["item_id", "date"]).copy()
    grp = df.groupby("item_id")["sales"]
    for lag in LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)
    for window in ROLL_WINDOWS:
        df[f"roll_mean_{window}"] = grp.transform(lambda s: s.shift(1).rolling(window).mean())
    return df


def encode_items(df, item_map=None):
    """Label-encode item_id. Pass in a map fit on training data to encode new data consistently."""
    df = df.copy()
    if item_map is None:
        item_map = {v: i for i, v in enumerate(sorted(df["item_id"].unique()))}
    df["item_enc"] = df["item_id"].map(item_map)
    return df, item_map


def build_training_table(df, item_map=None):
    """Build the supervised feature table, dropping rows without full lag history."""
    df = add_lag_rolling_features(df)
    df, item_map = encode_items(df, item_map)
    df["snap"] = df["snap"].astype(int)
    df = df.dropna(subset=FEATURE_COLS)
    return df, item_map


def train_model(train_df, params=None):
    """Fit an XGBoost regressor on the engineered feature table."""
    params = params or DEFAULT_PARAMS
    model = XGBRegressor(objective="reg:squarederror", tree_method="hist", n_jobs=-1, **params)
    model.fit(train_df[FEATURE_COLS], train_df["sales"])
    return model


def iterative_forecast(model, sales_history_wide, exog_df, item_map, horizon_dates):
    """Recursively forecast `horizon_dates` day by day.

    Each day's lag/rolling features are built from actual history plus
    previously predicted days, since lag_7/lag_14 fall inside the forecast
    horizon for later days when the horizon exceeds those lags.

    sales_history_wide: DataFrame indexed by date, columns=item_id, containing
        at least the last MAX_WINDOW days of known sales.
    exog_df: long dataframe with wday, month, snap, price for the horizon dates.
    Returns: long dataframe of item_id, date, sales_pred.
    """
    history = sales_history_wide.copy()
    items = history.columns
    item_enc = np.array([item_map[i] for i in items])

    preds = []
    for d in horizon_dates:
        exog_d = exog_df[exog_df["date"] == d].set_index("item_id").loc[list(items)]

        X = pd.DataFrame({
            "lag_7": history.iloc[-7].values,
            "lag_14": history.iloc[-14].values,
            "lag_28": history.iloc[-28].values,
            "roll_mean_7": history.iloc[-7:].mean().values,
            "roll_mean_28": history.iloc[-28:].mean().values,
            "wday": exog_d["wday"].values,
            "month": exog_d["month"].values,
            "snap": exog_d["snap"].astype(int).values,
            "price": exog_d["price"].values,
            "item_enc": item_enc,
        })[FEATURE_COLS]

        pred = np.clip(model.predict(X), 0, None)
        preds.append(pd.DataFrame({"item_id": items, "date": d, "sales_pred": pred}))
        history.loc[d] = pred

    return pd.concat(preds, ignore_index=True)


def walk_forward_forecast(df, sim_dates, refit_every=30, params=None):
    """Forecast the simulation period with monthly refits.

    For each ~`refit_every`-day block of `sim_dates`, retrain on all actual
    data up to the block's start (mimicking a monthly retraining cadence),
    then forecast that block recursively.
    """
    exog_cols = ["item_id", "date", "wday", "month", "snap", "price"]
    all_preds = []
    for block_start_idx in range(0, len(sim_dates), refit_every):
        block_dates = sim_dates[block_start_idx: block_start_idx + refit_every]
        block_start = block_dates[0]

        train_raw = df[df["date"] < block_start]
        train_table, item_map = build_training_table(train_raw, item_map=None)
        model = train_model(train_table, params)

        sales_wide = train_raw.pivot(index="date", columns="item_id", values="sales")
        exog_df = df.loc[df["date"].isin(block_dates), exog_cols]
        block_preds = iterative_forecast(model, sales_wide, exog_df, item_map, block_dates)
        all_preds.append(block_preds)

    return pd.concat(all_preds, ignore_index=True)


def compute_validation_sigma(df, validation_dates, params=None):
    """Forecast a validation slice of history and return per-item residual std (sigma_error)."""
    validation_start = validation_dates[0]
    train_raw = df[df["date"] < validation_start]
    train_table, item_map = build_training_table(train_raw, item_map=None)
    model = train_model(train_table, params)

    sales_wide = train_raw.pivot(index="date", columns="item_id", values="sales")
    exog_cols = ["item_id", "date", "wday", "month", "snap", "price"]
    exog_df = df.loc[df["date"].isin(validation_dates), exog_cols]
    preds = iterative_forecast(model, sales_wide, exog_df, item_map, validation_dates)

    actual = df.loc[df["date"].isin(validation_dates), ["item_id", "date", "sales"]]
    merged = preds.merge(actual, on=["item_id", "date"])
    merged["residual"] = merged["sales"] - merged["sales_pred"]

    sigma = merged.groupby("item_id")["residual"].std().rename("sigma_error").reset_index()
    return sigma, merged
