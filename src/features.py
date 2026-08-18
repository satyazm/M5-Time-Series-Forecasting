"""
Build the lag/rolling/calendar/price feature table from
data/processed/curated.parquet.

Leakage rule (see claude.md): every feature derived from `sales` is computed
on a `sales` series shifted by >=1 day *before* any window aggregation, so a
row's features are built purely from information strictly before that row's
own date. Calendar (day-of-week, month, event, SNAP) and price features are
exogenous -- known to the retailer ahead of time -- so they may use same-day
values without shifting.

Functions that add columns mutate `df` in place and also return it, so they
can be chained without copying the (tens-of-millions-of-rows) frame at every
step.
"""

from pathlib import Path

import numpy as np
import pandas as pd

CURATED_PATH = Path("data/processed/curated.parquet")
FEATURES_PATH = Path("data/processed/features.parquet")

LAGS = [7, 14, 28, 365]
ROLLING_WINDOWS = [7, 28, 90]
PRICE_ROLLING_WINDOW = 28

# M5 calendar convention: wday=1 is Saturday, wday=2 is Sunday (verified
# against calendar.csv in notebooks/01_eda.ipynb).
WEEKEND_WDAYS = [1, 2]

SNAP_COLUMNS = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}
EVENT_TYPES = ["Cultural", "National", "Religious", "Sporting"]


def sort_by_series_and_date(df: pd.DataFrame) -> pd.DataFrame:
    """Every groupby(...).rolling()/.shift() feature below assumes each
    series' rows are contiguous and in ascending date order."""
    return df.sort_values(["id", "date"]).reset_index(drop=True)


def add_lag_features(df: pd.DataFrame, lags=LAGS) -> pd.DataFrame:
    grouped_sales = df.groupby("id", observed=True)["sales"]
    for lag in lags:
        df[f"lag_{lag}"] = grouped_sales.shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, windows=ROLLING_WINDOWS) -> pd.DataFrame:
    # shift(1) FIRST: rolling stats for day t must only see days < t, never
    # day t's own sales.
    shifted = df.groupby("id", observed=True)["sales"].shift(1)
    for w in windows:
        grouped = shifted.groupby(df["id"], observed=True)
        df[f"rolling_mean_{w}"] = grouped.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        df[f"rolling_std_{w}"] = grouped.rolling(w, min_periods=2).std().reset_index(level=0, drop=True)
    return df


def add_zero_streak_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Consecutive zero-sales days immediately preceding (not including)
    today. Computed as a run-length count ending on each day, then shifted
    by 1 within each series so today's own zero/nonzero status can never
    leak into its own feature value."""
    is_zero = df["sales"] == 0
    new_series_boundary = df["id"] != df["id"].shift(1)
    new_run = (~is_zero) | new_series_boundary
    run_id = new_run.cumsum()
    streak_incl_today = is_zero.astype("int32").groupby(run_id).cumsum()

    streak_asof_yesterday = streak_incl_today.groupby(df["id"], observed=True).shift(1)
    # NaN only for each series' first row (no prior history) -> 0 prior
    # zero-days is the correct value here, not an imputed guess.
    df["zero_streak"] = streak_asof_yesterday.fillna(0).astype("int32")
    return df


def add_item_age_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Days since the series' first appearance in the curated table (i.e.
    since preprocess.py's release-week trim), NOT days since first nonzero
    sale -- the latter would require future information for the rows
    before that first sale is observed."""
    first_date = df.groupby("id", observed=True)["date"].transform("min")
    df["item_age_days"] = (df["date"] - first_date).dt.days.astype("int32")
    return df


def _add_days_to_next_event(df: pd.DataFrame) -> pd.DataFrame:
    """Event dates are on a known calendar, fixed in advance -- using the
    gap to the next one is not a leak of the sales target, unlike a sales-
    derived feature would be."""
    cal = df[["date", "event_type_1"]].drop_duplicates("date").sort_values("date").reset_index(drop=True)
    has_event = cal["event_type_1"].notna()
    event_date = cal["date"].where(has_event)
    # ffill in reverse date order = nearest event date >= this date.
    next_event_date = event_date[::-1].ffill()[::-1]
    cal["days_to_next_event"] = (next_event_date - cal["date"]).dt.days
    return df.merge(cal[["date", "days_to_next_event"]], on="date", how="left")


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df["dayofweek"] = df["wday"]
    df["is_weekend"] = df["wday"].isin(WEEKEND_WDAYS).astype("int8")

    for event_type in EVENT_TYPES:
        df[f"event_type_{event_type}"] = (df["event_type_1"] == event_type).astype("int8")

    snap_matrix = np.column_stack([df[col].to_numpy() for col in SNAP_COLUMNS.values()])
    state_order = {state: i for i, state in enumerate(SNAP_COLUMNS)}
    state_idx = df["state_id"].map(state_order).to_numpy()
    df["snap"] = snap_matrix[np.arange(len(df)), state_idx].astype("int8")
    return df


def add_price_features(df: pd.DataFrame, window=PRICE_ROLLING_WINDOW) -> pd.DataFrame:
    grouped_price = df.groupby("id", observed=True)["sell_price"]
    price_roll_mean = grouped_price.rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
    df["price_roll_mean_28"] = price_roll_mean
    df["price_pct_change_28"] = df["sell_price"] / price_roll_mean - 1
    return df


def build_feature_table(curated_path: Path = CURATED_PATH) -> pd.DataFrame:
    df = pd.read_parquet(curated_path)
    df = sort_by_series_and_date(df)
    df = _add_days_to_next_event(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_zero_streak_feature(df)
    df = add_item_age_feature(df)
    df = add_calendar_features(df)
    df = add_price_features(df)
    return df


def main() -> None:
    features = build_feature_table()
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_PATH, index=False)
    print(
        f"wrote {FEATURES_PATH} ({FEATURES_PATH.stat().st_size / 1e6:.1f} MB), "
        f"{len(features):,} rows, {features.shape[1]} columns"
    )


if __name__ == "__main__":
    main()
