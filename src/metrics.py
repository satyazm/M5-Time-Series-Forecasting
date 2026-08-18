"""
WRMSSE per the M5 competition definition, computed at the bottom
(item-store) level.

    RMSSE_i = sqrt( MSE_forecast_i / MSE_naive_in_sample_i )
    MSE_forecast_i        = mean over the validation horizon of (actual - forecast)^2
    MSE_naive_in_sample_i = mean over the training window of (y_t - y_{t-1})^2

    WRMSSE = sum_i weight_i * RMSSE_i

    weight_i = dollar sales of series i over the final 28 days of the
               training window, divided by total dollar sales of all
               series over that same window.

Both the scale (in-sample naive error) and the weights are computed from
each fold's own TRAINING window, matching the official M5 definition, not
from a fixed pre-published weights file -- that's the only way weights stay
correct across rolling-origin folds with different origins.

Scope note: the official M5 metric averages this same weighted-RMSSE
computation across 12 hierarchy levels (total -> state -> ... -> item,
item-store), with weights renormalized to sum to 1 within each level, then
takes the equal-weighted average of the 12 level scores. We compute the
bottom (item-store) level only -- that's the level every model in this
project actually predicts at directly, and it's the hardest level to score
well on (least aggregation smoothing -- see notebooks/01_eda.ipynb section
2). Extending `wrmsse()` to the other 11 levels is a straightforward reuse
once reconcile.py (MinT, Week 3) produces coherent forecasts at every
level: loop this same function over additional group-by keys (state_id,
store_id, cat_id, dept_id, and their combinations) instead of `id`. Not a
rewrite -- deferred here because there's nothing to reconcile yet.
"""

import numpy as np
import pandas as pd


def compute_series_weights(train: pd.DataFrame, weight_window: int = 28, id_col: str = "id") -> pd.Series:
    train_end = train["date"].max()
    window_start = train_end - pd.Timedelta(days=weight_window - 1)
    recent = train.loc[train["date"] >= window_start]

    dollar_sales = (recent["sales"] * recent["sell_price"]).groupby(recent[id_col], observed=True).sum()
    total = dollar_sales.sum()
    if total <= 0:
        raise ValueError("total dollar sales in the WRMSSE weighting window is <= 0 -- cannot compute weights")
    return dollar_sales / total


def compute_naive_in_sample_scale(train: pd.DataFrame, id_col: str = "id", value_col: str = "sales") -> pd.Series:
    """Per-series mean squared one-step naive error over the training
    window. Series with fewer than 2 training observations have an
    undefined scale (NaN) and must be excluded upstream."""
    train_sorted = train.sort_values([id_col, "date"])
    grouped = train_sorted.groupby(id_col, observed=True)[value_col]
    diffs = grouped.diff()
    n_obs = grouped.transform("count")

    sum_sq_diff = (diffs ** 2).groupby(train_sorted[id_col], observed=True).sum()
    n_per_series = train_sorted.groupby(id_col, observed=True)[value_col].count()

    scale = sum_sq_diff / (n_per_series - 1)
    scale = scale.where(n_per_series >= 2)  # NaN where undefined, not 0 or inf
    return scale


def per_series_rmsse(
    eval_df: pd.DataFrame,
    scale: pd.Series,
    id_col: str = "id",
    actual_col: str = "sales",
    forecast_col: str = "forecast",
) -> pd.Series:
    sq_err = (eval_df[actual_col] - eval_df[forecast_col]) ** 2
    mse = sq_err.groupby(eval_df[id_col], observed=True).mean()
    aligned_scale = scale.reindex(mse.index)
    return np.sqrt(mse / aligned_scale)


def wrmsse(
    eval_df: pd.DataFrame,
    train: pd.DataFrame,
    weight_window: int = 28,
    id_col: str = "id",
    actual_col: str = "sales",
    forecast_col: str = "forecast",
):
    """
    eval_df: one row per (series, date) in the validation horizon, with
    both the actual value (`actual_col`) and the model's forecast
    (`forecast_col`).
    train: the SAME fold's training window (used for both the weights and
    the in-sample naive scale).

    Returns (wrmsse_score: float, per_series_scores: pd.Series).
    """
    weights = compute_series_weights(train, weight_window, id_col=id_col)
    scale = compute_naive_in_sample_scale(train, id_col=id_col, value_col=actual_col)

    valid_scale_ids = scale.dropna()[scale.dropna() > 0].index
    eval_ids = eval_df[id_col].unique()
    common_ids = weights.index.intersection(valid_scale_ids).intersection(eval_ids)

    if len(common_ids) == 0:
        raise ValueError("no series have both a valid weight and a valid in-sample scale -- cannot score this fold")

    weights = weights.loc[common_ids]
    weights = weights / weights.sum()  # renormalize after dropping excluded series

    scored_eval = eval_df[eval_df[id_col].isin(common_ids)]
    per_series = per_series_rmsse(scored_eval, scale, id_col, actual_col, forecast_col)
    per_series = per_series.reindex(common_ids)

    score = float((per_series * weights.reindex(common_ids)).sum())
    return score, per_series
