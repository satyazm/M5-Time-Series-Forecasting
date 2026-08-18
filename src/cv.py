"""
Rolling-origin (walk-forward) cross-validation splitter for the M5 feature
table.

Embargo decision: embargo_days defaults to 0, not 365 -- and that's a
deliberate call, not an oversight. An embargo gap exists to stop a
validation-fold label from influencing a training-fold feature when
features/labels are built from windows that straddle the train/validation
boundary (the classic case is shuffled k-fold CV, or overlapping-label
setups like De Prado's purged/embargoed CV in finance). Neither applies
here:

1. Every feature in features.py is causal by construction -- shift(1) is
   applied before any lag/rolling window, so a row's features depend only
   on strictly earlier dates in the GLOBAL feature table, regardless of
   where a fold boundary later falls. This is asserted directly by
   tests/test_features.py's leakage test, not just assumed.
2. Rolling-origin folds are already strictly chronological: a fold's
   entire training window (all dates <= train_end) precedes its entire
   validation window (val_start..val_end), by construction, for every
   fold. There is no scenario where a later fold's validation dates leak
   backward into an earlier fold's training set.

Given both hold, a 365-day embargo (to fully "clear" lag_365) would buy zero
additional leakage protection -- it would only burn training history. With
~5 years of data, a 28-day horizon, and 5 folds, that's the difference
between every fold having 4+ years of training data (embargo=0) versus
losing over a year of it per fold for no correctness benefit. embargo_days
is kept as a parameter in case a future feature turns out not to be
strictly causal (or as an extra defensive margin someone explicitly wants),
but 0 is the correct default, not a shortcut.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_end: pd.Timestamp  # last date INCLUDED in training (inclusive)
    val_start: pd.Timestamp  # first date of the validation window (inclusive)
    val_end: pd.Timestamp  # last date of the validation window (inclusive)


def rolling_origin_splits(
    dates,
    horizon: int = 28,
    n_folds: int = 5,
    embargo_days: int = 0,
    min_train_days: int = 90,
) -> list:
    """
    Build up to `n_folds` non-overlapping, chronologically ordered
    validation windows of length `horizon`, walking backward from the most
    recent date in `dates`. Each fold's training set is an expanding
    window: every date <= train_end, where
    train_end = val_start - 1 - embargo_days.

    Stops early (returns fewer than n_folds) if a candidate fold would
    leave less than `min_train_days` of training history -- we don't
    silently pad or reuse a shorter horizon.

    Returned folds are in chronological order (folds[0] is the earliest
    origin, folds[-1] is the most recent).
    """
    unique_dates = pd.Series(pd.to_datetime(pd.Series(dates)).unique()).sort_values().reset_index(drop=True)
    first_date = unique_dates.iloc[0]
    last_date = unique_dates.iloc[-1]

    folds = []
    for k in range(n_folds):
        val_end = last_date - pd.Timedelta(days=k * horizon)
        val_start = val_end - pd.Timedelta(days=horizon - 1)
        train_end = val_start - pd.Timedelta(days=1 + embargo_days)

        if (train_end - first_date).days < min_train_days:
            break

        folds.append(Fold(fold_id=k, train_end=train_end, val_start=val_start, val_end=val_end))

    folds.reverse()
    return [
        Fold(fold_id=i, train_end=f.train_end, val_start=f.val_start, val_end=f.val_end)
        for i, f in enumerate(folds)
    ]


def split(df: pd.DataFrame, fold: Fold, date_col: str = "date"):
    train = df.loc[df[date_col] <= fold.train_end]
    val = df.loc[(df[date_col] >= fold.val_start) & (df[date_col] <= fold.val_end)]
    return train, val
