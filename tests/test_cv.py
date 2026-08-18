import pandas as pd
import pytest

from src.cv import rolling_origin_splits, split


def test_folds_are_chronological_and_nonoverlapping():
    dates = pd.date_range("2011-01-01", periods=300, freq="D")
    folds = rolling_origin_splits(dates, horizon=28, n_folds=3, embargo_days=0, min_train_days=10)

    assert len(folds) == 3
    # chronological: fold i's val window ends before fold i+1's val window starts
    for i in range(len(folds) - 1):
        assert folds[i].val_end < folds[i + 1].val_start
        assert folds[i].fold_id == i

    # most recent fold ends on the last available date
    assert folds[-1].val_end == dates.max()

    # each validation window is exactly `horizon` days, train precedes it
    for f in folds:
        assert (f.val_end - f.val_start).days == 27
        assert f.train_end < f.val_start


def test_stops_early_when_min_train_days_not_satisfiable():
    dates = pd.date_range("2011-01-01", periods=100, freq="D")
    # asking for 5 folds of 28 days each would need ~140+ days of history
    # before the first one even starts -- shouldn't be possible here.
    folds = rolling_origin_splits(dates, horizon=28, n_folds=5, embargo_days=0, min_train_days=30)

    assert 0 < len(folds) < 5
    for f in folds:
        assert (f.train_end - dates.min()).days >= 30


def test_embargo_shifts_train_end_back_without_moving_validation():
    dates = pd.date_range("2011-01-01", periods=300, freq="D")
    no_embargo = rolling_origin_splits(dates, horizon=28, n_folds=1, embargo_days=0, min_train_days=10)
    with_embargo = rolling_origin_splits(dates, horizon=28, n_folds=1, embargo_days=10, min_train_days=10)

    assert no_embargo[0].val_start == with_embargo[0].val_start
    assert no_embargo[0].val_end == with_embargo[0].val_end
    assert (no_embargo[0].train_end - with_embargo[0].train_end).days == 10


def test_split_respects_inclusive_boundaries():
    dates = pd.date_range("2011-01-01", periods=300, freq="D")
    df = pd.DataFrame({"date": dates, "value": range(len(dates))})
    folds = rolling_origin_splits(dates, horizon=28, n_folds=1, embargo_days=0, min_train_days=10)
    fold = folds[0]

    train, val = split(df, fold)

    assert train["date"].max() == fold.train_end
    assert val["date"].min() == fold.val_start
    assert val["date"].max() == fold.val_end
    assert len(val) == 28
    assert train["date"].max() < val["date"].min()
    # no row counted in both
    assert set(train.index).isdisjoint(set(val.index))
