import numpy as np
import pandas as pd
import pytest

from src.features import (
    _add_days_to_next_event,
    add_calendar_features,
    add_item_age_feature,
    add_lag_features,
    add_price_features,
    add_rolling_features,
    add_zero_streak_feature,
    build_feature_table,
    sort_by_series_and_date,
)


def _make_series(
    id_, item_id, store_id, state_id, start_date, sales,
    prices=None, event_type_1=None, snap=None,
):
    n = len(sales)
    dates = pd.date_range(start_date, periods=n, freq="D")
    if prices is None:
        prices = [5.0] * n
    if event_type_1 is None:
        event_type_1 = [None] * n
    if snap is None:
        snap = {"CA": [0] * n, "TX": [0] * n, "WI": [0] * n}

    # M5 convention: wday=1 Saturday, wday=2 Sunday, ... wday=7 Friday.
    wday = ((dates.dayofweek - 5) % 7) + 1

    return pd.DataFrame({
        "id": id_,
        "item_id": item_id,
        "dept_id": "dept_1",
        "cat_id": "cat_1",
        "store_id": store_id,
        "state_id": state_id,
        "date": dates,
        "d": [f"d_{i}" for i in range(n)],
        "sales": sales,
        "sell_price": prices,
        "wm_yr_wk": 11101,
        "weekday": dates.day_name(),
        "wday": wday,
        "month": dates.month,
        "year": dates.year,
        "event_name_1": [None] * n,
        "event_type_1": event_type_1,
        "event_name_2": [None] * n,
        "event_type_2": [None] * n,
        "snap_CA": snap["CA"],
        "snap_TX": snap["TX"],
        "snap_WI": snap["WI"],
    })


# ---------------------------------------------------------------------------
# lag features
# ---------------------------------------------------------------------------

def test_add_lag_features_shifts_within_series():
    df = _make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=list(range(1, 31)))
    df = sort_by_series_and_date(df)
    df = add_lag_features(df, lags=[1, 7])

    assert df.loc[7, "lag_1"] == df.loc[6, "sales"]
    assert df.loc[7, "lag_7"] == df.loc[0, "sales"]
    assert pd.isna(df.loc[0, "lag_1"])


def test_add_lag_features_does_not_cross_series_boundary():
    s1 = _make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=[10] * 5)
    s2 = _make_series("s2", "i2", "st2", "TX", "2011-01-01", sales=[20] * 5)
    df = sort_by_series_and_date(pd.concat([s1, s2], ignore_index=True))
    df = add_lag_features(df, lags=[1])

    first_row_s2 = df[df["id"] == "s2"].iloc[0]
    assert pd.isna(first_row_s2["lag_1"])


# ---------------------------------------------------------------------------
# rolling features
# ---------------------------------------------------------------------------

def test_add_rolling_features_excludes_current_day():
    sales = [10, 20, 30, 40, 100]
    df = sort_by_series_and_date(_make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=sales))
    df = add_rolling_features(df, windows=[3])

    # window at the last row must be the 3 days BEFORE it, not including its own 100.
    assert df.loc[4, "rolling_mean_3"] == pytest.approx(np.mean(sales[1:4]))
    assert df.loc[4, "rolling_mean_3"] != pytest.approx(np.mean(sales[2:5]))


def test_add_rolling_features_std_needs_two_points():
    df = sort_by_series_and_date(_make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=[5, 5, 5]))
    df = add_rolling_features(df, windows=[7])

    assert pd.isna(df.loc[0, "rolling_std_7"])  # no prior history at all
    assert pd.isna(df.loc[1, "rolling_std_7"])  # only 1 prior point


def test_rolling_mean_7_lands_on_correct_row_for_interleaved_series():
    """Regression guard for row alignment: build 3 series with overlapping
    date ranges, shuffle the row order (so the pipeline's own sort/groupby
    has to do the work), then look up specific (id, date) pairs -- not
    positional indices -- and compare against a hand-computed mean of the
    7 days strictly before that date. A misalignment bug (e.g. a broken
    reset_index after groupby().rolling()) would silently swap values
    between series without raising, which a positional check could miss."""
    s1 = _make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    s2 = _make_series("s2", "i2", "st2", "TX", "2011-01-03", sales=[10, 0, 0, 5, 0, 0, 0, 3, 0, 9, 1, 2])
    s3 = _make_series("s3", "i3", "st3", "WI", "2011-01-02", sales=[0, 1, 0, 2, 0, 3, 0, 4, 0, 5])

    combined = pd.concat([s1, s2, s3], ignore_index=True)
    shuffled = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    df = sort_by_series_and_date(shuffled)
    df = add_rolling_features(df, windows=[7])

    def rolling_mean_7_at(series_id, date_str):
        row = df[(df["id"] == series_id) & (df["date"] == pd.Timestamp(date_str))]
        assert len(row) == 1, f"expected exactly one row for ({series_id}, {date_str})"
        return row.iloc[0]["rolling_mean_7"]

    # s1: 2011-01-08 is day index 7 -> 7 prior days are indices 0..6 -> sales 1..7
    assert rolling_mean_7_at("s1", "2011-01-08") == pytest.approx(np.mean([1, 2, 3, 4, 5, 6, 7]))
    # s1: 2011-01-10 is day index 9 -> 7 prior days are indices 2..8 -> sales 3..9
    assert rolling_mean_7_at("s1", "2011-01-10") == pytest.approx(np.mean([3, 4, 5, 6, 7, 8, 9]))

    # s2 starts 2011-01-03; 2011-01-11 is day index 8 -> 7 prior days are indices 1..7
    assert rolling_mean_7_at("s2", "2011-01-11") == pytest.approx(np.mean([0, 0, 5, 0, 0, 0, 3]))

    # s3 starts 2011-01-02; 2011-01-09 is day index 7 -> 7 prior days are indices 0..6
    assert rolling_mean_7_at("s3", "2011-01-09") == pytest.approx(np.mean([0, 1, 0, 2, 0, 3, 0]))
    # s3: 2011-01-04 is day index 2 -> only 2 prior days exist (indices 0..1) -> partial window
    assert rolling_mean_7_at("s3", "2011-01-04") == pytest.approx(np.mean([0, 1]))


# ---------------------------------------------------------------------------
# zero-sales streak
# ---------------------------------------------------------------------------

def test_add_zero_streak_feature_is_asof_yesterday():
    sales = [0, 0, 3, 0, 0, 0, 2]
    df = sort_by_series_and_date(_make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=sales))
    df = add_zero_streak_feature(df)

    assert df["zero_streak"].tolist() == [0, 1, 2, 0, 1, 2, 3]


def test_zero_streak_resets_across_series_boundary():
    s1 = _make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=[0, 0, 0])
    s2 = _make_series("s2", "i2", "st2", "TX", "2011-01-01", sales=[0, 5])
    df = sort_by_series_and_date(pd.concat([s1, s2], ignore_index=True))
    df = add_zero_streak_feature(df)

    first_row_s2 = df[df["id"] == "s2"].iloc[0]
    assert first_row_s2["zero_streak"] == 0  # must not inherit s1's trailing streak


# ---------------------------------------------------------------------------
# item age
# ---------------------------------------------------------------------------

def test_add_item_age_feature_counts_from_first_appearance():
    df = sort_by_series_and_date(_make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=[1] * 10))
    df = add_item_age_feature(df)

    assert df["item_age_days"].tolist() == list(range(10))


def test_item_age_independent_per_series():
    s1 = _make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=[1] * 3)
    s2 = _make_series("s2", "i2", "st2", "TX", "2011-01-05", sales=[1] * 3)
    df = sort_by_series_and_date(pd.concat([s1, s2], ignore_index=True))
    df = add_item_age_feature(df)

    assert df[df["id"] == "s2"]["item_age_days"].tolist() == [0, 1, 2]


# ---------------------------------------------------------------------------
# calendar features
# ---------------------------------------------------------------------------

def test_is_weekend_flags_m5_weekend_wdays():
    df = sort_by_series_and_date(_make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=[1] * 7))
    df = add_calendar_features(df)

    assert df.loc[df["wday"].isin([1, 2]), "is_weekend"].eq(1).all()
    assert df.loc[~df["wday"].isin([1, 2]), "is_weekend"].eq(0).all()


def test_event_type_one_hot():
    df = sort_by_series_and_date(_make_series(
        "s1", "i1", "st1", "CA", "2011-01-01", sales=[1, 1, 1],
        event_type_1=[None, "Sporting", "National"],
    ))
    df = add_calendar_features(df)
    onehot_cols = ["event_type_Cultural", "event_type_National", "event_type_Religious", "event_type_Sporting"]

    assert df.loc[0, onehot_cols].sum() == 0
    assert df.loc[1, "event_type_Sporting"] == 1
    assert df.loc[1, [c for c in onehot_cols if c != "event_type_Sporting"]].sum() == 0
    assert df.loc[2, "event_type_National"] == 1


def test_snap_feature_selects_state_matching_column():
    df = sort_by_series_and_date(_make_series(
        "s1", "i1", "st1", "TX", "2011-01-01", sales=[1, 1, 1],
        snap={"CA": [1, 1, 1], "TX": [0, 1, 0], "WI": [1, 1, 1]},
    ))
    df = add_calendar_features(df)

    # store is in TX -> feature must track snap_TX, not snap_CA/snap_WI
    assert df["snap"].tolist() == [0, 1, 0]


def test_days_to_next_event():
    df = sort_by_series_and_date(_make_series(
        "s1", "i1", "st1", "CA", "2011-01-01", sales=[1] * 5,
        event_type_1=[None, None, "National", None, None],
    ))
    df = _add_days_to_next_event(df)
    result = df["days_to_next_event"].tolist()

    assert result[:3] == [2, 1, 0]
    assert pd.isna(result[3]) and pd.isna(result[4])  # no more events in the test window


# ---------------------------------------------------------------------------
# price features
# ---------------------------------------------------------------------------

def test_price_pct_change_reflects_discount():
    prices = [10.0] * 10 + [5.0]
    df = sort_by_series_and_date(_make_series("s1", "i1", "st1", "CA", "2011-01-01", sales=[1] * 11, prices=prices))
    df = add_price_features(df, window=28)

    last = df.iloc[-1]
    assert last["price_pct_change_28"] < 0
    assert last["price_roll_mean_28"] == pytest.approx(np.mean(prices))


# ---------------------------------------------------------------------------
# leakage: corrupting a future value must not change any historical row's
# feature values.
# ---------------------------------------------------------------------------

def test_corrupting_future_value_does_not_change_historical_features(tmp_path):
    n = 40
    rng = np.random.default_rng(0)
    sales = rng.integers(0, 5, size=n).tolist()
    prices = [10.0 + 0.1 * i for i in range(n)]
    event_type_1 = [None] * n
    event_type_1[20] = "Sporting"

    df = _make_series(
        "s1", "i1", "st1", "CA", "2011-01-01",
        sales=sales, prices=prices, event_type_1=event_type_1,
    )

    corrupt_idx = 30
    corrupted = df.copy()
    corrupted.loc[corrupt_idx, "sales"] = 99_999
    corrupted.loc[corrupt_idx, "sell_price"] = 9_999.0

    def _build(frame, name):
        path = tmp_path / f"curated_{name}.parquet"
        frame.to_parquet(path, index=False)
        return build_feature_table(curated_path=path)

    orig_feats = _build(df, "orig")
    corrupted_feats = _build(corrupted, "corrupted")

    corrupt_date = df.loc[corrupt_idx, "date"]
    sales_derived_cols = (
        [f"lag_{lag}" for lag in [7, 14, 28, 365]]
        + [f"rolling_mean_{w}" for w in [7, 28, 90]]
        + [f"rolling_std_{w}" for w in [7, 28, 90]]
        + ["zero_streak"]
    )

    # Rows strictly before the corrupted date must be byte-identical in
    # every column -- nothing about them can depend on their own future.
    before = orig_feats["date"] < corrupt_date
    pd.testing.assert_frame_equal(
        orig_feats.loc[before].reset_index(drop=True),
        corrupted_feats.loc[before].reset_index(drop=True),
    )

    # The corrupted row's OWN sales-derived features must also be
    # unchanged: they're built from shift(1) on days strictly before it,
    # so they cannot see that same row's own (corrupted) sales value. This
    # is the assertion that actually catches a missing shift(1) bug.
    at_corrupt = orig_feats["date"] == corrupt_date
    pd.testing.assert_frame_equal(
        orig_feats.loc[at_corrupt, sales_derived_cols].reset_index(drop=True),
        corrupted_feats.loc[at_corrupt, sales_derived_cols].reset_index(drop=True),
    )

    # Sanity check the test itself isn't vacuous: some row AFTER the
    # corrupted date must actually change, since it legitimately depends
    # on the corrupted historical sales value.
    after = orig_feats["date"] > corrupt_date
    changed = ~np.isclose(
        orig_feats.loc[after, "rolling_mean_7"].fillna(-1).to_numpy(),
        corrupted_feats.loc[after, "rolling_mean_7"].fillna(-1).to_numpy(),
    )
    assert changed.any()
