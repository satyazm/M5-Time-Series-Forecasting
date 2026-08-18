import numpy as np
import pandas as pd
import pytest

from src.cv import rolling_origin_splits, split
from src.train_lightgbm import (
    CATEGORICAL_FEATURES,
    DEFAULT_PARAMS,
    FEATURE_COLUMNS,
    QUANTILES,
    READ_COLUMNS,
    STRATIFY_COLUMNS,
    build_stratified_sample,
    evaluate_fold,
    load_features,
    pinball_loss,
    predict_quantiles,
    run_cv,
    run_optuna_sweep,
    train_quantile_models,
)


def _synthetic_panel(n_series=4, n_days=150, seed=0):
    """A tiny but schema-complete stand-in for features.parquet: every
    column train_lightgbm.py expects, filled with cheap synthetic values.
    Feature *correctness* is features.py's job (tested in
    tests/test_features.py) -- this only needs to be numerically valid
    input for LightGBM."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2011-01-01", periods=n_days, freq="D")

    frames = []
    for i in range(n_series):
        sales = rng.poisson(lam=2.0, size=n_days).astype(float)
        frames.append(pd.DataFrame({
            "id": f"s{i}",
            "item_id": f"item_{i % 2}",
            "dept_id": "dept_0",
            "cat_id": "cat_0",
            "store_id": f"store_{i % 2}",
            "state_id": "CA",
            "date": dates,
            "sales": sales,
            "sell_price": 5.0 + rng.normal(0, 0.1, n_days),
            "days_to_next_event": rng.integers(0, 30, n_days).astype(float),
            "lag_7": np.roll(sales, 7),
            "lag_14": np.roll(sales, 14),
            "lag_28": np.roll(sales, 28),
            "lag_365": np.full(n_days, np.nan),
            "rolling_mean_7": rng.uniform(0, 5, n_days),
            "rolling_std_7": rng.uniform(0, 2, n_days),
            "rolling_mean_28": rng.uniform(0, 5, n_days),
            "rolling_std_28": rng.uniform(0, 2, n_days),
            "rolling_mean_90": rng.uniform(0, 5, n_days),
            "rolling_std_90": rng.uniform(0, 2, n_days),
            "zero_streak": rng.integers(0, 5, n_days).astype(float),
            "item_age_days": np.arange(n_days).astype(float),
            "dayofweek": (np.arange(n_days) % 7 + 1).astype(float),
            "is_weekend": ((np.arange(n_days) % 7) < 2).astype(float),
            "month": dates.month.astype(float),
            "event_type_Cultural": rng.integers(0, 2, n_days).astype(float),
            "event_type_National": rng.integers(0, 2, n_days).astype(float),
            "event_type_Religious": rng.integers(0, 2, n_days).astype(float),
            "event_type_Sporting": rng.integers(0, 2, n_days).astype(float),
            "snap": rng.integers(0, 2, n_days).astype(float),
            "price_roll_mean_28": 5.0 + rng.normal(0, 0.05, n_days),
            "price_pct_change_28": rng.normal(0, 0.02, n_days),
        }))

    panel = pd.concat(frames, ignore_index=True)
    for col in CATEGORICAL_FEATURES:
        panel[col] = panel[col].astype("category")
    return panel


def _synthetic_multi_cell_panel(states=("CA", "TX", "WI"), cats=("FOODS", "HOBBIES"), series_per_cell=20, n_days=10):
    """Minimal frame spanning multiple (state_id, cat_id) cells -- only
    what build_stratified_sample touches (the 5 categorical id columns,
    date), not the full feature schema."""
    dates = pd.date_range("2011-01-01", periods=n_days, freq="D")
    rows = []
    sid = 0
    for state in states:
        for cat in cats:
            for _ in range(series_per_cell):
                rows.append(pd.DataFrame({
                    "id": f"s{sid}",
                    "item_id": f"item_{sid}",
                    "dept_id": "dept_0",
                    "cat_id": cat,
                    "store_id": f"store_{state}",
                    "state_id": state,
                    "date": dates,
                    "sales": 1.0,
                }))
                sid += 1
    panel = pd.concat(rows, ignore_index=True)
    for col in CATEGORICAL_FEATURES:
        panel[col] = panel[col].astype("category")
    return panel


# ---------------------------------------------------------------------------
# build_stratified_sample
# ---------------------------------------------------------------------------

def test_build_stratified_sample_respects_series_per_cell():
    panel = _synthetic_multi_cell_panel(series_per_cell=20)

    sample = build_stratified_sample(panel, series_per_cell=5, seed=0)

    counts = (
        sample[["id"] + STRATIFY_COLUMNS].drop_duplicates("id")
        .groupby(STRATIFY_COLUMNS, observed=True)["id"].count()
    )
    assert (counts == 5).all()
    assert len(counts) == 3 * 2  # 3 states x 2 categories


def test_build_stratified_sample_preserves_full_history_of_sampled_series():
    panel = _synthetic_multi_cell_panel(series_per_cell=10, n_days=15)

    sample = build_stratified_sample(panel, series_per_cell=3, seed=0)

    for series_id, group in sample.groupby("id"):
        assert len(group) == 15  # no truncation -- only which series are kept changes


def test_build_stratified_sample_is_deterministic_given_a_seed():
    panel = _synthetic_multi_cell_panel(series_per_cell=20)

    sample_a = build_stratified_sample(panel, series_per_cell=5, seed=42)
    sample_b = build_stratified_sample(panel, series_per_cell=5, seed=42)

    assert set(sample_a["id"]) == set(sample_b["id"])


def test_build_stratified_sample_caps_at_available_series_in_small_cells():
    panel = _synthetic_multi_cell_panel(series_per_cell=3)

    sample = build_stratified_sample(panel, series_per_cell=10, seed=0)  # request more than exists

    counts = (
        sample[["id"] + STRATIFY_COLUMNS].drop_duplicates("id")
        .groupby(STRATIFY_COLUMNS, observed=True)["id"].count()
    )
    assert (counts == 3).all()


# ---------------------------------------------------------------------------
# load_features: regression guard for a real bug this task hit --
# "sell_price" was listed once in NUMERIC_FEATURES and once again in the
# extra columns appended for READ_COLUMNS, which made pd.read_parquet
# return a duplicate-named column and LightGBM reject the whole frame
# outright. No other test exercises load_features (they all build panels
# directly), so this is the only thing that would have caught it.
# ---------------------------------------------------------------------------

def test_load_features_has_no_duplicate_columns(tmp_path):
    panel = _synthetic_panel(n_series=2, n_days=30)
    # features.parquet also carries columns train_lightgbm.py doesn't use
    # (d, wm_yr_wk, weekday, ...) -- include a couple to mimic that shape.
    panel["wm_yr_wk"] = 11101
    panel["weekday"] = "Saturday"

    path = tmp_path / "features.parquet"
    panel.to_parquet(path, index=False)

    loaded = load_features(path)

    assert not loaded.columns.duplicated().any()
    assert set(READ_COLUMNS).issubset(set(loaded.columns))
    assert list(loaded.columns).count("sell_price") == 1
    # a plain 2D selection must work -- this is exactly what broke before the fix
    X = loaded[FEATURE_COLUMNS]
    assert X.shape[1] == len(FEATURE_COLUMNS)
    for col in CATEGORICAL_FEATURES:
        assert loaded[col].dtype.name == "category"


# ---------------------------------------------------------------------------
# trains without error
# ---------------------------------------------------------------------------

def test_train_quantile_models_runs_without_error():
    panel = _synthetic_panel(n_series=3, n_days=120)

    models = train_quantile_models(
        panel, DEFAULT_PARAMS, quantiles=[0.1, 0.5, 0.9], n_estimators=20, early_stopping_rounds=5
    )

    assert set(models.keys()) == {0.1, 0.5, 0.9}
    for model in models.values():
        assert hasattr(model, "predict")


def test_evaluate_fold_returns_finite_bottom_level_wrmsse_and_pinball():
    panel = _synthetic_panel(n_series=4, n_days=150)
    folds = rolling_origin_splits(panel["date"], horizon=14, n_folds=1, embargo_days=0, min_train_days=60)
    train, val = split(panel, folds[0])

    score, pinball_by_q, models = evaluate_fold(train, val, DEFAULT_PARAMS, quantiles=[0.1, 0.5, 0.9], n_estimators=20)

    assert np.isfinite(score) and score >= 0
    assert set(pinball_by_q.keys()) == {0.1, 0.5, 0.9}
    assert all(np.isfinite(v) and v >= 0 for v in pinball_by_q.values())


def test_run_cv_end_to_end_on_synthetic_panel():
    panel = _synthetic_panel(n_series=4, n_days=200)

    result = run_cv(
        panel, params=DEFAULT_PARAMS, quantiles=[0.1, 0.5, 0.9],
        n_folds=2, horizon=14, embargo_days=0, n_estimators=20,
    )

    assert len(result["fold_wrmsse"]) == 2
    assert all(np.isfinite(s) and s >= 0 for s in result["fold_wrmsse"])
    assert len(result["fold_pinball"]) == 2


def test_run_optuna_sweep_returns_best_params():
    panel = _synthetic_panel(n_series=4, n_days=200)

    study = run_optuna_sweep(panel, n_trials=2, n_estimators=15, n_folds=1, horizon=14, embargo_days=0)

    assert study.best_trial is not None
    assert "num_leaves" in study.best_params
    assert np.isfinite(study.best_value)


# ---------------------------------------------------------------------------
# quantile crossing: predictions must be monotonically non-decreasing
# ---------------------------------------------------------------------------

class _StubModel:
    """Fake model with a fixed, deliberately out-of-order prediction, used
    to prove predict_quantiles' sorting step actually fixes crossing --
    independent of whether a real LightGBM fit happens to cross on any
    particular dataset."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_predict_quantiles_enforces_monotonicity_even_when_raw_predictions_cross():
    quantiles = [0.1, 0.5, 0.9]
    # q=0.5's stub predicts BELOW q=0.1's stub, and q=0.9's stub sits in
    # between -- a real crossing, not just noise.
    models = {0.1: _StubModel(5.0), 0.5: _StubModel(1.0), 0.9: _StubModel(3.0)}
    X = pd.DataFrame({"dummy": [0, 0, 0]})

    pred_df = predict_quantiles(models, X, quantiles=quantiles)
    values = pred_df[[f"q{q}" for q in quantiles]].to_numpy()

    assert np.all(np.diff(values, axis=1) >= 0)
    # the fix actually reordered the raw values rather than clipping/no-op-ing them
    assert set(values[0]) == {1.0, 3.0, 5.0}


def test_quantile_predictions_are_monotonic_on_real_trained_models():
    panel = _synthetic_panel(n_series=4, n_days=150)

    models = train_quantile_models(panel, DEFAULT_PARAMS, quantiles=QUANTILES, n_estimators=30, early_stopping_rounds=5)
    pred_df = predict_quantiles(models, panel[FEATURE_COLUMNS], quantiles=QUANTILES)

    values = pred_df[[f"q{q}" for q in QUANTILES]].to_numpy()
    assert np.all(np.diff(values, axis=1) >= 0)


# ---------------------------------------------------------------------------
# pinball loss
# ---------------------------------------------------------------------------

def test_pinball_loss_matches_hand_computed_value():
    y_true = np.array([10.0, 10.0, 10.0])
    y_pred = np.array([8.0, 10.0, 12.0])
    q = 0.9

    # row0 (under-forecast, y>=yhat): q*(y-yhat)       = 0.9*2 = 1.8
    # row1 (exact):                                     0.0
    # row2 (over-forecast, y<yhat):  (1-q)*(yhat-y)     = 0.1*2 = 0.2
    expected = np.mean([1.8, 0.0, 0.2])

    assert pinball_loss(y_true, y_pred, q) == pytest.approx(expected)


def test_pinball_loss_is_zero_for_perfect_forecast():
    y = np.array([1.0, 2.0, 3.0])
    assert pinball_loss(y, y, 0.5) == pytest.approx(0.0)


def test_pinball_loss_penalizes_underforecast_more_at_high_quantile():
    y_true = np.array([10.0])
    under = pinball_loss(y_true, np.array([5.0]), 0.9)  # yhat < y
    over = pinball_loss(y_true, np.array([15.0]), 0.9)  # yhat > y
    assert under > over
