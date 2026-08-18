import numpy as np
import pandas as pd
import pytest

from src.train_baselines import MODEL_NAMES, evaluate_baselines, fit_predict_all_baselines


def _synthetic_train(n_days=40):
    dates = pd.date_range("2011-01-01", periods=n_days, freq="D")
    s1 = pd.DataFrame({"id": "s1", "date": dates, "sales": (np.arange(n_days) % 7).astype(float)})
    s2 = pd.DataFrame({"id": "s2", "date": dates, "sales": np.zeros(n_days)})
    s2.loc[[5, 12, 20, 33], "sales"] = [3.0, 1.0, 2.0, 4.0]  # intermittent
    return pd.concat([s1, s2], ignore_index=True)


def test_fit_predict_all_baselines_returns_expected_shape_and_models():
    train = _synthetic_train()
    horizon = 7

    long = fit_predict_all_baselines(train, horizon)

    assert set(long["model"]) == set(MODEL_NAMES)
    assert set(long["id"]) == {"s1", "s2"}
    assert len(long) == 2 * horizon * len(MODEL_NAMES)
    assert long["forecast"].notna().all()
    assert (long["forecast"] >= 0).all()


def test_naive_forecast_repeats_last_actual_value():
    train = _synthetic_train()
    horizon = 7

    long = fit_predict_all_baselines(train, horizon)

    last_s1 = train.loc[train["id"] == "s1", "sales"].iloc[-1]
    naive_s1 = long[(long["model"] == "Naive") & (long["id"] == "s1")]["forecast"].to_numpy()
    assert np.allclose(naive_s1, last_s1)


def test_seasonal_naive_tiles_last_observed_week():
    train = _synthetic_train()
    horizon = 7

    long = fit_predict_all_baselines(train, horizon)

    last_week_s1 = train.loc[train["id"] == "s1", "sales"].iloc[-7:].to_numpy()
    snaive_s1 = (
        long[(long["model"] == "SeasonalNaive") & (long["id"] == "s1")]
        .sort_values("date")["forecast"]
        .to_numpy()
    )
    assert snaive_s1 == pytest.approx(last_week_s1)


def test_evaluate_baselines_end_to_end_on_synthetic_parquet(tmp_path):
    rng = np.random.default_rng(0)
    n_days = 200
    dates = pd.date_range("2011-01-01", periods=n_days, freq="D")

    frames = []
    for i, series_id in enumerate(["s1", "s2", "s3"]):
        sales = rng.integers(0, 5, size=n_days).astype(float)
        price = 5.0 + i
        frames.append(pd.DataFrame({"id": series_id, "date": dates, "sales": sales, "sell_price": price}))
    features = pd.concat(frames, ignore_index=True)

    path = tmp_path / "features.parquet"
    features.to_parquet(path, index=False)

    results = evaluate_baselines(features_path=path, n_folds=2, horizon=28, embargo_days=0)

    assert set(results["model"]) == set(MODEL_NAMES)
    assert results["fold"].nunique() == 2
    assert len(results) == 2 * len(MODEL_NAMES)
    assert results["bottom_level_wrmsse"].notna().all()
    assert (results["bottom_level_wrmsse"] >= 0).all()
