import pandas as pd
import pytest

from src.metrics import compute_naive_in_sample_scale, compute_series_weights, wrmsse


def _train_frame():
    dates = pd.date_range("2011-01-01", periods=6, freq="D")
    a = pd.DataFrame({"id": "A", "date": dates, "sales": [0, 2, 0, 2, 0, 2], "sell_price": 2.0})
    b = pd.DataFrame({"id": "B", "date": dates, "sales": [1, 3, 1, 3, 1, 3], "sell_price": 1.0})
    return pd.concat([a, b], ignore_index=True)


def test_compute_series_weights_are_dollar_sales_share():
    weights = compute_series_weights(_train_frame(), weight_window=28)

    # A: sum(sales)=6 * price 2.0 = 12; B: sum(sales)=12 * price 1.0 = 12 -> even split
    assert weights["A"] == pytest.approx(0.5)
    assert weights["B"] == pytest.approx(0.5)
    assert weights.sum() == pytest.approx(1.0)


def test_compute_series_weights_uses_only_last_window_days():
    dates = pd.date_range("2011-01-01", periods=10, freq="D")
    # A sells only in the first 7 days, nothing in the last 3; B is the reverse.
    a = pd.DataFrame({"id": "A", "date": dates, "sales": [10] * 7 + [0] * 3, "sell_price": 1.0})
    b = pd.DataFrame({"id": "B", "date": dates, "sales": [0] * 7 + [5] * 3, "sell_price": 1.0})
    weights = compute_series_weights(pd.concat([a, b], ignore_index=True), weight_window=3)

    assert weights["A"] == pytest.approx(0.0)
    assert weights["B"] == pytest.approx(1.0)


def test_compute_naive_in_sample_scale_matches_hand_calc():
    scale = compute_naive_in_sample_scale(_train_frame())

    # A: diffs [2,-2,2,-2,2] -> squared sum 20 / (6-1) = 4.0; B is the same shape shifted by +1.
    assert scale["A"] == pytest.approx(4.0)
    assert scale["B"] == pytest.approx(4.0)


def test_compute_naive_in_sample_scale_undefined_for_short_series():
    dates = pd.date_range("2011-01-01", periods=1, freq="D")
    train = pd.DataFrame({"id": "A", "date": dates, "sales": [5], "sell_price": 1.0})

    scale = compute_naive_in_sample_scale(train)

    assert pd.isna(scale["A"])


def test_wrmsse_matches_hand_computed_value():
    train = _train_frame()
    val_dates = pd.date_range("2011-01-07", periods=2, freq="D")
    eval_df = pd.DataFrame({
        "id": ["A", "A", "B", "B"],
        "date": [val_dates[0], val_dates[1], val_dates[0], val_dates[1]],
        "sales": [4, 4, 2, 2],
        "forecast": [2, 2, 2, 2],
    })

    # A: MSE=(4-2)^2=4, scale=4.0 -> RMSSE_A=sqrt(4/4)=1.0
    # B: MSE=(2-2)^2=0, scale=4.0 -> RMSSE_B=0.0
    # weights are 0.5/0.5 -> WRMSSE = 0.5*1.0 + 0.5*0.0 = 0.5
    score, per_series = wrmsse(eval_df, train)

    assert per_series["A"] == pytest.approx(1.0)
    assert per_series["B"] == pytest.approx(0.0)
    assert score == pytest.approx(0.5)


def test_wrmsse_excludes_series_with_undefined_scale_and_renormalizes():
    dates = pd.date_range("2011-01-01", periods=6, freq="D")
    a = pd.DataFrame({"id": "A", "date": dates, "sales": [0, 2, 0, 2, 0, 2], "sell_price": 2.0})
    c = pd.DataFrame({"id": "C", "date": dates[:1], "sales": [5], "sell_price": 1.0})  # 1 obs -> undefined scale
    train = pd.concat([a, c], ignore_index=True)

    val_dates = pd.date_range("2011-01-07", periods=2, freq="D")
    eval_df = pd.DataFrame({
        "id": ["A", "A", "C", "C"],
        "date": [val_dates[0], val_dates[1], val_dates[0], val_dates[1]],
        "sales": [4, 4, 9, 9],
        "forecast": [2, 2, 1, 1],
    })

    score, per_series = wrmsse(eval_df, train)

    assert "C" not in per_series.index
    # only A remains -> its weight renormalizes to 1.0, and its RMSSE is
    # unchanged from the previous test (1.0), so score == 1.0
    assert score == pytest.approx(1.0)


def test_wrmsse_raises_when_no_series_scoreable():
    dates = pd.date_range("2011-01-01", periods=1, freq="D")
    train = pd.DataFrame({"id": "A", "date": dates, "sales": [5], "sell_price": 1.0})
    eval_df = pd.DataFrame({"id": ["A"], "date": [dates[0] + pd.Timedelta(days=1)], "sales": [1], "forecast": [1]})

    with pytest.raises(ValueError):
        wrmsse(eval_df, train)
