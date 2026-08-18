"""
Baseline forecasters, evaluated with bottom-level WRMSSE (src/metrics.py)
over rolling-origin CV (src/cv.py) on data/processed/features.parquet.
"Bottom-level" because metrics.wrmsse() scores at the item-store level
only, not the full 12-level M5 hierarchy average (see src/metrics.py's
docstring) -- named explicitly everywhere here (and in train_lightgbm.py)
so results are never silently compared against a differently-scoped
number.

Models come from `statsforecast` (Nixtla) rather than hand-rolled math, per
claude.md's "prefer library implementations over hand-rolled math" rule:
- Naive: last observed actual value, repeated flat across the horizon.
- SeasonalNaive(season_length=7): last observed 7-day pattern, tiled across
  the horizon.
- CrostonClassic: classic Croston's method (Croston, 1972) for intermittent
  demand -- exponentially smooths demand size and inter-demand interval,
  updated only on periods with nonzero demand.
- TSB(alpha_d, alpha_p): Teunter-Syntetos-Babai (2011) -- exponentially
  smooths the *probability* of demand every period (not just on nonzero
  periods, which is what fixes Croston's known bias for
  intermittent/obsolescing series) and the demand size on nonzero periods.

cv.py (fold logic) and metrics.py (M5 WRMSSE) stay custom: rolling-origin
CV with this project's specific embargo reasoning, and WRMSSE with M5's
per-fold recomputed weights, aren't something a generic forecasting library
provides off the shelf in the form this project needs.

Embargo: 0 days. See src/cv.py's module docstring for the full reasoning --
short version: features are causal by construction (tested in
tests/test_features.py) and rolling-origin folds are already strictly
chronological, so an embargo buys no additional leakage protection here. A
365-day embargo (to fully clear lag_365) would only burn training history
for zero correctness benefit, which is why we don't use one.
"""

from pathlib import Path

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import CrostonClassic, Naive, SeasonalNaive, TSB

from src.cv import rolling_origin_splits, split
from src.metrics import wrmsse

FEATURES_PATH = Path("data/processed/features.parquet")
HORIZON = 28
N_FOLDS = 5
EMBARGO_DAYS = 0
SEASON_LENGTH = 7
TSB_ALPHA_D = 0.1  # demand-size smoothing
TSB_ALPHA_P = 0.1  # demand-probability smoothing

MODEL_NAMES = ["Naive", "SeasonalNaive", "CrostonClassic", "TSB"]


def _build_models():
    return [
        Naive(),
        SeasonalNaive(season_length=SEASON_LENGTH),
        CrostonClassic(),
        TSB(alpha_d=TSB_ALPHA_D, alpha_p=TSB_ALPHA_P),
    ]


def fit_predict_all_baselines(train: pd.DataFrame, horizon: int, n_jobs: int = -1) -> pd.DataFrame:
    """Fits all four baselines on `train` in one pass and returns a long
    frame: id, date, model, forecast."""
    sf_input = train[["id", "date", "sales"]].rename(columns={"id": "unique_id", "date": "ds", "sales": "y"})
    sf_input["unique_id"] = sf_input["unique_id"].astype(str)

    sf = StatsForecast(models=_build_models(), freq="D", n_jobs=n_jobs)
    sf.fit(sf_input)
    wide = sf.predict(h=horizon)

    wide = wide.rename(columns={"unique_id": "id", "ds": "date"})
    return wide.melt(id_vars=["id", "date"], value_vars=MODEL_NAMES, var_name="model", value_name="forecast")


def evaluate_baselines(
    features_path: Path = FEATURES_PATH,
    n_folds: int = N_FOLDS,
    horizon: int = HORIZON,
    embargo_days: int = EMBARGO_DAYS,
) -> pd.DataFrame:
    df = pd.read_parquet(features_path, columns=["id", "date", "sales", "sell_price"])
    df["id"] = df["id"].astype(str)

    folds = rolling_origin_splits(df["date"], horizon=horizon, n_folds=n_folds, embargo_days=embargo_days)
    print(f"running {len(folds)} rolling-origin folds (embargo_days={embargo_days})")

    results = []
    for fold in folds:
        train, val = split(df, fold)
        actual = val[["id", "date", "sales"]]

        print(
            f"\nfold {fold.fold_id}: train<= {fold.train_end.date()} "
            f"({len(train):,} rows) | val {fold.val_start.date()}..{fold.val_end.date()} "
            f"({len(val):,} rows)"
        )
        forecasts_long = fit_predict_all_baselines(train, horizon)

        for name in MODEL_NAMES:
            model_forecasts = forecasts_long.loc[forecasts_long["model"] == name, ["id", "date", "forecast"]]
            eval_df = actual.merge(model_forecasts, on=["id", "date"], how="inner")
            score, _ = wrmsse(eval_df, train)
            results.append({
                "fold": fold.fold_id,
                "train_end": fold.train_end.date(),
                "val_start": fold.val_start.date(),
                "val_end": fold.val_end.date(),
                "model": name,
                "bottom_level_wrmsse": score,
            })
            print(f"  {name:16s} bottom-level WRMSSE={score:.4f}")

    return pd.DataFrame(results)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    summary = results.groupby("model")["bottom_level_wrmsse"].agg(["mean", "std"])
    summary.columns = ["bottom_level_wrmsse_mean", "bottom_level_wrmsse_std"]
    return summary.sort_values("bottom_level_wrmsse_mean")


def main() -> None:
    pd.set_option("display.width", 120)

    results = evaluate_baselines()

    print("\n" + "=" * 60)
    print("Per-fold bottom-level WRMSSE")
    print("=" * 60)
    pivot = results.pivot(index="fold", columns="model", values="bottom_level_wrmsse")[MODEL_NAMES]
    print(pivot.round(4))

    print("\n" + "=" * 60)
    print("Summary across folds (mean +/- std bottom-level WRMSSE)")
    print("=" * 60)
    print(summarize(results).round(4))


if __name__ == "__main__":
    main()
