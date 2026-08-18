"""
Global LightGBM quantile-regression model, trained once across all 30,490
M5 series (not one model per series), on data/processed/features.parquet.

Evaluated with the same rolling-origin CV (src/cv.py) as train_baselines.py,
and scored with **bottom-level WRMSSE** (src/metrics.py) -- "bottom-level"
because metrics.wrmsse() scores at the item-store level only, not the full
12-level M5 hierarchy average (see src/metrics.py's docstring). Every
log/print in this module says "bottom-level WRMSSE" explicitly, and so does
train_baselines.py now, so results are never silently compared against a
differently-scoped number.

Quantile approach: objective='quantile' is trained SEPARATELY per M5-
Uncertainty quantile (LightGBM has no native multi-quantile output), then
predictions are sorted per row at inference time to enforce monotonicity.
Independently-trained per-quantile models can otherwise produce *crossing*
quantiles (e.g. the q0.75 prediction landing below the q0.5 prediction for
the same row) -- a well-documented failure mode of this approach, not a
hypothetical one (see tests/test_train_lightgbm.py's crossing test).
Sorting each row's 9 predictions ascending (the standard "rearrangement"
fix, Chernozhukov et al. 2010) guarantees monotonicity without materially
changing the marginal quantile loss.

Optuna sweep scope: hyperparameters are tuned against the MEDIAN (q=0.5)
model's mean bottom-level WRMSSE across folds, not against all 9 quantiles.
Training all 9 quantile models for every (trial x fold) combination would
mean 20-30 trials x 5 folds x 9 quantiles = 900-1350 LightGBM fits on a
~45M-row training set -- unnecessary, since num_leaves/max_depth/
learning_rate/etc. are structural properties of the tree ensemble that
transfer well across quantiles of the same objective family. Once the
sweep picks a config, the full 9-quantile suite is trained once with it
for the final reported model. This is standard practice for per-quantile
LightGBM ensembles, not a shortcut specific to this project.

Optuna sweep INPUT is a stratified subsample (build_stratified_sample), not
the full 46.9M-row dataset -- see that function's docstring for why
stratified beats a single-store or fully-random subsample here. The two
smaller real-data runs used earlier to verify this module (a full-dataset
single-quantile/single-fold fit, and a CA_1-only dry run of the whole
sweep+final pipeline) are kept only as documented verification artifacts;
neither is the actual tuning input. Once the sweep (on the stratified
sample) picks hyperparameters, the final 9-quantile suite is trained on the
FULL dataset -- tuning needs to be fast, but the reported model and its
bottom-level WRMSSE need to reflect the real, full population.
"""

from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd

from src.cv import rolling_origin_splits, split
from src.metrics import wrmsse

FEATURES_PATH = Path("data/processed/features.parquet")
MLRUNS_PATH = Path("mlruns")
EXPERIMENT_NAME = "lightgbm_quantile"

HORIZON = 28
N_FOLDS = 5
EMBARGO_DAYS = 0

QUANTILES = [0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995]
MEDIAN_QUANTILE = 0.5

EARLY_STOP_HOLDOUT_DAYS = 28
EARLY_STOPPING_ROUNDS = 50
DEFAULT_N_ESTIMATORS = 500

CATEGORICAL_FEATURES = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
NUMERIC_FEATURES = [
    "sell_price", "days_to_next_event",
    "lag_7", "lag_14", "lag_28", "lag_365",
    "rolling_mean_7", "rolling_std_7",
    "rolling_mean_28", "rolling_std_28",
    "rolling_mean_90", "rolling_std_90",
    "zero_streak", "item_age_days",
    "dayofweek", "is_weekend", "month",
    "event_type_Cultural", "event_type_National", "event_type_Religious", "event_type_Sporting",
    "snap",
    "price_roll_mean_28", "price_pct_change_28",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
# NOTE: "sell_price" is deliberately not repeated here -- it's already in
# FEATURE_COLUMNS via NUMERIC_FEATURES. Listing it twice made
# pd.read_parquet return a duplicate-named column, which LightGBM then
# rejected outright ("Feature (sell_price) appears more than one time").
READ_COLUMNS = FEATURE_COLUMNS + ["id", "date", "sales"]

DEFAULT_PARAMS = dict(
    num_leaves=63,
    max_depth=-1,
    learning_rate=0.05,
    min_child_samples=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
)

STRATIFY_COLUMNS = ["state_id", "cat_id"]
STRATIFY_SERIES_PER_CELL = 175
STRATIFY_SEED = 0


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    diff = y_true - y_pred
    loss = np.maximum(quantile * diff, (quantile - 1) * diff)
    return float(np.mean(loss))


def load_features(features_path: Path = FEATURES_PATH) -> pd.DataFrame:
    df = pd.read_parquet(features_path, columns=READ_COLUMNS)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("category")
    return df


def build_stratified_sample(
    df: pd.DataFrame,
    series_per_cell: int = STRATIFY_SERIES_PER_CELL,
    seed: int = STRATIFY_SEED,
) -> pd.DataFrame:
    """
    Sample *series* (not rows) for the Optuna sweep: draw up to
    `series_per_cell` series from every (state_id, cat_id) cell -- 3 states
    x 3 categories = 9 cells in M5 -- keeping each sampled series' FULL
    date history intact. Only the number of series shrinks; the CV fold
    structure, feature values, and per-series history length are
    untouched.

    Why stratified beats the two obvious alternatives:

    - A single store (e.g. the CA_1 dry run used to verify this module's
      mechanics) is one state's demand pattern and one store's local
      assortment/promo quirks. It can't inform hyperparameters about
      TX/WI-specific dynamics -- different SNAP calendars, different
      baseline volumes (notebooks/01_eda.ipynb section 3) -- because those
      states are simply absent from the sample.
    - A fully-random sample of series is dominated by whichever segment
      has the most series by chance. In this dataset (verified against
      features.parquet) FOODS has 2.5-3.4x as many series per state as
      HOBBIES, and is also the LEAST intermittent category (EDA section
      1). A random draw mostly tunes num_leaves/min_child_samples/etc.
      for FOODS's relatively dense demand and only incidentally covers
      HOBBIES/HOUSEHOLD's sparser, harder-to-fit profiles -- exactly the
      series most sensitive to those hyperparameters.
    - Stratifying by (state_id, cat_id) forces every state and every
      category to contribute equally to the tuning signal, so the chosen
      hyperparameters generalize to the full 30,490-series population
      instead of overfitting to whatever a random draw happened to favor.

    At series_per_cell=175, the sample is ~175*9=1,575 series (~5% of all
    30,490) -- every cell in the real dataset has at least ~1,700 series
    available, so this never has to fall back to "take everything in a
    small cell." Small enough for a 20-30 trial sweep to finish in minutes
    rather than hours; still spans the full state x category design.
    """
    series_keys = df[["id"] + STRATIFY_COLUMNS].drop_duplicates("id")
    sampled_ids = (
        series_keys.groupby(STRATIFY_COLUMNS, observed=True)["id"]
        .apply(lambda ids: ids.sample(n=min(series_per_cell, len(ids)), random_state=seed))
    )

    sample_df = df[df["id"].isin(set(sampled_ids))].copy()
    for col in CATEGORICAL_FEATURES:
        sample_df[col] = sample_df[col].cat.remove_unused_categories()
    return sample_df


def _internal_train_holdout_split(train: pd.DataFrame, holdout_days: int = EARLY_STOP_HOLDOUT_DAYS):
    """Temporal holdout carved out of the fold's OWN training window, used
    only for LightGBM early stopping -- never the fold's actual CV
    validation set. compute_series_weights/compute_naive_in_sample_scale in
    metrics.py still use the fold's FULL training window, matching the
    official M5 definition; this split only affects which rows are used to
    grow trees."""
    cutoff = train["date"].max() - pd.Timedelta(days=holdout_days - 1)
    fit_rows = train.loc[train["date"] < cutoff]
    holdout_rows = train.loc[train["date"] >= cutoff]
    if len(fit_rows) == 0 or len(holdout_rows) == 0:
        return train, train  # too little history to carve a holdout; fit and "early-stop" on the same data
    return fit_rows, holdout_rows


def train_quantile_models(
    train: pd.DataFrame,
    params: dict,
    quantiles=QUANTILES,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> dict:
    fit_rows, holdout_rows = _internal_train_holdout_split(train)
    X_fit, y_fit = fit_rows[FEATURE_COLUMNS], fit_rows["sales"]
    X_holdout, y_holdout = holdout_rows[FEATURE_COLUMNS], holdout_rows["sales"]

    models = {}
    for q in quantiles:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=n_estimators,
            verbosity=-1,
            **params,
        )
        model.fit(
            X_fit, y_fit,
            eval_set=[(X_holdout, y_holdout)],
            eval_metric="quantile",
            categorical_feature=CATEGORICAL_FEATURES,
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        models[q] = model
    return models


def predict_quantiles(models: dict, X: pd.DataFrame, quantiles=QUANTILES) -> pd.DataFrame:
    """Predicts every quantile then sorts each row ascending to enforce
    monotonicity -- see module docstring."""
    raw = np.column_stack([models[q].predict(X) for q in quantiles])
    raw = np.clip(raw, 0, None)  # sales can't be negative
    sorted_preds = np.sort(raw, axis=1)
    return pd.DataFrame(sorted_preds, columns=[f"q{q}" for q in quantiles], index=X.index)


def evaluate_fold(
    train: pd.DataFrame,
    val: pd.DataFrame,
    params: dict,
    quantiles=QUANTILES,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
):
    models = train_quantile_models(train, params, quantiles, n_estimators=n_estimators)
    pred_df = predict_quantiles(models, val[FEATURE_COLUMNS], quantiles)

    pinball_by_quantile = {
        q: pinball_loss(val["sales"].to_numpy(), pred_df[f"q{q}"].to_numpy(), q)
        for q in quantiles
    }

    eval_df = val[["id", "date", "sales"]].copy()
    eval_df["forecast"] = pred_df[f"q{MEDIAN_QUANTILE}"].to_numpy()
    bottom_level_wrmsse, _ = wrmsse(eval_df, train)

    return bottom_level_wrmsse, pinball_by_quantile, models


def run_cv(
    df: pd.DataFrame,
    params: dict = None,
    quantiles=QUANTILES,
    n_folds: int = N_FOLDS,
    horizon: int = HORIZON,
    embargo_days: int = EMBARGO_DAYS,
    trial: "optuna.Trial" = None,
    median_only: bool = False,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
) -> dict:
    """
    Runs the full rolling-origin CV over an already-loaded feature
    DataFrame (see load_features -- kept separate so the Optuna sweep and
    the final run don't each re-read/re-decode the parquet file).

    If `median_only` is True, only the q=0.5 model is trained/evaluated
    per fold (used by the Optuna objective -- see module docstring). If
    `trial` is given, each fold's bottom-level WRMSSE is reported to
    Optuna for pruning.
    """
    params = params or DEFAULT_PARAMS
    quantiles_to_run = [MEDIAN_QUANTILE] if median_only else quantiles

    folds = rolling_origin_splits(df["date"], horizon=horizon, n_folds=n_folds, embargo_days=embargo_days)

    fold_wrmsse = []
    fold_pinball = []
    last_models = None
    for fold in folds:
        train, val = split(df, fold)
        score, pinball_by_q, models = evaluate_fold(train, val, params, quantiles_to_run, n_estimators=n_estimators)
        fold_wrmsse.append(score)
        fold_pinball.append(pinball_by_q)
        last_models = models

        print(f"  fold {fold.fold_id}: bottom-level WRMSSE={score:.4f}")

        if trial is not None:
            trial.report(score, step=fold.fold_id)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return {"fold_wrmsse": fold_wrmsse, "fold_pinball": fold_pinball, "models": last_models, "folds": folds}


def make_optuna_objective(df: pd.DataFrame, n_estimators: int = DEFAULT_N_ESTIMATORS, **run_cv_kwargs):
    def objective(trial: "optuna.Trial") -> float:
        params = dict(
            num_leaves=trial.suggest_int("num_leaves", 15, 255),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 500),
            feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
            bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
            bagging_freq=1,
        )
        print(f"\ntrial {trial.number}: {params}")
        result = run_cv(df, params=params, median_only=True, trial=trial, n_estimators=n_estimators, **run_cv_kwargs)
        return float(np.mean(result["fold_wrmsse"]))

    return objective


def run_optuna_sweep(df: pd.DataFrame, n_trials: int = 25, n_estimators: int = DEFAULT_N_ESTIMATORS, **run_cv_kwargs) -> optuna.Study:
    study = optuna.create_study(direction="minimize", pruner=optuna.pruners.MedianPruner())
    study.optimize(make_optuna_objective(df, n_estimators=n_estimators, **run_cv_kwargs), n_trials=n_trials)
    return study


def _log_feature_importance(models: dict, quantile: float = MEDIAN_QUANTILE) -> None:
    model = models[quantile]
    importance = dict(zip(FEATURE_COLUMNS, [int(v) for v in model.feature_importances_]))
    mlflow.log_dict(importance, "feature_importance.json")


def main(n_trials: int = 25) -> None:
    mlflow.set_tracking_uri(f"file:{MLRUNS_PATH.resolve()}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("loading data/processed/features.parquet ...")
    df = load_features()

    sample_df = build_stratified_sample(df)
    print(
        f"\nstratified sweep sample: {sample_df['id'].nunique():,} series "
        f"({STRATIFY_SERIES_PER_CELL}/cell x {len(STRATIFY_COLUMNS)}-way cells), {len(sample_df):,} rows "
        f"-- see build_stratified_sample's docstring for why (not a single store, not fully random)"
    )

    print(f"\nOptuna sweep: {n_trials} trials on the stratified sample (median-quantile bottom-level WRMSSE, pruned on intermediate fold scores)")
    study = run_optuna_sweep(sample_df, n_trials=n_trials)
    best_params = {**DEFAULT_PARAMS, **study.best_params}
    print(f"\nbest params: {best_params}")
    print(f"best mean bottom-level WRMSSE (median-only sweep, stratified sample): {study.best_value:.4f}")

    print("\nTraining final 9-quantile suite on the FULL dataset with best params...")
    with mlflow.start_run(run_name="lightgbm_quantile_final"):
        mlflow.log_params(best_params)
        mlflow.log_param("n_estimators", DEFAULT_N_ESTIMATORS)
        mlflow.log_param("early_stopping_rounds", EARLY_STOPPING_ROUNDS)
        mlflow.log_param("quantiles", str(QUANTILES))
        mlflow.log_param("n_folds", N_FOLDS)
        mlflow.log_param("horizon", HORIZON)
        mlflow.log_param("embargo_days", EMBARGO_DAYS)
        mlflow.log_param("optuna_trials", n_trials)
        mlflow.log_param("optuna_sweep_input", "stratified_sample")
        mlflow.log_param("optuna_sweep_n_series", int(sample_df["id"].nunique()))
        mlflow.log_param("optuna_best_median_wrmsse", study.best_value)

        result = run_cv(df, params=best_params, quantiles=QUANTILES, median_only=False)

        for fold_id, (score, pinball_by_q) in enumerate(zip(result["fold_wrmsse"], result["fold_pinball"])):
            mlflow.log_metric("bottom_level_wrmsse", score, step=fold_id)
            for q, loss in pinball_by_q.items():
                mlflow.log_metric(f"pinball_q{q}", loss, step=fold_id)

        mean_wrmsse = float(np.mean(result["fold_wrmsse"]))
        std_wrmsse = float(np.std(result["fold_wrmsse"]))
        mlflow.log_metric("bottom_level_wrmsse_mean", mean_wrmsse)
        mlflow.log_metric("bottom_level_wrmsse_std", std_wrmsse)

        mean_pinball_by_q = {q: float(np.mean([fold[q] for fold in result["fold_pinball"]])) for q in QUANTILES}
        for q, loss in mean_pinball_by_q.items():
            mlflow.log_metric(f"pinball_q{q}_mean", loss)

        _log_feature_importance(result["models"])

        print(f"\nbottom-level WRMSSE: {mean_wrmsse:.4f} +/- {std_wrmsse:.4f}")
        print("pinball loss by quantile (mean across folds):")
        for q, loss in mean_pinball_by_q.items():
            print(f"  q{q}: {loss:.4f}")


if __name__ == "__main__":
    main(n_trials=25)
