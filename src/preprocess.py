"""
Merge the raw M5 CSVs (calendar, sell_prices, sales_train_*) into a single
curated long-format Parquet table: one row per (series id, date).

Assumption: we build off `sales_train_evaluation.csv` (d_1..d_1941) rather
than `sales_train_validation.csv` (d_1..d_1913) because it is a strict
superset -- it gives more training history plus a genuine held-out final
28 days for later evaluation, and rolling-origin CV (src/cv.py) carves up
folds from within it anyway. Pass a different `sales_file` to override.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

SERIES_ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]

REQUIRED_COLUMNS = {
    "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
    "date", "d", "sales", "sell_price", "wm_yr_wk",
    "snap_CA", "snap_TX", "snap_WI",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
}


def load_calendar(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        parse_dates=["date"],
        dtype={
            "wm_yr_wk": "int32",
            "weekday": "category",
            "wday": "int8",
            "month": "int8",
            "year": "int16",
            "d": "object",
            "event_name_1": "category",
            "event_type_1": "category",
            "event_name_2": "category",
            "event_type_2": "category",
            "snap_CA": "int8",
            "snap_TX": "int8",
            "snap_WI": "int8",
        },
    )


def load_sell_prices(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype={
            "store_id": "category",
            "item_id": "category",
            "wm_yr_wk": "int32",
            "sell_price": "float32",
        },
    )


def load_sales(path: Path) -> tuple[pd.DataFrame, list[str]]:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    day_cols = [c for c in header if c.startswith("d_")]
    dtype = {c: "category" for c in ["id"] + SERIES_ID_COLS}
    # int32 headroom: M5 daily unit sales are small (<10k) but int16 risks
    # silent overflow on a future/different dataset, so we play it safe.
    dtype.update({c: "int32" for c in day_cols})
    sales = pd.read_csv(path, dtype=dtype)
    return sales, day_cols


def melt_sales(sales: pd.DataFrame, day_cols: list[str]) -> pd.DataFrame:
    long = sales.melt(
        id_vars=["id"] + SERIES_ID_COLS,
        value_vars=day_cols,
        var_name="d",
        value_name="sales",
    )
    long["d"] = long["d"].astype("category")
    return long


def trim_pre_launch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Left-censoring fix. `sell_prices` only has a (store_id, item_id,
    wm_yr_wk) row once that item is actually stocked at that store, so
    weeks before an item's first sell_price show up in `sales` as zeros
    that mean "not yet in assortment", not "zero demand". Treating them
    as real intermittent demand biases baselines (Croston/TSB) and lag
    features. We drop every row before each series' first observed
    sell_price (its release week).
    """
    release_wk = (
        df.dropna(subset=["sell_price"])
        .groupby(["store_id", "item_id"], observed=True)["wm_yr_wk"]
        .min()
        .rename("release_wk")
    )
    df = df.merge(release_wk, on=["store_id", "item_id"], how="left")
    before = len(df)
    df = df[df["wm_yr_wk"] >= df["release_wk"]].drop(columns="release_wk")
    after = len(df)
    dropped = before - after
    pct = dropped / before if before else 0.0
    print(f"trim_pre_launch: dropped {dropped:,} pre-launch rows ({pct:.1%})")
    return df.reset_index(drop=True)


def validate_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    assert not missing, f"curated table missing columns: {missing}"

    assert df["sales"].notna().all(), "sales has nulls"
    assert (df["sales"] >= 0).all(), "sales has negative values"
    assert df["sell_price"].notna().all(), (
        "sell_price has nulls -- trim_pre_launch should have removed "
        "every pre-release row"
    )
    assert (df["sell_price"] > 0).all(), "sell_price has non-positive values"
    assert df["date"].notna().all(), "date has nulls"
    assert pd.api.types.is_datetime64_any_dtype(df["date"]), "date column is not datetime"

    dup_key = int(df.duplicated(subset=["id", "date"]).sum())
    assert dup_key == 0, f"{dup_key} duplicate (id, date) rows"

    n_series = df["id"].nunique()
    print(
        f"validate_schema OK: {len(df):,} rows, {n_series:,} series, "
        f"{df['date'].min().date()} to {df['date'].max().date()}"
    )


def build_curated_table(
    raw_dir: Path = RAW_DIR,
    sales_file: str = "sales_train_evaluation.csv",
) -> pd.DataFrame:
    calendar = load_calendar(raw_dir / "calendar.csv")
    prices = load_sell_prices(raw_dir / "sell_prices.csv")
    sales, day_cols = load_sales(raw_dir / sales_file)

    long = melt_sales(sales, day_cols)
    del sales

    long = long.merge(calendar, on="d", how="left")
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    long = trim_pre_launch(long)
    validate_schema(long)
    return long


def main() -> None:
    curated = build_curated_table()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "curated.parquet"
    curated.to_parquet(out_path, index=False)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
