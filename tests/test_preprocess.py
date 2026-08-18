import pandas as pd
import pytest

from src.preprocess import build_curated_table, trim_pre_launch, validate_schema


# ---------------------------------------------------------------------------
# Synthetic mini M5 dataset used for the end-to-end tests.
#
# Two series over 5 days:
#   item_1 / store_A: on sale (has a sell_price) from day 1 onward.
#   item_2 / store_B: not stocked until day 4 -- sell_prices has no row for
#     it in wk 11101, so its d_1..d_3 zeros are left-censoring, not demand,
#     and should be dropped by trim_pre_launch.
# ---------------------------------------------------------------------------

def _write_mini_m5(raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)

    calendar = pd.DataFrame({
        "date": pd.date_range("2011-01-29", periods=5, freq="D"),
        "wm_yr_wk": [11101, 11101, 11101, 11102, 11102],
        "weekday": ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday"],
        "wday": [1, 2, 3, 4, 5],
        "month": [1, 1, 1, 2, 2],
        "year": [2011, 2011, 2011, 2011, 2011],
        "d": ["d_1", "d_2", "d_3", "d_4", "d_5"],
        "event_name_1": [None] * 5,
        "event_type_1": [None] * 5,
        "event_name_2": [None] * 5,
        "event_type_2": [None] * 5,
        "snap_CA": [0, 0, 0, 1, 1],
        "snap_TX": [0, 0, 0, 0, 1],
        "snap_WI": [0, 0, 0, 0, 0],
    })
    calendar.to_csv(raw_dir / "calendar.csv", index=False)

    sell_prices = pd.DataFrame({
        "store_id": ["store_A", "store_A", "store_B"],
        "item_id": ["item_1", "item_1", "item_2"],
        "wm_yr_wk": [11101, 11102, 11102],
        "sell_price": [3.5, 3.5, 2.0],
    })
    # note store_B/item_2 has no wk 11101 row -> not yet released that week
    sell_prices.to_csv(raw_dir / "sell_prices.csv", index=False)

    sales = pd.DataFrame({
        "id": ["item_1_store_A_validation", "item_2_store_B_validation"],
        "item_id": ["item_1", "item_2"],
        "dept_id": ["dept_1", "dept_1"],
        "cat_id": ["cat_1", "cat_1"],
        "store_id": ["store_A", "store_B"],
        "state_id": ["CA", "TX"],
        "d_1": [2, 0],
        "d_2": [0, 0],
        "d_3": [3, 0],
        "d_4": [1, 5],
        "d_5": [0, 2],
    })
    sales.to_csv(raw_dir / "sales.csv", index=False)


@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / "raw"
    _write_mini_m5(d)
    return d


def test_build_curated_table_drops_pre_launch_rows(raw_dir):
    curated = build_curated_table(raw_dir=raw_dir, sales_file="sales.csv")

    # item_1/store_A: on sale from day 1 -> all 5 rows kept
    # item_2/store_B: released wk 11102 (day 4) -> only d_4, d_5 kept
    assert len(curated) == 7

    item2 = curated[curated["item_id"] == "item_2"]
    assert set(item2["d"]) == {"d_4", "d_5"}
    assert item2["sales"].tolist() == [5, 2]


def test_build_curated_table_has_no_null_sell_price(raw_dir):
    curated = build_curated_table(raw_dir=raw_dir, sales_file="sales.csv")
    assert curated["sell_price"].notna().all()


def test_build_curated_table_no_duplicate_series_dates(raw_dir):
    curated = build_curated_table(raw_dir=raw_dir, sales_file="sales.csv")
    assert curated.duplicated(subset=["id", "date"]).sum() == 0


# ---------------------------------------------------------------------------
# Unit tests for trim_pre_launch in isolation
# ---------------------------------------------------------------------------

def _toy_frame():
    return pd.DataFrame({
        "store_id": ["A", "A", "A", "B", "B", "B"],
        "item_id": ["x", "x", "x", "y", "y", "y"],
        "wm_yr_wk": [1, 2, 3, 1, 2, 3],
        "sales": [0, 4, 5, 0, 0, 7],
        "sell_price": [1.0, 1.0, 1.0, None, None, 2.0],
    })


def test_trim_pre_launch_drops_only_pre_release_rows():
    out = trim_pre_launch(_toy_frame())
    # item y released at wk 3 -> wk 1,2 dropped; item x released at wk 1 -> nothing dropped
    assert len(out) == 4
    assert out[out["item_id"] == "y"]["wm_yr_wk"].tolist() == [3]
    assert out[out["item_id"] == "x"]["wm_yr_wk"].tolist() == [1, 2, 3]


def test_trim_pre_launch_result_has_no_null_price():
    out = trim_pre_launch(_toy_frame())
    assert out["sell_price"].notna().all()


def test_trim_pre_launch_series_never_priced_is_dropped_entirely():
    df = _toy_frame()
    df.loc[df["item_id"] == "y", "sell_price"] = None  # never on sale
    out = trim_pre_launch(df)
    assert "y" not in out["item_id"].unique()


# ---------------------------------------------------------------------------
# validate_schema
# ---------------------------------------------------------------------------

def _clean_frame():
    return pd.DataFrame({
        "id": ["a_1"],
        "item_id": ["a"],
        "dept_id": ["d"],
        "cat_id": ["c"],
        "store_id": ["s"],
        "state_id": ["CA"],
        "date": pd.to_datetime(["2011-01-29"]),
        "d": ["d_1"],
        "sales": [3],
        "sell_price": [1.5],
        "wm_yr_wk": [11101],
        "snap_CA": [0],
        "snap_TX": [0],
        "snap_WI": [0],
        "event_name_1": [None],
        "event_type_1": [None],
        "event_name_2": [None],
        "event_type_2": [None],
    })


def test_validate_schema_passes_on_clean_frame():
    validate_schema(_clean_frame())  # should not raise


def test_validate_schema_raises_on_missing_column():
    df = _clean_frame().drop(columns=["sell_price"])
    with pytest.raises(AssertionError, match="missing columns"):
        validate_schema(df)


def test_validate_schema_raises_on_negative_sales():
    df = _clean_frame()
    df.loc[0, "sales"] = -1
    with pytest.raises(AssertionError, match="negative"):
        validate_schema(df)


def test_validate_schema_raises_on_null_sell_price():
    df = _clean_frame()
    df.loc[0, "sell_price"] = None
    with pytest.raises(AssertionError, match="sell_price has nulls"):
        validate_schema(df)


def test_validate_schema_raises_on_duplicate_id_date():
    df = pd.concat([_clean_frame(), _clean_frame()], ignore_index=True)
    with pytest.raises(AssertionError, match="duplicate"):
        validate_schema(df)
