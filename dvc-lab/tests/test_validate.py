import numpy as np
import pandas as pd
import pytest

from validate import validate

FEATURES = ["BALANCE", "PURCHASES", "CREDIT_LIMIT"]


def make_data(rows=150):
    """Small clean dataset with the same columns as CC_GENERAL.csv."""
    return pd.DataFrame({
        "CUST_ID": [f"C{i}" for i in range(rows)],
        "BALANCE": np.linspace(10, 5000, rows),
        "PURCHASES": np.linspace(0, 3000, rows),
        "CREDIT_LIMIT": np.linspace(500, 20000, rows),
    })


def test_clean_data_passes():
    report = validate(make_data(), FEATURES, min_rows=100)
    assert report["passed"]
    assert report["problems"] == []
    assert report["usable_rows"] == 150


def test_missing_column_fails():
    df = make_data().drop(columns=["CREDIT_LIMIT"])
    report = validate(df, FEATURES, min_rows=100)
    assert not report["passed"]
    assert "missing columns" in report["problems"][0]


def test_too_few_rows_fails():
    report = validate(make_data(rows=20), FEATURES, min_rows=100)
    assert not report["passed"]
    assert "only 20 usable rows" in report["problems"][0]


def test_negative_values_fail():
    df = make_data()
    df.loc[5, "BALANCE"] = -25.0
    report = validate(df, FEATURES, min_rows=100)
    assert not report["passed"]
    assert "1 negative values" in report["problems"][0]


def test_duplicate_ids_fail():
    df = make_data()
    df.loc[1, "CUST_ID"] = "C0"
    report = validate(df, FEATURES, min_rows=100)
    assert not report["passed"]
    assert "duplicate CUST_ID values" in report["problems"]


def test_rows_with_missing_values_are_dropped():
    df = make_data()
    df.loc[[3, 7], "CREDIT_LIMIT"] = np.nan
    report = validate(df, FEATURES, min_rows=100)
    assert report["passed"]
    assert report["usable_rows"] == 148
    assert report["dropped_rows"] == 2


def test_missing_values_count_against_min_rows():
    # 101 rows but 2 have a missing value, so only 99 are usable
    df = make_data(rows=101)
    df.loc[[0, 1], "BALANCE"] = np.nan
    report = validate(df, FEATURES, min_rows=100)
    assert not report["passed"]
    assert "only 99 usable rows" in report["problems"][0]


@pytest.mark.parametrize("min_rows", [0, -5, 2.5, "abc"])
def test_bad_min_rows_fails(min_rows):
    report = validate(make_data(), FEATURES, min_rows=min_rows)
    assert not report["passed"]
    assert "min_rows must be a whole number of at least 1" in report["problems"][0]


def test_empty_features_fail():
    report = validate(make_data(), [], min_rows=100)
    assert not report["passed"]
    assert "features must be a list of column names" in report["problems"]