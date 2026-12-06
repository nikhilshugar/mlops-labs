import json
import os
import sys

import pandas as pd

from common import RAW_PATH, VALIDATION_REPORT, load_params


def validate(df, features, min_rows):
    """
    Checks the settings and the data before the data is used. Returns a report
    with the row counts, a list of problems and whether the data passed.
    """
    problems = []

    # check the settings from params.yaml first
    if not isinstance(features, list) or not features:
        problems.append("features must be a list of column names")
    if not isinstance(min_rows, int) or min_rows < 1:
        problems.append(f"min_rows must be a whole number of at least 1, got {min_rows}")
    if problems:
        return {"rows": len(df), "usable_rows": 0, "problems": problems, "passed": False}

    missing_columns = [col for col in features if col not in df.columns]
    if missing_columns:
        problems.append(f"missing columns: {missing_columns}")
        return {"rows": len(df), "usable_rows": 0, "problems": problems, "passed": False}

    # rows with a missing value in one of the features can't be used
    usable = df.dropna(subset=features)
    if len(usable) < min_rows:
        problems.append(f"only {len(usable)} usable rows, need at least {min_rows}")

    negative = int((usable[features] < 0).sum().sum())
    if negative > 0:
        problems.append(f"{negative} negative values in {features}")

    if "CUST_ID" in df.columns and df["CUST_ID"].duplicated().any():
        problems.append("duplicate CUST_ID values")

    return {
        "rows": len(df),
        "usable_rows": len(usable),
        "dropped_rows": len(df) - len(usable),
        "problems": problems,
        "passed": not problems,
    }


if __name__ == "__main__":
    params = load_params()
    report = validate(pd.read_csv(RAW_PATH), params["features"], params["data"]["min_rows"])

    os.makedirs(os.path.dirname(VALIDATION_REPORT), exist_ok=True)
    with open(VALIDATION_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    if not report["passed"]:
        # a non-zero exit makes dvc repro stop here
        sys.exit("Data validation failed: " + "; ".join(report["problems"]))
    print(f"Validation passed: {report['usable_rows']} of {report['rows']} rows usable")