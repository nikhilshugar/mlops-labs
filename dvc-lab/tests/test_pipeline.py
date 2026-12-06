from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common import load_params
from evaluate import evaluate
from preprocess import preprocess
from train import train

FEATURES = ["BALANCE", "PURCHASES", "CREDIT_LIMIT"]


def make_raw_data():
    """5 customers, one with a missing balance."""
    return pd.DataFrame({
        "CUST_ID": ["C1", "C2", "C3", "C4", "C5"],
        "BALANCE": [40.9, 3202.5, 2495.1, np.nan, 817.7],
        "PURCHASES": [95.4, 0.0, 773.2, 1499.0, 16.0],
        "CREDIT_LIMIT": [1000.0, 7000.0, 7500.0, 7500.0, 1200.0],
    })


def make_clusters():
    """3 groups of 20 points far apart, so K-Means with 3 clusters should find them."""
    rng = np.random.default_rng(0)
    centers = [[0.1, 0.1, 0.1], [0.5, 0.5, 0.5], [0.9, 0.9, 0.9]]
    points = np.vstack([rng.normal(c, 0.02, size=(20, 3)) for c in centers])
    return pd.DataFrame(points, columns=FEATURES)


def test_preprocess_scales_to_0_1():
    scaled, _ = preprocess(make_raw_data(), FEATURES)
    assert scaled.min().min() == 0.0
    assert scaled.max().max() == 1.0


def test_preprocess_keeps_only_features_and_drops_missing():
    scaled, _ = preprocess(make_raw_data(), FEATURES)
    assert list(scaled.columns) == FEATURES
    assert len(scaled) == 4


def test_scaler_can_be_reused_on_new_data():
    # the smallest value of each column should scale to 0
    _, scaler = preprocess(make_raw_data(), FEATURES)
    new = pd.DataFrame([[40.9, 0.0, 1000.0]], columns=FEATURES)
    assert np.allclose(scaler.transform(new), [[0.0, 0.0, 0.0]])


def test_train_finds_the_clusters():
    model = train(make_clusters(), n_clusters=3, random_state=42)
    # each group of 20 points should end up in its own cluster
    assert sorted(np.bincount(model.labels_)) == [20, 20, 20]


def test_train_same_seed_same_model():
    data = make_clusters()
    first = train(data, n_clusters=3, random_state=42)
    second = train(data, n_clusters=3, random_state=42)
    assert np.allclose(first.cluster_centers_, second.cluster_centers_)


@pytest.mark.parametrize("n_clusters", [1, 0, -2, 2.5, "four"])
def test_train_rejects_bad_n_clusters(n_clusters):
    with pytest.raises(ValueError, match="n_clusters must be a whole number of at least 2"):
        train(make_clusters(), n_clusters=n_clusters, random_state=42)


def test_train_rejects_more_clusters_than_rows():
    # make_clusters() has 60 rows
    with pytest.raises(ValueError, match="must be smaller than the number of rows"):
        train(make_clusters(), n_clusters=60, random_state=42)


def test_evaluate_reports_all_metrics():
    data = make_clusters()
    metrics = evaluate(train(data, n_clusters=3, random_state=42), data)
    assert set(metrics) == {"n_clusters", "silhouette", "inertia", "smallest_cluster", "largest_cluster"}
    assert metrics["n_clusters"] == 3
    assert metrics["smallest_cluster"] == 20
    assert metrics["largest_cluster"] == 20


def test_evaluate_right_k_scores_higher():
    data = make_clusters()
    right = evaluate(train(data, n_clusters=3, random_state=42), data)
    wrong = evaluate(train(data, n_clusters=6, random_state=42), data)
    assert right["silhouette"] > 0.8
    assert right["silhouette"] > wrong["silhouette"]


def test_params_file_has_pipeline_settings():
    params = load_params(Path(__file__).parent.parent / "params.yaml")
    assert params["features"] == FEATURES
    assert params["data"]["min_rows"] > 0
    assert params["train"]["n_clusters"] >= 2