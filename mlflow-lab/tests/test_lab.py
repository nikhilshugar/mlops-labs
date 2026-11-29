from pathlib import Path

import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient

from linear_regression import eval_metrics, load_data, split_data, train_and_log
from registry import CHAMPION_ALIAS, promote_if_better
from sweep import run_sweep

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "winequality-red.csv"
MODEL_NAME = "ElasticnetWineModel"


@pytest.fixture
def data():
    return load_data(DATA_FILE)


@pytest.fixture
def tmp_mlflow(tmp_path):
    """Points MLflow at a new database and artifact folder in a temp directory,
    so the tests never touch the real runs or models."""
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    experiment_id = mlflow.create_experiment("test", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=experiment_id)
    yield MlflowClient()
    if mlflow.active_run():
        mlflow.end_run()


def test_eval_metrics_perfect_prediction():
    rmse, mae, r2 = eval_metrics(np.array([3, 5, 7]), np.array([3, 5, 7]))
    assert rmse == 0
    assert mae == 0
    assert r2 == 1


def test_eval_metrics_known_values():
    rmse, mae, r2 = eval_metrics(np.array([1, 2, 3]), np.array([2, 2, 2]))
    assert rmse == pytest.approx(np.sqrt(2 / 3))
    assert mae == pytest.approx(2 / 3)


def test_load_data_reads_wine_data(data):
    assert data.shape == (1599, 12)
    assert "quality" in data.columns


def test_load_data_stops_when_file_missing():
    with pytest.raises(SystemExit):
        load_data("data/missing.csv")


def test_split_data_is_repeatable(data):
    train_x_1, test_x_1, _, _ = split_data(data)
    train_x_2, test_x_2, _, _ = split_data(data)
    assert len(train_x_1) == 1199
    assert len(test_x_1) == 400
    assert list(test_x_1.index) == list(test_x_2.index)
    assert "quality" not in train_x_1.columns


def test_train_and_log_records_run(tmp_mlflow, data):
    run_id, rmse = train_and_log(data, 0.5, 0.5)
    run = tmp_mlflow.get_run(run_id)
    assert run.data.params["alpha"] == "0.5"
    assert run.data.params["l1_ratio"] == "0.5"
    assert run.data.metrics["rmse"] == pytest.approx(rmse)
    assert rmse == pytest.approx(0.7932, abs=1e-4)
    assert run.data.tags["model_uri"].startswith("models:/")


def test_sweep_picks_lowest_rmse(tmp_mlflow, data):
    best = run_sweep(data, alphas=[0.01, 0.5], l1_ratios=[0.1])
    assert best["alpha"] == 0.01
    assert best["l1_ratio"] == 0.1
    assert best["rmse"] == pytest.approx(0.6742, abs=1e-4)


def test_promote_only_when_better(tmp_mlflow, data):
    good_id, good_rmse = train_and_log(data, 0.01, 0.1)
    worse_id, worse_rmse = train_and_log(data, 0.5, 0.5)
    good_uri = tmp_mlflow.get_run(good_id).data.tags["model_uri"]
    worse_uri = tmp_mlflow.get_run(worse_id).data.tags["model_uri"]

    # no champion yet, so the first model is promoted
    assert promote_if_better(good_uri, good_rmse) is True
    champion = tmp_mlflow.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    assert int(champion.version) == 1

    # a worse model and an equal model are both refused, the champion stays
    assert promote_if_better(worse_uri, worse_rmse) is False
    assert promote_if_better(good_uri, good_rmse) is False
    champion = tmp_mlflow.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    assert int(champion.version) == 1