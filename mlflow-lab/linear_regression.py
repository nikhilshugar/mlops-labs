# The data set used in this example is from http://archive.ics.uci.edu/ml/datasets/Wine+Quality
# P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis.
# Modeling wine preferences by data mining from physicochemical properties. In Decision Support Systems, Elsevier, 47(4):547-553, 2009.

import logging
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import mlflow
import mlflow.data
import mlflow.sklearn
from mlflow.models import infer_signature

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

DATA_PATH = "data/winequality-red.csv"
EXPERIMENT_NAME = "wine-quality-elasticnet"
MODEL_NAME = "ElasticnetWineModel"


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


def load_data(path):
    """Reads the local wine-quality csv. Stops with a clear message if it is missing."""
    if not os.path.exists(path):
        sys.exit(f"Data file not found: {path}")
    return pd.read_csv(path, sep=";")


def split_data(data):
    """75/25 train/test split with a fixed seed, so every run uses the same split."""
    train, test = train_test_split(data, random_state=40)
    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    return train_x, test_x, train[["quality"]], test[["quality"]]


def train_and_log(data, alpha, l1_ratio, nested=False):
    """
    Trains one ElasticNet model in its own MLflow run and logs the settings,
    metrics, dataset and model. Returns the run id and the test rmse.
    Models are not registered here, only the best one from a sweep is.
    """
    train_x, test_x, train_y, test_y = split_data(data)

    # name the run after its settings so runs are easy to tell apart
    with mlflow.start_run(run_name=f"alpha={alpha}, l1_ratio={l1_ratio}", nested=nested) as run:
        # record which data this run was trained on
        dataset = mlflow.data.from_pandas(data, source=DATA_PATH, name="winequality-red", targets="quality")
        mlflow.log_input(dataset, context="training")

        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x, train_y)
        rmse, mae, r2 = eval_metrics(test_y, lr.predict(test_x))

        print(f"Elasticnet model (alpha={alpha}, l1_ratio={l1_ratio}): RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}")

        mlflow.log_params({"alpha": alpha, "l1_ratio": l1_ratio})
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})

        signature = infer_signature(train_x, lr.predict(train_x))
        model_info = mlflow.sklearn.log_model(lr, name="model", signature=signature)
        # save where the model is stored, so the sweep can register it directly
        mlflow.set_tag("model_uri", model_info.model_uri)

        return run.info.run_id, rmse


if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    # local copy of the data, so runs don't depend on the internet
    data = load_data(DATA_PATH)

    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    # all runs go into one named experiment instead of "Default"
    mlflow.set_experiment(EXPERIMENT_NAME)
    train_and_log(data, alpha, l1_ratio)