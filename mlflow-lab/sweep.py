import warnings

import mlflow

from linear_regression import DATA_PATH, EXPERIMENT_NAME, load_data, train_and_log
from registry import promote_if_better

# every combination of these becomes its own child run
ALPHAS = [0.01, 0.05, 0.1, 0.5, 1.0]
L1_RATIOS = [0.1, 0.5, 0.9]


def run_sweep(data, alphas=ALPHAS, l1_ratios=L1_RATIOS):
    """
    Trains one model per alpha / l1_ratio combination as child runs under one
    parent run, then asks MLflow for the child with the lowest rmse.
    Returns the best run's id, model uri, settings and rmse.
    """
    with mlflow.start_run(run_name="sweep") as parent:
        for alpha in alphas:
            for l1_ratio in l1_ratios:
                train_and_log(data, alpha, l1_ratio, nested=True)

        # pick the winner from what MLflow recorded, not from memory
        best = mlflow.search_runs(
            experiment_ids=[parent.info.experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}'",
            order_by=["metrics.rmse ASC"],
            max_results=1,
        ).iloc[0]

        result = {
            "run_id": best["run_id"],
            "model_uri": best["tags.model_uri"],
            "alpha": float(best["params.alpha"]),
            "l1_ratio": float(best["params.l1_ratio"]),
            "rmse": float(best["metrics.rmse"]),
        }

        # keep the winner on the parent run so it shows without opening every child
        mlflow.log_params({"best_alpha": result["alpha"], "best_l1_ratio": result["l1_ratio"],
                           "runs_tried": len(alphas) * len(l1_ratios)})
        mlflow.log_metric("best_rmse", result["rmse"])
        mlflow.set_tag("best_run_id", result["run_id"])

    print(f"Best of {len(alphas) * len(l1_ratios)} runs: alpha={result['alpha']}, "
          f"l1_ratio={result['l1_ratio']}, rmse={result['rmse']:.4f}")
    return result


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    mlflow.set_experiment(EXPERIMENT_NAME)
    best = run_sweep(load_data(DATA_PATH))
    # only the sweep winner is registered, and only if it beats the current champion
    promote_if_better(best["model_uri"], best["rmse"])