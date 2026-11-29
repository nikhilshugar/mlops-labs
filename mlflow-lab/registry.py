import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from linear_regression import MODEL_NAME

CHAMPION_ALIAS = "champion"


def get_champion_rmse(client, model_name=MODEL_NAME):
    """Returns the test rmse of the current champion, or None if there is no champion yet."""
    try:
        version = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
    except MlflowException:
        return None
    return client.get_run(version.run_id).data.metrics["rmse"]


def promote_if_better(model_uri, rmse, model_name=MODEL_NAME):
    """
    Registers the model at model_uri and gives it the champion alias,
    but only if it beats the current champion. Returns True if it was promoted.
    """
    client = MlflowClient()
    champion_rmse = get_champion_rmse(client, model_name)

    if champion_rmse is not None and rmse >= champion_rmse:
        print(f"Kept the current champion (rmse {champion_rmse:.4f}), new model (rmse {rmse:.4f}) is not better")
        return False

    version = mlflow.register_model(model_uri, model_name)
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, version.version)
    print(f"Registered version {version.version} of {model_name} as {CHAMPION_ALIAS} (rmse {rmse:.4f})")
    return True