import sys
import warnings

import numpy as np
import requests

from linear_regression import DATA_PATH, load_data

SERVER_URL = "http://127.0.0.1:5001"


if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    # check the model server is up before sending data
    try:
        requests.get(f"{SERVER_URL}/ping", timeout=5).raise_for_status()
    except requests.RequestException:
        sys.exit(f"Model server not reachable at {SERVER_URL}. Start it with mlflow models serve first.")

    # send 10 wines in one request instead of one request per wine
    sample = load_data(DATA_PATH).sample(10, random_state=1)
    payload = {"dataframe_split": sample.drop(["quality"], axis=1).to_dict(orient="split")}
    response = requests.post(f"{SERVER_URL}/invocations", json=payload, timeout=10)
    response.raise_for_status()

    predictions = np.ravel(response.json()["predictions"])
    for actual, predicted in zip(sample["quality"], predictions):
        print(f"actual quality {actual}, predicted {predicted:.2f}")