import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from common import METRICS_PATH, MODEL_PATH, PROCESSED_PATH


def evaluate(model, data):
    """
    Scores the clusters. Silhouette goes from -1 to 1, higher means the
    clusters are better separated.
    """
    labels = model.predict(data)
    sizes = np.bincount(labels)
    return {
        "n_clusters": int(model.n_clusters),
        "silhouette": round(float(silhouette_score(data, labels)), 4),
        "inertia": round(float(model.inertia_), 4),
        "smallest_cluster": int(sizes.min()),
        "largest_cluster": int(sizes.max()),
    }


if __name__ == "__main__":
    metrics = evaluate(joblib.load(MODEL_PATH), pd.read_csv(PROCESSED_PATH))

    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Silhouette score: {metrics['silhouette']}")