import os
import sys

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from common import MODEL_PATH, PROCESSED_PATH, load_params


def train(data, n_clusters, random_state):
    """Trains a K-Means model with the given number of clusters."""
    # the silhouette score in evaluate needs at least 2 clusters
    if not isinstance(n_clusters, int) or n_clusters < 2:
        raise ValueError(f"n_clusters must be a whole number of at least 2, got {n_clusters}")
    if n_clusters >= len(data):
        raise ValueError(f"n_clusters ({n_clusters}) must be smaller than the number of rows ({len(data)})")

    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    # one thread, so the results are added up in the same order every run
    # and the model file is identical each time
    with threadpool_limits(limits=1):
        model.fit(data)
    return model


if __name__ == "__main__":
    params = load_params()["train"]
    try:
        model = train(pd.read_csv(PROCESSED_PATH), params["n_clusters"], params["random_state"])
    except ValueError as e:
        # a non-zero exit makes dvc repro stop here
        sys.exit(f"Training stopped: {e}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Trained K-Means with {params['n_clusters']} clusters")