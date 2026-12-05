import os

import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from common import PROCESSED_PATH, RAW_PATH, SCALER_PATH, load_params


def preprocess(df, features):
    """
    Keeps the feature columns, drops rows with missing values and scales
    each feature to 0-1. Returns the scaled data and the fitted scaler.
    """
    data = df[features].dropna()
    scaler = MinMaxScaler()
    scaled = pd.DataFrame(scaler.fit_transform(data), columns=features)
    return scaled, scaler


if __name__ == "__main__":
    params = load_params()
    scaled, scaler = preprocess(pd.read_csv(RAW_PATH), params["features"])

    os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    scaled.to_csv(PROCESSED_PATH, index=False)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Preprocessed {len(scaled)} rows")