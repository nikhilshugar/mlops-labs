import yaml

RAW_PATH = "data/raw/CC_GENERAL.csv"
VALIDATION_REPORT = "reports/validation.json"
PROCESSED_PATH = "data/processed/features.csv"
SCALER_PATH = "models/scaler.pkl"
MODEL_PATH = "models/kmeans.pkl"
METRICS_PATH = "reports/metrics.json"


def load_params(path="params.yaml"):
    """Reads the pipeline settings from params.yaml."""
    with open(path) as f:
        return yaml.safe_load(f)