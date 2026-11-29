import warnings

import numpy as np
import mlflow.pyfunc

from linear_regression import DATA_PATH, MODEL_NAME, load_data

if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    # load whichever version has the champion alias, no version number needed
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")

    sample = load_data(DATA_PATH).head(5)
    predictions = np.ravel(model.predict(sample.drop(["quality"], axis=1)))

    for actual, predicted in zip(sample["quality"], predictions):
        print(f"actual quality {actual}, predicted {predicted:.2f}")