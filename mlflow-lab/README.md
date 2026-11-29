# MLflow Lab 1 - Wine Quality with Experiment Tracking

![MLflow lab tests](https://github.com/nikhilshugar/mlops-labs/actions/workflows/mlflow-lab-tests.yml/badge.svg)

This is my version of MLflow Lab 1 from the MLOps course. The original lab trains an ElasticNet model on the red wine quality dataset and logs one run at a time to MLflow. I added a hyperparameter sweep, registered only the best model, served it and added tests.

Original lab: [course repo](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab1)

## What to install

- Python 3.12 or newer (I tested with 3.14.7 on Windows 11). On Windows, tick "Add python.exe to PATH" when installing.
- Git

These Python packages are installed in the setup step from `requirements.txt`:

- mlflow 3.18.0
- scikit-learn 1.9.1
- numpy 2.5.5
- pandas 3.1.1
- requests 2.34.2
- pytest 9.2.0

## Setup (one time)

Windows:

```
git clone https://github.com/nikhilshugar/mlops-labs.git
cd mlops-labs/mlflow-lab
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Mac/Linux:

```
git clone https://github.com/nikhilshugar/mlops-labs.git
cd mlops-labs/mlflow-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Run everything from the `mlflow-lab` folder with the virtual environment active. In every new terminal, activate it again (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on Mac/Linux).

1. Run the sweep (trains 15 models, about a minute):

```
python sweep.py
```

2. Predict with the champion model:

```
python predict.py
```

3. Serve the champion in a second terminal:

```
mlflow models serve -m "models:/ElasticnetWineModel@champion" -p 5001 --env-manager local
```

Wait until it shows `Uvicorn running on http://127.0.0.1:5001`, then in the first terminal:

```
python serving.py
```

4. Open the MLflow UI in a third terminal:

```
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050
```

Then open http://127.0.0.1:5050. I use port 5050 because 5000 is taken by AirPlay on Macs.

5. Run the tests:

```
pytest -v
```

To stop the server or the UI, press Ctrl+C or close the terminal.

## What a successful run looks like

- `sweep.py` ends with `Best of 15 runs: alpha=0.01, l1_ratio=0.1, rmse=0.6742` and `Registered version 1 of ElasticnetWineModel as champion`.
- Running `sweep.py` again ends with `Kept the current champion` and no new version is registered.
- `predict.py` prints 5 lines like `actual quality 5, predicted 5.09`.
- `serving.py` prints 10 predictions from one request.
- `pytest -v` shows 8 passed.
- In the UI, the `sweep` run has 15 child runs, and Models > ElasticnetWineModel shows Version 1 with `@champion`.

Sweep runs:

![sweep](assets/sweep.png)

Champion model:

![champion](assets/champion.png)

Tests and batch predictions:

![terminal](assets/terminal.png)

## Changes I made

1. Clean tracking: runs go into a named experiment, each run is named after its settings, and the dataset is logged with each run. The data is now in `data/` instead of being downloaded every run. Also fixed a deprecated argument and the "l2_ratio" typo in the output.
2. Sweep: `sweep.py` tries 15 settings as child runs under one parent run and picks the one with the lowest RMSE. RMSE went from 0.7932 to 0.6742 and R2 from 0.11 to 0.36.
3. Model registry: the original registered every run as a new version. Now only the sweep winner is registered, and only if it's better than the current champion. `predict.py` loads it as `ElasticnetWineModel@champion`.
4. Serving: the original `serving.py` didn't serve anything and crashed on Windows. The champion is now served with `mlflow models serve`, and `serving.py` sends 10 wines in one request.
5. Tests: 8 pytest tests for the data, metrics, training, sweep and champion logic. They use a temporary MLflow database, and GitHub Actions runs them on every push to this lab.
6. Other: pinned package versions, removed xgboost and ipykernel, and removed the old notebooks and images.

## If something goes wrong

- "Data file not found": run the commands from the `mlflow-lab` folder.
- `serving.py` says the server is not reachable: start `mlflow models serve` first.
- `predict.py` can't find the model: run `python sweep.py` first.
- `mlflow models serve` tries to set up pyenv: add `--env-manager local`.
- Port 5050 or 5001 already in use: stop the other program using it.