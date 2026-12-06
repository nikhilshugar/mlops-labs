# DVC Lab 1 - Credit Card Clustering Pipeline with Data Versioning

![DVC lab tests](https://github.com/nikhilshugar/mlops-labs/actions/workflows/dvc-lab-tests.yml/badge.svg)

This is my version of DVC Lab 1 from the MLOps course. The original lab tracks one data file with DVC and pushes it to a Google Cloud bucket. I turned it into a 5-stage DVC pipeline that validates the data and trains a K-Means model, compared cluster counts with DVC experiments, set up two remotes and added tests.

Original lab: [course repo](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/DVC_Labs/Lab_1)

## What to install

- Python 3.11 (I tested with 3.11.9 on Windows 11). On Windows, use the installer from python.org and tick "Add python.exe to PATH". On Mac, use the installer from python.org or run `brew install python@3.11`.
- Git

These Python packages are installed in the setup step from `requirements.txt`:

- dvc[gs] 3.67.1 (DVC with Google Cloud Storage support)
- pandas 3.1.2
- numpy 2.4.6
- scikit-learn 1.9.1
- pyyaml 6.0.4
- threadpoolctl 3.8.0
- pytest 9.2.0

## Setup (one time)

Windows:

```
git clone https://github.com/nikhilshugar/mlops-labs.git
cd mlops-labs/dvc-lab
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Mac/Linux:

```
git clone https://github.com/nikhilshugar/mlops-labs.git
cd mlops-labs/dvc-lab
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Run everything from the `dvc-lab` folder with the virtual environment active. In every new terminal, activate it again (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on Mac/Linux). The first step needs internet to download the dataset.

On Mac/Linux, `dvc dag` and `dvc exp show` open in a scrolling viewer. Use the arrow keys to scroll and press `q` to close it.

1. Run the pipeline (about 10 seconds):

```
dvc repro
```

2. See the stages and the results:

```
dvc dag
dvc metrics show
```

3. Push the data and model to the local remote, delete them, and get them back. The local remote is the `storage` folder inside `dvc-lab`. `dvc push` creates it and it's not in Git.

Windows:

```
dvc push
Remove-Item -Recurse -Force .dvc\cache
Remove-Item data\raw\CC_GENERAL.csv, data\processed\features.csv, models\kmeans.pkl, models\scaler.pkl
dvc pull
dvc status
```

Mac/Linux:

```
dvc push
rm -rf .dvc/cache
rm data/raw/CC_GENERAL.csv data/processed/features.csv models/kmeans.pkl models/scaler.pkl
dvc pull
dvc status
```

4. Compare 3 to 8 clusters with DVC experiments (about a minute):

Windows (PowerShell):

```
foreach ($k in 3..8) { dvc exp run -n "k$k" -S "train.n_clusters=$k" }
dvc exp show --only-changed
```

Mac/Linux:

```
for k in 3 4 5 6 7 8; do dvc exp run -n "k$k" -S "train.n_clusters=$k"; done
dvc exp show --only-changed
```

5. Check that a bad setting and bad data stop the pipeline. The first asks for 1 cluster, which can't be scored. The second asks for at least 100000 usable rows, which the data doesn't have:

```
dvc exp run -n bad-k -S train.n_clusters=1
dvc exp run -n bad-data -S data.min_rows=100000
```

Each run prints my message saying why it stopped, then DVC prints a red `ERROR: failed to reproduce` line for that stage. That's expected, it's how DVC shows that a stage stopped the pipeline.

6. Go back to the committed settings (4 clusters):

```
git restore params.yaml
dvc repro
dvc metrics show
```

7. Run the tests:

```
pytest -v
```

## What a successful run looks like

- `dvc repro` downloads the data and prints `Preprocessed 8949 rows` and `Trained K-Means with 4 clusters`. It skips validate and evaluate (`didn't change, skipping`) because their reports are committed and the data and model come out exactly the same as mine.
- `dvc dag` shows the 5 stages in order: download, validate, preprocess, train, evaluate.
- `dvc metrics show` shows validation passed with 8949 of 8950 rows usable (one row has no credit limit), silhouette 0.5125, inertia 74.2337, a smallest cluster of 428 customers and a largest of 5725.
- `dvc push` shows `4 files pushed`, `dvc pull` shows `4 files fetched and 4 files added`, and `dvc status` shows `Data and pipelines are up to date.`
- In the experiments table, k4 has the highest silhouette score.
- The bad-k run stops at train with `Training stopped: n_clusters must be a whole number of at least 2, got 1`, followed by DVC's `ERROR: failed to reproduce 'train'` line.
- The bad-data run stops at validate with `Data validation failed: only 8949 usable rows, need at least 100000`, followed by DVC's `ERROR: failed to reproduce 'validate'` line. Preprocess, train and evaluate don't run.
- After step 6, `dvc metrics show` shows validation passed and silhouette 0.5125 again, and `git status` shows no changes.
- `pytest -v` shows 26 passed.

Experiment results:

| Clusters | Silhouette | Inertia | Smallest cluster | Largest cluster |
|---|---|---|---|---|
| 3 | 0.4893 | 93.8769 | 834 | 5786 |
| 4 | 0.5125 | 74.2337 | 428 | 5725 |
| 5 | 0.4694 | 61.1798 | 352 | 5274 |
| 6 | 0.4457 | 53.0475 | 241 | 4677 |
| 7 | 0.4138 | 47.3083 | 23 | 4350 |
| 8 | 0.4029 | 42.2019 | 23 | 4168 |

4 clusters has the highest silhouette score, so that's what `params.yaml` uses. With 7 or 8 clusters the smallest cluster is only 23 customers. The full table is in `reports/experiments.csv`.

Bad data stopping the pipeline:

![validation stop](assets/validation_stop.png)

## Google Cloud Storage remote

The second remote, `gcs`, is my own bucket (`nikhil-mlops-dvc-lab`, in us-east1 with public access blocked), so it only works with my key. The key is kept out of Git: its path is in `.dvc/config.local`, which DVC never commits, and `.gitignore` blocks `*key*.json`.

Push and restore from the bucket:

![gcs push](assets/gcs_push.png)

The files in the bucket:

![gcs bucket](assets/gcs_bucket.png)

To use your own bucket instead:

```
dvc remote modify gcs url gs://<your-bucket>
dvc remote modify --local gcs credentialpath <path-to-your-key.json>
dvc push -r gcs
```

## Changes I made

1. Fixed the setup: removed the professor's key path from `.dvc/config` and the DVC cache and lock files that were committed to Git. Made a local folder the default remote so the lab runs on any machine. Replaced the `requirements.txt` (about 200 lines copied from an Airflow environment) with only the packages this lab needs, pinned. Fixed `.gitignore`, which blocked every `.json` file.
2. Pipeline: the original tracks one text file with `dvc add`. I added a 5-stage pipeline in `dvc.yaml` with the settings in `params.yaml`, so `dvc repro` only reruns the stages whose code, data or settings changed. It uses the credit card dataset (`CC_GENERAL.csv`) that the original README describes, downloaded from the course repo.
3. Data validation: the validate stage checks for missing columns, too few usable rows, negative values and duplicate customer IDs, and stops the pipeline before training if any check fails. The validation report and the model scores are tracked as DVC metrics.
4. Experiments: compared 3 to 8 clusters with `dvc exp run` and kept 4, which had the highest silhouette score.
5. Remotes: pushed and restored the data and model from the local remote and from my own Google Cloud Storage bucket, with the key kept out of Git.
6. Tests: 26 pytest tests for validation, preprocessing, training and evaluation, including each kind of bad data and bad setting. GitHub Actions runs the tests and the whole pipeline from scratch on every push to this lab.
7. Repeatable training: running the pipeline twice gave a different model file each time, even with the same data and settings. K-Means adds up results from several CPU threads in a different order each run, so the last decimal places changed. Training now uses one thread, so the same inputs give the same model file every time and `dvc repro` doesn't change `dvc.lock`. The scores didn't change.
8. Settings checks: bad values in `params.yaml` (or passed with `-S`) stop the pipeline with a clear message. `min_rows` must be a whole number of at least 1, and `n_clusters` must be a whole number of at least 2 and smaller than the number of rows. Without this, `n_clusters=1` only failed at the evaluate stage with a scikit-learn error, and a negative `min_rows` was accepted.

## If something goes wrong

- `WARNING: Unable to find less in the PATH`: harmless on Windows, the output still prints.
- `py` is not found on Windows: use `python -m venv .venv` instead, as long as `python --version` shows 3.11.
- `dvc pull` says files are missing: run `dvc push` first. The `storage` folder isn't in Git, so it's empty on a fresh clone.
- `Remove-Item` says access denied on `.dvc\cache`: include `-Force`. DVC makes cache files read-only.
- `dvc push -r gcs` fails: that remote needs my key. Use the local remote, which is the default.
- The download stage fails: check your internet connection, the dataset is downloaded from GitHub.
- `git status` shows `dvc.lock` changed after `dvc repro`: on a different type of CPU (for example a Mac with Apple Silicon) the model file can differ in the last decimal places. The scores are the same.
- To undo an experiment, use `git restore params.yaml` and `dvc repro`. `dvc exp apply` failed for me on Windows with a "being used by another process" error.