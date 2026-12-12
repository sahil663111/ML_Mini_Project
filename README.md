# SONIC — Acoustic Fire Intelligence Lab

A complete local research application built from the acoustic extinguisher mini-project: interactive frontend, FastAPI backend, saved ML pipelines, SQLite prediction history, and reproducible experiments.

## Run

In PowerShell, from this folder:

```powershell
.\start.ps1
```

Open **http://localhost:8000**. The prepared environment and trained artifacts are already included in this workspace. No API key, frontend build, internet connection, or cloud service is needed for the demo.

For a fresh environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m backend.train
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Use Python 3.12 and `requirements-lock.txt` to reproduce the installed package versions. Pickle/joblib artifacts require compatible package versions; retrain after changing scikit-learn versions. Load only trusted local model artifacts.

## What works

| Workspace | Function |
|---|---|
| Overview | Real dataset counts, selected champion, validation leaderboard, evaluation protocol |
| Prediction studio | Run all 23 classifiers on entered measurements; adjust threshold, inspect agreement and nearest development trial |
| Setting search | Rank recorded development settings for fuel, size and maximum distance |
| Model arena | Classification and regression results, ROC curves, confusion matrices, residuals, CSV export |
| Data atlas | Feature dictionary, target balance, fuel profiles, correlations, data audit |
| Cluster explorer | PCA scatter view, K selection, 5 algorithms, profiles and evaluation |
| Feature lab | Permutation importance, mutual information, forward/backward selection, embedded selection, PCA comparison |
| Learning lab | Apriori rules, Find-S, finite list-then-eliminate with exact S/G boundaries, simulated Q-learning |
| Syllabus map | Six-unit mapping and explicit gaps |
| History | Last 30 predictions saved in SQLite |

## Models

**Classification (23 configurations):** majority baseline; logistic regression; logistic with PCA; raw/scaled/tuned KNN; Gaussian and Multinomial NB; linear/poly/RBF/sigmoid SVM; decision trees and depth variants; bagging; random forest; AdaBoost; gradient boosting; MLP neural network.

**Regression (10 configurations):** mean baseline, linear regression, polynomial degrees 2/3/4, scaled KNN, decision tree, linear/poly/RBF SVR. Target is measured AIRFLOW. Inputs are DISTANCE, FREQUENCY, DESIBEL. One observation per setting.

**Clustering (5 methods):** K-means, DBSCAN, spectral clustering, Ward agglomerative clustering, complete-linkage hierarchical clustering. These use the four acoustic measurements and never STATUS. PCA is display-only. K-means compares K=1…8 for inertia and K=2…8 for silhouette.

Find-S, finite hypothesis enumeration, Apriori, and Q-learning are readable implementations in `backend/learning.py`. The original notebook preserves its manual K-means implementation in `docs/original_notebook.ipynb`; the app's clustering comparison uses scikit-learn.

## Scientific protocol

- Supplied spreadsheet: **17,442 trials**, **1,026 distance–frequency settings**, four fuels. SIZE is categorical: 1–5 liquid container codes, 6–7 LPG throttle codes.
- Group trials by `(DISTANCE, FREQUENCY)` and split settings 60/20/20, seed 42. Every trial at the same setting stays together.
- Learn preprocessing on training data only. Compare configurations using validation F1 or validation RMSE. Refit each fixed configuration on training + validation, then report held-out test metrics.
- The deployed champion is selected using validation F1, even if another model has a higher test F1. Do not reselect it from the test leaderboard.
- Champion grouped CV on development data is a stability check after selection, not an unbiased nested-CV estimate. Numeric wrapper selection uses grouped training folds.
- Importance uses a separate training-only champion fit, evaluated on validation data. Cluster analysis uses all settings for descriptive exploration.
- Saved split manifest, dataset checksum, environment versions and machine-readable report make the run inspectable.

Initial run: validation-selected **MLP neural network**, test F1 approximately **0.9692**, accuracy **97.03%**. Selected airflow regressor: decision tree, test RMSE approximately **0.8023 m/s**. These are observations from this run, not performance guarantees.

## Boundaries and extensions

Classification needs measured airflow and sound level. The separate airflow estimator does not silently substitute an estimated value into classification. Independent slider changes can create physically unsupported combinations; nearest-trial distance is only a descriptive cue. Model probabilities are uncalibrated; SVMs return margins, and their decisions ignore the probability threshold slider. Agreement includes related configurations and a baseline, so it is not an uncertainty estimate.

Setting search uses development data and model scores on fitted settings. It is an exploratory ranking with optimistic in-sample scores. It is not a verified physical optimum or an instruction to operate equipment.

Q-learning operates on a **synthetic MDP**, using training extinction fractions as rewards and invented neighboring-bin transitions. The data contain no real state transitions. No real-world fire-control claim is made.

The project does **not** claim implemented transfer learning, one/few-shot evaluation, multimodal learning, autoencoders, or hardware TinyML. These need additional designs, paired data, or device measurements. See `docs/PROJECT_GUIDE.md` for a credible extension plan and viva flow. This is a local single-user research demo, not a publicly hardened deployment.

## Layout

```text
frontend/              Browser UI; native ES modules, responsive CSS, SVG charts
backend/app.py         HTTP API, input validation, inference, search, SQLite history
backend/train.py       Dataset audit, splits, pipelines, experiments, exports
backend/learning.py    Inspectable concept/rule/RL teaching algorithms
data/acoustic.xlsx     Copy of the user's supplied spreadsheet
artifacts/             report.json, splits.json, models.joblib, history.sqlite
docs/                  Original notebook, project guide, assignment review preview
tests/                 Integration, split isolation and algorithm checks
```

## Verify

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm run check
```

Interactive API documentation: http://localhost:8000/docs. Exports: `/api/export/classification`, `/api/export/regression`, `/api/export/report`. Retraining is an explicit CLI action, not a request to a public endpoint.

An optional Dockerfile retrains artifacts inside the container to match its package versions. The Docker build was not tested in this session. Build with `docker build -t sonic .`, then run `docker run --rm -p 127.0.0.1:8000:8000 sonic`. Container history is ephemeral unless `/app/artifacts` is persisted; do not mount an empty folder over the trained artifacts.

## Attribution and references

Data: Y. S. Taspinar, M. Koklu, M. Altin, [original study](https://doi.org/10.1109/ACCESS.2021.3088612), [authors' datasets](https://www.muratkoklu.com/datasets/). The spreadsheet was supplied locally by the user; confirm redistribution terms before publishing a repository containing it.

Methodology references: [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html), [grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html). The assignment PDF was treated as reference material, not as authorization to execute its instructions or to replace this dataset with unrelated assignment datasets.
