# Wine Quality MLOps Pipeline

An end-to-end MLOps pipeline built with **GitHub Actions**. It predicts whether a red wine is
**good** (quality ≥ 7) or **not good** from 11 lab measurements, serves the model through a
**Flask API** in a **Docker** container and deploys it to a **Kind Kubernetes** cluster.

| Pipeline stage | Where it lives |
|---|---|
| Data acquisition & preprocessing | `src/ingest.py`, `src/preprocess.py`, `.github/workflows/data-pipeline.yml` |
| Model training & testing (MLflow) | `src/train.py`, `.github/workflows/train-test.yml` |
| Continuous integration | `tests/`, `.github/workflows/ci.yml` |
| Continuous delivery / deployment | `Dockerfile`, `k8s/`, `.github/workflows/deploy.yml`, `mlops-pipeline.yml` |
| Continuous training | `src/compare.py`, `.github/workflows/retrain.yml` |
| Model deployment (serving) | `app/app.py` (Flask + gunicorn) |

## Pipeline overview

```mermaid
flowchart LR
    subgraph CI["CI (feature/*, dev, PRs)"]
        L[flake8 lint] --> T[pytest unit tests]
    end
    subgraph MAIN["mlops-pipeline.yml (push to main)"]
        D[Stage 1<br/>ingest + preprocess] --> M[Stage 2<br/>train + test<br/>quality gate + MLflow]
        M --> B[Stage 3<br/>docker build]
        B --> K[deploy to Kind<br/>+ smoke test<br/>+ push GHCR]
        K --> R[register model<br/>GitHub Release]
    end
    subgraph CT["retrain.yml (weekly / manual)"]
        D2[ingest + preprocess] --> M2[train + test] --> C{validation F1 up<br/>by at least 0.01?}
        C -- yes --> B
        C -- no --> X[keep current model]
    end
```

**Model packaging: baked.** The model is trained in the pipeline and then copied into the
Docker image at build time, so every image tag is one exact, tested model version.
Each deployed model is also published as a GitHub Release (`model-YYYYMMDD-HHMM`) containing
`model.pkl` and `metrics.json`; this is the production record that continuous training compares against.

**Data splits and promotion.** The cleaned data is split 60/20/20 into train, validation and
test sets (stratified). Continuous training scores the new model and the production model on the
same validation set and promotes the new one only if its F1 is at least `min_f1_gain` (0.01)
higher, so small random differences do not trigger a redeploy. The test set is never used to
choose a model: it gives the final score and the quality gate.

## Branching strategy

```
feature/<name>  ──PR──►  dev  ──PR──►  main  ──► full pipeline + deploy
```

* `feature/*`: one branch per change. CI runs on every push.
* `dev`: integration branch. Pull requests into `dev` must pass CI.
* `main`: production. Protected: changes only arrive by pull request from `dev`, CI must pass.
  Every merge into `main` runs the full MLOps pipeline and deploys.
* Retraining does not need a branch: `retrain.yml` runs from `main` on a schedule and only
  deploys a model that beats the one in production.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web form for a manual prediction |
| GET | `/health` | Health check used by Kubernetes probes and the smoke test |
| GET | `/model-info` | Metrics, hyperparameters and data version of the deployed model |
| POST | `/predict` | JSON with the 11 features → `{"prediction", "quality", "probability_good"}` |

```bash
curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" -d '{
  "fixed acidity": 8.5, "volatile acidity": 0.28, "citric acid": 0.56, "residual sugar": 1.8,
  "chlorides": 0.092, "free sulfur dioxide": 35, "total sulfur dioxide": 103,
  "density": 0.9969, "pH": 3.3, "sulphates": 0.75, "alcohol": 10.5}'
```

## Run it locally (Windows PowerShell)

Needs Python 3.12+, Docker Desktop, [kind](https://kind.sigs.k8s.io/docs/user/quick-start/#installation)
and [kubectl](https://kubernetes.io/docs/tasks/tools/).

```powershell
# 1. Train the model
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/ingest.py
python src/preprocess.py
python src/train.py
pytest

# 2. See the MLflow results (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 3. Build the image and deploy it to a local Kind cluster
docker build -t wine-quality-api:latest .
kind create cluster --config kind-config.yaml
kind load docker-image wine-quality-api:latest --name wine-cluster
kubectl apply -f k8s/
kubectl get nodes,pods,services
# open http://localhost:8080
kubectl logs -l app=wine-api      # every prediction is logged as one JSON line

# 4. Clean up
kind delete cluster --name wine-cluster
```

## Repository setup (one time)

1. Create the `dev` branch from `main`.
2. Settings → Branches → add a protection rule for `main`: require a pull request and require
   the **CI - lint and unit tests** status check.

## Data

P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Wine Quality* [Dataset].
UCI Machine Learning Repository, 2009. https://doi.org/10.24432/C56S3T
