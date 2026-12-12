"""
Trains a Random Forest on data/processed/train.csv, scores it on the validation
and test sets, logs the run to MLflow and saves:
  model/model.pkl      - the trained model (used by the Flask API)
  model/metrics.json   - validation and test scores + hyperparameters
The run fails (exit code 1) if the test score misses the quality gate.

Run:  python src/train.py                       (uses params.json)
      python src/train.py --n-estimators 300    (override a hyperparameter)
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from preprocess import FEATURES

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("model")


def parse_args(defaults):
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=defaults["n_estimators"])
    parser.add_argument("--max-depth", type=int, default=defaults["max_depth"])
    return parser.parse_args()


def score(model, data):
    predictions = model.predict(data[FEATURES])
    scores = {
        "accuracy": accuracy_score(data["label"], predictions),
        "precision": precision_score(data["label"], predictions),
        "recall": recall_score(data["label"], predictions),
        "f1": f1_score(data["label"], predictions),
    }
    return {name: round(value, 4) for name, value in scores.items()}


def main():
    params = json.load(open("params.json"))
    args = parse_args(params["model"])
    hyperparams = {**params["model"], "n_estimators": args.n_estimators,
                   "max_depth": args.max_depth, "random_state": params["random_state"]}

    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "validation.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("wine-quality")

    with mlflow.start_run() as run:
        model = RandomForestClassifier(**hyperparams)
        model.fit(train[FEATURES], train["label"])
        # Validation scores are for comparing models; the test score is the final result.
        metrics = {"validation": score(model, val), "test": score(model, test)}

        mlflow.log_params(hyperparams)
        for split_name, scores in metrics.items():
            mlflow.log_metrics({f"{split_name}_{name}": value for name, value in scores.items()})
        # Random Forests are made of sklearn Tree objects - we trained them, so we trust them.
        mlflow.sklearn.log_model(model, name="model",
                                 skops_trusted_types=["sklearn.tree._tree.Tree"])
        print("Hyperparameters:", hyperparams)
        print("Scores:", metrics)

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_DIR / "model.pkl")
        info = {
            "metrics": metrics,
            "hyperparameters": hyperparams,
            "data_version": (DATA_DIR / "data_version.txt").read_text(),
            "mlflow_run_id": run.info.run_id,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        json.dump(info, open(MODEL_DIR / "metrics.json", "w"), indent=2)

    gate = params["quality_gate"]
    final = metrics["test"]
    if final["accuracy"] < gate["min_accuracy"] or final["f1"] < gate["min_f1"]:
        raise SystemExit(f"Quality gate FAILED: {final} vs {gate}")
    print("Quality gate passed, ready for depolyment")


if __name__ == "__main__":
    main()
