"""
Flask API that serves the trained model.

Endpoints
  GET  /            simple web form for a manual test
  GET  /health      used by Kubernetes probes and the smoke test
  GET  /model-info  metrics + hyperparameters of the deployed model
  POST /predict     JSON in  -> prediction out

Example:
  curl -X POST localhost:8080/predict -H "Content-Type: application/json" \
       -d '{"fixed acidity": 7.4, "volatile acidity": 0.7, ...}'
"""
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

MODEL_PATH = os.getenv("MODEL_PATH", "model/model.pkl")
METRICS_PATH = os.getenv("METRICS_PATH", "model/metrics.json")

# A real "good" wine from the dataset, used to pre-fill the web form.
EXAMPLE_WINE = {
    "fixed acidity": 8.5, "volatile acidity": 0.28, "citric acid": 0.56,
    "residual sugar": 1.8, "chlorides": 0.092, "free sulfur dioxide": 35,
    "total sulfur dioxide": 103, "density": 0.9969, "pH": 3.3,
    "sulphates": 0.75, "alcohol": 10.5,
}

app = Flask(__name__)
model = joblib.load(MODEL_PATH)          # the model is "baked" into the image
model_info = json.load(open(METRICS_PATH)) if Path(METRICS_PATH).exists() else {}
# The model remembers the column names it was trained on, in order - use those.
FEATURES = list(model.feature_names_in_)


def predict_one(values):
    """values: dict of the 11 features -> dict with the prediction."""
    missing = [name for name in FEATURES if name not in values]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    inputs = {name: float(values[name]) for name in FEATURES}
    row = pd.DataFrame([inputs])
    probability_good = float(model.predict_proba(row)[0][1])
    is_good = probability_good >= 0.5
    result = {
        "prediction": int(is_good),
        "quality": "good" if is_good else "not good",
        "probability_good": round(probability_good, 3),
    }
    # MONITORING: log every prediction as one line of JSON. View with `kubectl logs`.
    print(json.dumps({"input": inputs, "output": result}), flush=True)
    return result


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/model-info")
def info():
    return jsonify(model_info)


@app.post("/predict")
def predict():
    try:
        return jsonify(predict_one(request.get_json(force=True)))
    except (ValueError, TypeError) as error:
        return jsonify(error=str(error)), 400


@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    values = request.form or EXAMPLE_WINE
    if request.method == "POST":
        try:
            result = predict_one(request.form)
        except (ValueError, TypeError) as problem:
            error = str(problem)
    return render_template("index.html", features=FEATURES, values=values,
                           result=result, error=error, info=model_info)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
