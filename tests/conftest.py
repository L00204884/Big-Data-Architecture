"""Shared test setup: makes src/ and app/ importable and builds a tiny model,
so the unit tests run fast and do not need the real training pipeline."""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]

from preprocess import FEATURES  # noqa: E402


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    """A Flask test client that serves a tiny model trained on random data."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((50, len(FEATURES))), columns=FEATURES)
    y = rng.integers(0, 2, 50)
    model_file = tmp_path_factory.mktemp("model") / "model.pkl"
    joblib.dump(RandomForestClassifier(n_estimators=5).fit(X, y), model_file)

    os.environ["MODEL_PATH"] = str(model_file)
    os.environ["METRICS_PATH"] = "does-not-exist.json"
    import app as flask_app  # imported here so it picks up MODEL_PATH
    return flask_app.app.test_client()
