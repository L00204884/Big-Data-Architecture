"""
Continuous training: decides whether the newly trained model should replace the
model in production.

Both models are scored on the same validation set, so the comparison stays fair
even when the data has changed since the production model was trained. The test
set is not used here, so it still gives an unbiased final score.

Run:  python src/compare.py model/model.pkl production/model.pkl
Prints promote=true or promote=false (GitHub Actions reads this as an output).
"""
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score

from preprocess import FEATURES


def should_promote(new_f1, prod_f1, min_gain):
    """Promote if nothing is in production yet, or the new F1 is higher by at least min_gain.

    min_gain stops the pipeline redeploying for a difference that is just noise.
    """
    if prod_f1 is None:
        return True
    return round(new_f1 - prod_f1, 4) >= min_gain  # round away floating-point error


def validation_f1(model_path, val):
    # The production model comes from this repository's own GitHub Release, so it is trusted.
    model = joblib.load(model_path)
    return round(f1_score(val["label"], model.predict(val[FEATURES])), 4)


def main():
    params = json.load(open("params.json"))
    val = pd.read_csv("data/processed/validation.csv")
    new_f1 = validation_f1(sys.argv[1], val)
    prod_path = Path(sys.argv[2])
    prod_f1 = validation_f1(prod_path, val) if prod_path.exists() else None

    print("New model validation F1:       ", new_f1)
    print("Production model validation F1:", prod_f1 if prod_f1 is not None else "none deployed")
    promote = should_promote(new_f1, prod_f1, params["min_f1_gain"])
    print(f"Promote new model (needs a gain of {params['min_f1_gain']}):", promote)

    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            out.write(f"promote={str(promote).lower()}\n")


if __name__ == "__main__":
    main()
