"""
Validates and cleans data/raw/winequality-red.csv, adds the label column and
splits it into train, validation and test CSVs in data/processed/.

Run:  python src/preprocess.py
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_FILE = Path("data/raw/winequality-red.csv")
OUT_DIR = Path("data/processed")

FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]


def validate(df):
    """Fail fast if the data does not look like the wine dataset."""
    missing = set(FEATURES + ["quality"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if len(df) < 1000:
        raise ValueError(f"Too few rows: {len(df)}")
    if (df[FEATURES] < 0).any().any():
        raise ValueError("Negative values found in features")


def clean(df, good_threshold):
    """Drop bad rows and create the binary label: 1 = good wine, 0 = not good."""
    df = df.dropna().drop_duplicates().copy()
    df["label"] = (df["quality"] >= good_threshold).astype(int)
    return df[FEATURES + ["label"]]


def split(df, params):
    """Split into train, validation and test sets.

    The validation set is used to compare models (continuous training), so the
    test set is never used to choose a model and gives an honest final score.
    stratify keeps the same good/not-good ratio in every set.
    """
    seed = params["random_state"]
    rest, test = train_test_split(df, test_size=params["test_size"],
                                  random_state=seed, stratify=df["label"])
    # validation_size is a share of the whole dataset, so rescale it to the rest
    val_share = params["validation_size"] / (1 - params["test_size"])
    train, val = train_test_split(rest, test_size=val_share,
                                  random_state=seed, stratify=rest["label"])
    return train, val, test


def main():
    params = json.load(open("params.json"))
    df = pd.read_csv(RAW_FILE)
    validate(df)
    df = clean(df, params["good_quality_threshold"])
    train, val, test = split(df, params)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    val.to_csv(OUT_DIR / "validation.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    # A fingerprint of the raw data, so we can tell later which data a model used.
    data_hash = hashlib.sha256(RAW_FILE.read_bytes()).hexdigest()[:12]
    (OUT_DIR / "data_version.txt").write_text(data_hash)

    print(f"Clean rows: {len(df)}  train: {len(train)}  validation: {len(val)}  test: {len(test)}")
    print(f"Good wines: {df['label'].mean():.1%}  data version: {data_hash}")


if __name__ == "__main__":
    main()
