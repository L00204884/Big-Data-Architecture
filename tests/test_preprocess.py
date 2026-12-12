"""Unit tests for data validation, cleaning, splitting and the CT promotion rule."""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from compare import should_promote, validation_f1
from preprocess import FEATURES, clean, split, validate

PARAMS = {"test_size": 0.2, "validation_size": 0.2, "random_state": 42}


def make_df(rows=1200, quality=6):
    data = {name: [1.0] * rows for name in FEATURES}
    data["quality"] = [quality] * rows
    return pd.DataFrame(data)


def random_labelled_data(rows=100):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((rows, len(FEATURES))), columns=FEATURES)
    df["label"] = rng.integers(0, 2, rows)
    return df


def test_validate_accepts_good_data():
    validate(make_df())  # should not raise


def test_validate_rejects_missing_column():
    with pytest.raises(ValueError):
        validate(make_df().drop(columns=["alcohol"]))


def test_validate_rejects_negative_values():
    df = make_df()
    df.loc[0, "pH"] = -1
    with pytest.raises(ValueError):
        validate(df)


def test_clean_creates_label_and_removes_duplicates():
    df = pd.concat([make_df(1, quality=7), make_df(1, quality=7), make_df(1, quality=5)])
    df.iloc[2, 0] = 2.0  # make the third row different from the first two
    cleaned = clean(df, good_threshold=7)
    assert len(cleaned) == 2                      # one duplicate removed
    assert sorted(cleaned["label"]) == [0, 1]     # quality 7 -> 1, quality 5 -> 0


def test_split_is_60_20_20_with_no_shared_rows():
    df = random_labelled_data(rows=100)
    train, val, test = split(df, PARAMS)
    assert (len(train), len(val), len(test)) == (60, 20, 20)
    assert not set(train.index) & set(val.index)
    assert not set(train.index) & set(test.index)
    assert not set(val.index) & set(test.index)


def test_promote_when_no_production_model():
    assert should_promote(0.5, None, min_gain=0.01)


def test_promote_only_if_better_by_min_gain():
    assert should_promote(0.60, 0.55, min_gain=0.01)
    assert should_promote(0.56, 0.55, min_gain=0.01)          # exactly the minimum gain
    assert not should_promote(0.555, 0.55, min_gain=0.01)     # gain too small
    assert not should_promote(0.50, 0.55, min_gain=0.01)      # worse


def test_validation_f1_scores_a_saved_model(tmp_path):
    data = random_labelled_data()
    model_file = tmp_path / "model.pkl"
    model = RandomForestClassifier(n_estimators=5, random_state=0)
    joblib.dump(model.fit(data[FEATURES], data["label"]), model_file)
    assert 0 <= validation_f1(model_file, data) <= 1
