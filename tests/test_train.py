"""Data checks and threshold-selection hygiene (small synthetic data and a small model: fast)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train as T  # noqa: E402


def synth(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in T.FEATURES_A + T.FEATURES_B})
    df["id"] = np.arange(n) + 1000
    df[T.LABEL] = (df["eccentricity"] + 0.5 * rng.normal(size=n)) > 0.8
    return df


def write(df, tmp_path):
    p = tmp_path / "a.csv"
    df.to_csv(p, index=False)
    return p


def test_duplicate_ids_rejected(tmp_path):
    df = synth()
    df.loc[5, "id"] = df.loc[4, "id"]
    with pytest.raises(ValueError, match="duplicate"):
        T.load_checked(write(df, tmp_path))


def test_missing_labels_dropped_not_turned_true(tmp_path):
    df = synth().astype({T.LABEL: object})
    df.loc[[1, 2, 3], T.LABEL] = np.nan              # astype(bool) at HEAD would make these True
    d, y, info = T.load_checked(write(df, tmp_path))
    assert info["rows_missing_label"] == 3 and len(d) == len(df) - 3
    assert y.sum() == synth()[T.LABEL].drop(index=[1, 2, 3]).sum()


def test_bad_label_values_rejected(tmp_path):
    df = synth().astype({T.LABEL: object})
    df.loc[0, T.LABEL] = "maybe"
    with pytest.raises(ValueError, match="unrecognised"):
        T.load_checked(write(df, tmp_path))


def test_single_class_rejected(tmp_path):
    df = synth()
    df[T.LABEL] = False
    with pytest.raises(ValueError, match="one class"):
        T.load_checked(write(df, tmp_path))


class Spy(BaseEstimator, ClassifierMixin):
    """Records the row ids it is fitted on; predicts 0.5 for everything."""
    seen = []

    def fit(self, X, y):
        Spy.seen.append(set(X["id"]))
        self.classes_ = np.array([False, True])
        return self

    def predict_proba(self, X):
        return np.full((len(X), 2), 0.5)


def test_oof_rows_never_predicted_by_a_model_that_saw_them():
    df = synth(100)
    Spy.seen = []
    X = df[["id"]]
    p = T.oof_proba(Spy(), X, df[T.LABEL], folds=5, repeats=2)
    assert len(Spy.seen) == 10 and np.allclose(p, 0.5)
    for fitted in Spy.seen:                          # each fit leaves out ~20 rows ...
        assert 75 <= len(fitted) <= 85
    # ... and every row is left out exactly once per repeat
    left_out = [set(df["id"]) - s for s in Spy.seen]
    for r in range(2):
        ids = [i for s in left_out[5 * r:5 * r + 5] for i in s]
        assert sorted(ids) == sorted(df["id"])


def test_choose_threshold_maximises_f1():
    y = np.array([0, 0, 0, 1, 1, 1, 0, 1], bool)
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.6, 0.7, 0.65, 0.9])
    c = T.choose_threshold(y, p)
    assert c["threshold"] == pytest.approx(0.35) and c["f1"] == pytest.approx(2 * 0.8 * 1.0 / 1.8)


def test_threshold_uses_training_rows_only(tmp_path, monkeypatch):
    df = synth(400)
    path = write(df, tmp_path)
    small = lambda: make_pipeline(SimpleImputer(), RandomForestClassifier(n_estimators=20, random_state=0))
    monkeypatch.setattr(T, "model_a_pipeline", small)
    seen = []
    real = T.choose_threshold
    monkeypatch.setattr(T, "choose_threshold", lambda y, p: (seen.append(set(pd.Series(y).index)), real(y, p))[1])
    out = tmp_path / "out"
    T.main(["--data", str(path), "--out", str(out), "--folds", "3", "--repeats", "1"])
    d, y, _ = T.load_checked(path)
    _, idx_te = train_test_split(d.index, test_size=0.2, stratify=y, random_state=T.SEED)
    assert seen and not seen[0] & set(idx_te)        # first call: the main threshold, training rows only
    info = json.loads((out / "model_a_threshold.json").read_text())
    assert set(info) >= {"chosen", "test_at_0.5", "test_at_chosen", "nested_cv", "note"}
    assert len(info["nested_cv"]["folds"]) == 3
    assert (out / "model_a_pr_curve.png").exists() and "impact probability" in info["note"]
