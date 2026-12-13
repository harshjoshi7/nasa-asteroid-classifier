"""Asteroid ids, label spellings, fold sizes and the seed-sensitivity study (synthetic data only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import train as T  # noqa: E402


def synth(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in T.FEATURES_A + T.FEATURES_B})
    df["id"] = np.arange(n) + 2000000
    df[T.LABEL] = (df["eccentricity"] + 0.5 * rng.normal(size=n)) > 0.8
    return df


def load_text(tmp_path, df):
    p = tmp_path / "a.csv"
    df.to_csv(p, index=False)
    return T.load_checked(p)


# ----------------------------------------------------------------------------- ids
@pytest.mark.parametrize("bad", [np.nan, "", "   ", "\t"])
def test_missing_or_blank_id_rejected(tmp_path, bad):
    df = synth().astype({"id": object})
    df.loc[7, "id"] = bad                                         # Codex: one missing id was accepted
    with pytest.raises(ValueError, match="1 missing or blank asteroid id.*\\[9\\]"):
        load_text(tmp_path, df)


@pytest.mark.parametrize("a, b", [(2000433, "2000433.0"), ("2000433", " 2000433 "), (2000433, 2000433.0)])
def test_equivalent_ids_in_other_types_are_duplicates(tmp_path, a, b):
    df = synth().astype({"id": object})
    df.loc[3, "id"], df.loc[4, "id"] = a, b
    with pytest.raises(ValueError, match="duplicate asteroid id.*2000433"):
        load_text(tmp_path, df)


def test_ids_normalised_and_overlap_check_sees_them(tmp_path):
    df = synth().astype({"id": object})
    df.loc[0, "id"] = " 2000000.0 "
    d, y, info = load_text(tmp_path, df)
    assert d.loc[0, "id"] == "2000000" and d["id"].is_unique


@pytest.mark.parametrize("col", ["id", T.LABEL, "eccentricity", "moid_au"])
def test_missing_required_column(tmp_path, col):
    with pytest.raises(ValueError, match=f"missing columns: \\['{col}'\\]"):
        load_text(tmp_path, synth().drop(columns=[col]))


# -------------------------------------------------------------------------- labels
def test_numeric_labels_with_a_missing_value(tmp_path):
    """Codex: 0/1 labels with one gap are read by pandas as 0.0/1.0 and were all rejected."""
    df = synth()
    lab = df[T.LABEL].astype(int).astype(object)
    lab[10] = np.nan
    df[T.LABEL] = lab
    d, y, info = load_text(tmp_path, df)
    assert info["rows_missing_label"] == 1 and len(y) == 299
    assert y.sum() == synth()[T.LABEL].drop(index=10).sum()


@pytest.mark.parametrize("values", [
    [True, False], [1, 0], [1.0, 0.0], ["TRUE", "false"], ["Yes", " no "], ["1", "0.0"], [True, "0", 1.0, "no"]])
def test_supported_label_spellings(tmp_path, values):
    df = synth(40)
    df[T.LABEL] = [values[i % len(values)] for i in range(40)]
    d, y, info = load_text(tmp_path, df)
    want = [T.LABEL_VALUES[str(values[i % len(values)]).strip().lower()] for i in range(40)]
    assert y.tolist() == want and info["rows_missing_label"] == 0


@pytest.mark.parametrize("bad", [2, -1, 0.5, "maybe", "hazardous", "1.5", "t"])
def test_unsupported_label_values_rejected(tmp_path, bad):
    df = synth().astype({T.LABEL: object})
    df.loc[5, T.LABEL] = bad
    with pytest.raises(ValueError, match="unrecognised label values"):
        load_text(tmp_path, df)


def test_bool_labels_read_from_csv(tmp_path):
    d, y, info = load_text(tmp_path, synth())
    assert y.dtype == bool and y.sum() == synth()[T.LABEL].sum()


def test_single_class_after_dropping_missing(tmp_path):
    df = synth().astype({T.LABEL: object})
    df.loc[df[T.LABEL] == True, T.LABEL] = np.nan                # noqa: E712
    with pytest.raises(ValueError, match="only one class"):
        load_text(tmp_path, df)


def test_all_labels_missing(tmp_path):
    df = synth().astype({T.LABEL: object})
    df[T.LABEL] = np.nan
    with pytest.raises(ValueError, match="only one class present \\(no rows\\)"):
        load_text(tmp_path, df)


# ---------------------------------------------------------------------- fold sizes
def test_too_few_examples_for_the_folds(tmp_path):
    df = synth(200)
    df[T.LABEL] = False
    df.loc[:4, T.LABEL] = True                                    # 5 hazardous rows: too few for 5 x 5 folds
    df.to_csv(tmp_path / "x.csv", index=False)
    with pytest.raises(ValueError, match="smaller class has 5 rows; 5-fold"):
        T.main(["--data", str(tmp_path / "x.csv"), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()                        # stops before writing anything
    y = pd.Series([True] * 40 + [False] * 160)
    T.check_fold_sizes(y, 5)                                      # 40 is enough for 5 x 5
    with pytest.raises(ValueError):
        T.check_fold_sizes(y, 1)


# --------------------------------------------------------------- seed sensitivity
def small(seed=42):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=15, class_weight="balanced", random_state=seed, n_jobs=1))


def test_seed_sensitivity_structure_and_benchmark_split():
    df = synth(400)
    df["id"] = df["id"].astype(str)
    y = df[T.LABEL].astype(bool)
    s = T.seed_sensitivity(df, y, [7, 42], folds=3, repeats=1, make_model=small)
    assert [r["seed"] for r in s["runs"]["split_and_model"]] == [7, 42]
    for kind in ("split_and_model", "model_only"):
        for r in s["runs"][kind]:
            c = r["at_chosen"]["confusion"]
            assert sum(c.values()) == 80                          # 20 % test rows each time
            assert 0 < r["chosen_threshold"] < 1
        assert set(s["summary"][kind]) >= {"chosen_threshold", "average_precision", "at_chosen_recall", "at_0.5_fp", "at_chosen_fn"}
    # seed 42 in both studies uses the benchmark split and forest seed: identical results
    assert s["runs"]["split_and_model"][1] == s["runs"]["model_only"][1]
    # other seeds give a different split, so the scored rows differ
    assert s["runs"]["split_and_model"][0] != s["runs"]["model_only"][0]
