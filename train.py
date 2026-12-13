"""Train two hazardous-asteroid classifiers on asteroids.csv.

Model A: random forest on close-approach and orbit-shape features only
         (MOID, absolute magnitude H and diameter are excluded on purpose).
Model B: depth-2 decision tree on MOID and H only (checks NASA's PHA rule).

Model A is reported at the default 0.5 threshold and at a threshold chosen from out-of-fold
probabilities on the training rows only (the test labels are never used to choose it). Nested
cross-validation estimates how well that whole procedure (fit + threshold choice) generalises.
The label is NASA's "potentially hazardous" flag (an orbit/size rule), not an impact probability.

Usage:  python train.py [--out outputs] [--repeats 2] [--folds 5]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

PINK, INK, GREY = "#E8447A", "#3A1C2B", "#C9BFC4"
SEED = 42
OUT = Path("outputs")

FEATURES_A = ["closest_miss_au", "fastest_velocity_km_s", "eccentricity", "inclination_deg",
              "semi_major_axis_au", "perihelion_distance_au", "aphelion_distance_au",
              "orbital_period_days"]
FEATURES_B = ["moid_au", "absolute_magnitude_h"]
LEAKY = {"moid_au", "absolute_magnitude_h", "diameter_min_km", "diameter_max_km"}
LABEL = "is_hazardous"


# Accepted spellings of the label (case and surrounding spaces ignored). Numbers 0/1 may arrive
# as 0.0/1.0 when pandas reads an integer column that has a missing value.
LABEL_VALUES = {"true": True, "false": False, "yes": True, "no": False,
                "1": True, "0": False, "1.0": True, "0.0": False}


def normalise_ids(raw: pd.Series) -> pd.Series:
    """Asteroid ids as canonical text: surrounding spaces removed and whole numbers written
    without a decimal part, so 2000433, "2000433" and 2000433.0 are the same id. Missing,
    blank and whitespace-only ids are an error (they would undermine the duplicate and
    train/test overlap checks)."""
    s = raw.map(lambda v: None if pd.isna(v) else str(v).strip())
    s = s.map(lambda v: v[:-2] if v is not None and v.endswith(".0") and v[:-2].lstrip("-").isdigit() else v)
    bad = s.isna() | (s == "")
    if bad.any():
        raise ValueError(f"{int(bad.sum())} missing or blank asteroid id(s), at data row(s) "
                         f"{(np.flatnonzero(bad.to_numpy())[:5] + 2).tolist()} (file line numbers)")
    return s


def normalise_labels(raw: pd.Series) -> pd.Series:
    """True/False/None per row. None = missing label. Anything not in LABEL_VALUES is an error."""
    lab = raw.map(lambda v: None if pd.isna(v) else LABEL_VALUES.get(str(v).strip().lower(), "bad"))
    bad = lab.map(lambda v: isinstance(v, str))
    if bad.any():
        raise ValueError(f"unrecognised label values: {sorted(raw[bad].astype(str).unique())[:5]} "
                         f"(accepted: {sorted(LABEL_VALUES)})")
    return lab


def load_checked(path) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Read the table and check it: required columns, ids present and unique (after
    normalise_ids), labels that are really True/False (a missing label is dropped and counted,
    never read as either class), and both classes present."""
    df = pd.read_csv(path, dtype={"id": "string", LABEL: "string"})
    need = ["id", LABEL] + FEATURES_A + FEATURES_B
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df["id"] = normalise_ids(df["id"])
    dup = df["id"][df["id"].duplicated()].unique().tolist()
    if dup:
        raise ValueError(f"{len(dup)} duplicate asteroid id(s), e.g. {dup[:5]}")
    lab = normalise_labels(df[LABEL])
    keep = lab.notna()
    info = {"rows_read": int(len(df)), "rows_missing_label": int((~keep).sum())}
    df = df[keep].reset_index(drop=True)
    y = lab[keep].astype(bool).reset_index(drop=True)
    if y.nunique() < 2:
        only = str(y.iloc[0]) if len(y) else "no rows"
        raise ValueError(f"only one class present ({only}); a classifier cannot be trained")
    return df, y, info


def check_fold_sizes(y, folds: int, test_size: float = 0.2):
    """Nested CV splits the outer-training rows again into `folds`; every split needs at least one
    member of each class per fold. Fail early with a clear message instead of deep in sklearn."""
    n_min = int(min(y.sum(), (~y).sum()))
    inner = int(n_min * (1 - test_size) * (folds - 1) / folds)       # smallest class in an inner CV
    if folds < 2:
        raise ValueError(f"--folds must be at least 2 (got {folds})")
    if inner < folds:
        raise ValueError(f"the smaller class has {n_min} rows; {folds}-fold nested cross-validation needs "
                         f"about {int(np.ceil(folds * folds / ((folds - 1) * (1 - test_size))))} or more")


def model_a_pipeline(seed=SEED):
    # The imputer is part of the pipeline, so in every CV fold it is fitted on that fold's training rows only.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=400, class_weight="balanced", min_samples_leaf=2,
                               random_state=seed, n_jobs=-1))


def seed_sensitivity(df, y, seeds, folds=5, repeats=2, make_model=None):
    """How much Model A's results move with the random seed. For each seed s the whole procedure
    is repeated with nothing tuned on test rows:
      split_and_model: new stratified 80/20 split (seed s), forest seed s, out-of-fold threshold
                       from that split's training rows (fold seeds s, s+1), scored on its test rows;
      model_only:      the benchmark seed-42 split, forest seed s, threshold from its training rows.
    The seed-42 benchmark itself is reported separately and is not changed by this study."""
    make_model = make_model or model_a_pipeline
    X = df[FEATURES_A]
    split42 = train_test_split(df.index, test_size=0.2, stratify=y, random_state=SEED)
    runs = {"split_and_model": [], "model_only": []}
    for s in seeds:
        for kind, (tr, te) in (("split_and_model", train_test_split(df.index, test_size=0.2, stratify=y, random_state=s)),
                               ("model_only", split42)):
            assert not set(df.loc[tr, "id"]) & set(df.loc[te, "id"])
            p_oof = oof_proba(make_model(s), X.loc[tr], y[tr], folds, repeats, seed=s)
            thr = choose_threshold(y[tr], p_oof)["threshold"]
            p = clone(make_model(s)).fit(X.loc[tr], y[tr]).predict_proba(X.loc[te])[:, 1]
            runs[kind].append({"seed": s, "chosen_threshold": round(thr, 4),
                               "average_precision": round(float(average_precision_score(y[te], p)), 4),
                               "at_0.5": scores(y[te], p, 0.5), "at_chosen": scores(y[te], p, thr)})
    summary = {}
    for kind, rows in runs.items():
        out = {}
        for key, get in (("chosen_threshold", lambda r: r["chosen_threshold"]), ("average_precision", lambda r: r["average_precision"]),
                         *[(f"{at}_{m}", (lambda at, m: lambda r: r[at][m])(at, m)) for at in ("at_0.5", "at_chosen")
                           for m in ("precision", "recall", "f1")],
                         *[(f"{at}_{c}", (lambda at, c: lambda r: r[at]["confusion"][c])(at, c)) for at in ("at_0.5", "at_chosen")
                           for c in ("fp", "fn")]):
            v = np.array([get(r) for r in rows], float)
            out[key] = {"mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0,
                        "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
        summary[kind] = out
    return {"seeds": list(seeds), "folds": folds, "repeats": repeats, "runs": runs, "summary": summary,
            "note": "Sensitivity only: no setting was tuned on test rows; the seed-42 benchmark is unchanged."}


def oof_proba(model, X, y, folds=5, repeats=2, seed=SEED):
    """Out-of-fold probabilities: each row is predicted by a model that never saw it. With repeats,
    the folds are reshuffled (fixed seeds) and the probabilities averaged."""
    X, y = X.reset_index(drop=True), pd.Series(np.asarray(y, bool))
    p = np.zeros(len(y))
    for r in range(repeats):
        for tr, va in StratifiedKFold(folds, shuffle=True, random_state=seed + r).split(X, y):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            p[va] += m.predict_proba(X.iloc[va])[:, 1]
    return p / repeats


def choose_threshold(y, p):
    """Threshold that maximises F1 on (out-of-fold) probabilities."""
    prec, rec, thr = precision_recall_curve(np.asarray(y, bool), p)
    f1 = np.where(prec[:-1] + rec[:-1] > 0, 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12), 0)
    k = int(np.argmax(f1))
    return {"threshold": float(thr[k]), "precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k])}


def scores(y, p, thr):
    yhat = p >= thr
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[False, True]).ravel()
    return {"threshold": round(float(thr), 4), "precision": round(precision_score(y, yhat, zero_division=0), 4),
            "recall": round(recall_score(y, yhat, zero_division=0), 4), "f1": round(f1_score(y, yhat, zero_division=0), 4),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def nested_cv(model, X, y, folds=5, repeats=2, seed=SEED):
    """Outer folds score the whole procedure: fit on the outer-training rows, choose the threshold
    from inner out-of-fold probabilities on those rows only, then score the outer-test rows."""
    X, y = X.reset_index(drop=True), pd.Series(np.asarray(y, bool))
    rows = []
    for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed + 100).split(X, y)):
        thr = choose_threshold(y.iloc[tr], oof_proba(model, X.iloc[tr], y.iloc[tr], folds, repeats, seed))["threshold"]
        p = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
        rows.append({"fold": k, "average_precision": float(average_precision_score(y.iloc[te], p)),
                     "at_0.5": scores(y.iloc[te], p, 0.5), "at_chosen": scores(y.iloc[te], p, thr)})
    summ = {}
    for key in ("at_0.5", "at_chosen"):
        for m in ("threshold", "precision", "recall", "f1"):
            v = np.array([r[key][m] for r in rows])
            summ[f"{key}_{m}"] = {"mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4)}
    ap = np.array([r["average_precision"] for r in rows])
    summ["average_precision"] = {"mean": round(float(ap.mean()), 4), "sd": round(float(ap.std(ddof=1)), 4)}
    return {"outer_folds": folds, "inner_repeats": repeats, "folds": rows, "summary": summ}


def report(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    print(f"\n{name}")
    print(f"  hazardous precision {p:.3f}   recall {r:.3f}")
    print("  confusion matrix (rows = true, cols = predicted)")
    print("                 safe  hazardous")
    print(f"    safe       {tn:6d} {fp:10d}")
    print(f"    hazardous  {fn:6d} {tp:10d}")
    return {"precision": round(p, 4), "recall": round(r, 4),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def tree_rules(tree, names):
    t = tree.tree_
    rules = []
    for node in range(t.node_count):
        if t.children_left[node] != t.children_right[node]:
            rules.append({"node": node, "feature": names[t.feature[node]],
                          "threshold": round(float(t.threshold[node]), 4)})
    return rules


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--data", default="asteroids.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed-study", default="", help="comma-separated seeds, e.g. 7,17,42,77,99: write "
                    "model_a_seed_sensitivity.json (the seed-42 benchmark is unchanged)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    df, y, data_info = load_checked(args.data)
    check_fold_sizes(y, args.folds)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Asteroids: {len(df)} (rows with a missing label dropped: {data_info['rows_missing_label']})")
    print("Class balance:")
    print(f"  hazardous     {y.sum():5d} ({y.mean():.1%})")
    print(f"  not hazardous {(~y).sum():5d} ({1 - y.mean():.1%})")

    assert not (set(FEATURES_A) & LEAKY), "a leaky feature slipped into Model A"
    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, stratify=y, random_state=SEED)
    print(f"\nStratified split: {len(idx_tr)} train / {len(idx_te)} test "
          f"({y[idx_te].sum()} hazardous in test)")

    # Model A: the real challenge.
    print(f"Model A features: {FEATURES_A}")
    assert not set(df.loc[idx_tr, "id"]) & set(df.loc[idx_te, "id"]), "an asteroid is in both train and test"
    model_a = model_a_pipeline()
    model_a.fit(df.loc[idx_tr, FEATURES_A], y[idx_tr])
    res_a = report("Model A - random forest (no MOID / H / diameter), threshold 0.5",
                   y[idx_te], model_a.predict(df.loc[idx_te, FEATURES_A]))

    # Threshold for Model A from out-of-fold probabilities on the TRAINING rows only.
    p_oof = oof_proba(model_a_pipeline(), df.loc[idx_tr, FEATURES_A], y[idx_tr], args.folds, args.repeats)
    chosen = choose_threshold(y[idx_tr], p_oof)
    p_te = model_a.predict_proba(df.loc[idx_te, FEATURES_A])[:, 1]
    print(f"\nModel A threshold chosen from out-of-fold training probabilities (max F1, "
          f"{args.folds} folds x {args.repeats} repeats): {chosen['threshold']:.3f}")
    at_chosen = scores(y[idx_te], p_te, chosen["threshold"])
    c = at_chosen["confusion"]
    print(f"  test set at {chosen['threshold']:.3f}: precision {at_chosen['precision']:.3f}  recall {at_chosen['recall']:.3f}"
          f"  F1 {at_chosen['f1']:.3f}   TP {c['tp']}  FN {c['fn']}  FP {c['fp']}  TN {c['tn']}")
    ap_te, ap_oof = average_precision_score(y[idx_te], p_te), average_precision_score(y[idx_tr], p_oof)
    print(f"  average precision: test {ap_te:.3f}, out-of-fold training {ap_oof:.3f} (base rate {y.mean():.3f})")
    print("  nested cross-validation of the whole procedure (fit + threshold choice) ...")
    nested = nested_cv(model_a_pipeline(), df[FEATURES_A], y, args.folds, args.repeats)
    s = nested["summary"]
    print(f"  nested CV: AP {s['average_precision']['mean']:.3f} +/- {s['average_precision']['sd']:.3f}; "
          f"at chosen thresholds recall {s['at_chosen_recall']['mean']:.3f} +/- {s['at_chosen_recall']['sd']:.3f}, "
          f"precision {s['at_chosen_precision']['mean']:.3f} +/- {s['at_chosen_precision']['sd']:.3f}")
    threshold_info = {"method": "max F1 on out-of-fold probabilities of the training rows (test labels unused)",
                      "folds": args.folds, "repeats": args.repeats, "chosen": chosen,
                      "test_at_0.5": scores(y[idx_te], p_te, 0.5), "test_at_chosen": at_chosen,
                      "test_average_precision": round(float(ap_te), 4),
                      "oof_average_precision": round(float(ap_oof), 4), "base_rate": round(float(y.mean()), 4),
                      "nested_cv": nested,
                      "note": "Model A ranks asteroids for NASA's PHA label; it is not an impact probability."}
    (out / "model_a_threshold.json").write_text(json.dumps(threshold_info, indent=2))
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for yy, pp, lab, col in ((y[idx_tr], p_oof, f"out-of-fold, training rows (AP {ap_oof:.3f})", INK),
                             (y[idx_te], p_te, f"test rows (AP {ap_te:.3f})", PINK)):
        pr, rc, _ = precision_recall_curve(yy, pp)
        ax.plot(rc, pr, color=col, lw=2, label=lab)
    ax.scatter([at_chosen["recall"]], [at_chosen["precision"]], color=PINK, zorder=3, label=f"test at {chosen['threshold']:.3f}")
    ax.axhline(y.mean(), color=GREY, ls="--", lw=1, label="base rate")
    ax.set(xlabel="Recall (hazardous)", ylabel="Precision (hazardous)", title="Model A precision-recall", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False, labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "model_a_pr_curve.png", dpi=150)
    plt.close(fig)

    # Model B: the rule check.
    print(f"\nModel B features: {FEATURES_B}")
    b_tr = df.loc[idx_tr, FEATURES_B].notna().all(axis=1)
    b_te = df.loc[idx_te, FEATURES_B].notna().all(axis=1)
    tr_b, te_b = idx_tr[b_tr.to_numpy()], idx_te[b_te.to_numpy()]
    model_b = DecisionTreeClassifier(max_depth=2, random_state=SEED)
    model_b.fit(df.loc[tr_b, FEATURES_B], y[tr_b])
    res_b = report("Model B - decision tree, depth 2 (MOID + H)",
                   y[te_b], model_b.predict(df.loc[te_b, FEATURES_B]))
    rules = tree_rules(model_b, FEATURES_B)
    print("  split thresholds:")
    for r in rules:
        print(f"    node {r['node']}: {r['feature']} <= {r['threshold']}")

    # NASA's published rule applied directly, as a reference.
    rule = (df["moid_au"] <= 0.05) & (df["absolute_magnitude_h"] <= 22.0)
    agree = float((rule == y).mean())
    print(f"\nNASA rule (MOID <= 0.05 au and H <= 22.0) agrees with the label on {agree:.2%} of rows")

    # Feature importance for Model A.
    rf = model_a[-1]
    imp = pd.Series(rf.feature_importances_, index=FEATURES_A).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(imp.index, imp.values, color=PINK)
    ax.set(xlabel="Mean decrease in impurity", title="Model A feature importance")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=150)
    plt.close(fig)

    # MOID vs H scatter.
    fig, ax = plt.subplots(figsize=(8, 5.5))
    safe, haz = df[~y], df[y]
    ax.scatter(safe["moid_au"], safe["absolute_magnitude_h"], s=6, color=GREY, alpha=0.6,
               label=f"Not hazardous ({len(safe)})")
    ax.scatter(haz["moid_au"], haz["absolute_magnitude_h"], s=9, color=PINK, alpha=0.85,
               label=f"Potentially hazardous ({len(haz)})")
    ax.axvline(0.05, color=INK, ls="--", lw=1)
    ax.axhline(22.0, color=INK, ls="--", lw=1)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(left=0)
    ax.invert_yaxis()  # brighter (bigger) objects at the top
    ax.set(xlabel="MOID (au, symlog scale)", ylabel="Absolute magnitude H (lower = bigger)",
           title="NASA PHA rule: MOID <= 0.05 au and H <= 22.0")
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "moid_vs_h.png", dpi=150)
    plt.close(fig)

    metrics = {"n_asteroids": int(len(df)), "n_hazardous": int(y.sum()),
               "hazardous_share": round(float(y.mean()), 4),
               "model_a": {"features": FEATURES_A, **res_a},
               "model_b": {"features": FEATURES_B, "rules": rules, **res_b},
               "nasa_rule_agreement": round(agree, 4), "seed": SEED, "data_checks": data_info}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved charts and metrics to {out}/ (threshold study in model_a_threshold.json)")

    if args.seed_study:
        seeds = [int(s) for s in args.seed_study.split(",") if s.strip()]
        print(f"\nSeed sensitivity of Model A over seeds {seeds} ...")
        sens = seed_sensitivity(df, y, seeds, args.folds, args.repeats)
        (out / "model_a_seed_sensitivity.json").write_text(json.dumps(sens, indent=2))
        for kind, sm in sens["summary"].items():
            print(f"  {kind}: threshold {sm['chosen_threshold']['mean']:.3f} +/- {sm['chosen_threshold']['sd']:.3f}; "
                  f"at chosen: recall {sm['at_chosen_recall']['mean']:.3f} +/- {sm['at_chosen_recall']['sd']:.3f}, "
                  f"precision {sm['at_chosen_precision']['mean']:.3f} +/- {sm['at_chosen_precision']['sd']:.3f}; "
                  f"AP {sm['average_precision']['mean']:.3f} +/- {sm['average_precision']['sd']:.3f}")


if __name__ == "__main__":
    main()
