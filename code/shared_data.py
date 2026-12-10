"""
loads the shared tables with their saved folds and run a method over them in the common results format.

Usage:

    from shared_data import load_table, iter_folds, run_method

Everything a method needs comes from three places in shared-data/:
    synthetic/*.csv, bioresponse/*.csv(.gz)   the tables (first column y, then x0, x1, ...)
    folds/<table>.csv                          fold id 0-4 for every row (stratified, seed 503)
    manifest_addon.csv                         n, p, pos_label, true / linear / quadratic /
                                               interaction columns for every table

The following enforced so results from all three members line up:
  * folds come from folds/<table>.csv, never from a new StratifiedKFold call
  * pos_label comes from the manifest, never typed in (it is 1 in every table)
  * the scaler is fit on the training fold only, then applied to the test fold
  * every method is refit with logistic regression AND a random forest
  * one row per (table, fold, classifier, split) with the same columns for everyone
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler

SEED = 503
DATA_DIR = Path("shared-data")


LINEAR_MAIN = ["synth_p500_bal", "synth_p500_min20", "synth_p500_min05",
               "synth_p30_bal", "synth_p30_min20", "synth_p30_min05"]
LINEAR_ADDON = ["synth_p500_min01_n2000",                      # 1%, n = 2000
                "synth_p500_red20_min20", "synth_p500_red20_min05"]  # correlated copies
NONLINEAR = ["synth_nl_p500_bal", "synth_nl_p500_min20", "synth_nl_p500_min05",
             "synth_nl_p30_bal", "synth_nl_p30_min20", "synth_nl_p30_min05"]
BIORESPONSE = ["bioresponse_bal_n1807", "bioresponse_min20_y1", "bioresponse_min05_y1"]

ALL_TABLES = LINEAR_MAIN + LINEAR_ADDON + NONLINEAR + BIORESPONSE
BALANCED = [t for t in ALL_TABLES if t.endswith("_bal") or "_bal_" in t] 

EXCLUDED = {
    "synth_p500_min01": "only 4 minority rows; one test fold has none. "
                        "Use synth_p500_min01_n2000.",
    "bioresponse_min20": "old design with minority y=0. Use bioresponse_min20_y1.",
    "bioresponse_min05": "old design with minority y=0. Use bioresponse_min05_y1.",
    "bioresponse_bal_n2141": "old design with minority y=0. Use bioresponse_bal_n1807.",
    "bioresponse_full": "cite it for the original class counts only. "
                        "Use bioresponse_bal_n1807 for the balanced condition.",
}


# ------------------------------------------------------------- loading
def _manifest(data_dir):
    m = pd.read_csv(Path(data_dir) / "manifest_addon.csv")
    m["table"] = m["file"].map(lambda f: Path(f).name.replace(".csv.gz", "")
                               .replace(".csv", ""))
    return m.set_index("table")


def load_table(name, data_dir=DATA_DIR):
    """Load one table.

    Returns (X, y, info):
      X     float array (n, p), NOT standardized
      y     int array (n,)
      info  dict: name, file, n, p, pos_label, minority_rate, columns,
            true_idx, linear_idx, quadratic_idx, interaction_idx (sets of column
            indices; empty for Bioresponse, where the true columns are unknown)
    """
    if name in EXCLUDED:
        raise ValueError(f"{name} is excluded: {EXCLUDED[name]}")
    data_dir = Path(data_dir)
    m = _manifest(data_dir)
    if name not in m.index:
        raise KeyError(f"{name} is not in manifest_addon.csv. "
                       "Run generate_addon_data.py first.")
    row = m.loc[name]
    df = pd.read_csv(data_dir / row["file"])
    cols = list(df.columns[1:])
    y = df["y"].to_numpy().astype(int)
    X = df[cols].to_numpy(dtype=float)

    def idx(key):
        return {cols.index(c) for c in json.loads(row[key])}

    info = dict(name=name, file=row["file"], n=len(y), p=X.shape[1],
                pos_label=int(row["pos_label"]),
                minority_rate=float(row["minority_rate"]), columns=cols,
                true_idx=idx("true_cols"), linear_idx=idx("linear_cols"),
                quadratic_idx=idx("quadratic_cols"),
                interaction_idx=idx("interaction_cols"))
    return X, y, info


def load_folds(name, n_rows, data_dir=DATA_DIR):
    """Fold id (0-4) for every row of a table, checked against the table size."""
    f = pd.read_csv(Path(data_dir) / "folds" / f"{name}.csv")
    if len(f) != n_rows or not np.array_equal(f["row"].to_numpy(), np.arange(n_rows)):
        raise ValueError(f"folds/{name}.csv does not match the table "
                         f"({len(f)} fold rows vs {n_rows} data rows)")
    return f["fold"].to_numpy()


def iter_folds(name, data_dir=DATA_DIR):
    """Yield (fold, X_train, y_train, X_test, y_test, info) for the 5 saved folds.
    X is raw: fit any scaler on X_train only."""
    X, y, info = load_table(name, data_dir)
    folds = load_folds(name, len(y), data_dir)
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        yield k, X[tr], y[tr], X[te], y[te], info


# ------------------------------------------------------------- scoring
def proba_pos(clf, X, pos_label):
    """P(y = pos_label | x): the predict_proba column where classes_ == pos_label."""
    return clf.predict_proba(X)[:, np.flatnonzero(clf.classes_ == pos_label)[0]]


def metrics(y_true, p_pos, y_pred, pos_label):
    has_pos = np.any(y_true == pos_label)
    return dict(
        pr_auc=average_precision_score(y_true == pos_label, p_pos) if has_pos else np.nan,
        f1_minority=f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        accuracy=accuracy_score(y_true, y_pred))


def recovery(selected, info):
    """Counts of selected columns in each known group (NaN when unknown)."""
    S = set(int(j) for j in selected)
    if not info["true_idx"]:
        return dict(true_pos=np.nan, false_pos=np.nan, tp_linear=np.nan,
                    tp_quadratic=np.nan, tp_interaction=np.nan)
    out = dict(true_pos=len(S & info["true_idx"]), false_pos=len(S - info["true_idx"]),
               tp_linear=len(S & info["linear_idx"]))
    nonlinear = bool(info["quadratic_idx"] or info["interaction_idx"])
    out["tp_quadratic"] = len(S & info["quadratic_idx"]) if nonlinear else np.nan
    out["tp_interaction"] = len(S & info["interaction_idx"]) if nonlinear else np.nan
    return out


# ------------------------------------------------------------- default classifiers
def make_lr(class_weight=None, C=np.inf):
    return LogisticRegression(C=C, max_iter=5000, class_weight=class_weight)


def make_rf(class_weight=None):
    return RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1,
                                  class_weight=class_weight)


DEFAULT_CLASSIFIERS = {"LR": make_lr, "RF": make_rf}


# ------------------------------------------------------------- the runner
def run_method(tables, select, method, classifiers=DEFAULT_CLASSIFIERS,
               data_dir=DATA_DIR, out_dir="results", extra=None, verbose=True):
    """Run one method on each table over the saved folds and write the results CSV.

    select(X_train, y_train, info) -> array of selected column indices,
        or (indices, dict) to add per-fold extra columns to that fold's rows.
        info also carries the fold number as info["fold"].
        X_train is already standardized on the training fold. Return
        np.arange(X_train.shape[1]) to use every column (no selection).
        Use `info` only for pos_label / p, never true_idx (that would leak).
    method       name written to the results, e.g. "lasso" or "all_features_weighted"
    classifiers  {name: factory()} refit on the selected columns
    extra        dict of extra columns to add to every row (e.g. hyperparameters)

    Returns the results DataFrame (one row per table, fold, classifier, split).
    """
    tables = [tables] if isinstance(tables, str) else list(tables)
    rows = []
    for name in tables:
        for k, Xtr, ytr, Xte, yte, info in iter_folds(name, data_dir):
            pos = info["pos_label"]
            scaler = StandardScaler().fit(Xtr)               # training fold only
            Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)

            t0 = time.perf_counter()
            out_sel = select(Ztr, ytr, dict(info, fold=k))
            sel_time = time.perf_counter() - t0
            # a selector may return S, or (S, dict of per-fold extra columns)
            fold_extra = {}
            if isinstance(out_sel, tuple):
                out_sel, fold_extra = out_sel
            S = np.sort(np.asarray(out_sel, dtype=int))
            rec = recovery(S, info)

            for clf_name, factory in classifiers.items():
                t1 = time.perf_counter()
                if len(S) == 0:                               # nothing kept
                    clf = DummyClassifier(strategy="prior").fit(Ztr[:, S], ytr)
                else:
                    clf = factory().fit(Ztr[:, S], ytr)
                fit_time = time.perf_counter() - t1
                for split, Z, yy in [("train", Ztr, ytr), ("test", Zte, yte)]:
                    rows.append(dict(
                        dataset=name, pi=info["minority_rate"], data_seed=SEED,
                        fold=k, method=method, classifier=clf_name, split=split,
                        **metrics(yy, proba_pos(clf, Z[:, S], pos),
                                  clf.predict(Z[:, S]), pos),
                        n_selected=len(S), **rec,
                        runtime_s=sel_time + fit_time,
                        selected_idx=json.dumps(S.tolist()),
                        **(extra or {}), **fold_extra))
            if verbose:
                test_lr = [r for r in rows[-2 * len(classifiers):]
                           if r["split"] == "test"]
                msg = ", ".join(f"{r['classifier']} PR-AUC {r['pr_auc']:.3f}" for r in test_lr)
                tp = "" if np.isnan(rec["true_pos"]) else f" (true {rec['true_pos']})"
                print(f"{name} fold {k}: kept {len(S)}{tp}; {msg}; {sel_time:.1f}s")

    out = pd.DataFrame(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = tables[0] if len(tables) == 1 else f"{len(tables)}tables"
    path = out_dir / f"{method}__{tag}.csv"
    out.to_csv(path, index=False)
    if verbose:
        print(f"wrote {path}")
    return out


def summarize(results, split="test"):
    """Mean and 95% CI (t-interval over the 5 folds) per table, method, classifier."""
    from scipy import stats
    r = results[results["split"] == split]
    g = r.groupby(["dataset", "method", "classifier"])
    rows = []
    for key, d in g:
        row = dict(zip(["dataset", "method", "classifier"], key))
        for m in ["pr_auc", "f1_minority", "accuracy", "n_selected", "true_pos"]:
            v = d[m].dropna().to_numpy()
            if len(v) == 0:
                continue
            half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) \
                if len(v) > 1 else np.nan
            row[m] = v.mean()
            row[m + "_ci"] = half
        rows.append(row)
    return pd.DataFrame(rows)
