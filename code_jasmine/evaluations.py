from sklearn.model_selection import StratifiedKFold
from data_utils import load_dataset, list_datasets
from sklearn.metrics import (
     average_precision_score, roc_auc_score, f1_score, precision_score,
     recall_score, balanced_accuracy_score)
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from baselines import make_baselines

from functools import lru_cache
import numpy as np
import pandas as pd
import json
import os
import sys
import time

SEED = 503
N_FOLDS = 5

FOLD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "folds")

def make_folds(y, name=None):
    """
    Return 5 (train_idx, test_idx) pairs.
    Uses the shared fold CSV for `name` if there is one;
    otherwise falls back to a stratified split with SEED.
    """
    path = os.path.join(FOLD_DIR, f"{name}.csv") if name else None
    if path and os.path.exists(path):
        fold = pd.read_csv(path).sort_values("row")["fold"].to_numpy()
        assert len(fold) == len(y), f"{path} has {len(fold)} rows, data has {len(y)}"
        return [(np.where(fold != k)[0], np.where(fold == k)[0])
                for k in range(N_FOLDS)]
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(skf.split(X=y.reshape(-1, 1), y=y))

def to_mask(features, n_features):
    """
    Convert selections into a boolean (yes/no) in case we're not returning
    the same type of decisions.
    """
    features = np.asarray(features)
    if features.dtype == bool:
        if features.shape[0] != n_features:
            raise ValueError("mask length does not match n_features")
        return features.copy()
    mask = np.zeros(n_features, dtype=bool)
    mask[features.astype(int)] = True
    return mask

def selection_scores(selected, true_support, n_features):
    """
    Compare the selected features against the true support.

    Returns a dict with:
      n_selected : how many features were picked
      precision  : fraction of picked features that are truly relevant
      recall     : fraction of truly relevant features that were picked (TPR)
      f1         : harmonic mean of precision and recall
      fdr        : false discovery rate
      exact      : 1 if the selected set equals the true set, else 0

    Convention: if nothing is selected, precision = 0 and fdr = 0
    (no discoveries means no false discoveries).
    """
    sel = to_mask(selected, n_features)
    true = to_mask(true_support, n_features)

    tp = int(np.sum(sel & true))
    fp = int(np.sum(sel & ~true))
    fn = int(np.sum(~sel & true))
    n_sel = tp + fp

    precision = tp / n_sel if n_sel > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    fdr = fp / max(n_sel, 1)

    return {
        "n_selected": n_sel,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fdr": fdr,
        "exact": float(np.array_equal(sel, true)),
    }

def prediction_scores(y_true, proba, threshold=0.5):
    """
    How well a trained model predicts the label on a test fold.

    y_true : true 0/1 labels of the test rows (minority y=1)
    proba  : predicted probability of class 1

    Returns a dict with:
      pr_auc    : area under the precision-recall curve (average precision).
                  Main metric: threshold-free and focused on the minority class.
      roc_auc   : area under the ROC curve (threshold-free)
      f1        : F1 of the minority class at threshold
      precision : minority-class precision at threshold
      recall    : minority-class recall at threshold
      bal_acc   : balanced accuracy = average of the recall of each class

    If a test fold has only one class, the AUCs are undefined and come back
    as NaN (mean_ci() skips NaNs).
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    y_pred = (proba >= threshold).astype(int)

    if len(np.unique(y_true)) < 2:
        return {k: np.nan for k in
                ["pr_auc", "roc_auc", "f1", "precision", "recall", "bal_acc"]}

    return {
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
    }

def mean_ci(values, conf=0.95):
    """
    Mean and confidence interval of a list of per-fold scores.

    - Uses the t-distribution. NaNs are ignored. 
    - Returns a dict with mean, low, high, n.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n == 0:
        return {"mean": np.nan, "low": np.nan, "high": np.nan, "n": 0}
    m = v.mean()
    if n == 1:
        return {"mean": m, "low": np.nan, "high": np.nan, "n": 1}
    half = stats.t.ppf((1 + conf) / 2, df=n - 1) * v.std(ddof=1) / np.sqrt(n)
    return {"mean": m, "low": m - half, "high": m + half, "n": n}


def summarize(fold_results, conf=0.95):
    """
    Turn a list of per-fold score dicts into one row of mean +/- CI per metric.

    fold_results : prediction_scores(...) for each fold
    Returns metric: {"mean", "low", "high", "n"}
    """
    metrics = fold_results[0].keys()
    return {k: mean_ci([r[k] for r in fold_results], conf) for k in metrics}

def stability(masks):
    """
    masks : list of boolean masks, one per fold (all the same length p).
    Returns a number <= 1: 1 = the exact same features picked in every fold,
    about 0 = no more consistent than picking at random.
    NaN if every fold picked nothing or everything (undefined).
    """
    Z = np.asarray(masks, dtype=float) # M folds x p features
    M, p = Z.shape
    if M < 2:
        return np.nan
    k_bar = Z.sum(axis=1).mean() # average no of features picked
    if k_bar == 0 or k_bar == p:
        return np.nan
    freq = Z.mean(axis=0) # how often each feature is picked
    s2 = M / (M - 1) * freq * (1 - freq) # per-feature variance
    return 1 - s2.mean() / ((k_bar / p) * (1 - k_bar / p))


def evaluate(X, y, name, selector=None, selector_name=None,
             models=None, true_support=None, threshold=0.5):
    """
    Run one dataset through the 5 shared folds and score everything.

    X, y          : data from load_dataset(name)
    name          : dataset name
    selector      : optional function selector(X_train, y_train) that returns
                    the chosen features (boolean mask or column indices).
    selector_name : label for the results table (default: function name)
    models        : default = the four baselines from baselines.py.
    true_support  : true relevant features (synthetic data only). If given,
                    selection_scores() are added with a "sel_" prefix.
    """
    p = X.shape[1]
    if models is None:
        models = make_baselines()
    if selector is None:
        sel_label = "all_features"
    else:
        sel_label = selector_name or getattr(selector, "__name__", "selector")

    rows, masks = [], []
    for fold, (tr, te) in enumerate(make_folds(y, name)):
        X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]

        # pick features using the training fold only
        if selector is None:
            mask = np.ones(p, dtype=bool)
        else:
            mask = to_mask(selector(X_tr, y_tr), p)
        masks.append(mask)

        sel_info = {}
        if true_support is not None:
            sel_info = {f"sel_{k}": v for k, v in
                        selection_scores(mask, true_support, p).items()}

        # refit each model on the chosen features and score the test fold
        for model_name, model in models.items():
            if mask.sum() == 0:
                proba = np.full(len(te), y_tr.mean())
            else:
                m = clone(model)
                m.fit(X_tr[:, mask], y_tr)
                proba = m.predict_proba(X_te[:, mask])[:, 1]

            rows.append({
                "dataset": name, "selector": sel_label, "model": model_name,
                "fold": fold, "n_selected": int(mask.sum()),
                **prediction_scores(y_te, proba, threshold),
                **sel_info,
            })

    df = pd.DataFrame(rows)
    # one stability number per (dataset, selector), repeated on every row
    df["stability"] = stability(masks) if selector is not None else np.nan
    return df


def results_table(df, conf=0.95):
    """
    Collapse per-fold results into mean and CI per (dataset, selector, model).

    Columns come out as <metric>_mean, <metric>_low, <metric>_high.
    With only 5 folds the CI can spill past 0 or 1, so for metrics that live
    in [0, 1] the interval is clipped to that range.
    """
    keys = ["dataset", "selector", "model"]
    metrics = [c for c in df.columns if c not in keys + ["fold"]]
    unbounded = {"n_selected", "sel_n_selected", "stability"}
    out = []
    for group, g in df.groupby(keys, sort=False):
        row = dict(zip(keys, group))
        for k in metrics:
            r = mean_ci(g[k].to_numpy(dtype=float), conf)
            if k not in unbounded:
                r["low"], r["high"] = np.clip([r["low"], r["high"]], 0, 1)
            row[f"{k}_mean"], row[f"{k}_low"], row[f"{k}_high"] = \
                r["mean"], r["low"], r["high"]
        out.append(row)
    return pd.DataFrame(out)


def check_folds():
    """
    Print fold sizes and where each dataset's folds come from.
    """
    for name in list_datasets():
        X, y = load_dataset(name)
        path = os.path.join(FOLD_DIR, f"{name}.csv")
        source = "shared CSV" if os.path.exists(path) else "FALLBACK split"
        print(f"{name}  [{source}]")
        for i, (train_idx, test_idx) in enumerate(make_folds(y, name)):
            print(f"  fold {i}: train {len(train_idx)} rows "
                  f"({y[train_idx].sum()} minority), "
                  f"test {len(test_idx)} rows ({y[test_idx].sum()} minority)")
            
def run_all(names=None, selector=None, selector_name=None, models=None,
            true_support_fn=None, out_name=None, out_dir="results"):
    """
    Run evaluate() on many datasets at once and stack the results.

    names           : list of dataset names
    selector, selector_name, models : passed straight to evaluate()
    true_support_fn : optional function name -> true features (or None for
                      real data), so synthetic datasets get selection scores
    out_name        : if given, saves <out_dir>/<out_name>_folds.csv and
                      <out_dir>/<out_name>_table.csv
    """
    names = names or list_datasets()
    all_folds = []
    for name in names:
        print(f"running {name} ...", flush=True)
        X, y = load_dataset(name)
        truth = true_support_fn(name) if true_support_fn else None
        all_folds.append(evaluate(X, y, name, selector=selector,
                                  selector_name=selector_name, models=models,
                                  true_support=truth))

    folds_df = pd.concat(all_folds, ignore_index=True)
    table = results_table(folds_df)
    if out_name:
        os.makedirs(out_dir, exist_ok=True)
        folds_df.to_csv(os.path.join(out_dir, f"{out_name}_folds.csv"), index=False)
        table.to_csv(os.path.join(out_dir, f"{out_name}_table.csv"), index=False)
        print(f"saved {out_dir}/{out_name}_folds.csv and {out_dir}/{out_name}_table.csv")
    return folds_df, table

# ---------------------------------------------------------------------------

DATA_SEED = 503
TRUE_SUPPORT = list(range(10)) # x0-x9
RESULT_COLUMNS = [
    "dataset", "pi", "data_seed", "fold", "method", "classifier", "split",
    "pr_auc", "f1_minority", "accuracy", "n_selected", "true_pos",
    "false_pos", "runtime_s", "selected_idx", "view", "k", "weighting"]


@lru_cache(maxsize=None)
def _data(name):
    """
    Load a dataset and its shared folds once, then reuse them.
    """
    X, y = load_dataset(name)
    return X, y, make_folds(y, name)


def _split_scores(y_true, proba, threshold=0.5):
    """
    pr_auc, minority F1 and accuracy for one split (train or test).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = (proba >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    if len(np.unique(y_true)) < 2:
        return {"pr_auc": np.nan, "f1_minority": np.nan, "accuracy": acc}
    return {
        "pr_auc": average_precision_score(y_true, proba),
        "f1_minority": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": acc}


def score_selection(dataset, fold, cols, method, view, k=None,
                    weighting="unweighted", runtime_s=np.nan, models=None):
    """
    Refit the four baselines on columns 'cols' of one fold and score them.

    Returns 8 rows (4 classifiers x train/test) in RESULT_COLUMNS format.
    Everything is fit on the training fold only (LR scaling is inside its
    pipeline). If no column is selected, every row predicts the training
    minority rate.
    """
    X, y, folds = _data(dataset)
    tr, te = folds[fold]
    cols = np.asarray(cols, dtype=int)

    if dataset.startswith("synth"):
        tp = int(np.isin(cols, TRUE_SUPPORT).sum())
        fp = len(cols) - tp
    else: # true columns are unknown in bioresponse
        tp = fp = np.nan

    base = {
        "dataset": dataset, "pi": round(float(y.mean()), 2),
        "data_seed": DATA_SEED, "fold": fold, "method": method,
        "n_selected": len(cols), "true_pos": tp, "false_pos": fp,
        "runtime_s": runtime_s,
        "selected_idx": json.dumps(sorted(int(c) for c in cols)),
        "view": view, "k": k if k is not None else np.nan,
        "weighting": weighting}

    rows = []
    for clf_name, model in (models or make_baselines()).items():
        if len(cols) == 0:
            p_tr = np.full(len(tr), y[tr].mean())
            p_te = np.full(len(te), y[tr].mean())
        else:
            m = clone(model).fit(X[tr][:, cols], y[tr])
            p_tr = m.predict_proba(X[tr][:, cols])[:, 1]
            p_te = m.predict_proba(X[te][:, cols])[:, 1]
        for split, idx, p in (("train", tr, p_tr), ("test", te, p_te)):
            rows.append({**base, "classifier": clf_name, "split": split,
                         **_split_scores(y[idx], p)})
    return rows


def evaluate_topk(dataset, fold, ranking, k, method="",
                  weighting="unweighted", runtime_s=np.nan):
    """
    Matched-k evaluation: keep the top k columns of `ranking` and refit.

    dataset   : dataset's file name
    fold      : fold number 0-4 (shared fold files)
    ranking   : column indices, best first, computed on THAT fold's
                training rows only
    k         : how many columns to keep (capped at len(ranking))
    method    : method name (rfe, rf_importance, lasso, etc)
    weighting : "unweighted" or "class_aware" (the selector, not the refit)
    runtime_s : time to compute the ranking for this fold (no refit)
    """
    ranking = np.asarray(ranking, dtype=int)
    return score_selection(dataset, fold, ranking[:k], method,
                           view="matched_k", k=k, weighting=weighting,
                           runtime_s=runtime_s)


def _merge_save(df, path, keys):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if os.path.exists(path):
        old = pd.read_csv(path)
        done = df[keys].drop_duplicates()
        old = old.merge(done, on=keys, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"saved {path} ({len(df)} rows)")
    return df


def save_results(rows, path):
    """
    Save result rows in RESULT_COLUMNS order (merging into path)
    """
    df = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    return _merge_save(df, path, ["dataset", "weighting", "view"])


def run_as_tuned(names, selector, method, weighting="unweighted",
                 out_path=None):
    """
    As-tuned view: the selector picks its own number of columns per fold.
    runtime_s is the time the selector takes on the training fold.
    """
    rows = []
    for name in names:
        print(f"[as_tuned, {weighting}] {name}", flush=True)
        X, y, folds = _data(name)
        for f, (tr, te) in enumerate(folds):
            t0 = time.perf_counter()
            mask = to_mask(selector(X[tr], y[tr]), X.shape[1])
            runtime = time.perf_counter() - t0
            rows += score_selection(name, f, np.flatnonzero(mask), method,
                                    view="as_tuned", weighting=weighting,
                                    runtime_s=runtime)
    return save_results(rows, out_path) if out_path else pd.DataFrame(rows)


def run_matched_k(names, rank_fn, method, weighting="unweighted",
                  k_grid=(5, 10, 20, 50), out_path=None, rankings_path=None):
    """
    Matched-k view: one ranking per fold, then evaluate_topk for every k.
    """
    rows, ranks = [], []
    for name in names:
        print(f"[matched_k, {weighting}] {name}", flush=True)
        X, y, folds = _data(name)
        p = X.shape[1]
        for f, (tr, te) in enumerate(folds):
            t0 = time.perf_counter()
            ranking = np.asarray(rank_fn(X[tr], y[tr]), dtype=int)
            runtime = time.perf_counter() - t0
            ranks.append({"dataset": name, "weighting": weighting, "fold": f,
                          "ranking": json.dumps(ranking[:100].tolist())})
            for k in k_grid:
                if k < p:
                    rows += evaluate_topk(name, f, ranking, k, method,
                                          weighting, runtime)
    if rankings_path:
        _merge_save(pd.DataFrame(ranks), rankings_path,
                    ["dataset", "weighting"])
    return save_results(rows, out_path) if out_path else pd.DataFrame(rows)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["folds"]:
        check_folds()
        sys.exit()

    folds_df, table = run_all(names=args or None, out_name="exp1")

    show = ["dataset", "model", "pr_auc_mean", "pr_auc_low", "pr_auc_high",
            "f1_mean", "bal_acc_mean"]
    print()
    print(table[show].round(3).to_string(index=False))