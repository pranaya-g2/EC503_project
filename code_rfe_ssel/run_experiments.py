"""Stability selection and kernel RFE on the shared tables (5 saved folds, seed 503).
Phase 2 (pi = 0.5) and Phase 3 (pi = 0.20, 0.05). Each selector runs on the training fold,
its columns are refit with four classifiers (LR, LR_balanced, RF, RF_balanced), and the
metrics below are written to CSV:

  folds.csv       per (dataset, method, k, model, fold, split): PR-AUC, F1, columns kept
  selections.csv  per (dataset, method, fold): selected columns, top-50 ranking, runtime
  summary.csv     per (dataset, method, model), selector's own k: PR-AUC, F1, normalized
                  PR-AUC, paired improvement over all features (test and train), feature
                  precision / recall, Recall@10, recovery by type, stability, runtime, rank
  matched_k.csv   per (dataset, method, k, model): top-k of each ranking, k = 5, 10, 20, 50

    python run_experiments.py [--data ../shared-data] [--out results] [--jobs 4] [--tables ...]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rfe_kernel import kernel_rfe
from stability_selection import stability_selection

SEED = 503
PHASE2 = ["synth_p500_bal", "synth_p30_bal", "synth_nl_p500_bal", "synth_nl_p30_bal", "bioresponse_bal_n1807"]
PHASE3 = ["synth_p500_min20", "synth_p500_min05", "synth_p30_min20", "synth_p30_min05",
          "synth_nl_p500_min20", "synth_nl_p500_min05", "synth_nl_p30_min20",
          "synth_nl_p30_min05", "bioresponse_min20_y1", "bioresponse_min05_y1"]
K_GRID = (5, 10, 20, 50)
MATCHED = {"stability", "stability_uniform", "stability_stratified", "rfe_kernel", "rfe_kernel_balanced"}
MODELS = {
    "LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=SEED)),
    "LR_balanced": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED)),
    "RF": lambda: RandomForestClassifier(300, random_state=SEED),
    "RF_balanced": lambda: RandomForestClassifier(300, class_weight="balanced", random_state=SEED),
}


# ----------------------------------------------------------------- data
def load(data, name):
    path = next(data / sub / (name + ext) for sub in ("synthetic", "bioresponse")
                for ext in (".csv", ".csv.gz") if (data / sub / (name + ext)).exists())
    df = pd.read_csv(path)                                   # first column y, then x0, x1, ...
    folds = pd.read_csv(data / "folds" / f"{name}.csv").sort_values("row")["fold"].to_numpy()
    return df.iloc[:, 1:].to_numpy(float), df.iloc[:, 0].to_numpy(int), folds


def truth(name):
    """True columns by type (synthetic only): x0-x9; nonlinear files split them by type."""
    if not name.startswith("synth"):
        return {}
    if name.startswith("synth_nl"):
        return dict(true=set(range(10)), linear=set(range(4)),
                    interaction=set(range(4, 8)), quadratic={8, 9})
    return dict(true=set(range(10)))


def methods(name, p):
    m = ["stability", "rfe_kernel"] if name in PHASE2 else \
        ["stability_uniform", "stability_stratified", "rfe_kernel", "rfe_kernel_balanced"]
    if p == 30:
        m += ["stability_vmax5"] + ([] if name in PHASE2 else ["stability_uniform_vmax5"])
    return ["all_features"] + m


# ----------------------------------------------------------------- selection and scoring
def select(method, X, y, fold):
    """Returns (selected columns, full ranking or None)."""
    if method == "all_features":
        return np.arange(X.shape[1]), None
    if method.startswith("rfe"):
        return kernel_rfe(X, y, class_aware=method.endswith("balanced"))
    stable, P, m = stability_selection(X, y, V_max=5.0 if "vmax5" in method else 1.0, stratified="uniform" not in method, seed=SEED + fold)
    main = P[:m].max(axis=0) if m else np.zeros(P.shape[1])
    return stable, np.lexsort((-P.max(axis=0), -main))


def score(X, y, tr, te, S, base):
    S, rows = np.sort(S), []
    for name, make in MODELS.items():
        clf = make().fit(X[tr][:, S], y[tr]) if len(S) else None
        for split, idx in (("train", tr), ("test", te)):
            proba = (clf.predict_proba(X[idx][:, S])[:, 1] if clf is not None
                     else np.full(len(idx), y[tr].mean()))
            rows.append(dict(base, model=name, split=split, n_selected=len(S),
                             pr_auc=average_precision_score(y[idx], proba),
                             f1=f1_score(y[idx], (proba >= 0.5).astype(int), zero_division=0)))
    return rows


def run(data, name, method):
    X, y, folds = load(data, name)
    pi, true = y.mean(), truth(name).get("true", set())
    rows, sels = [], []
    for f in range(5):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        t0 = time.time()
        S, order = select(method, X[tr], y[tr], f)
        sels.append(dict(dataset=name, method=method, fold=f, runtime_s=time.time() - t0,
                         selected=json.dumps(S.tolist()),
                         ranking=json.dumps(order[:50].tolist()) if order is not None else ""))
        base = dict(dataset=name, pi=pi, method=method, fold=f)
        rows += [dict(r, k="auto", true_pos=len(set(S.tolist()) & true))
                 for r in score(X, y, tr, te, S, base)]
        if method in MATCHED:
            for k in [k for k in K_GRID if k < X.shape[1]]:
                rows += [dict(r, k=k, true_pos=len(set(order[:k].tolist()) & true))
                         for r in score(X, y, tr, te, order[:k], base)]
    print(f"done {name} {method}", flush=True)
    return rows, sels


# ----------------------------------------------------------------- metrics
def ci(v, lo=-np.inf, hi=np.inf):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), max(v.mean() - h, lo), min(v.mean() + h, hi)


def nogueira(sets, p):
    """Stability index of the selected sets across folds (Nogueira et al., 2018)."""
    Z = np.zeros((len(sets), p))
    for i, s in enumerate(sets):
        Z[i, list(s)] = 1
    kbar = Z.sum(axis=1).mean()
    if kbar in (0, p):
        return np.nan
    M = len(sets)
    s2 = M / (M - 1) * Z.mean(axis=0) * (1 - Z.mean(axis=0))
    return 1 - s2.mean() / (kbar / p * (1 - kbar / p))


def metric_cols(g, pi, base=None):
    out = {}
    for col, (lo, hi) in {"pr_auc": (0, 1), "f1": (0, 1)}.items():
        out.update(zip([f"{col}_mean", f"{col}_low", f"{col}_high"], ci(g[col], lo, hi)))
    out.update(zip(["norm_pr_auc_mean", "norm_pr_auc_low", "norm_pr_auc_high"],
                   ci((g.pr_auc - pi) / (1 - pi), hi=1)))
    if base is not None:
        out.update(zip(["delta_pr_auc_mean", "delta_pr_auc_low", "delta_pr_auc_high"],
                       ci(g.set_index("fold").pr_auc - base)))
    return out


def avg_rank(test, keys):
    """Mean PR-AUC rank (1 = best) of each method within each table, averaged over tables."""
    g = test.groupby(["phase", "dataset", "method", "model"] + keys).pr_auc.mean().reset_index()
    g["rank"] = g.groupby(["phase", "dataset", "model"] + keys).pr_auc.rank(ascending=False)
    return g.groupby(["phase", "method", "model"] + keys)["rank"].mean().rename("avg_rank")


def summarize(folds, sels, p_of):
    folds["phase"] = np.where(folds.dataset.isin(PHASE2), 2, 3)
    own = folds[folds.k == "auto"]
    test = own[own.split == "test"]
    rows = []
    for (t, meth, model), g in own.groupby(["dataset", "method", "model"], sort=False):
        pi, tr = g.pi.iloc[0], truth(t)
        base = test[(test.dataset == t) & (test.method == "all_features")
                    & (test.model == model)].set_index("fold").pr_auc
        gt, gtr = g[g.split == "test"], g[g.split == "train"]
        r = dict(dataset=t, phase=g.phase.iloc[0], pi=pi, p=p_of[t], method=meth, model=model,
                 **metric_cols(gt, pi, None if meth == "all_features" else base),
                 **{f"train_{k}": v for k, v in metric_cols(gtr, pi).items()})
        s = sels[(sels.dataset == t) & (sels.method == meth)].sort_values("fold")
        S = [set(json.loads(x)) for x in s.selected]
        r["n_selected_mean"] = np.mean([len(x) for x in S])
        if meth != "all_features":
            r["stability"] = nogueira(S, p_of[t])
            r["median_runtime_s"] = s.runtime_s.median()
            if tr:
                r["feature_precision"] = np.mean([len(x & tr["true"]) / len(x) if x else 0 for x in S])
                r["feature_recall"] = np.mean([len(x & tr["true"]) / 10 for x in S])
                rk = [json.loads(x) for x in s.ranking if x]
                r["recall_at_10"] = np.mean([len(set(o[:10]) & tr["true"]) / 10 for o in rk])
                for typ in ("linear", "interaction", "quadratic"):
                    if typ in tr:
                        r[f"{typ}_kept"] = np.mean([len(x & tr[typ]) for x in S])
        rows.append(r)
    summary = pd.DataFrame(rows)
    ranked = test[~test.method.str.contains("vmax5")]          # vmax5 runs cover p = 30 only
    return summary.merge(avg_rank(ranked, []).reset_index(), how="left",
                         on=["phase", "method", "model"])


def summarize_matched(folds, p_of):
    mk = folds[(folds.k != "auto") & (folds.split == "test")].copy()
    mk["k"] = mk.k.astype(int)
    rows = []
    for (t, meth, k, model), g in mk.groupby(["dataset", "method", "k", "model"], sort=False):
        pi, synth = g.pi.iloc[0], t.startswith("synth")
        rows.append(dict(dataset=t, phase=g.phase.iloc[0], pi=pi, p=p_of[t], method=meth, k=k,
                         model=model, true_pos_mean=g.true_pos.mean() if synth else np.nan,
                         **metric_cols(g, pi)))
    return pd.DataFrame(rows).merge(avg_rank(mk, ["k"]).reset_index(), how="left",
                                    on=["phase", "method", "model", "k"])


# ----------------------------------------------------------------- main
if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=here.parent / "shared-data")
    ap.add_argument("--out", type=Path, default=here / "results")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tables", nargs="*", default=PHASE2 + PHASE3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    p_of = {t: load(a.data, t)[0].shape[1] for t in a.tables}
    tasks = sorted([(t, m) for t in a.tables for m in methods(t, p_of[t])],
                   key=lambda tm: not tm[0].startswith("bio"))     # slowest first
    out = Parallel(n_jobs=a.jobs)(delayed(run)(a.data, t, m) for t, m in tasks)

    folds = pd.DataFrame([r for rows, _ in out for r in rows])
    sels = pd.DataFrame([s for _, ss in out for s in ss])
    folds.to_csv(a.out / "folds.csv", index=False)
    sels.to_csv(a.out / "selections.csv", index=False)
    summarize(folds, sels, p_of).to_csv(a.out / "summary.csv", index=False)
    summarize_matched(folds, p_of).to_csv(a.out / "matched_k.csv", index=False)
    print("wrote", a.out)
