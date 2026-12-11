"""E1 matched-k runs for Writer B (LASSO + elastic net), unweighted selectors.

For each table and shared fold:
  1) standardize the training fold
  2) build a lambda-path ranking (selection runtime only)
  3) keep the top k columns and refit the four baselines from baselines.py

Outputs (under zhuowan/results/):
  rankings/lasso.csv
  rankings/elastic_net.csv
  matched_k/lasso__matched_k.csv
  matched_k/elastic_net__matched_k.csv

k grid: {5, 10, 20, 50}; for p=30 drop 50.
Tables: 12 main synthetic + 3 Bioresponse (excludes addon / excluded tables).
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from baselines import make_baselines
from member_b_selectors import elastic_net_rank, lasso_rank
from shared_data import (
    BIORESPONSE,
    LINEAR_MAIN,
    NONLINEAR,
    SEED,
    iter_folds,
    metrics,
    proba_pos,
    recovery,
)

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent / "data"
OUT_ROOT = CODE_DIR.parent / "zhuowan" / "results"
RANK_DIR = OUT_ROOT / "rankings"
MATCH_DIR = OUT_ROOT / "matched_k"

# E1 required set: 12 synthetic + 3 bioresponse
E1_TABLES = list(LINEAR_MAIN) + list(NONLINEAR) + list(BIORESPONSE)
K_FULL = (5, 10, 20, 50)
K_P30 = (5, 10, 20)

METHODS = {
    "lasso": lasso_rank,
    "elastic_net": elastic_net_rank,
}


def k_grid_for(p: int):
    grid = K_P30 if p <= 30 else K_FULL
    return [k for k in grid if k <= p]


def _append_csv(path: Path, df: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def _done_keys(path: Path, key_cols):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    old = pd.read_csv(path, usecols=key_cols)
    return set(map(tuple, old[key_cols].to_numpy()))


def evaluate_topk(Xtr, ytr, Xte, yte, info, ranking, k, baselines):
    """Refit four baselines on ranking[:k] using raw (unscaled) columns."""
    S = np.asarray(ranking[:k], dtype=int)
    rec = recovery(S, info)
    pos = info["pos_label"]
    rows = []
    if len(S) == 0:
        # should not happen for k>=5, but keep safe
        from sklearn.dummy import DummyClassifier
        for clf_name in baselines:
            clf = DummyClassifier(strategy="prior").fit(Xtr[:, :1] * 0, ytr)
            for split, X, yy in (("train", Xtr, ytr), ("test", Xte, yte)):
                p_pos = np.full(len(yy), float((ytr == pos).mean()))
                pred = np.full(len(yy), clf.predict(Xtr[:1])[0])
                rows.append(
                    dict(
                        classifier=clf_name,
                        split=split,
                        **metrics(yy, p_pos, pred, pos),
                        n_selected=0,
                        **rec,
                        selected_idx=json.dumps([]),
                    )
                )
        return rows

    for clf_name, factory in baselines.items():
        # fresh unfitted model each fold/k
        clf = factory
        clf.fit(Xtr[:, S], ytr)
        for split, X, yy in (("train", Xtr, ytr), ("test", Xte, yte)):
            rows.append(
                dict(
                    classifier=clf_name,
                    split=split,
                    **metrics(yy, proba_pos(clf, X[:, S], pos),
                              clf.predict(X[:, S]), pos),
                    n_selected=len(S),
                    **rec,
                    selected_idx=json.dumps(S.tolist()),
                )
            )
    return rows


def run_method(method: str, tables, data_dir=DATA_DIR, resume=True):
    rank_fn = METHODS[method]
    rank_path = RANK_DIR / f"{method}.csv"
    out_path = MATCH_DIR / f"{method}__matched_k.csv"

    rank_keys = _done_keys(rank_path, ["dataset", "weighting", "fold"]) if resume else set()
    # result key includes k and classifier/split — resume at (dataset, fold, k)
    res_keys = set()
    if resume and out_path.exists() and out_path.stat().st_size > 0:
        old = pd.read_csv(out_path, usecols=["dataset", "fold", "k"])
        res_keys = set(map(tuple, old[["dataset", "fold", "k"]].drop_duplicates().to_numpy()))

    for name in tables:
        for fold, Xtr, ytr, Xte, yte, info in iter_folds(name, data_dir):
            p = info["p"]
            weighting = "unweighted"
            rank_key = (name, weighting, fold)

            # ranking (once per fold)
            if rank_key in rank_keys:
                # reload ranking from file
                rk = pd.read_csv(rank_path)
                row = rk[(rk["dataset"] == name) & (rk["fold"] == fold) &
                         (rk["weighting"] == weighting)].iloc[0]
                ranking = np.asarray(json.loads(row["ranking"]), dtype=int)
                sel_time = float(row.get("runtime_s", np.nan))
            else:
                scaler = StandardScaler().fit(Xtr)
                Ztr = scaler.transform(Xtr)
                t0 = time.perf_counter()
                ranking = rank_fn(Ztr, ytr, dict(info, fold=fold))
                sel_time = time.perf_counter() - t0
                # keep at least top 100 or all p
                keep_n = min(max(100, int(ranking.size)), int(ranking.size))
                ranking_save = ranking[:keep_n].tolist()
                _append_csv(
                    rank_path,
                    pd.DataFrame([{
                        "dataset": name,
                        "weighting": weighting,
                        "fold": int(fold),
                        "ranking": json.dumps(ranking_save),
                        "runtime_s": sel_time,
                        "p": p,
                        "cores": "n_jobs=-1 for RF refit; saga path is serial",
                    }]),
                )
                rank_keys.add(rank_key)
                print(f"[{method}] {name} fold {fold}: ranked in {sel_time:.1f}s "
                      f"(top5={ranking[:5].tolist()})", flush=True)

            for k in k_grid_for(p):
                if (name, fold, k) in res_keys:
                    continue
                baselines = make_baselines(seed=SEED)
                # baselines.py LR already includes StandardScaler; pass RAW X
                scored = evaluate_topk(
                    Xtr, ytr, Xte, yte, info, ranking, k, baselines
                )
                rows = []
                for r in scored:
                    rows.append(dict(
                        dataset=name,
                        pi=info["minority_rate"],
                        data_seed=SEED,
                        fold=int(fold),
                        method=method,
                        classifier=r["classifier"],
                        split=r["split"],
                        pr_auc=r["pr_auc"],
                        f1_minority=r["f1_minority"],
                        accuracy=r["accuracy"],
                        n_selected=r["n_selected"],
                        true_pos=r["true_pos"],
                        false_pos=r["false_pos"],
                        tp_linear=r["tp_linear"],
                        tp_quadratic=r["tp_quadratic"],
                        tp_interaction=r["tp_interaction"],
                        runtime_s=sel_time,  # selection only
                        selected_idx=r["selected_idx"],
                        view="matched_k",
                        k=int(k),
                        weighting=weighting,
                    ))
                _append_csv(out_path, pd.DataFrame(rows))
                res_keys.add((name, fold, k))
                test_lr = [r for r in rows if r["split"] == "test" and r["classifier"] == "LR"]
                msg = f"PR-AUC={test_lr[0]['pr_auc']:.3f}" if test_lr else ""
                print(f"[{method}] {name} fold {fold} k={k}: kept {k}; {msg}", flush=True)

    print(f"wrote rankings -> {rank_path}")
    print(f"wrote results  -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["lasso", "elastic_net", "both"], default="both")
    ap.add_argument("--tables", nargs="*", default=None,
                    help="subset of tables; default = E1 15 tables")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="quick test: synth_p30_bal only, both methods")
    args = ap.parse_args()

    tables = args.tables
    if args.smoke:
        tables = ["synth_p30_bal"]
    if tables is None:
        tables = E1_TABLES

    methods = ["lasso", "elastic_net"] if args.method == "both" else [args.method]
    print(f"data_dir={args.data_dir}")
    print(f"tables ({len(tables)}): {tables}")
    print(f"methods: {methods}")
    for m in methods:
        run_method(m, tables, data_dir=args.data_dir, resume=not args.no_resume)


if __name__ == "__main__":
    main()
