"""Phase 3, redundant column, and Bioresponse runs for LASSO and elastic net.

Excludes synth_p500_min01 because it has only four minority rows.
Runs unweighted and class aware LR or RF refits.
Writes one CSV per method and table so long Bioresponse runs can resume.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler

from member_b_selectors import elastic_net_select, lasso_select
from shared_data import (
    iter_folds,
    make_lr,
    make_rf,
    metrics,
    proba_pos,
    recovery,
    run_method,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "zhuowan" / "results"
SUMMARY_DIR = OUT_DIR / "summaries"

REDUNDANT = [
    "synth_p500_red20_min20",
    "synth_p500_red20_min05",
]
BIORESPONSE = [
    "bioresponse_bal_n1807",
    "bioresponse_min20_y1",
    "bioresponse_min05_y1",
]

CLASSIFIERS = {
    "LR": make_lr,
    "RF": make_rf,
    "Balanced_LR": lambda: make_lr(class_weight="balanced"),
    "Balanced_RF": lambda: make_rf(class_weight="balanced"),
}

BALANCED_ONLY = {
    "Balanced_LR": lambda: make_lr(class_weight="balanced"),
    "Balanced_RF": lambda: make_rf(class_weight="balanced"),
}


def out_path(method: str, table: str) -> Path:
    return OUT_DIR / f"{method}__{table}.csv"


def run_table(table: str, select, method: str) -> pd.DataFrame:
    path = out_path(method, table)
    if path.exists():
        print(f"skip existing {path.name}")
        return pd.read_csv(path)
    return run_method(
        [table],
        select,
        method,
        classifiers=CLASSIFIERS,
        data_dir=DATA_DIR,
        out_dir=OUT_DIR,
    )


def run_block(tables: list[str], tag: str) -> pd.DataFrame:
    frames = []
    for name, select in [("lasso", lasso_select), ("elastic_net", elastic_net_select)]:
        method = f"{name}__{tag}"
        for table in tables:
            frames.append(run_table(table, select, method))
    return pd.concat(frames, ignore_index=True)


def refit_balanced_from_existing(csv_name: str, method_tag: str) -> pd.DataFrame:
    """Reuse selected columns from prior Phase 3 runs; only add Balanced_* refits."""
    path = OUT_DIR / f"{method_tag}__balanced_refit.csv"
    if path.exists():
        print(f"skip existing {path.name}")
        return pd.read_csv(path)

    prior = pd.read_csv(OUT_DIR / csv_name)
    pick = (
        prior[(prior["split"] == "test") & (prior["classifier"] == "LR")]
        .drop_duplicates(["dataset", "fold"])
        .copy()
    )
    rows = []
    for _, r in pick.iterrows():
        name = r["dataset"]
        fold = int(r["fold"])
        S = np.asarray(json.loads(r["selected_idx"]), dtype=int)
        for k, Xtr, ytr, Xte, yte, info in iter_folds(name, DATA_DIR):
            if int(k) != fold:
                continue
            pos = info["pos_label"]
            scaler = StandardScaler().fit(Xtr)
            Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
            rec = recovery(S, info)
            for clf_name, factory in BALANCED_ONLY.items():
                t1 = time.perf_counter()
                if len(S) == 0:
                    clf = DummyClassifier(strategy="prior").fit(Ztr[:, S], ytr)
                else:
                    clf = factory().fit(Ztr[:, S], ytr)
                fit_time = time.perf_counter() - t1
                for split, Z, yy in [("train", Ztr, ytr), ("test", Zte, yte)]:
                    rows.append(
                        dict(
                            dataset=name,
                            pi=info["minority_rate"],
                            data_seed=503,
                            fold=fold,
                            method=method_tag,
                            classifier=clf_name,
                            split=split,
                            **metrics(
                                yy,
                                proba_pos(clf, Z[:, S], pos),
                                clf.predict(Z[:, S]),
                                pos,
                            ),
                            n_selected=len(S),
                            **rec,
                            runtime_s=fit_time,
                            selected_idx=json.dumps(S.tolist()),
                        )
                    )
            print(f"refit {name} fold {fold}: kept {len(S)}")
            break
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    print(f"wrote {path}")
    return out


def export_drive(all_rows: pd.DataFrame) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize(all_rows, split="test")
    summary_path = SUMMARY_DIR / "zhuowan_phase3_bio_summary_test.csv"
    summary.to_csv(summary_path, index=False)

    lr = summary[summary["classifier"].isin(["LR", "Balanced_LR"])].copy()
    lr_path = SUMMARY_DIR / "zhuowan_slide_tables_LR.csv"
    cols = [
        "dataset", "method", "classifier", "pr_auc", "pr_auc_ci",
        "f1_minority", "f1_minority_ci", "n_selected", "n_selected_ci",
        "true_pos", "true_pos_ci",
    ]
    keep = [c for c in cols if c in lr.columns]
    lr[keep].to_csv(lr_path, index=False)

    bio_sum = summary[summary["dataset"].astype(str).str.startswith("bioresponse")]
    bio_path = SUMMARY_DIR / "zhuowan_bioresponse_summary_test.csv"
    bio_sum.to_csv(bio_path, index=False)

    print("\n=== LR / Balanced_LR slide table ===")
    print(lr[keep].round(3).to_string(index=False))
    print(f"\nwrote {summary_path}")
    print(f"wrote {lr_path}")
    print(f"wrote {bio_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Class-aware refit on existing Phase 3 selections ===")
    bal_lasso = refit_balanced_from_existing("lasso__4tables.csv", "lasso__phase3_aware")
    bal_en = refit_balanced_from_existing(
        "elastic_net__4tables.csv", "elastic_net__phase3_aware"
    )

    print("\n=== Redundant-column add-ons ===")
    red = run_block(REDUNDANT, "red20")

    print("\n=== Bioresponse (missing piece) ===")
    bio = run_block(BIORESPONSE, "bio")

    prior_phase3 = pd.concat(
        [
            pd.read_csv(OUT_DIR / "lasso__4tables.csv"),
            pd.read_csv(OUT_DIR / "elastic_net__4tables.csv"),
        ],
        ignore_index=True,
    ).copy()
    prior_phase3["method"] = prior_phase3["method"].map(
        {"lasso": "lasso__phase3", "elastic_net": "elastic_net__phase3"}
    )

    all_rows = pd.concat(
        [bio, red, prior_phase3, bal_lasso, bal_en], ignore_index=True
    )
    export_drive(all_rows)
    print("Excluded synth_p500_min01 (only 4 minority rows).")


if __name__ == "__main__":
    main()
