"""E3: LASSO / EN as-tuned on nonlinear imbalanced synthetic tables.

Tables (required by work split):
  synth_nl_p500_min20, synth_nl_p500_min05,
  synth_nl_p30_min20,  synth_nl_p30_min05

Same settings as other Writer B as-tuned runs (shared folds, seed 503,
unweighted selector, LR + RF + class-aware refits).
"""

from pathlib import Path

import pandas as pd

from member_b_selectors import elastic_net_select, lasso_select
from shared_data import make_lr, make_rf, run_method, summarize

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "zhuowan" / "results" / "e3_nl_imbalance"
DRIVE = ROOT / "zhuowan" / "results" / "drive_upload" / "e3_nl_imbalance"

TABLES = [
    "synth_nl_p500_min20",
    "synth_nl_p500_min05",
    "synth_nl_p30_min20",
    "synth_nl_p30_min05",
]

CLASSIFIERS = {
    "LR": make_lr,
    "RF": make_rf,
    "Balanced_LR": lambda: make_lr(class_weight="balanced"),
    "Balanced_RF": lambda: make_rf(class_weight="balanced"),
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DRIVE.mkdir(parents=True, exist_ok=True)
    frames = []
    for method, select in [("lasso", lasso_select), ("elastic_net", elastic_net_select)]:
        df = run_method(
            TABLES,
            select,
            method,
            classifiers=CLASSIFIERS,
            data_dir=DATA_DIR,
            out_dir=OUT_DIR,
            extra={"view": "as_tuned", "weighting": "unweighted"},
            verbose=True,
        )
        frames.append(df)
        path = OUT_DIR / f"{method}__as_tuned_nl_imbalance.csv"
        df.to_csv(path, index=False)
        df.to_csv(DRIVE / path.name, index=False)
        print("wrote", path)

    all_rows = pd.concat(frames, ignore_index=True)
    summary = summarize(all_rows, split="test")
    sp = OUT_DIR / "e3_nl_imbalance_summary_test.csv"
    summary.to_csv(sp, index=False)
    summary.to_csv(DRIVE / sp.name, index=False)

    # summarize() only keeps a subset of numeric columns; recovery-by-type
    # means are computed separately from the fold-level CSVs.
    cols = [
        c for c in [
            "dataset", "method", "classifier", "pr_auc", "f1_minority",
            "n_selected", "true_pos",
        ]
        if c in summary.columns
    ]
    print(summary[cols].round(3).to_string(index=False))

    test = all_rows[(all_rows["split"] == "test") & (all_rows["classifier"] == "LR")]
    rec_cols = ["tp_linear", "tp_interaction", "tp_quadratic"]
    if set(rec_cols).issubset(test.columns):
        rec = (
            test.groupby(["dataset", "method"], as_index=False)[
                ["n_selected", "true_pos"] + rec_cols
            ]
            .mean(numeric_only=True)
            .round(3)
        )
        print("\nLR recovery by type (mean over folds)")
        print(rec.to_string(index=False))

    print("wrote", sp)


if __name__ == "__main__":
    main()
