"""Phase 2 balanced tables for the progress and final reports."""

from pathlib import Path

import pandas as pd

from member_b_selectors import elastic_net_select, lasso_select
from shared_data import run_method, summarize

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_DIR = Path(__file__).resolve().parents[1] / "zhuowan" / "results"
TABLES = ["synth_p30_bal", "synth_p500_bal"]


def main():
    frames = []
    for name, select in [("lasso", lasso_select), ("elastic_net", elastic_net_select)]:
        frames.append(run_method(
            TABLES, select, name + "_bal", data_dir=DATA_DIR, out_dir=OUT_DIR))
    summary = summarize(pd.concat(frames, ignore_index=True), split="test")
    path = OUT_DIR / "member_b_summary_bal_test.csv"
    summary.to_csv(path, index=False)
    cols = [
        "dataset", "method", "classifier", "pr_auc", "pr_auc_ci",
        "f1_minority", "f1_minority_ci", "accuracy", "n_selected",
        "n_selected_ci", "true_pos", "true_pos_ci",
    ]
    print(summary[cols].round(3).to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
