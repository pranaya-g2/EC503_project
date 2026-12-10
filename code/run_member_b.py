"""Run Member B minimum synthetic experiments.

Tables are linear synthetic data with 30 or 500 columns and 20 percent or
5 percent minority. Both selectors use the shared folds and write one
results file each.
"""

from pathlib import Path

from member_b_selectors import elastic_net_select, lasso_select
from shared_data import run_method, summarize

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_DIR = Path(__file__).resolve().parents[1] / "zhuowan" / "results"
TABLES = [
    "synth_p30_min20",
    "synth_p30_min05",
    "synth_p500_min20",
    "synth_p500_min05",
]


def main():
    methods = [("lasso", lasso_select), ("elastic_net", elastic_net_select)]
    frames = []
    for name, select in methods:
        frames.append(run_method(
            TABLES, select, name, data_dir=DATA_DIR, out_dir=OUT_DIR))
    import pandas as pd
    all_rows = pd.concat(frames, ignore_index=True)
    summary = summarize(all_rows, split="test")
    path = OUT_DIR / "member_b_summary_test.csv"
    summary.to_csv(path, index=False)
    cols = ["dataset", "method", "classifier", "pr_auc", "f1_minority",
            "accuracy", "n_selected", "true_pos"]
    print(summary[cols].round(3).to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
