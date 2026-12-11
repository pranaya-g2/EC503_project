"""Summarize Writer B matched-k CSVs for Drive / teammates."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "zhuowan" / "results"
OUT = ROOT / "matched_k" / "member_b_matched_k_summary_test.csv"


def main():
    frames = []
    for method in ("lasso", "elastic_net"):
        path = ROOT / "matched_k" / f"{method}__matched_k.csv"
        df = pd.read_csv(path)
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    test = all_df[(all_df["split"] == "test")].copy()

    g = test.groupby(["dataset", "method", "classifier", "k"], as_index=False)
    summary = g.agg(
        pr_auc_mean=("pr_auc", "mean"),
        pr_auc_std=("pr_auc", "std"),
        f1_mean=("f1_minority", "mean"),
        n_selected=("n_selected", "mean"),
        true_pos_mean=("true_pos", "mean"),
        n_folds=("fold", "nunique"),
    )
    summary.to_csv(OUT, index=False)

    # compact LR/RF view for the figure panels Pranaya cares about
    focus = [
        "synth_p500_bal", "synth_p500_min20", "synth_p500_min05",
        "synth_nl_p500_bal", "synth_nl_p500_min20", "synth_nl_p500_min05",
        "bioresponse_bal_n1807", "bioresponse_min20_y1", "bioresponse_min05_y1",
    ]
    show = summary[
        summary["dataset"].isin(focus) & summary["classifier"].isin(["LR", "RF"])
    ].sort_values(["dataset", "method", "classifier", "k"])
    print(show.round(3).to_string(index=False))
    print(f"\nwrote {OUT}")
    print(f"rows in summary: {len(summary)}; methods: {sorted(summary.method.unique())}")
    print(f"datasets: {sorted(summary.dataset.unique())}")


if __name__ == "__main__":
    main()
