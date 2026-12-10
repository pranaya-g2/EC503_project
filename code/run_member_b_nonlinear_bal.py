"""Phase 2 nonlinear balanced tables for LASSO and elastic net."""

from pathlib import Path

import pandas as pd

from member_b_selectors import elastic_net_select, lasso_select
from shared_data import run_method, summarize

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "zhuowan" / "results"
SUMMARY_DIR = OUT_DIR / "summaries"

TABLES = ["synth_nl_p30_bal", "synth_nl_p500_bal"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, select in [("lasso", lasso_select), ("elastic_net", elastic_net_select)]:
        frames.append(
            run_method(
                TABLES,
                select,
                f"{name}__nl_bal",
                data_dir=DATA_DIR,
                out_dir=OUT_DIR,
            )
        )
    all_rows = pd.concat(frames, ignore_index=True)
    test = all_rows[all_rows["split"] == "test"].copy()
    pick = test[test["classifier"] == "LR"]
    g = (
        pick.groupby(["dataset", "method"])[
            [
                "n_selected",
                "true_pos",
                "false_pos",
                "tp_linear",
                "tp_quadratic",
                "tp_interaction",
                "pr_auc",
                "f1_minority",
            ]
        ]
        .mean()
        .reset_index()
    )
    path = SUMMARY_DIR / "zhuowan_nonlinear_bal_recovery.csv"
    g.to_csv(path, index=False)
    print(g.round(2).to_string(index=False))
    print("wrote", path)


if __name__ == "__main__":
    main()
