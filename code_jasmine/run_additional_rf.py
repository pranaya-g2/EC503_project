"""
This code is used for running additional experiments with RF Importance 
selector. Full RF Importance runs are in run_rf.py
"""

import os
import sys

from data_utils import list_datasets
from evaluations import run_as_tuned, run_matched_k
from rf_importance import make_rf_selector, rank_features

METHOD = "rf_importance"
AS_TUNED = "results/A/rf_importance__as_tuned.csv"
MATCHED_K = "results/A/rf_importance__matched_k.csv"
RANKINGS = "results/rankings/rf_importance.csv"

# which files to compute
names = [n for n in list_datasets()
         if n != "synth_p500_min01"]

if sys.argv[1:] == ["synth"]:
    names = [n for n in names if n.startswith("synth")]
elif sys.argv[1:] == ["bio"]:
    names = [n for n in names if n.startswith("bioresponse")]
imbalanced = [n for n in names if "min" in n] 

for balanced, weighting, tables in [(False, "unweighted", names),
                                    (True, "class_aware", imbalanced)]:
    run_as_tuned(tables, make_rf_selector(balanced=balanced), METHOD,
                 weighting, out_path=AS_TUNED)
    run_matched_k(tables,
                  lambda X, y, b=balanced: rank_features(X, y, balanced=b),
                  METHOD, weighting, out_path=MATCHED_K,
                  rankings_path=RANKINGS)
