"""
This is the main code used for running Rf Importance related experiments.

There was a commented code down below to compute sq, int, lin, noise
for additional results. 
"""

from rf_importance import make_rf_selector
from evaluations import run_all
from data_utils import list_datasets

# this is used to compute lin sq int
# from evaluations import make_folds, to_mask 

all_names = list_datasets()
synth_names = [name for name in all_names
               if name.startswith("synth") and name != "synth_p500_min01"]
bio_names = [name for name in all_names if name.startswith("bioresponse")]


def get_truth(name):
    return list(range(10)) if name.startswith("synth_") else None

folds_synth, table_synth = run_all(
    names=synth_names,
    selector=make_rf_selector(balanced=True),
    selector_name="rf_importance_balanced",
    true_support_fn=get_truth,
    out_name="rfimp_bal_synth_fixed")

folds_bio, table_bio = run_all(
    names=bio_names,
    selector=make_rf_selector(balanced=True),
    selector_name="rf_importance_balanced",
    true_support_fn=get_truth,
    out_name="rfimp_bal_bio_fixed") # file name can be changed according to
                                    # each experiment 


show1 = ["dataset", "model", "n_selected_mean", "sel_recall_mean",
        "sel_precision_mean", "stability_mean", "pr_auc_mean",
        "pr_auc_low", "pr_auc_high", "f1_mean"]
print(table_synth[show1].round(3).to_string(index=False))

show2 = ["dataset", "model", "n_selected_mean", "stability_mean",
         "pr_auc_mean", "pr_auc_low", "pr_auc_high", "f1_mean"]
print(table_bio[show2].round(3).to_string(index=False))

# for computing lin, sq, int, noise of rf importance
"""
GROUPS = {"Lin": range(0, 4), "Int": range(4, 8), "Sq": range(8, 10)}

for name in ["synth_nl_p30_bal", "synth_nl_p500_bal"]:
    X, y = load_dataset(name)
    X, y = np.asarray(X), np.asarray(y)
    folds = make_folds(y, name)
    selector = make_rf_selector(balanced=False)
    counts = {g: [] for g in GROUPS} | {"Noise": []}
    for tr, te in folds:
        mask = to_mask(selector(X[tr], y[tr]), X.shape[1])
        for g, idx in GROUPS.items():
            counts[g].append(mask[list(idx)].sum())
        counts["Noise"].append(mask[10:].sum())
    print(name, {g: round(np.mean(v), 1) for g, v in counts.items()})
"""