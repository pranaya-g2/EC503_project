from data_utils import list_datasets
from evaluations import run_as_tuned

names = [n for n in list_datasets()
         if "red20" not in n and n != "synth_p500_min01"]

def keep_all(X_train, y_train):
    return list(range(X_train.shape[1]))

run_as_tuned(names, keep_all, "all_features", "unweighted",
             out_path="results/A/all_features__as_tuned.csv")