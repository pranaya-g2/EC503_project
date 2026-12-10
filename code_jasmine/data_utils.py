"""
Shared data loading for the EC 503 project.

Folder layout expected:
    project/
        data_utils.py
        data/
            bioresponse/
                .csv
            synthetic/
                .csv
        our_code.py

Every CSV has a column named "y" (0/1) and the rest are features.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

def load_dataset(name, data_dir=DATA_DIR):
    # return X (features, float array) and y (labels, 0/1 int array).
    # subfolder = "bioresponse" 
    if name.startswith("bioresponse"): 
        subfolder = "bioresponse"
    elif name.startswith("synth_nl"): 
        subfolder = "synthetic_nl"
    else:
        subfolder = "synthetic"
    df = pd.read_csv(Path(data_dir) / subfolder / f"{name}.csv")
    y = df["y"].astype(int).to_numpy()
    X = df.drop(columns="y").to_numpy(dtype=float)
    return X, y

def list_datasets(group=None, data_dir=DATA_DIR):
    """
    This function can be used to load each group of datasets separately.
    list_datasets(): list all
    list_datasets("name_of_dataset"): list each separately
    """
    folder = group if group else "*"
    return sorted(p.stem for p in Path(data_dir).glob(f"{folder}/*.csv"))

if __name__ == "__main__":
    for name in list_datasets(): # change here
        try:
            X, y = load_dataset(name)
            print(f"{name}: X {X.shape}, y=1: {(y == 1).sum()}, "
                  f"y=0: {(y == 0).sum()}")
        except FileNotFoundError:
            print(f"{name}: file not found in {DATA_DIR}")
