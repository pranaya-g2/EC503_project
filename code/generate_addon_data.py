"""
generate_addon_data.py  --  EC503 project, add-on shared tables (seed 503)

Builds ONLY the files the original generator (generate_shared_data.py) does not
make. It never overwrites an existing file. Same conventions as the shared data:
first column is the label y, then x0, x1, ...; no standardization; seed 503.

New files
---------
synthetic/synth_p500_bal.csv          linear, 400 rows, 500 cols, 200/200   (Phases 1-2)
synthetic/synth_p30_bal.csv           linear, 400 rows,  30 cols, 200/200   (Phases 1-2)
synthetic/synth_p500_min01_n2000.csv  linear, 2000 rows, 500 cols, 20 minority (1%)
                                      replaces the unusable 400-row 1% file
synthetic/synth_nl_p500_{bal,min20,min05}.csv
                                      nonlinear, 400 rows, 500 cols, 200/80/20 minority
synthetic/synth_nl_p30_{bal,min20,min05}.csv
                                      nonlinear, 400 rows,  30 cols, 200/80/20 minority
bioresponse/bioresponse_bal_n1807.csv.gz
                                      1807 rows from bioresponse_full: 904 y=1,
                                      903 y=0. Same row count as
                                      bioresponse_min05_y1, so bal vs min05_y1
                                      changes only the class balance.

Bioresponse minority label is y=1 (team decision, Nov 14 2026), the same as the
synthetic files. Only the y=1 design is used: bioresponse_full, *_min20_y1,
*_min05_y1 and bal_n1807 (BIO_TABLES below). The old y=0 files
(bioresponse_min20, bioresponse_min05, bioresponse_bal_n2141) are ignored.
Bioresponse files may be .csv or .csv.gz; the .csv.gz copy is used if both exist.
folds/<file stem>.csv                 one row per table row: fold id 0-4 from
                                      StratifiedKFold(5, shuffle=True, random_state=503),
                                      for EVERY table in the folder (old and new)
manifest_addon.csv                    every table: n, p, minority label/count/rate,
                                      true / linear / quadratic / interaction columns

Nonlinear design (synth_nl_*)
-----------------------------
All 500 columns are independent N(0,1). Ten columns are useful:
    x0-x3   linear terms           x0 + x1 + x2 + x3
    x4-x7   two product pairs      2 * (x4*x5 + x6*x7)
    x8-x9   two quadratic terms    2 * [(x8^2 - 1) + (x9^2 - 1)] / sqrt(2)
Each product and each centred square has variance 1 before its weight of 2.
A latent score adds Gaussian noise,
    s = (sum of the weighted terms) + sigma * e,   e ~ N(0,1),  sigma = 1,
and the rows with the highest s form the minority class (y=1), exactly
round(pi * n) of them, so the counts match the linear files (200 / 80 / 20).
Because each x is symmetric around 0, cov(x4, x4*x5) = E[x4^2] E[x5] = 0 and
cov(x8, x8^2) = E[x8^3] = 0: x4-x9 have zero linear correlation with the score,
which is why a linear selector (LASSO, elastic net) should miss them.
The weight 2 on the nonlinear terms was chosen so that, on the ten true columns
alone, a random forest clearly beats logistic regression. With weight 1 the linear part dominated and the two
classifiers scored the same.

Usage
-----
    python generate_addon_data.py --data-dir path/to/shared-data
    python generate_addon_data.py --data-dir shared-data --check-linear
        (--check-linear regenerates synth_p500_min20 with the settings assumed
         below and compares it with the existing file, to confirm the new linear
         files use exactly the same generator settings as the old ones)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold

SEED = 503
N_FOLDS = 5
POS_LABEL = 1        # minority label in every table (synthetic and Bioresponse)

# Bioresponse tables in use (y=1 minority design), as file stems.
BIO_FULL = "bioresponse_full"
BIO_BAL = "bioresponse_bal_n1807"
BIO_TABLES = ["bioresponse_min20_y1", "bioresponse_min05_y1", BIO_BAL, BIO_FULL]
BIO_BAL_COUNTS = {1: 904, 0: 903}     # same n as bioresponse_min05_y1 (90 + 1717)

LINEAR_KW = dict(
    n_informative=10, n_redundant=0, n_repeated=0, n_clusters_per_class=1,
    class_sep=1.0, flip_y=0, shuffle=False, random_state=SEED,
)

NL_SIGMA = 1.0                 # noise sd on the latent score
NL_W_LIN, NL_W_INT, NL_W_QUAD = 1.0, 2.0, 2.0   # term weights
NL_LINEAR = [0, 1, 2, 3]
NL_PAIRS = [(4, 5), (6, 7)]
NL_QUAD = [8, 9]


# --------------------------------------------------------------------- helpers
def to_frame(X, y):
    cols = {"y": y.astype(int)}
    cols.update({f"x{j}": X[:, j] for j in range(X.shape[1])})
    return pd.DataFrame(cols)


def write_new(df, path, made):
    if path.exists():
        print(f"  skip (exists): {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)          # .gz suffix -> gzip automatically
    made.append(path)
    print(f"  wrote {path}  rows={len(df)}  cols={df.shape[1]-1}  "
          f"counts={df['y'].value_counts().sort_index().to_dict()}")


def linear_table(n, p, minority_rate):
    weights = None if minority_rate == 0.5 else [1 - minority_rate, minority_rate]
    X, y = make_classification(n_samples=n, n_features=p, weights=weights, **LINEAR_KW)
    return to_frame(X, y)


def nonlinear_table(n, p, minority_rate, rng):
    X = rng.standard_normal((n, p))
    s = NL_W_LIN * X[:, NL_LINEAR].sum(axis=1)
    for a, b in NL_PAIRS:
        s += NL_W_INT * X[:, a] * X[:, b]
    for q in NL_QUAD:
        s += NL_W_QUAD * (X[:, q] ** 2 - 1) / np.sqrt(2)
    s += NL_SIGMA * rng.standard_normal(n)
    k = int(round(minority_rate * n))
    y = np.zeros(n, dtype=int)
    y[np.argsort(-s)[:k]] = 1             # top-k latent scores = minority
    return to_frame(X, y)


def bio_path(data_dir, name):
    """Existing Bioresponse file for a stem: .csv.gz if present, else .csv, else None."""
    for suffix in (".csv.gz", ".csv"):
        path = data_dir / "bioresponse" / f"{name}{suffix}"
        if path.exists():
            return path
    return None


def table_files(data_dir):
    files = sorted(data_dir.glob("synthetic/*.csv"))
    for name in BIO_TABLES:               # y=1 design only; full table last
        path = bio_path(data_dir, name)
        if path is None:
            print(f"  WARNING: bioresponse/{name}.csv(.gz) not found; skipped")
        else:
            files.append(path)
    return files


def stem(path):
    return path.name.replace(".csv.gz", "").replace(".csv", "")


# ------------------------------------------------------------------- builders
def build_linear(data_dir, made):
    syn = data_dir / "synthetic"
    write_new(linear_table(400, 500, 0.5), syn / "synth_p500_bal.csv", made)
    write_new(linear_table(400, 30, 0.5), syn / "synth_p30_bal.csv", made)
    write_new(linear_table(2000, 500, 0.01), syn / "synth_p500_min01_n2000.csv", made)


def build_nonlinear(data_dir, made):
    syn = data_dir / "synthetic"
    offset = 0
    for p in (500, 30):
        for rate, tag in [(0.5, "bal"), (0.20, "min20"), (0.05, "min05")]:
            # one generator per file, seeded from (503, fixed offset), so each
            # file is reproducible on its own and the files are independent draws
            rng = np.random.default_rng([SEED, offset])
            offset += 1
            write_new(nonlinear_table(400, p, rate, rng),
                      syn / f"synth_nl_p{p}_{tag}.csv", made)


def build_bioresponse(data_dir, made):
    existing = bio_path(data_dir, BIO_BAL)
    if existing is not None:
        print(f"  skip (exists): {existing}")
        return
    full_path = bio_path(data_dir, BIO_FULL)
    if full_path is None:
        print(f"  WARNING: bioresponse/{BIO_FULL}.csv(.gz) not found; "
              "Bioresponse balanced file not made")
        return
    out = data_dir / "bioresponse" / f"{BIO_BAL}.csv.gz"
    full = pd.read_csv(full_path)
    rng = np.random.default_rng(SEED)
    take1 = rng.choice(np.flatnonzero(full["y"].values == 1),
                       size=BIO_BAL_COUNTS[1], replace=False)
    take0 = rng.choice(np.flatnonzero(full["y"].values == 0),
                       size=BIO_BAL_COUNTS[0], replace=False)
    idx = rng.permutation(np.concatenate([take1, take0]))
    write_new(full.iloc[idx].reset_index(drop=True), out, made)


def build_folds(data_dir):
    fold_dir = data_dir / "folds"
    fold_dir.mkdir(exist_ok=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f in table_files(data_dir):
        out = fold_dir / f"{stem(f)}.csv"
        if out.exists():
            continue
        y = pd.read_csv(f, usecols=["y"])["y"].values
        fold = np.empty(len(y), dtype=int)
        for k, (_, test) in enumerate(skf.split(np.zeros(len(y)), y)):
            fold[test] = k
        pd.DataFrame({"row": np.arange(len(y)), "fold": fold}).to_csv(out, index=False)
    print(f"  folds in {fold_dir}")


def build_manifest(data_dir):
    rows = []
    for f in table_files(data_dir):
        y = pd.read_csv(f, usecols=["y"])["y"].values
        p = len(pd.read_csv(f, nrows=0).columns) - 1
        name = f.name
        # Minority label is 1 by design in every table. Balanced files and
        # bioresponse_full (where y=1 is actually the LARGER class) also get 1,
        # so PR-AUC / F1 are always measured on the same class.
        minority = POS_LABEL
        n_min = int((y == minority).sum())
        intended_majority = name.startswith(BIO_FULL) or "_bal" in name
        if n_min > len(y) / 2 and not intended_majority:
            print(f"  WARNING: {name}: label {minority} is the majority class "
                  f"({n_min}/{len(y)}) -- check this file")
        lin, quad, inter, true = [], [], [], []
        if name.startswith("synth_nl_"):
            lin = NL_LINEAR
            inter = [j for pair in NL_PAIRS for j in pair]
            quad = NL_QUAD
            true = sorted(lin + inter + quad)
            gen = "generate_addon_data.py (nonlinear latent score, top-k)"
        elif name.startswith("synth_"):
            lin = true = list(range(10))
            gen = "make_classification (linear)"
        else:
            gen = "OpenML 4134 subsample"
        min_per_fold = n_min / N_FOLDS
        rows.append(dict(
            file=str(f.relative_to(data_dir)), n=len(y), p=p,
            pos_label=minority, n_minority=n_min,
            minority_rate=round(n_min / len(y), 4),
            true_cols=json.dumps([f"x{j}" for j in true]),
            linear_cols=json.dumps([f"x{j}" for j in lin]),
            quadratic_cols=json.dumps([f"x{j}" for j in quad]),
            interaction_cols=json.dumps([f"x{j}" for j in inter]),
            folds_ok=min_per_fold >= 2,     # >= 2 minority rows per test fold
            generator=gen,
        ))
    out = data_dir / "manifest_addon.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  wrote {out} ({len(rows)} tables)")


def check_linear(data_dir):
    path = data_dir / "synthetic" / "synth_p500_min20.csv"
    if not path.exists():
        print(f"  cannot check: {path} not found")
        return
    old = pd.read_csv(path)
    new = linear_table(400, 500, 0.20)
    same = old.shape == new.shape and np.array_equal(old["y"], new["y"]) and \
        np.allclose(old.drop(columns="y").values, new.drop(columns="y").values)
    print("  linear settings MATCH the existing files" if same else
          "  MISMATCH: edit LINEAR_KW to match generate_shared_data.py before using "
          "the new linear files (delete them and rerun)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="shared-data", type=Path)
    ap.add_argument("--check-linear", action="store_true")
    args = ap.parse_args()
    d = args.data_dir
    made = []
    if args.check_linear:
        print("Checking linear generator settings:")
        check_linear(d)
    print("Linear add-ons:")
    build_linear(d, made)
    print("Nonlinear tables:")
    build_nonlinear(d, made)
    print("Bioresponse balanced:")
    build_bioresponse(d, made)
    print("Folds and manifest:")
    build_folds(d)
    build_manifest(d)
    print(f"Done. {len(made)} new tables.")


if __name__ == "__main__":
    main()
