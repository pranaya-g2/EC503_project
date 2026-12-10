# EC503 project

Feature selection for high dimensional imbalanced classification.

Team members
Pranaya Govindaraj (gpranaya@bu.edu)
Jasmine Khakhunmalee (pkhakhu@bu.edu)
Zhuowan Wen (zhuowan@bu.edu)

## What this folder contains

The `code` directory holds runnable Python for LASSO and elastic net selection (Zhuowan), plus the shared fold harness in `shared_data.py`.

The `zhuowan/results` directory holds summary CSVs from completed runs. Full fold level CSVs can be regenerated locally.

Data tables are not stored in git. Place them under `data` as described below, or generate the add on synthetic tables with `code/generate_addon_data.py`.

## Data layout

Expected paths relative to the repo root

```
data/
  manifest_addon.csv
  folds/
  synthetic/
  synthetic_nl/
  bioresponse/
```

All methods use the shared fold files with seed 503. Do not standardize a table before the train or test split. Scaling belongs inside each training fold.

Bioresponse is OpenML 4134. The analyzed files keep y=1 as the positive or minority label in the y1 design tables.

## How to run Zhuowan selectors

From `code` after installing numpy, pandas, scikit-learn, and scipy

```
python run_member_b_bal.py
python run_member_b.py
python run_member_b_nonlinear_bal.py
python run_member_b_phase3_bio.py
```

`member_b_selectors.py` chooses columns with penalized logistic regression (saga). LASSO uses l1_ratio=1. Elastic net uses l1_ratio=0.5. Penalty strength is chosen by stratified 3 fold average precision on the training fold. The shared runner then refits logistic regression and a random forest on the kept columns.

We exclude `synth_p500_min01` because it has only four minority rows.

## Notes for graders

Software used is Python with scikit-learn. No GPU is required. Random seed is 503 wherever the shared harness sets it.
