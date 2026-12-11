# EC503 project

Feature selection for high dimensional imbalanced classification.

Team members
Pranaya Govindaraj (gpranaya@bu.edu)
Jasmine Khakhunmalee (pkhakhu@bu.edu)
Zhuowan Wen (zhuowan@bu.edu)

## What this folder contains

The `code` directory holds runnable Python for LASSO and elastic net selection (Zhuowan), the shared fold harness in `shared_data.py`, and `baselines.py` for the four shared refit models.

The `zhuowan/results` directory holds summary CSVs from completed runs, including matched-k (E1) outputs under `zhuowan/results/matched_k/` and rankings under `zhuowan/results/rankings/`. Full fold level CSVs can be regenerated locally.

The `zhuowan/final_report` directory holds Zhuowan's Writer B draft sections (tex, pdf, docx) and figures for the group report.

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

## How to run Zhuowan selectors (as-tuned)

From `code` after installing numpy, pandas, scikit-learn, and scipy

```
python run_member_b_bal.py
python run_member_b.py
python run_member_b_nonlinear_bal.py
python run_member_b_phase3_bio.py
```

`member_b_selectors.py` chooses columns with penalized logistic regression (saga). LASSO uses l1_ratio=1. Elastic net uses l1_ratio=0.5. Penalty strength is chosen by stratified 3 fold average precision on the training fold. The shared runner then refits logistic regression and a random forest on the kept columns.

We exclude `synth_p500_min01` because it has only four minority rows.

## How to run matched-k (E1)

Matched-k keeps the same number of columns for every selector so comparisons do not mix different sparsity levels. Rankings follow entry order on a 100-point lambda path from lambda_max down. Columns that never enter are ordered by absolute coefficient at the weakest lambda, then by column index.

```
python run_member_b_matched_k.py
python summarize_matched_k.py
```

Useful options

```
python run_member_b_matched_k.py --smoke
python run_member_b_matched_k.py --method lasso
python run_member_b_matched_k.py --tables synth_p500_min20 bioresponse_min20_y1
```

Default tables are the 12 main synthetic tables plus 3 Bioresponse tables. The k grid is {5, 10, 20, 50}; for p=30 the value 50 is dropped. Refits use the four models in `baselines.py` (LR, LR_balanced, RF, RF_balanced). Selection runtime excludes the refit.

Outputs

```
zhuowan/results/rankings/lasso.csv
zhuowan/results/rankings/elastic_net.csv
zhuowan/results/matched_k/lasso__matched_k.csv
zhuowan/results/matched_k/elastic_net__matched_k.csv
zhuowan/results/matched_k/member_b_matched_k_summary_test.csv
```

See `zhuowan/results/matched_k/README_matched_k.md` for column details.

## Notes for graders

Software used is Python with scikit-learn. No GPU is required. Random seed is 503 wherever the shared harness sets it. Matched-k rankings and as-tuned selection both use only the training fold for standardization and model fitting.
