# Writer B matched-k (E1)

Unweighted LASSO and elastic-net rankings with fixed-k baseline refits.

## Files
- `lasso__matched_k.csv`, `elastic_net__matched_k.csv`: per-fold rows with `view=matched_k`, `k`, `weighting=unweighted`, and the four baselines from `baselines.py` (LR, LR_balanced, RF, RF_balanced).
- `../rankings/lasso.csv`, `../rankings/elastic_net.csv`: column order best-first (JSON list).
- `member_b_matched_k_summary_test.csv`: mean test metrics by dataset, method, classifier, and k.

## Settings
- Tables: 12 main synthetic + 3 Bioresponse.
- k in {5, 10, 20, 50}; for p=30 drop 50.
- Ranking: entry order on a 100-point lambda path from lambda_max down; never-entered columns by |coef| at the weakest lambda, then index.
- Seed 503 shared folds. Selection runtime excludes refit.

## Code
- `code_zhuowan/member_b_selectors.py` (`lasso_rank`, `elastic_net_rank`)
- `code_zhuowan/run_member_b_matched_k.py`
- `code_zhuowan/summarize_matched_k.py`
- `code_zhuowan/baselines.py`
