# E3: LASSO / EN as-tuned on nonlinear imbalanced data

Required tables
- synth_nl_p500_min20, synth_nl_p500_min05
- synth_nl_p30_min20, synth_nl_p30_min05

Settings match other Writer B as-tuned runs: shared folds, seed 503, unweighted selector, LR / RF / Balanced_LR / Balanced_RF refits.

Files
- lasso__as_tuned_nl_imbalance.csv
- elastic_net__as_tuned_nl_imbalance.csv
- e3_nl_imbalance_summary_test.csv

Code
- code_zhuowan/run_member_b_e3_nl_imbalance.py
