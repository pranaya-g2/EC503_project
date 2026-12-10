"""LASSO and elastic net column selection for Member B (Zhuowan).

These functions plug into shared_data.run_method. That runner standardizes
the training fold before it calls select, then refits logistic regression
and a random forest on the columns returned here. The functions only choose
columns. They do not use class weights, and they do not look at the true
columns stored in info.
"""

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold

SEED = 503
ZERO = 1e-8


def _select(X, y, l1_ratio, seed=SEED):
    """Keep columns whose penalized logistic weight is not zero.

    The penalty strength is chosen by 3 fold stratified cross validation
    on this training fold, scored by average precision. l1_ratio=1 is
    LASSO. l1_ratio=0.5 is the elastic net used in the minimum plan.
    """
    model = LogisticRegressionCV(
        Cs=10,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
        l1_ratios=(float(l1_ratio),),
        solver="saga",
        scoring="average_precision",
        max_iter=4000,
        n_jobs=-1,
        random_state=seed,
        use_legacy_attributes=False,
    )
    model.fit(X, y)
    kept = np.flatnonzero(np.abs(np.ravel(model.coef_)) > ZERO)
    return kept


def lasso_select(X, y, info=None):
    return _select(X, y, l1_ratio=1.0)


def elastic_net_select(X, y, info=None):
    return _select(X, y, l1_ratio=0.5)
