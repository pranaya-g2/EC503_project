"""Member B: LASSO and elastic-net column selection.

These functions plug into shared_data.run_method. That runner standardizes
the training fold before it calls select, then refits logistic regression
and a random forest on the columns returned here. The functions only choose
columns. They do not use class weights, and they do not look at the true
columns stored in info.

rank_penalized / lasso_rank / elastic_net_rank implement the matched-k
ranking rule from the work-split PDF: entry order on a 100-point lambda
path from lambda_max downward; never-entered columns follow by absolute
coefficient at the smallest lambda, then by column index.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold

SEED = 503
ZERO = 1e-8
N_LAMBDAS = 100
PATH_MIN_RATIO = 1e-4


def _select(X, y, l1_ratio, seed=SEED):
    """Keep columns whose penalized logistic weight is not zero.

    The penalty strength is chosen by 3-fold stratified cross-validation
    on this training fold, scored by average precision. l1_ratio=1 is
    LASSO. l1_ratio=0.5 is the elastic net in the minimum plan.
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


def _lambda_max(X, y, l1_ratio):
    """Null-model lambda scale so the path starts with all coefficients zero."""
    n = X.shape[0]
    y_c = y.astype(float) - float(y.mean())
    corr = np.max(np.abs(X.T @ y_c)) / max(n, 1)
    # elastic-net null needs a larger lambda when l1_ratio < 1
    return max(corr / max(float(l1_ratio), 1e-6), 1e-8)


def rank_penalized(X, y, l1_ratio, n_lambdas=N_LAMBDAS, seed=SEED,
                   max_iter=1500, tol=1e-3):
    """Return column indices ordered best-first for matched-k selection.

    X must already be standardized on the training fold only.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n, p = X.shape
    lam_max = _lambda_max(X, y, l1_ratio)
    lambdas = np.geomspace(lam_max, lam_max * PATH_MIN_RATIO, n_lambdas)

    entry = np.full(p, np.inf, dtype=float)
    last_abs = np.zeros(p, dtype=float)

    # sklearn >=1.8: leave penalty at default; l1_ratio in (0,1] selects elastic-net/L1
    clf = LogisticRegression(
        l1_ratio=float(l1_ratio),
        solver="saga",
        warm_start=True,
        max_iter=max_iter,
        tol=tol,
        random_state=seed,
        fit_intercept=True,
    )
    # Early-exit once every column has entered, or we already have a full top-100 order.
    for i, lam in enumerate(lambdas):
        clf.set_params(C=1.0 / lam)
        clf.fit(X, y)
        coef = np.abs(np.ravel(clf.coef_))
        last_abs = coef
        newly = (entry == np.inf) & (coef > ZERO)
        entry[newly] = float(i)
        n_entered = int(np.isfinite(entry).sum())
        if n_entered >= min(p, 100) and i >= 10:
            # finish at the weakest lambda so never-entered cols get |coef|
            if i < len(lambdas) - 1:
                clf.set_params(C=1.0 / lambdas[-1])
                clf.fit(X, y)
                last_abs = np.abs(np.ravel(clf.coef_))
                newly = (entry == np.inf) & (last_abs > ZERO)
                entry[newly] = float(len(lambdas) - 1)
            break

    # primary: earlier entry; secondary: larger |coef| at end of path; tertiary: index
    order = np.lexsort((np.arange(p), -last_abs, entry))
    return order.astype(int)


def lasso_rank(X, y, info=None):
    return rank_penalized(X, y, l1_ratio=1.0)


def elastic_net_rank(X, y, info=None):
    return rank_penalized(X, y, l1_ratio=0.5)
