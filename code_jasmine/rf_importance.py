"""
RF importance feature selector.

- Fits a random forest on the training fold 
- Ranks features by mean decrease in impurity (sklearn's feature_importances_)
- Keeps the top k
**k is chosen by inner stratified 3-fold CV over K_GRID, scored by PR-AUC of
logistic regression refit on the top-k features -- the same rule as kernel
RFE, so the two selectors are comparable. Importances are recomputed inside
each inner split, so the inner validation rows never influence the ranking.
"""
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 503
K_GRID = (5, 10, 20, 50, 100)
INNER_FOLDS = 3


def _forest(balanced, seed):
    return RandomForestClassifier(n_estimators=300,
        class_weight="balanced" if balanced else None,
        n_jobs=-1, random_state=seed)


def _scorer_model(seed):
    # unweighted LR, as used for the refit in every selector
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=5000, random_state=seed))


def rank_features(X, y, balanced=False, seed=SEED):
    """
    Feature indices sorted from most to least important.
    """
    rf = _forest(balanced, seed).fit(X, y)
    return np.argsort(rf.feature_importances_)[::-1]


def choose_k(X, y, balanced=False, seed=SEED, k_grid=K_GRID):
    """
    Pick k by inner stratified CV; returns (best_k, {k: mean PR-AUC}).
    """
    p = X.shape[1]
    ks = sorted({min(k, p) for k in k_grid})          # e.g. p=30 -> 5, 10, 20, 30
    skf = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    scores = {k: [] for k in ks}
    for tr, va in skf.split(X, y):
        order = rank_features(X[tr], y[tr], balanced, seed)
        both_classes = (len(np.unique(y[va])) == 2)
        for k in ks:
            if not both_classes:
                scores[k].append(np.nan)
                continue
            cols = order[:k]
            m = clone(_scorer_model(seed)).fit(X[tr][:, cols], y[tr])
            proba = m.predict_proba(X[va][:, cols])[:, 1]
            scores[k].append(average_precision_score(y[va], proba))
    means = {k: float(np.nanmean(v)) if not np.all(np.isnan(v)) else -np.inf
             for k, v in scores.items()}
    best_k = max(ks, key=lambda k: (means[k], -k)) # in max>1, pick the second max
    return best_k, means


def make_rf_selector(balanced=False, seed=SEED, k_grid=K_GRID):
    """
    Return a selector(X_train, y_train) -> boolean mask for evaluate().
    """
    def rf_importance_selector(X_train, y_train):
        k, _ = choose_k(X_train, y_train, balanced, seed, k_grid)
        order = rank_features(X_train, y_train, balanced, seed)
        mask = np.zeros(X_train.shape[1], dtype=bool)
        mask[order[:k]] = True
        return mask
    rf_importance_selector.__name__ = ("rf_importance_balanced" if balanced
                                       else "rf_importance")
    return rf_importance_selector


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=400, n_features=500, n_informative=10,
                               n_redundant=0, shuffle=False, random_state=SEED)
    k, means = choose_k(X, y)
    order = rank_features(X, y)
    print("PR-AUC by k:", {kk: round(v, 3) for kk, v in means.items()})
    print("chosen k:", k)
    print("true columns (0-9) in top k:", int(np.sum(order[:k] < 10)), "of", k)