"""Recursive feature elimination with a degree-2 polynomial-kernel SVM (Guyon et al., 2002).

Ranking criterion DeltaJ(i) = 1/2 a'Ha - 1/2 a'H(-i)a, in closed form for the kernel
K(x, x') = (gamma x.x' + 1)^2
"""

import numpy as np
from sklearn.base import clone
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

K_GRID = (5, 10, 20, 50, 100)


def kernel_dJ(est):
    Xsv, v, g = est.support_vectors_, est.dual_coef_.ravel(), est._gamma
    A = g * (Xsv @ Xsv.T) + est.coef0
    Z = v[:, None] * Xsv
    dJ = g * (Z * (A @ Z)).sum(axis=0) - 0.5 * g**2 * (v @ Xsv**2) ** 2
    return np.sqrt(dJ - dJ.min()) # squaring keeps same order as delta J


def make_svc(class_aware=False):
    return SVC(kernel="poly", degree=2, coef0=1.0, gamma="scale", C=1.0,
               class_weight="balanced" if class_aware else None)


def kernel_rfe_ranking(X, y, class_aware=False, rho=0.1, fine_below=100):
    """All columns, most important first: drop a fraction rho per round down to
    `fine_below` columns, then one per round."""
    svc = make_svc(class_aware)
    keep, tail = np.arange(X.shape[1]), []
    if X.shape[1] > fine_below:
        coarse = RFE(svc, n_features_to_select=fine_below, step=rho, importance_getter=kernel_dJ).fit(X, y)
        keep = np.flatnonzero(coarse.support_)
        dropped = np.flatnonzero(~coarse.support_)
        tail = dropped[np.argsort(coarse.ranking_[dropped], kind="stable")].tolist()
    fine = RFE(clone(svc), n_features_to_select=1, step=1, importance_getter=kernel_dJ).fit(X[:, keep], y)
    return np.array(keep[np.argsort(fine.ranking_, kind="stable")].tolist() + tail)


def kernel_rfe(X, y, class_aware=False, k_grid=K_GRID, seed=503):
    """Returns (selected columns, full ranking). k is chosen by inner 3-fold stratified CV
    on PR-AUC of a logistic regression refit on the top k columns."""
    ks = [k for k in k_grid if k <= X.shape[1]] or [X.shape[1]]
    cw = "balanced" if class_aware else None
    scores = np.zeros(len(ks))
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y):
        sc = StandardScaler().fit(X[tr])
        Xtr, Xva = sc.transform(X[tr]), sc.transform(X[va])
        order = kernel_rfe_ranking(Xtr, y[tr], class_aware)
        for j, k in enumerate(ks):
            lr = LogisticRegression(max_iter=5000, class_weight=cw).fit(Xtr[:, order[:k]], y[tr])
            scores[j] += average_precision_score(y[va], lr.predict_proba(Xva[:, order[:k]])[:, 1])
    k = ks[int(np.argmax(scores))]
    order = kernel_rfe_ranking(StandardScaler().fit_transform(X), y, class_aware)
    return np.sort(order[:k]), order
