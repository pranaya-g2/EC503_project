"""Stability selection with an L1-logistic base selector (Meinshausen and Buhlmann, 2010).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def half_sample(y, rng, stratified):
    if not stratified:
        return np.sort(rng.choice(len(y), size=len(y) // 2, replace=False))
    parts = [rng.choice(np.flatnonzero(y == c), size=(y == c).sum() // 2, replace=False)
             for c in np.unique(y)]
    return np.sort(np.concatenate(parts))


def lambda_max(X, y):
    """Smallest lambda at which every coefficient is zero."""
    yc = (y == y.max()).astype(float)
    return float(np.max(np.abs(X.T @ (yc - yc.mean()))))


def fit_path(X, y, lambdas):
    """Selected columns at each lambda, shape (L, p)."""
    sel = np.zeros((len(lambdas), X.shape[1]), dtype=bool)
    for l, lam in enumerate(lambdas):
        clf = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=1.0 / lam, intercept_scaling=10.0, max_iter=1000, tol=1e-4).fit(X, y)
        sel[l] = clf.coef_.ravel() != 0
    return sel


def stability_selection(X, y, B=50, pi_thr=0.6, V_max=1.0, stratified=True,
                        n_lambdas=40, lambda_min_ratio=0.01, seed=503):
    """Returns (stable columns, selection probabilities pi_path of shape (L, p), m), where
    the first m lambdas form the region whose expected false selections are at most V_max."""
    Xs = StandardScaler().fit_transform(X)
    n, p = Xs.shape
    halves = [half_sample(y, np.random.default_rng(int(s)), stratified) for s in np.random.SeedSequence(seed).generate_state(B)]
    lam1 = max(lambda_max(Xs[I], y[I]) for I in halves)
    lambdas = lam1 * np.logspace(0, np.log10(lambda_min_ratio), n_lambdas)
    sels = np.stack([fit_path(Xs[I], y[I], lambdas) for I in halves])
    q_max = np.sqrt(V_max * (2 * pi_thr - 1) * p)
    q_hat = np.logical_or.accumulate(sels, axis=1).sum(axis=2).mean(axis=0)
    ok = np.flatnonzero(q_hat <= q_max)
    m = int(ok[-1]) + 1 if len(ok) else 0
    pi_path = sels.mean(axis=0)
    stable = (np.flatnonzero(pi_path[:m].max(axis=0) >= pi_thr) if m else np.array([], dtype=int))
    return stable, pi_path, m
