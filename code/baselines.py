"""
Baseline classifiers shared by every experiment.

Experiment 1 (imbalance, no selection): all four models on all features.
Experiment 2 (selection, no imbalance): LR and RF on all features are the
"all-features reference"; the same LR / RF are refit on each selector's
chosen features.

Usage:
    from baselines import make_baselines
    for name, model in make_baselines().items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 503


def make_lr(balanced=False, seed=SEED):
    """
    Logistic regression with feature standardization.

    Scaling matters for LR (features on different scales get penalized
    unequally); it is fit on the training fold only, inside the pipeline,
    so no test information leaks in.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=5000,
            class_weight="balanced" if balanced else None,
            random_state=seed,
        ),
    )


def make_rf(balanced=False, seed=SEED):
    """
    Random forest. Trees don't need feature scaling.
    """
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced" if balanced else None,
        n_jobs=-1,
        random_state=seed,
    )


def make_baselines(seed=SEED):
    """
    Fresh, unfitted copies of the four baseline models.

    Call this once per fold so every fold starts from untrained models.
    """
    return {
        "LR": make_lr(balanced=False, seed=seed),
        "LR_balanced": make_lr(balanced=True, seed=seed),
        "RF": make_rf(balanced=False, seed=seed),
        "RF_balanced": make_rf(balanced=True, seed=seed),
    }


if __name__ == "__main__":
    
    from sklearn.datasets import make_classification
    from sklearn.metrics import average_precision_score

    X, y = make_classification(n_samples=400, n_features=30, n_informative=4,
                               weights=[0.95], random_state=SEED)
    split = 300
    for name, model in make_baselines().items():
        model.fit(X[:split], y[:split])
        proba = model.predict_proba(X[split:])[:, 1]
        print(f"{name:12s} PR-AUC = {average_precision_score(y[split:], proba):.3f}")