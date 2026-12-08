import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from .preprocessing import processor


def fit_map(X, y, C):
    model = make_pipeline(processor(), LogisticRegression(C=C, solver="lbfgs",
                                                          max_iter=500, tol=1e-8))
    return model.fit(X, y)


def bootstrap(X, y, count, C, rng):
    """Rééchantillonnage de paires, avec réestimation de l'imputation et de l'échelle."""
    models = []
    for _ in range(count):
        sample = rng.integers(len(X), size=len(X))
        models.append(fit_map(X.iloc[sample], y.iloc[sample], C))
    return models


def bootstrap_draws(models, X):
    return np.stack([model.predict_proba(X)[:, 1] for model in models])
