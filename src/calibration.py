import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import log_loss


def scale(p, T):
    return expit(logit(np.clip(p, 1e-12, 1-1e-12)) / T)


def temperature(p, y):
    result = minimize_scalar(lambda log_t: log_loss(y, scale(p, np.exp(log_t)),
                                                     labels=[0, 1]),
                             method="bounded", bounds=(-3, 3))
    if not result.success:
        raise RuntimeError(result.message)
    return float(np.exp(result.x))


def reliability(y, p, bins=10):
    groups = np.minimum((np.asarray(p) * bins).astype(int), bins - 1)
    rows = pd.DataFrame({"bin": groups, "y": np.asarray(y), "p": p})
    return rows.groupby("bin").agg(n=("y", "size"), observed=("y", "mean"),
                                    predicted=("p", "mean")).reset_index()


def ece(y, p, bins=10):
    tab = reliability(y, p, bins)
    return np.average(abs(tab.observed - tab.predicted), weights=tab.n)
