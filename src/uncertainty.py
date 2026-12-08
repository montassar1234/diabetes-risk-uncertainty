import numpy as np
import pandas as pd


def summarize(draws):
    low, high = np.quantile(draws, [.025, .975], axis=0)
    mean = draws.mean(axis=0)
    return pd.DataFrame(dict(mean=mean, low=low, high=high, width=high-low,
                             epistemic=draws.var(axis=0),
                             aleatoric=(draws*(1-draws)).mean(axis=0),
                             predictive=mean*(1-mean)))


def examples(pred):
    choices = {"Risque faible": pred["mean"], "Risque élevé": -pred["mean"],
               "Près du seuil": abs(pred["mean"]-.5), "Intervalle large": -pred.width,
               "Intervalle étroit": pred.width}
    used, rows = set(), []
    for label, scores in choices.items():
        i = next(i for i in scores.sort_values(kind="stable").index if i not in used)
        used.add(i)
        rows.append(dict(profil=label, **pred.loc[i].to_dict()))
    return pd.DataFrame(rows)


def risk_curve(pred):
    error = pred.sort_values("width", kind="stable").error.to_numpy()
    k = np.arange(1, len(error)+1)
    return pd.DataFrame(dict(coverage=k/len(error), risk=np.cumsum(error)/k))
