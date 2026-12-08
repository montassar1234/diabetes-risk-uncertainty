import arviz as az
import numpy as np
import pymc as pm
from scipy.special import expit
from .preprocessing import FEATURES


def fit_bayes(Z, y, cfg, mode):
    settings = cfg[mode]
    with pm.Model(coords={"variable": FEATURES}) as model:
        intercept = pm.Normal("intercept", mu=0, sigma=cfg["prior_intercept_sd"])
        beta = pm.Normal("beta", mu=0, sigma=cfg["prior_beta_sd"], dims="variable")
        pm.Bernoulli("diagnostic", logit_p=intercept + pm.math.dot(Z, beta), observed=y)
        trace = pm.sample(draws=settings["draws"], tune=settings["tune"],
                          chains=settings["chains"], cores=1, random_seed=cfg["seed"],
                          target_accept=cfg["target_accept"], nuts_sampler="pymc",
                          compile_kwargs={"mode": "NUMBA"}, progressbar=False, return_inferencedata=True)
    return trace


def probability_draws(trace, Z):
    posterior = trace.posterior.stack(sample=("chain", "draw"))
    beta = posterior.beta.transpose("sample", "variable").values
    return expit(beta @ Z.T + posterior.intercept.values[:, None])


def diagnostics(trace):
    summary = az.summary(trace, var_names=["intercept", "beta"], round_to="none",
                         hdi_prob=.95)
    divergences = int(trace.sample_stats.diverging.sum())
    passed = (summary.r_hat.lt(1.01).all() and summary.ess_bulk.ge(400).all()
              and summary.ess_tail.ge(400).all() and divergences == 0)
    return summary, divergences, bool(passed)
