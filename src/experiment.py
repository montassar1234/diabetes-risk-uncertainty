"""Orchestration des ajustements. Les chronomètres excluent la sérialisation."""
from importlib.metadata import version
import json
import platform
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from .preprocessing import ROOT, clean, load_data, partitions, processor
from .classical_model import fit_map, bootstrap
from .bayesian_model import fit_bayes, diagnostics


def context(mode):
    cfg = yaml.safe_load((ROOT/"config.yaml").read_text(encoding="utf-8"))
    out = ROOT/"outputs" if mode == "full" else ROOT/"outputs"/"quick"
    for folder in ("models", "metrics", "figures"):
        (out/folder).mkdir(parents=True, exist_ok=True)
    raw, y = load_data()
    return cfg, out, raw, clean(raw), y, partitions(y, cfg)


def timed(fn, *args):
    start = perf_counter()
    result = fn(*args)
    return result, perf_counter()-start


def fit(mode):
    cfg, out, raw, X, y, split = context(mode)
    idx = split["train"]
    xt, yt = X.loc[idx], y.loc[idx]
    dest = out/"models"
    map_model, t_map = timed(fit_map, xt, yt, cfg["C"])
    bag, t_boot = timed(bootstrap, xt, yt, cfg[mode]["bootstrap"], cfg["C"],
                        np.random.default_rng(cfg["seed"]+2))
    start = perf_counter()
    prep = processor().fit(xt)
    trace = fit_bayes(prep.transform(xt), yt.values, cfg, mode)
    t_bayes = perf_counter()-start
    diag, div, ok = diagnostics(trace)
    diag.to_csv(out/"metrics"/"mcmc.csv", index_label="parametre")
    trace.to_netcdf(dest/"posterior.nc")
    joblib.dump((map_model, bag, prep), dest/"estimators.joblib", compress=3)
    info = dict(mode=mode, seed=cfg["seed"], settings=cfg[mode], map_s=t_map,
                bootstrap_s=t_boot, bayes_s=t_bayes, diagnostics_passed=ok,
                divergences=div, python=platform.python_version(), system=platform.platform(),
                packages={p:version(p) for p in ["numpy", "scipy", "pandas", "pymc",
                          "arviz", "matplotlib", "scikit-learn", "pytensor"]})
    (out/"metrics"/"run.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    pd.concat([pd.DataFrame({"id": ids, "partition": name, "y": y.loc[ids].values})
               for name,ids in split.items()]).to_csv(out/"metrics"/"partitions.csv",index=False)
    if mode == "full" and not ok:
        raise RuntimeError("Diagnostics insuffisants. Examiner mcmc.csv avant interprétation.")
    return info
