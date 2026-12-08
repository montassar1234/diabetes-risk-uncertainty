"""Évaluation sur les jeux réservés. Aucun estimateur de base n'est réajusté ici."""
import json
from time import perf_counter

import arviz as az
import joblib
import numpy as np
import pandas as pd

from . import calibration, conformal_prediction as conformal
from .bayesian_model import probability_draws
from .classical_model import bootstrap_draws
from .distribution_shift import scenarios
from .evaluation import scores
from .experiment import context
from .uncertainty import examples, risk_curve, summarize


def evaluate(mode):
    cfg, out, raw, X, y, split = context(mode)
    dest = out/"metrics"
    info = json.loads((dest/"run.json").read_text())
    if mode == "full" and not info["diagnostics_passed"]:
        raise RuntimeError("Évaluation suspendue après échec des diagnostics")
    model, bag, prep = joblib.load(out/"models"/"estimators.joblib")
    trace = az.from_netcdf(out/"models"/"posterior.nc")
    xt, xc, xv = (X.loc[split[s]] for s in ["train", "cal", "test"])
    yc, yv = y.loc[xc.index].to_numpy(), y.loc[xv.index].to_numpy()
    def bayes(x):
        return probability_draws(trace, prep.transform(x))
    draws_cal = bayes(xc)
    cal_p = {"MAP": model.predict_proba(xc)[:,1], "Bayes": draws_cal.mean(axis=0)}
    temps = {m:calibration.temperature(p, yc) for m,p in cal_p.items()}
    levels = (.90, .95)
    cutoffs = {q:conformal.thresholds(cal_p["Bayes"],yc,q) for q in levels}
    width_cut = np.quantile(summarize(draws_cal).width, cfg["retention_target"])
    rows, sets_rows, allsets, curves, metric_rows = [], [], [], [], []
    for scenario, x in scenarios(xv):
        start = perf_counter()
        map_p = model.predict_proba(x)[:,1]
        point_time = perf_counter()-start
        start = perf_counter()
        boot = bootstrap_draws(bag, x)
        boot_low, boot_high = np.quantile(boot,[.025,.975],axis=0)
        boot_time = perf_counter()-start
        start = perf_counter()
        stats = summarize(bayes(x))
        bayes_time = perf_counter()-start
        p = stats["mean"].values
        for level,q in cutoffs.items():
            sets = conformal.predict_sets(p, q)
            sets_rows.append(dict(scenario=scenario, level=level, q0=q[0], q1=q[1],
                                  **conformal.assess(sets,yv)))
            allsets.extend(dict(scenario=scenario,level=level,id=int(i),y=int(label),
                                include_0=bool(s[0]),include_1=bool(s[1]))
                           for i,label,s in zip(x.index,yv,sets))
        for name,prob,width in [("MAP",map_p,boot_high-boot_low),("Bayes",p,stats.width)]:
            measures = scores(yv,prob,cfg["classification_threshold"],cfg["ece_bins"])
            rows.append(dict(scenario=scenario, model=name, **measures,
                             width=np.mean(width), predictive=np.mean(prob*(1-prob)),
                             epistemic=stats.epistemic.mean() if name=="Bayes" else None,
                             aleatoric=stats.aleatoric.mean() if name=="Bayes" else None))
            if scenario != "Référence":
                continue
            for state,pp in [("Brut",prob),("Température",calibration.scale(prob,temps[name]))]:
                metric_rows.append(dict(model=name, state=state,T=temps[name] if state!="Brut" else 1.,
                                        **scores(yv,pp,cfg["classification_threshold"],cfg["ece_bins"])))
                tab = calibration.reliability(yv,pp,cfg["ece_bins"])
                curves.append(tab.assign(model=name,state=state))
        if scenario == "Référence":
            pred = stats.assign(id=x.index.to_numpy(), y=yv, map=map_p, boot_low=boot_low,
                                boot_high=boot_high,error=((p>=cfg["classification_threshold"])!=yv))
            costs = [dict(model="MAP",fit_s=info["map_s"],inference_s=point_time),
                     dict(model="MAP + bootstrap",fit_s=info["map_s"]+info["bootstrap_s"],
                          inference_s=point_time+boot_time),
                     dict(model="Bayes",fit_s=info["bayes_s"],inference_s=bayes_time)]
    selected = pred.width <= width_cut
    def subset(name, mask):
        return dict(group=name,n=int(mask.sum()),coverage=mask.mean(),
                    risk=pred.loc[mask,"error"].mean(),width=pred.loc[mask,"width"].mean())
    groups = [subset("Toutes", np.ones(len(pred),dtype=bool)),
              subset("Retenues",selected), subset("Écartées",~selected),
              subset("Correctes",~pred.error),subset("Erreurs",pred.error)]
    # PPC conditionnel sur les entrées train, par quartile de glucose imputé.
    rng = np.random.default_rng(cfg["seed"]+3)
    replicates = rng.binomial(1,bayes(xt))
    glucose_groups = pd.qcut(prep.transform(xt)[:,1],4,labels=False,duplicates="drop")
    ppc = []
    for group in np.unique(glucose_groups):
        mask = glucose_groups == group
        rate = replicates[:,mask].mean(axis=1)
        ppc.append(dict(quartile=int(group+1), n=int(mask.sum()), observed=y.loc[xt.index].values[mask].mean(),
                        mean=rate.mean(), low=np.quantile(rate,.025), high=np.quantile(rate,.975)))
    # Différence appariée de Brier sur le test. Modèles et apprentissage fixés.
    delta = (pred["mean"]-yv)**2 - (pred["map"]-yv)**2
    reps = np.asarray(delta)[rng.integers(len(yv),size=(3000,len(yv)))].mean(axis=1)
    summary = dict(temperature=temps, cutoff_width=float(width_cut),
                   brier_difference=float(delta.mean()), paired_brier_interval=np.quantile(reps,[.025,.975]).tolist(),
                   test_n=len(yv))
    tables = {"performance":metric_rows,"shift":rows,"conformal":sets_rows,"sets":allsets,
              "reliability":pd.concat(curves),"predictions":pred,"examples":examples(pred),
              "risk_coverage":risk_curve(pred),"groups":groups,"costs":costs,"ppc":ppc,
              "missing":pd.DataFrame({"feature":X.columns,"zeros_raw":(raw==0).sum().values,
                    "missing_raw":raw.isna().sum().values,"missing_clean":X.isna().sum().values,
                    "train_median":xt.median().values})}
    for name,table in tables.items():
        pd.DataFrame(table).to_csv(dest/f"{name}.csv",index=False)
    (dest/"analysis.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    from .figures import make_figures
    make_figures(out, xt, y.loc[xt.index], trace)
    trace.close() if hasattr(trace,"close") else None
    print(pd.DataFrame(metric_rows).round(4).to_string(index=False),flush=True)
