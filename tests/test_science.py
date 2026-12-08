import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import brier_score_loss

from src.calibration import ece, reliability, scale, temperature
from src.conformal_prediction import assess, predict_sets, thresholds
from src.distribution_shift import scenarios
from src.evaluation import scores
from src.preprocessing import ROOT, clean, load_data, partitions, processor
from src.uncertainty import summarize, risk_curve


def test_dataset_and_zero_semantics():
    raw,y=load_data()
    x=clean(raw)
    assert raw.shape==(768,8) and y.sum()==268
    assert raw.isna().sum().sum()==0
    assert x.isna().sum().tolist()==[0,5,35,227,374,11,0,0]
    assert x.Grossesses.eq(0).any()


def test_partition_independence_and_preprocessing():
    raw,y=load_data()
    cfg=yaml.safe_load((ROOT/"config.yaml").read_text())
    idx=partitions(y,cfg)
    assert sorted(np.concatenate(list(idx.values())))==list(range(768))
    assert all(abs(y.loc[ids].mean()-y.mean())<.01 for ids in idx.values())
    x=clean(raw)
    train=x.loc[idx["train"]]
    prep=processor().fit(train)
    assert np.allclose(prep[0].statistics_,train.median())
    before=prep[0].statistics_.copy()
    prep.transform(x.loc[idx["test"]].fillna(1e8))
    assert np.array_equal(before,prep[0].statistics_)


def test_ece_endpoints_and_nonempty_bins():
    p=np.array([0.,.2,.7,1.]); y=np.array([0,1,1,1])
    assert np.isclose(ece(y,p),(.8+.3)/4)
    assert reliability(y,p).n.sum()==4


def test_temperature_monotone_and_threshold_invariant():
    p=np.array([.02,.1,.4,.6,.7,.98])
    y=np.array([0,1,0,0,1,1])
    t=temperature(p,y)
    assert t>0 and np.all(np.diff(scale(p,t))>0)
    assert np.array_equal(p>=.5,scale(p,t)>=.5)


def test_total_variance_and_quantiles():
    draws=np.array([[.2,.4],[.4,.4],[.8,.4]])
    frame=summarize(draws)
    assert np.allclose(frame.epistemic+frame.aleatoric,frame.predictive)
    assert np.allclose(frame.width,np.ptp(np.quantile(draws,[.025,.975],axis=0),axis=0))
    assert frame.width.iloc[1]==0


def test_conformal_rank_and_small_class():
    p=np.array([.1,.2,.3,.8,.9]); y=np.array([0,0,0,1,1])
    q=thresholds(p,y,.75)
    assert np.isclose(q[0],.3) and np.isinf(q[1])
    sets=predict_sets(np.array([.2,.8]),q)
    assert sets.tolist()==[[True,True],[False,True]]
    a=assess(sets,[0,1])
    assert a["coverage"]==1 and a["size"]==1.5


def test_shift_preserves_missing_and_other_columns():
    raw,_=load_data()
    x=clean(raw)
    shifted=dict(scenarios(x))["Glucose +30"]
    assert shifted.drop(columns="Glucose").equals(x.drop(columns="Glucose"))
    assert shifted.Glucose.isna().equals(x.Glucose.isna())
    assert np.allclose((shifted.Glucose-x.Glucose).dropna(),30)


def test_risk_coverage_and_scores():
    df=pd.DataFrame({"width":[.2,.1,.3],"error":[1,0,1]})
    assert np.allclose(risk_curve(df).risk,[0,.5,2/3])
    p=np.array([.1,.8,.7]);y=np.array([0,1,0])
    assert np.isclose(scores(y,p)["brier"],brier_score_loss(y,p))
