"""Complementarity of post, previous reaction and semantic relevance, holding the click target fixed."""
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from compare import CATBOOST_PARAMS, _validation_ndcg
from study_data import WORK, OUT, frames
from study_history import prior_state
from study_outcomes import METRICS, outcomes
from run_engagement import split_calibration


def assemble(side, state, idx):
    x = np.load(WORK / f"{side}.npy")[idx]
    st = np.load(WORK / "funnel" / f"{side}_static.npy")[idx]
    sem = np.load(WORK / "semantic" / f"{side}_semantic.npy")[idx]
    return np.column_stack((x, st, (state>0).astype(float), (state==3).astype(float), sem))


def main():
    t,v=frames()
    early, late, cut = split_calibration(t)
    first, last = (t.request_key.isin(s.request_key).to_numpy() for s in (early, late))
    sa,sb=prior_state(early,late)
    a=assemble("xt",sa,first)
    b=assemble("xt",sb,last)
    state=np.load(WORK/"history/state.npz")
    x=assemble("xt",state["train"],slice(None))
    z=assemble("xv",state["val"],slice(None))
    basic=np.load(WORK/"funnel/inner.npz")
    y=early.click.to_numpy()
    cols=np.arange(a.shape[1])
    blocks={"post_reaction":cols[:-6], "post_cosine":np.r_[cols[:-8],cols[-6]],
            "return_cosine":cols[:-5], "return_semantic":cols}
    predictions={"X":basic["X"],"post":basic["content_click"]}
    for m,sel in blocks.items():
        predictions[m]=CatBoostRegressor(**CATBOOST_PARAMS).fit(a[:,sel],y).predict(b[:,sel])
    arr,_,_=_validation_ndcg(late,predictions.values(),labels=outcomes(late))
    df=pd.DataFrame(arr.mean(axis=0),index=["qilin",*predictions],columns=METRICS)
    df.index.name="model"
    df.to_csv(OUT/"joint_inner.csv")
    allowed=df.loc[list(predictions)].ge(df.loc["X"]).all(axis=1)
    chosen=df.loc[allowed.index[allowed],METRICS[2]].idxmax()
    (OUT/"joint_choice.json").write_text(json.dumps({"selected":chosen,"inner_cutoff":cut}))
    print(df.round(6).to_string(),chosen,flush=True)
    results={}
    for m,sel in blocks.items():
        if m=="post_reaction":
            continue
        model=CatBoostRegressor(**CATBOOST_PARAMS).fit(x[:,sel],t.click.to_numpy())
        model.save_model(str(WORK / (m+".cbm")))
        results[m]=model.predict(z[:,sel])
    np.savez(WORK / "history/joint.npz",**results)


if __name__=="__main__":
    main()
