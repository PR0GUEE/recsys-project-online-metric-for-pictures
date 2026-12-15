"""Calibrate repeat penalties on training exposures standardized by original position."""
import numpy as np
import pandas as pd
from study_data import WORK, OUT, frames
from study_history import prior_state
from run_engagement import split_calibration
from study_outcomes import outcomes, METRICS
from compare import _validation_ndcg


def factors(frame, state):
    # Use the exposure mix of the repeat group. Freeze rates before scoring.
    y = outcomes(frame)
    p = frame.position.to_numpy()
    debut = state == 0
    base = np.stack([np.bincount(p[debut], weights=col[debut], minlength=31) for col in y.T], axis=1)
    rates = base / np.maximum(np.bincount(p[debut], minlength=31)[:,None], 1)
    sets = {"repeat":state>0, "inactive":(state>0)&(state<3), "active":state==3,
            "other_silent":state==1, "above_silent":state==2}
    rows=[]
    for group, mask in sets.items():
        expected = rates[p[mask]].sum(axis=0)
        observed = y[mask].sum(axis=0)
        for k, signal in enumerate(["click","long","like"]):
            rows.append(dict(group=group, signal=signal, exposures=int(mask.sum()),
                             observed=int(observed[k]), expected=expected[k],
                             ratio=observed[k]/expected[k] if expected[k] else 1.))
    return pd.DataFrame(rows)


def apply(base, tag, factors_table):
    out = {}
    ratios = factors_table.set_index(["group","signal"]).ratio
    for target in ["click", "long", "like"]:
        shared = ratios.loc["repeat",target]
        split = [1.,ratios.loc["inactive",target],ratios.loc["inactive",target],ratios.loc["active",target]]
        above = [1.,ratios.loc["other_silent",target],ratios.loc["above_silent",target],split[-1]]
        out["repeat_"+target+"_factor"]=base*np.where(tag>0,shared,1.)
        out["history_"+target+"_factor"]=base*np.take(split,tag)
        out["direction_"+target+"_factor"]=base*np.take(above,tag)
    return out


def main():
    t,v=frames()
    early, late, _=split_calibration(t)
    state=np.load(WORK/"history/state.npz")
    for part, a, b, sa, sb, pred in [
        ("inner",early,late,*prior_state(early,late),np.load(WORK/"funnel/inner.npz")),
        ("validation",t,v,state["train"],state["val"],np.load(WORK/"funnel/preds.npz"))]:
        stats=factors(a,sa)
        stats.to_csv(OUT/f"novelty_{part}_weights.csv",index=False)
        x=pred["content_click"]
        variants=apply(x,sb,stats)
        scores,_,_=_validation_ndcg(b,[x,*variants.values()],labels=outcomes(b))
        summary=pd.DataFrame(scores.mean(axis=0),columns=METRICS,index=["qilin","post",*variants])
        summary.index.name="model"
        summary.to_csv(OUT/f"novelty_{part}.csv")
        print(part,summary.round(6).to_string())
        if part=="validation":
            np.savez(WORK/"history/novelty.npz",**variants)


if __name__=="__main__":
    main()
