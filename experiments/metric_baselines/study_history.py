"""Learn from return visits without inferring that an unclicked post was rejected."""
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from compare import CATBOOST_PARAMS, _validation_ndcg
from study_data import WORK, OUT, frames
from study_outcomes import outcomes, METRICS
from run_engagement import split_calibration
from study_personal import history, metadata

CACHE = WORK / "history"


def prior_state(train, target):
    """Only earlier completed training sessions of this user may contribute."""
    keys = ["user_id", "session_id"]
    group = train.groupby(keys, dropna=False)
    before = train[["user_id", "note_id"]].copy()
    before["until"] = group.request_end.transform("max")
    activity = train[["click", "like", "collect", "share", "comment"]].any(axis=1)
    last = train.position.where(train.click.eq(1)).groupby(train.request_key).transform("max")
    before["reacted"] = activity.astype(int)
    before["above"] = (~activity & (train.position < last)).astype(int)
    before["seen"] = 1
    before = before.groupby(["user_id", "note_id", "until"], as_index=False).sum()
    cols = ["seen", "reacted", "above"]
    before[cols] = before.groupby(["user_id", "note_id"])[cols].cumsum()
    res = []
    for side in [train, target]:
        req = side[["user_id", "note_id"]].copy()
        req["until"] = side.groupby(keys, dropna=False).request_start.transform("min")
        req["row"] = np.arange(len(side))
        rows = pd.merge_asof(req.sort_values("until"), before.sort_values("until"), on="until",
                             by=["user_id","note_id"], allow_exact_matches=False)
        prev = rows.sort_values("row")[cols].fillna(0)
        res.append(np.select([prev.reacted > 0, prev.above > 0, prev.seen > 0], [3,2,1], default=0))
    return res


def resolve(t, v, xt, xv, st, sv, ht, hv, baseline, export=False):
    a,b = prior_state(t, v)
    if export:
        np.savez(CACHE/"state.npz", train=a, val=b)
        for side, data, tag in [("train",t,a), ("all",v,b)]:
            measures = data.assign(state=tag, band=np.searchsorted([1,3,6,10,30], data.position),
                                   long=(data.click.eq(1)&data.page_time.ge(10)).astype(int))
            stats=measures.groupby(["band","state"]).agg(rows=("click","size"), clicks=("click","sum"),
                        long_views=("long","sum"), likes=("like","sum")).reset_index()
            stats.to_csv(OUT/f"return_{side}.csv", index=False)

    def flags(state):
        return np.column_stack((state > 0, state == 3, state == 2)).astype(float)

    def blocks(x, s, h, state):
        content = np.column_stack((x, s))
        exposure = flags(state)
        return {"post": content,
                "post_seen": np.column_stack((content, exposure[:, :1])),
                "post_reaction": np.column_stack((content, exposure[:, :2])),
                "post_above": np.column_stack((content, exposure)),
                "post_habits": np.column_stack((content, h[:, :18]))}

    tx, vx = blocks(xt, st, ht, a), blocks(xv, sv, hv, b)
    preds=dict(baseline)
    for name in tx:
        model = CatBoostRegressor(**CATBOOST_PARAMS).fit(tx[name], t.click.to_numpy())
        preds[name] = model.predict(vx[name])
        if export:
            model.save_model(str(WORK / f"{name}.cbm"))
        print(name, flush=True)
    return preds


def performance(v, pred, name):
    s, _, _ = _validation_ndcg(v,pred.values(), labels=outcomes(v))
    result=pd.DataFrame(s.mean(axis=0),index=["qilin",*pred],columns=METRICS)
    result.index.name="model"
    result.to_csv(OUT / f"return_{name}_metrics.csv")
    print(name,result.round(6).to_string(),flush=True)
    return result


def main():
    CACHE.mkdir(exist_ok=True)
    t,v=frames()
    xt,xv=[np.load(WORK / f"{k}.npy") for k in ("xt","xv")]
    st,sv=[np.load(WORK / "funnel" / f"{k}_static.npy") for k in ("xt","xv")]
    ht,hv=[np.load(WORK / "personal" / f"{k}_personal.npy") for k in ("xt","xv")]
    early, late, cutoff = split_calibration(t)
    first, last = (t.request_key.isin(s.request_key).to_numpy() for s in (early, late))
    ie, iv, _=history(early,late,metadata())
    inner=np.load(WORK/"funnel/inner.npz")
    dev=resolve(early,late,xt[first],xt[last],st[first],st[last],ie,iv,{k:inner[k] for k in ["X","multi"]})
    metrics=performance(late,dev,"inner")
    # Prefer the highest validation-on-train click NDCG among variants matching X on the other endpoints.
    eligible=metrics.loc[list(dev)].ge(metrics.loc["X"]).all(axis=1)
    winner=metrics.loc[eligible.index[eligible], METRICS[0]].idxmax()
    (OUT/"return_choice.json").write_text(json.dumps({"inner_cut":cutoff,"chosen":winner}))
    print("Selected on earlier data",winner,flush=True)
    ref=np.load(WORK/"models.npz")
    preds=resolve(t,v,xt,xv,st,sv,ht,hv,{k:ref[k] for k in ["X","multi"]},True)
    performance(v,preds,"validation")
    np.savez(CACHE/"preds.npz",**{k:s for k,s in preds.items() if k not in ref.files})


if __name__ == "__main__":
    main()
