"""Check if an observed post attribute, rather than a universal rank penalty, explains a trough."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from compare import CATBOOST_PARAMS, _validation_ndcg
from study_data import WORK, OUT, frames
from study_outcomes import METRICS, outcomes
from run_engagement import split_calibration


def position_rates(t, flag):
    a=t.assign(flag=flag, long=(t.click.eq(1)&t.page_time.ge(10)).astype(int))
    return a.groupby(["position","flag"]).agg(rows=("like","size"),clicks=("click","sum"),
             long_views=("long","sum"),likes=("like","sum")).reset_index()


def main():
    t,v=frames()
    early, late, cut = split_calibration(t)
    first, last = (t.request_key.isin(s.request_key).to_numpy() for s in (early, late))
    xt,xv=[np.load(WORK / f"{side}.npy") for side in ("xt","xv")]
    ft,fv=[np.load(WORK/"funnel"/f"{side}_static.npy")[:,1]!=0 for side in ("xt","xv")]
    position_rates(t,ft).to_csv(OUT/"flag_by_rank.csv",index=False)
    inner=np.load(WORK / "funnel/inner.npz")
    full=np.load(WORK / "models.npz")
    preds={}
    for name, a,b,x,z,f,g,base in [
        ("inner",early,late,xt[first],xt[last],ft[first],ft[last],inner["X"]),
        ("validation",t,v,xt,xv,ft,fv,full["X"])]:
        rates=position_rates(a,f)
        events=rates.groupby("flag")[["clicks","long_views","likes"]].sum()
        unmarked=rates.loc[~rates.flag].set_index("position")
        marked=rates.loc[rates.flag].set_index("position")
        ratio=events.loc[True]/unmarked[events.columns].div(unmarked.rows,axis=0).mul(
            marked.rows,axis=0).sum(axis=0)
        values={"X":base}
        seeds=[42] if name=="inner" else [42,17,91,123,2026]
        for seed in seeds:
            model=CatBoostRegressor(**dict(CATBOOST_PARAMS,random_seed=seed))
            model.fit(np.column_stack((x,f)), a.click.to_numpy())
            score=model.predict(np.column_stack((z,g)))
            if seed==42:
                values["flag"]=score
                if name=="validation":
                    model.save_model(str(WORK/"flag.cbm"))
            else:
                preds[f"flag_{seed}"]=score
        for target in ratio.index:
            values["flag_scale_"+target]=base*np.where(g,ratio[target],1.)
        s,_,_=_validation_ndcg(b,values.values(),labels=outcomes(b))
        summary=pd.DataFrame(s.mean(axis=0),columns=METRICS,index=["qilin",*values])
        summary.index.name="model"
        summary.to_csv(OUT/f"flag_{name}.csv")
        print(name,ratio.to_dict(),summary.to_string(),flush=True)
        if name=="validation":
            preds.update({k:y for k,y in values.items() if k!="X"})
    np.savez(WORK / "funnel/flag.npz",**preds)


if __name__=="__main__":
    main()
