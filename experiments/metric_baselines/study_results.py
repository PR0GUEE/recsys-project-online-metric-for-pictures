"""One scorecard for all new directions; preserve the first series separately."""
import numpy as np
import pandas as pd
from compare import _validation_ndcg, _cluster_bootstrap
from study_data import WORK, OUT, frames
from study_novelty import apply
from study_outcomes import METRICS, outcomes, contrast
from like_hits import evaluate_like_hits


def predictions():
    originals = np.load(WORK/"models.npz")
    scores = {k:originals[k] for k in ["X","multi","pos_base","Y"]}
    for folder in ["personal","semantic","neighbours","funnel","history"]:
        scores.update(np.load(WORK/folder/"preds.npz"))
    scores.pop("content_click")  # same settings and identical scores under the shorter name post
    scores.update(np.load(WORK/"history/novelty.npz"))
    scores.update(np.load(WORK/"history/joint.npz"))
    seeds=dict(np.load(WORK/"repeats.npz"))
    seeds.update(np.load(WORK/"history/repeats.npz"))
    seeds.update(np.load(WORK/"history/cosine_repeats.npz"))
    for source in ["flag", "controls"]:
        for name, pred in np.load(WORK/"funnel"/f"{source}.npz").items():
            (seeds if name.split("_")[-1].isdigit() else scores)[name]=pred
    state=np.load(WORK/"history/state.npz")["val"]
    ratio=pd.read_csv(OUT/"novelty_validation_weights.csv")
    for seed in [17,91,123,2026]:
        adjusted=apply(seeds[f"post_{seed}"],state,ratio)
        for key in ["history_like_factor","repeat_click_factor"]:
            seeds[f"{key}_{seed}"]=adjusted[key]
    return scores,seeds


def main():
    _,v=frames()
    pred,seeds=predictions()
    names=["qilin",*pred,*seeds]
    arr,count,starts=_validation_ndcg(v,[*pred.values(),*seeds.values()],labels=outcomes(v))
    users=v.user_id.iloc[starts].to_numpy()
    boot=_cluster_bootstrap(arr,np.ones((len(starts),3)),users)
    avg=pd.DataFrame(arr[:,:len(pred)+1].mean(axis=0),index=["qilin",*pred],columns=METRICS)
    hits=pd.DataFrame(evaluate_like_hits(v,pred))
    hits=hits[hits.cohort=="all"].pivot(index="model",columns="metric",values="hits")
    summary=avg.join(hits)
    summary.index.name="model"
    summary.to_csv(OUT/"new_models.csv")
    pairs=[(k,ref) for k in pred for ref in ["qilin","X","multi","post","post_reaction"] if k!=ref]
    pairs.extend([("post_reaction","post_seen"),("post_above","post_reaction"),
                  ("H2_feedback_X","H2_shown_X"),("post","no_commercial"),("post","no_media"),
                  ("post","no_topics"),("post","no_style"),("post","flag"),("flag","no_commercial")])
    detail=pd.DataFrame(contrast(names,arr,boot,list(dict.fromkeys(pairs))))
    detail.to_csv(OUT/"new_differences.csv",index=False)

    def label(key,seed):
        return key if seed==42 or key=="qilin" else f"{key}_{seed}"

    rows=[]
    for seed in [42,17,91,123,2026]:
        for model in ["post","flag","post_reaction","return_cosine","history_like_factor","repeat_click_factor"]:
            for ref in ["qilin","X","multi","post"]:
                if model==ref:
                    continue
                tag=(label(model,seed),label(ref,seed))
                for r in contrast(names,arr,boot,[tag]):
                    rows.append(dict(r,model=model,control=ref,seed=seed))
    pd.DataFrame(rows).to_csv(OUT/"new_seeds.csv",index=False)
    tag=np.load(WORK/"history/state.npz")["val"]
    has_repeat=np.maximum.reduceat(tag, starts)>0
    flagged=np.load(WORK/"funnel/xv_static.npy")[:,1]!=0
    any_flag=np.logical_or.reduceat(flagged,starts)
    rows=[]
    for cohort,mask in [("repeat",has_repeat),("no_repeat",~has_repeat),("flag",any_flag),("no_flag",~any_flag)]:
        for i,k in enumerate(names[:len(pred)+1]):
            means=arr[mask,i,:].mean(axis=0)
            rows.append(dict(cohort=cohort,requests=int(mask.sum()),liked=int((count[mask,2]>0).sum()),
                             model=k,**dict(zip(METRICS,means))))
    pd.DataFrame(rows).to_csv(OUT/"new_groups.csv",index=False)


if __name__=="__main__":
    main()
