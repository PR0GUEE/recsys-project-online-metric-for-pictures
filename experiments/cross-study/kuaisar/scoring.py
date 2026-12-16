"""Metrics over logged candidate sets. Tied scores randomize uniformly."""
import numpy as np
import pandas as pd

def evaluate(sid, y, score, ad):
    idx = np.lexsort((-score, sid))
    g,p,rel,ads = (v[idx] for v in (sid,score,y,ad))
    starts = np.flatnonzero(np.r_[True, g[:-1]!=g[1:]])
    ties = np.flatnonzero(np.r_[True, (g[:-1]!=g[1:]) | (p[:-1]!=p[1:])])
    run = np.diff(np.r_[ties,len(g)])
    group_starts = np.searchsorted(ties,starts)
    rank = ties - np.repeat(starts,np.diff(np.r_[group_starts,len(run)]))
    dcg = np.r_[0, np.cumsum(1/np.log2(np.arange(2,12)))]
    discounts = dcg[(rank+run).clip(max=10)]-dcg[rank.clip(max=10)]
    at10 = np.minimum(rank+run,10)-np.minimum(rank,10)
    hits = np.add.reduceat(rel.astype(np.int64),starts)
    frac = np.add.reduceat(rel.astype(np.int64),ties)/run
    ads_frac = np.add.reduceat(ads.astype(np.int64),ties)/run
    result = {
        'ndcg10': np.add.reduceat(frac*discounts,group_starts) / np.where(hits>0,dcg[hits.clip(max=10)],1),
        'recall10': np.add.reduceat(frac*at10,group_starts) / hits.clip(min=1),
        'p1': frac[group_starts],
        'ads_top10': np.add.reduceat(ads_frac*at10,group_starts),
    }
    return result

def summarize(meta,scores,comparisons):
    records=[]
    for group, mask in meta.items():
        if group=='user' or not np.any(mask):
            continue
        _,u = np.unique(meta['user'][mask],return_inverse=True)
        n,k = len(u),max(u)+1
        for model,base in comparisons:
            a,b = scores[model],scores[base]
            d = a['ndcg10'][mask]-b['ndcg10'][mask]
            m = d.mean()
            resid = np.bincount(u,weights=d-m)
            half = 1.96*np.linalg.norm(resid)/n*np.sqrt(k/(k-1)) if k>1 else np.nan
            records.append(dict(slice=group,model=model,reference=base,n=n,users=k,
                                delta=m,lo=m-half,hi=m+half,
                                **{key:vals[mask].mean() for key,vals in a.items()}))
    return pd.DataFrame(records)

def check():
    from itertools import permutations
    n = 12
    y = np.array([0,1,1]+[0]*8+[1])
    ad = np.array([1]+[0]*9+[1,0])
    g = np.zeros(n)
    v = np.array([2]*3+[1]*6+[0]*3)
    saved=evaluate(g,y,v,ad)
    rows=[]
    for first in permutations(range(3)):
        for end in permutations(range(9,12)):
            i = list(first)+list(range(3,9))+list(end)
            d = 1/np.log2(np.arange(2,12))
            rows.append([y[i][:10]@d/sum(d[:3]),y[i][:10].sum()/3,y[i[0]],ad[i][:10].sum()])
    np.testing.assert_allclose(np.ravel(list(saved.values())),np.mean(rows,axis=0))
    ix=np.random.default_rng(42).permutation(n)
    again=evaluate(g[ix],y[ix],v[ix],ad[ix])
    np.testing.assert_allclose(list(saved.values()),list(again.values()))
    s=evaluate(np.array([1,1,2,2]),np.array([0,1,0,0]),np.array([1,2,1,2]),np.zeros(4))
    np.testing.assert_allclose(s['ndcg10'],[1,0])

if __name__=='__main__':
    check()
