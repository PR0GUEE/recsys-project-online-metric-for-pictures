"""Preserve training-query weights, shuffling depth only among unclicked hotels."""
from pathlib import Path
import json, sys, time
import pandas as pd
import numpy as np
from study import SEEDS, read, features, fit, pairs, ndcg, sha
from diagnostics import ci


def shuffled_depth(tr,seed):
    fake = tr.copy()
    neg = np.flatnonzero(tr.click_bool==0)
    rng = np.random.default_rng(seed+300)
    queries = tr.srch_id.to_numpy()[neg]
    shuffle = neg[np.lexsort((rng.random(len(queries)),queries))]
    assert np.array_equal(tr.srch_id.to_numpy()[shuffle],queries)
    fake.loc[neg,'depth'] = tr.depth.to_numpy()[shuffle]
    assert np.array_equal(fake.depth[tr.click_bool==1],tr.depth[tr.click_bool==1])
    assert np.array_equal(fake.depth.groupby(fake.srch_id).sum(),tr.depth.groupby(tr.srch_id).sum())
    return fake


def main(path):
    start = time.monotonic()
    run = json.loads(Path('run.json').read_text())
    assert sha('study.py')==run['code_sha256']
    d = read(path)
    tr = d[d.day<'2013-04-24'].reset_index(drop=True)
    te = d[d.day>='2013-05-01'].reset_index(drop=True)
    q = te.drop_duplicates('srch_id')
    del d
    x,z = features(tr),features(te)
    real = np.load(path.parent/'preds.npz',allow_pickle=False)
    variants = ['skip3','skip025','skip_only','pair_skip','pair_skip_only']
    pred = {k:np.zeros(len(te)) for k in variants+['random_train']}
    n = tr[tr.random_bool==1].srch_id.nunique()
    for seed in SEEDS:
        fake = shuffled_depth(tr,seed)
        pre = pairs(fake)
        assert pre[1].sum()==run['skip_pairs']
        for k in variants:
            print(seed,k,flush=True)
            pred[k] += fit(k,seed,fake,x,z,pre,False)/len(SEEDS)
        ids = tr[tr.random_bool==0].srch_id.unique()
        sel = np.random.default_rng(seed+400).choice(ids,n,replace=False)
        take = tr.srch_id.isin(sel)
        meta = tr[take].reset_index(drop=True)
        pred['random_train'] += fit('click',seed,meta,x[take].reset_index(drop=True),z,None,False)/len(SEEDS)
    rows = []
    for k,c in pred.items():
        a = ndcg(te,real[k])
        p = ndcg(te,c)
        control = 'ordinary_same_count' if k=='random_train' else 'placebo'
        for target in ['booking','click']:
            for mode in [0,1]:
                sel = np.isfinite(a[target]) & (q.random_bool.to_numpy()==mode)
                delta = (a[target]-p[target])[sel]
                rows.append([mode,target,len(delta),k,control,a[target][sel].mean(),p[target][sel].mean(),
                             *ci(delta,q.day[sel])])
    pd.DataFrame(rows,columns='random_bool target requests model control ndcg10 control_ndcg10 delta lo95 hi95'.split()).to_csv(
        'placebo.csv',index=False,float_format='%.9f')
    meta = dict(seconds=time.monotonic()-start,train_matched=n,seeds=SEEDS,
                hashes={f:sha(f) for f in ['study.py','diagnostics.py','placebo.py','placebo.csv']})
    Path('placebo.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
