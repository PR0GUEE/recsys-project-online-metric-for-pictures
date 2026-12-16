"""Exploratory post-hoc transfer of AdSERP attention profiles to Expedia train pairs."""
from pathlib import Path
import sys, time, json
import numpy as np
import pandas as pd
import catboost as cb
from study import read, features, pairs, ndcg, sha, SEEDS, CONFIG
from diagnostics import ci


def main(path):
    start = time.monotonic()
    source = '../adserp/pairs.csv'
    profiles = pd.read_csv(source)
    profiles = profiles[(profiles.layout=='gap')&(profiles.scope=='all')]
    run = json.loads(Path('run.json').read_text())
    assert sha('study.py')==run['code_sha256']
    d = read(path)
    tr = d[d.day<'2013-04-24'].reset_index(drop=True)
    te = d[d.day>='2013-05-01'].reset_index(drop=True)
    del d
    q = te.drop_duplicates('srch_id')
    x,z = features(tr),features(te)
    pair,above = pairs(tr)
    pos = tr.position.to_numpy()
    dist = np.abs(pos[pair[:,0]]-pos[pair[:,1]]).clip(max=5).astype(int)
    assert len(pair)==run['pairs'] and min(dist)==1
    with np.load(path.parent/'preds.npz',allow_pickle=False) as pred:
        flat = ndcg(te,pred['pair_click'])
    rows = []
    for name in ('read','look','read500'):
        curve = profiles[profiles.outcome==name].set_index('d')
        weight = np.where(above,curve.above.loc[dist],curve.below.loc[dist])
        weight /= weight.mean()
        assert np.isclose(weight.mean(),1) and np.all(weight>0)
        data = cb.Pool(x,label=tr.click_bool.to_numpy(),group_id=tr.srch_id.to_numpy(),
                       pairs=pair,pairs_weight=weight)
        y = np.zeros(len(te))
        for seed in SEEDS:
            print(name,seed,round(time.monotonic()-start,1),flush=True)
            model = cb.CatBoostRanker(loss_function='PairLogit',random_seed=seed,**CONFIG).fit(data)
            y += model.predict(z)/len(SEEDS)
        metric = ndcg(te,y)
        for t in ['booking','click']:
            for mode in [0,1,'all']:
                sel = np.isfinite(metric[t]) & ((q.random_bool.to_numpy()==mode) if mode!='all' else True)
                delta = (metric[t]-flat[t])[sel]
                rows.append([name,mode,t,len(delta),weight.min(),weight.max(),metric[t][sel].mean(),
                             flat[t][sel].mean(),*ci(delta,q.day[sel])])
        pd.DataFrame(rows,columns='profile random_bool target requests w_min w_max ndcg10 flat_ndcg10 delta lo95 hi95'.split()).to_csv(
            'transfer.csv',index=False,float_format='%.9f')
    meta = dict(seconds=time.monotonic()-start,seeds=SEEDS,
                hashes={f:sha(f) for f in [source,'study.py','diagnostics.py','transfer.py','transfer.csv']})
    Path('transfer.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
