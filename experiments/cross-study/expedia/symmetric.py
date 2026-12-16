"""Post-hoc sensitivity to outcome-dependent pair weights, refit read for paired intervals."""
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
    curve = profiles[(profiles.layout=='gap')&(profiles.scope=='all')&(profiles.outcome=='read')].set_index('d')
    for f,h in json.loads(Path('transfer.json').read_text())['hashes'].items():
        assert sha(f)==h
    d = read(path)
    tr = d[d.day<'2013-04-24'].reset_index(drop=True)
    te = d[d.day>='2013-05-01'].reset_index(drop=True)
    del d
    q = te.drop_duplicates('srch_id')
    x,z = features(tr),features(te)
    pair,above = pairs(tr)
    pos = tr.position.to_numpy()
    dist = np.abs(pos[pair[:,0]]-pos[pair[:,1]]).clip(max=5).astype(int)
    a = curve.above.loc[dist].to_numpy()
    b = curve.below.loc[dist].to_numpy()
    top = ~above  # true if clicked hotel is above the unclicked one
    assert np.array_equal(top,pos[pair[:,0]]<pos[pair[:,1]])
    with np.load(path.parent/'preds.npz',allow_pickle=False) as pred:
        flat = ndcg(te,pred['pair_click'])
    prev = pd.read_csv('transfer.csv')
    rows = []
    masses = []
    for name,weight in [('flat',np.ones(len(a))),('read',np.where(above,a,b)),
                        ('arithmetic',(a+b)/2),('minimum',np.minimum(a,b)),('harmonic',2*a*b/(a+b))]:
        weight /= weight.mean()
        assert np.isclose(weight.mean(),1) and np.all(weight>0)
        masses.append([name,top.sum(),above.sum(),weight[top].sum(),weight[above].sum(),weight[top].sum()/weight.sum()])
        pd.DataFrame(masses,columns='profile upper_wins lower_wins upper_mass lower_mass upper_share'.split()).to_csv(
            'pair_mass.csv',index=False)
        if name=='flat':
            continue
        data = cb.Pool(x,label=tr.click_bool.to_numpy(),group_id=tr.srch_id.to_numpy(),
                       pairs=pair,pairs_weight=weight)
        y = np.zeros(len(te))
        for seed in SEEDS:
            print(name,seed,round(time.monotonic()-start,1),flush=True)
            model = cb.CatBoostRanker(loss_function='PairLogit',random_seed=seed,**CONFIG).fit(data)
            y += model.predict(z)/len(SEEDS)
        metric = ndcg(te,y)
        if name=='read':
            direct = metric
            for rec in prev[prev.profile=='read'].itertuples():
                mask = (q.random_bool.to_numpy()==int(rec.random_bool)) if rec.random_bool!='all' else np.ones(len(q),bool)
                assert abs(np.nanmean(direct[rec.target][mask])-rec.ndcg10)<1e-8
        for t in ['booking','click']:
            for mode in [0,1,'all']:
                sel = np.isfinite(metric[t]) & ((q.random_bool.to_numpy()==mode) if mode!='all' else True)
                for ctl,base in [('flat',flat),('read',direct)]:
                    delta = (metric[t]-base[t])[sel]
                    rows.append([name,mode,t,len(delta),ctl,metric[t][sel].mean(),base[t][sel].mean(),
                                 *ci(delta,q.day[sel])])
        pd.DataFrame(rows,columns='profile random_bool target requests control ndcg10 control_ndcg10 delta lo95 hi95'.split()).to_csv(
            'symmetric.csv',index=False,float_format='%.9f')
    meta = dict(seconds=time.monotonic()-start,seeds=SEEDS,
                hashes={f:sha(f) for f in [source,'study.py','diagnostics.py','symmetric.py','symmetric.csv','pair_mass.csv']})
    Path('symmetric.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
