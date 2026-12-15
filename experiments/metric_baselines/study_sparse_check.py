"""Paired comparisons on the same slate and family-wise check of 9 rules x 3 outcomes."""
import numpy as np
import pandas as pd
from compare import _validation_ndcg, _cluster_bootstrap, BOOTSTRAP_SEED
from study_data import WORK, OUT, frames
from study_slots import lock_slots
from study_outcomes import METRICS, outcomes, contrast


def family_check(arr, users, names, draws=50000):
    diff = arr[:, 1:] - arr[:, :1]
    ids, keys = pd.factorize(users, use_na_sentinel=False)
    n = len(keys)
    changes = diff.reshape(len(users), -1)
    totals = np.zeros((n, changes.shape[1]+1))
    np.add.at(totals, ids, np.column_stack((changes, np.ones(len(users)))))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    parts = []
    for i in range(0, draws, 256):
        weights = rng.multinomial(n, np.full(n,1/n), size=min(256,draws-i))
        batch = weights @ totals
        parts.append(batch[:, :-1]/batch[:, -1:])
    tail = .025 / changes.shape[1]
    lo, hi = np.quantile(np.vstack(parts), [tail, 1-tail], axis=0)
    index = pd.MultiIndex.from_product([names, METRICS], names=["model", "metric"])
    pd.DataFrame(dict(delta=changes.mean(axis=0), low=lo, high=hi, draws=draws,
                      comparisons=changes.shape[1]), index=index).to_csv(OUT / "sparse_family.csv")


def main():
    _,v = frames()
    pred = dict(np.load(WORK / "history/sparse.npz"))
    arr, _, idx = _validation_ndcg(v, list(pred.values()), labels=outcomes(v))
    users = v.user_id.iloc[idx].to_numpy()
    family_check(arr, users, list(pred))
    marked = np.load(WORK / "funnel/xv_static.npy")[:, 1] != 0
    repeat = np.load(WORK / "history/state.npz")["val"] > 0
    pred["click_locked"] = lock_slots(idx, pred["click_both"], marked)
    pred.update(np.load(WORK / "history/consensus.npz"))
    names = ["qilin", *pred]
    arr, cnt, idx = _validation_ndcg(v, list(pred.values()), labels=outcomes(v))
    boot = _cluster_bootstrap(arr, np.ones((len(idx),len(METRICS))), users)
    comparisons = [(m, ref) for m in ["click_both","click_locked","long_both","like_both"]
                   for ref in names if m != ref]
    pd.DataFrame(contrast(names, arr, boot, comparisons)).to_csv(OUT / "sparse_controls.csv", index=False)
    has_mark = np.logical_or.reduceat(marked, idx)
    has_repeat = np.logical_or.reduceat(repeat, idx)
    rows = []
    for mark, past in [(False,False),(False,True),(True,False),(True,True)]:
        mask = (has_mark == mark) & (has_repeat == past)
        for k, model in enumerate(names):
            delta = arr[mask, k] - arr[mask, 0]
            rows.append(dict(mark=mark, repeat=past, model=model, requests=int(mask.sum()),
                             with_like=int((cnt[mask,2]>0).sum()), up=int((delta[:,2]>1e-12).sum()),
                             down=int((delta[:,2]<-1e-12).sum()), **dict(zip(METRICS,delta.mean(axis=0)))))
    pd.DataFrame(rows).to_csv(OUT / "sparse_groups.csv",index=False)


if __name__ == "__main__":
    main()
