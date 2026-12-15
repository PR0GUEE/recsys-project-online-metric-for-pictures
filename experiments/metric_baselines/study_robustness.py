"""Additional sensitivity checks. Reuse the primary fit, vary the seed, mirror local pairs."""
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from compare import _validation_ndcg, _request_starts, _cluster_bootstrap
from engagement_models import PAIRWISE_PARAMS
from run_engagement import signals
from run_reward_ablation import LOCAL_PAIR_STRENGTH
from study_data import BASE, WORK, OUT, frames
from position_free_preferences import _preference_pairs


def mirror_pairs(train, pairs, base):
    # Both sides must flank exactly the same winner at the same distance.
    t = signals(train)
    strong = (t["like"] + t["collect"] + t["long_view"]) > 0
    p = train.position.to_numpy()
    unique = ~train.duplicated(["request_key", "position"], keep=False).to_numpy()
    w, l = pairs.T
    gap = p[w] - p[l]
    eligible = unique[w] & unique[l] & strong[w] & np.isin(abs(gap), [1, 2])
    ix = np.flatnonzero(eligible)
    codes = 5 * w[ix].astype(np.int64)
    mirrored = np.isin(codes - gap[ix], codes + gap[ix])
    both = ix[mirrored]
    group = pd.factorize(train.request_key, sort=False)[0][w]
    for sign, label in [(1, "up"), (-1, "down")]:
        side = both[sign * gap[both] > 0]
        n = np.bincount(group[side])
        raw = base.copy()
        raw[side] += LOCAL_PAIR_STRENGTH / n[group[side]]
        yield label, raw / np.bincount(group, weights=raw)[group], len(side), int((n > 0).sum())


def main():
    train, val = frames()
    x, z = [np.load(WORK / f"{side}.npy")[:, :-1] for side in ("xt", "xv")]
    curve = json.loads((BASE / "outputs/qilin-avatar-rerank/calibration/curves.json").read_text())
    target, pairs, base, boosted, _ = _preference_pairs(train, curve["updated"]["click"])
    old = np.load(WORK / "models.npz")
    labels = val[["like"]].to_numpy(bool)
    groups = train.request_key.to_numpy()
    rows = []
    def fit(weights, seed):
        pool = Pool(x, label=target, group_id=groups, pairs=pairs, pairs_weight=weights)
        params = dict(PAIRWISE_PARAMS, random_seed=seed)
        return CatBoostRanker(**params).fit(pool).predict(z)

    def report(pred, seed, kind, n=None, req=None):
        scores, _, starts = _validation_ndcg(val, pred, labels=labels)
        b = _cluster_bootstrap(scores, np.ones((len(starts), 1)), val.user_id.iloc[starts])
        lo, hi = np.quantile(b[:, 2, 0] - b[:, 1, 0], [0.025, 0.975])
        a, c = scores[:, 1:, 0].mean(axis=0)
        rows.append(dict(experiment=kind, seed=seed, control=a, variant=c, delta=c-a, lo=lo, hi=hi,
                         matched_pairs_per_side=n, matched_requests=req))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(OUT / "stability.csv", index=False)

    report([old["pair_base"], old["pair_curve"]], 42, "curve_vs_base")
    for seed in [17, 91, 123, 2026]:
        report([fit(base, seed), fit(boosted, seed)], seed, "curve_vs_base")
    mirrored = {}
    for label, weight, count, reqs in mirror_pairs(train, pairs, base):
        mirrored[label] = fit(weight, 42)
    report([mirrored["down"], mirrored["up"]], 42, "up_vs_down", count, reqs)


if __name__ == "__main__":
    main()
