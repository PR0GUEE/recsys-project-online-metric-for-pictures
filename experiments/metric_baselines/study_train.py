"""Train controlled Qilin baselines. Only the inner temporal split tunes penalty mass."""
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor, Pool

from compare import CATBOOST_PARAMS, _request_starts, _validation_ndcg
from engagement_models import PAIRWISE_PARAMS
from position_free_preferences import _preference_pairs
from reformulation_signals import fast_requery_after_bounce
from run_engagement import signals, composite, COMPOSITES, split_calibration
from run_reward_ablation import LOCAL_PAIR_STRENGTH
from study_data import BASE, WORK, OUT, frames


def costs(df):
    t = signals(df)
    position = df.position.to_numpy()
    start = _request_starts(df)
    deepest = np.maximum.reduceat(position * t["click"], start)
    gap = np.repeat(deepest, np.diff(start, append=len(df))) - position
    log = (t["click"] - t["skip_penalty"]) * (1 - t["active"])
    flat = (log > 0).astype(float)
    local = flat * (gap <= 2)
    return {key: value * (log.sum() / value.sum() if value.sum() else 0)
            for key, value in (("log", log), ("flat", flat), ("local", local))}


def choose_strength(train, xt):
    early, late, cut = split_calibration(train)
    ie = train.request_key.isin(early.request_key)
    il = train.request_key.isin(late.request_key)
    x, valid = xt[ie], xt[il]
    labels = late[["like"]].to_numpy(dtype=bool)
    rows = []
    for shape, cost in costs(early).items():
        for strength in [0.25, 0.5, 1.0]:
            target = early.click.to_numpy() - strength * cost
            pred = CatBoostRegressor(**CATBOOST_PARAMS).fit(x, target).predict(valid)
            score = _validation_ndcg(late, [pred], labels=labels)[0][:, 1, 0].mean()
            rows.append(dict(shape=shape, strength=strength, score=score,
                             early=early.request_key.nunique(), late=late.request_key.nunique(), cutoff=cut))
    df = pd.DataFrame(rows)
    common = df.groupby("strength").score.mean().idxmax()
    df["chosen"] = df.strength == common
    df.to_csv(OUT / "tuning.csv", index=False)
    return common


def pair_controls(train, pairs, base):
    t = signals(train)
    win, lose = pairs.T
    strong = (t["like"] + t["collect"] + t["long_view"]) > 0
    pos = train.position.to_numpy()
    gap = pos[win] - pos[lose]
    group = pd.factorize(train.request_key, sort=False)[0][win]
    for name, direction in [("above", 1), ("below", -1)]:
        near = strong[win] & (direction * gap >= 1) & (direction * gap <= 2)
        count = np.bincount(group, weights=near)
        extra = LOCAL_PAIR_STRENGTH * near / np.maximum(1, count[group])
        raw = base + extra
        yield name, raw / np.bincount(group, weights=raw)[group], int(near.sum())


def fit():
    train, val = frames()
    x, z = [np.load(WORK / f"{side}.npy") for side in ("xt", "xv")]
    t = signals(train)
    pred = {}

    def record(name, model, features):
        pred[name] = model.predict(features)
        model.save_model(str(WORK / (name + ".cbm")))
        print(name, flush=True)

    def point(name, y):
        record(name, CatBoostRegressor(**CATBOOST_PARAMS).fit(x, y), z)

    point("Y", t["skip_penalty"])
    point("X", t["click"])
    curve = json.loads((BASE / "outputs/qilin-avatar-rerank/calibration/curves.json").read_text())
    reward, pairs, base, augmented, details = _preference_pairs(train, curve["updated"]["click"])
    weights = {"base": base, "curve": augmented}
    for key, w, n in pair_controls(train, pairs, base):
        weights[key] = w
        details[key + "_pairs"] = n
    for use_position in [False, True]:
        end = x.shape[1] if use_position else x.shape[1] - 1
        for key in (["base", "curve"] if use_position else weights):
            pool = Pool(x[:, :end], label=reward, group_id=train.request_key.to_numpy(),
                        pairs=pairs, pairs_weight=weights[key])
            model = CatBoostRanker(**PAIRWISE_PARAMS).fit(pool)
            record(("pos_" if use_position else "pair_") + key, model, z[:, :end])
            np.savez(WORK / "models.npz", **pred)

    strength = choose_strength(train, x)
    candidate_costs = costs(train)
    point("guard", t["click"] - candidate_costs["log"])
    for name, cost in candidate_costs.items():
        details[name + "_mass"] = float(cost.sum())
        details[name + "_posts"] = int((cost > 0).sum())
        point("equal_" + name, t["click"] - strength * cost)
    point("long", t["long_view"])
    point("likes", t["like"])
    multi = composite(t, COMPOSITES["strong_actions"])
    point("multi", multi)
    quick = fast_requery_after_bounce(train)
    details["short_requery_posts"] = int(quick.sum())
    point("requery", multi - 0.25 * quick / sum(COMPOSITES["strong_actions"].values()))
    details.update(seed=CATBOOST_PARAMS["random_seed"], common_strength=float(strength))
    (OUT / "coverage.json").write_text(json.dumps(details, indent=2))
    np.savez(WORK / "models.npz", **pred)


if __name__ == "__main__":
    fit()
