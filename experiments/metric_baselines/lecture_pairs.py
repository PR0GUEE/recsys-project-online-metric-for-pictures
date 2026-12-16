"""Vary confidence in existing PairLogit preferences, keeping the winners fixed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from engagement_models import PAIRWISE_PARAMS
from position_free_preferences import _preference_pairs
from run_reward_ablation import LOCAL_PAIR_STRENGTH


def confidence_weights(train):
    """Return the original pairs and three matched reallocations of extra weight."""
    group, requests = pd.factorize(train.request_key, sort=False)
    if (group < 0).any() or (np.diff(group) < 0).any():
        raise ValueError("Expected complete, contiguous request keys")
    pos = train.position.to_numpy()
    if not train.position.between(1, 30).all():
        raise ValueError("Expected original Qilin positions 1–30")

    # Only use the base arm. The helper also computes a curve arm, which we discard.
    reward, pairs, base, _, coverage = _preference_pairs(train, {"e_by_position": np.ones(30)})
    if not len(pairs):
        raise ValueError("Training requires at least one engaged/inactive pair")
    win, lose = pairs.T
    strong = (train.like.eq(1) | train.collect.eq(1) |
              (train.click.eq(1) & train.page_time.ge(10))).to_numpy()
    unique = ~train.duplicated(["request_key", "position"], keep=False).to_numpy()
    eligible = strong[win] & unique[win] & unique[lose]
    gap = pos[win] - pos[lose]
    near = eligible & np.isin(abs(gap), [1, 2])
    far = eligible & (abs(gap) > 2)

    # A loser row identifies a post in exactly one request. To bracket it, require
    # strong winners on opposite sides, each at most two original ranks away.
    above = np.bincount(lose[near & (gap < 0)], minlength=len(train)) > 0
    below = np.bincount(lose[near & (gap > 0)], minlength=len(train)) > 0
    between = near & above[lose] & below[lose]

    def counts(mask):
        return np.bincount(win[mask], minlength=len(train))

    n_near, n_far, n_between = map(counts, (near, far, between))
    matched = (n_near > 0) & (n_far > 0)
    winners = np.bincount(group[matched], minlength=len(requests))
    changes = matched & (n_between > 0) & (n_between < n_near)
    stats = dict(
        seed=PAIRWISE_PARAMS["random_seed"], requests=len(requests), pairs=len(pairs),
        requests_with_pairs=coverage["requests_with_preference_pairs"],
        ambiguous_position_rows=int((~unique).sum()),
        matched_requests=int((winners > 0).sum()), matched_winners=int(matched.sum()),
        bracketed_pairs=int(n_between[matched].sum()),
        between_changed_requests=len(np.unique(group[changes])),
        between_changed_winners=int(changes.sum()),
        raw_bonus_per_matched_request=LOCAL_PAIR_STRENGTH, bonus_pairs={},
    )
    masks = {
        "conf_far": far,
        "conf_near": near,
        "conf_between": between | (near & (n_between[win] == 0)),
    }
    weights = {}
    for name, mask in masks.items():
        selected = mask & matched[win]
        rows = win[selected]
        mass = base.copy()
        mass[selected] += LOCAL_PAIR_STRENGTH / winners[group[rows]] / counts(selected)[rows]
        # The base weights sum to 1 per request. Unmatched requests stay unchanged.
        mass /= 1 + LOCAL_PAIR_STRENGTH * (winners[group[win]] > 0)
        weights[name] = mass
        stats["bonus_pairs"][name] = int(selected.sum())
    return reward, pairs, weights, stats


def fit_confidence(train, xt, directory):
    """Fit on the standard rank features with the final position column removed."""
    xt = np.asarray(xt)
    if (xt.ndim != 2 or xt.shape[1] < 2 or
            not np.array_equal(xt[:, -1], train.position.to_numpy())):
        raise ValueError("Pass aligned training features ending in original_qilin_position")
    reward, pairs, weights, stats = confidence_weights(train)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    models = {}
    for name, mass in weights.items():
        pool = Pool(xt[:, :-1], label=reward, group_id=train.request_key.to_numpy(),
                    pairs=pairs, pairs_weight=mass)
        models[name] = CatBoostRanker(**PAIRWISE_PARAMS).fit(pool)
        models[name].save_model(str(directory / f"{name}.cbm"))
    (directory / "confidence_train.json").write_text(json.dumps(stats, indent=2) + "\n")
    return models
