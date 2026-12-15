"""Paired, request-level ranking evaluation with user-cluster uncertainty."""
import numpy as np
import pandas as pd

from compare import _rank_candidates, _validation_ndcg, _cluster_bootstrap
from features import _normalize_text
from study_data import WORK, OUT, frames

PRIMARY = [("pair_curve", "pair_base"), ("Y_D", "Y_C"), ("Y_D", "Y_Smatched")]
EXTRA = [("pair_above", "pair_base"), ("pair_below", "pair_base"), ("pair_above", "pair_below"),
         ("pair_curve", "pair_above"), ("pos_curve", "pos_base"), ("guard", "Y"), ("centered", "X"), ("centered", "Y"), ("average_cost", "X"),
         ("Y", "average_cost"), ("Y_no_pos", "X_no_pos"), ("Y_only_pos", "X_only_pos"), ("Y", "X"),
         ("equal_local", "equal_log"), ("equal_flat", "equal_log"), ("requery", "multi"),
         ("Y_D", "Y_R"), ("Y_D", "Y"), ("Y_Donly", "Y"), ("Y_C", "Y"), ("Y_S", "Y_C"),
         ("pair_base_D", "pair_base_C"), ("pair_base_D", "pair_base_Smatched"),
         ("pair_base_D", "pair_base"), ("pair_base_C", "pair_base")]


def score_arrays(val, preds):
    labels = val[["like", "click", "collect"]].to_numpy(bool)
    logged, counts, starts = _validation_ndcg(val, preds.values(), labels=labels)
    sizes = np.diff(starts, append=len(val))
    group = np.repeat(np.arange(len(starts)), sizes)
    rank = np.arange(len(val)) - starts[group] + 1
    hits, tops = [], []
    for p in [None, *preds.values()]:
        order = np.arange(len(val)) if p is None else _rank_candidates(p, group)
        hits.append(np.column_stack([np.logical_or.reduceat(labels[order, 0] & (rank <= k), starts) for k in (1, 3, 5)]))
        top = np.full((len(starts), 5), -1)
        keep = rank <= 5
        top[group[keep], rank[keep]-1] = order[keep]
        tops.append(top)
    arr = np.concatenate((logged, np.stack(hits, axis=1)), axis=2)
    return arr, starts, sizes, counts[:, 0], np.stack(tops, axis=1)


def metadata(v, starts, sizes, counts):
    query = v.iloc[starts].set_index("request_key")
    freq = pd.read_parquet(WORK / "freq.parquet").freq
    n = query["query"].map(_normalize_text).map(freq).fillna(0).to_numpy()
    bank = pd.read_csv(WORK / "bank/bank.csv", keep_default_na=False).set_index("request_key").loc[query.index]
    cover = bank.covered.to_numpy()
    masks = {"all": counts >= 0, "liked": counts > 0, "unseen": n == 0, "once": n == 1,
             "2-4": (n >= 2) & (n <= 4), "5+": n >= 5, "covered": cover, "uncovered": ~cover,
             "covered_unseen": cover & (n == 0), "up_to_10": sizes <= 10, "over_10": sizes > 10,
             "D_differs_from_C": (bank.feedback_source != bank.semantic_source).to_numpy(),
             "D_differs_from_Smatched": cover & (bank.feedback_source != bank.shown_source).to_numpy()}
    return query.user_id.to_numpy(), masks


def summarize(names, scores, positive, masks, users):
    rows = []
    for cohort, keep in masks.items():
        liked = keep & positive
        for model, a in zip(names, scores.transpose(1, 0, 2)):
            row = dict(cohort=cohort, model=model, requests=int(keep.sum()), users=len(np.unique(users[keep])),
                       liked=int(liked.sum()), ndcg=a[keep, 0].mean(),
                       conditional=a[liked, 0].mean() if liked.any() else None,
                       click_ndcg=a[keep, 1].mean(), collect_ndcg_all=a[keep, 2].mean())
            for j, k in enumerate([1, 3, 5], 3):
                row[f"hit{k}"] = int(a[keep, j].sum())
                row[f"rate{k}"] = a[keep, j].mean()
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "slices.csv", index=False)
    df[df.cohort == "all"].to_csv(OUT / "metrics.csv", index=False)


def comparisons(names, scores, tops, users, masks, positive):
    pairs = PRIMARY + EXTRA + [(model, "qilin") for model in names[1:]]
    rows = []
    for cohort in ["all", "covered"]:
        mask = masks[cohort]
        data = scores[mask][:, :, [0, 3, 4, 5]]
        boot = _cluster_bootstrap(data, np.ones((len(data), 4)), users[mask])
        for a, b in pairs:
            i, j = names.index(a), names.index(b)
            diff = data[:, i] - data[:, j]
            boot_delta = boot[:, i] - boot[:, j]
            moved = (tops[:, i] != tops[:, j]).any(axis=1) & mask
            primary = cohort == "all" and (a, b) in PRIMARY
            row = dict(cohort=cohort, model=a, control=b, primary=primary,
                       different1=int(((tops[:, i, 0] != tops[:, j, 0]) & mask).sum()),
                       different5=int(moved.sum()), different5_liked=int((moved & positive).sum()),
                       better=int((diff[:, 0] > 1e-12).sum()), worse=int((diff[:, 0] < -1e-12).sum()))
            for k, label in enumerate(["ndcg", "hit1", "hit3", "hit5"]):
                lo, hi = np.quantile(boot_delta[:, k], [0.025, 0.975])
                row[label] = diff[:, k].mean()
                row[label + "_lo"], row[label + "_hi"] = lo, hi
            if primary:
                q = 0.025 / len(PRIMARY)
                row["adjusted_lo"], row["adjusted_hi"] = np.quantile(boot_delta[:, 0], [q, 1-q])
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "differences.csv", index=False)


def main():
    _, val = frames()
    preds = {**np.load(WORK / "models.npz"), **np.load(WORK / "expansion.npz"), **np.load(WORK / "effects.npz")}
    names = ["qilin", *preds]
    scores, starts, sizes, counts, tops = score_arrays(val, preds)
    users, masks = metadata(val, starts, sizes, counts)
    summarize(names, scores, counts > 0, masks, users)
    comparisons(names, scores, tops, users, masks, counts > 0)


if __name__ == "__main__":
    main()
