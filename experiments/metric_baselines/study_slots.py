"""Keep marked slots fixed to isolate changes among all other posts."""
import numpy as np
import pandas as pd
from compare import _validation_ndcg, _cluster_bootstrap, _request_starts
from study_data import WORK, OUT, frames
from study_outcomes import METRICS, outcomes, contrast
from like_hits import evaluate_like_hits


def lock_slots(starts, score, locked):
    """Return one score per original row. Only the free rows may exchange ranks."""
    result = -np.arange(len(score), dtype=float)
    for start, stop in zip(starts, np.r_[starts[1:], len(score)]):
        free = start + np.flatnonzero(~locked[start:stop])
        chosen = free[np.argsort(-score[free], kind="stable")]
        result[chosen] = -free
    return result


def main():
    t, v = frames()
    x = np.load(WORK / "history/consensus.npz")
    ft, fv = (np.load(WORK / "funnel" / f"{side}_static.npy")[:, 1] != 0 for side in ["xt", "xv"])
    # These two lookups only see the training click averages. No text or user history.
    rate = t.assign(flag=ft).groupby(["position", "flag"]).click.mean()
    default = v.position.map(t.groupby("position").click.mean()).to_numpy()
    keys = pd.MultiIndex.from_arrays([v.position, fv])
    simple = rate.reindex(keys).to_numpy()
    starts = _request_starts(v)
    pred = {"position_ctr": default, "position_flag_ctr": np.where(np.isnan(simple), default, simple),
            "marked_last": -fv.astype(float)}
    for k in ["X", "return_cosine", "history_like_factor"]:
        pred[k] = x[k]
        pred[k + "_locked"] = lock_slots(starts, x[k], fv)
    names = ["qilin", *pred]
    arr, _, idx = _validation_ndcg(v, list(pred.values()), labels=outcomes(v))
    boot = _cluster_bootstrap(arr, np.ones((len(starts), len(METRICS))), v.user_id.iloc[idx].to_numpy())
    summary = pd.DataFrame(arr.mean(axis=0), index=names, columns=METRICS)
    hits = pd.DataFrame(evaluate_like_hits(v, pred))
    summary = summary.join(hits[hits.cohort == "all"].pivot(index="model", columns="metric", values="hits"))
    summary.index.name = "model"
    summary.to_csv(OUT / "slots.csv")
    pd.DataFrame(contrast(names, arr, boot, [(x, y) for x in pred for y in names if x != y])).to_csv(
        OUT / "slot_differences.csv", index=False)
    print(summary.round(6).to_string())


if __name__ == "__main__":
    main()
