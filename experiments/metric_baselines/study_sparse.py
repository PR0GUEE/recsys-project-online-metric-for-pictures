"""Keep the original order of new unmarked results. Learn exceptions from train."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from compare import _validation_ndcg, _cluster_bootstrap
from study_data import WORK, OUT, frames
from study_history import prior_state
from study_outcomes import outcomes, METRICS, contrast
from run_engagement import split_calibration
from like_hits import evaluate_like_hits
from qilin_rank import score_exceptions


def fit(a, b, fa, fb, sa, sb, label):
    clean = ~fa & (sa == 0)
    groups = {"marked": fa & (sa == 0), "silent": ~fa & (sa > 0) & (sa < 3),
              "active": ~fa & (sa == 3), "both": fa & (sa > 0)}
    rank = a.position.to_numpy()-1
    counts = np.bincount(rank[clean], minlength=30)
    predictions, parameters = {}, {}
    for kind, y in zip(["click", "long", "like"], outcomes(a).T):
        total = np.bincount(rank[clean], weights=y[clean], minlength=30)
        curve = isotonic_regression(total / counts, weights=counts, increasing=False).x
        params = {}
        for key, mask in groups.items():
            reference = curve[rank[mask]].sum()
            params[key] = y[mask].sum()/reference if reference else 1.
        for rule, value in score_exceptions(b.position, fb, sb, curve, params).items():
            predictions[kind+"_"+rule] = value
        parameters[kind] = dict(curve=curve.tolist(), factors=params)
    (OUT / f"sparse_{label}.json").write_text(json.dumps(parameters, indent=2))
    if label == "validation":
        np.savez(WORK / "history/sparse.npz", **predictions)
    names = ["qilin", *predictions]
    arr, _, idx = _validation_ndcg(b, list(predictions.values()), labels=outcomes(b))
    boot = _cluster_bootstrap(arr, np.ones((len(idx), len(METRICS))), b.user_id.iloc[idx].to_numpy())
    summary = pd.DataFrame(arr.mean(axis=0), index=names, columns=METRICS)
    hits = pd.DataFrame(evaluate_like_hits(b, predictions))
    summary = summary.join(hits[hits.cohort == "all"].pivot(index="model", columns="metric", values="hits"))
    summary.index.name = "model"
    summary.to_csv(OUT / f"sparse_{label}.csv")
    pairs = [(m, ref) for m in predictions for ref in names if m != ref]
    pd.DataFrame(contrast(names, arr, boot, pairs)).to_csv(OUT / f"sparse_{label}_diff.csv", index=False)
    print(label, summary.round(6).to_string(), sep="\n")


def main():
    t,v = frames()
    early, late, _ = split_calibration(t)
    ft, fv = (np.load(WORK / "funnel" / f"{side}_static.npy")[:, 1] != 0 for side in ["xt", "xv"])
    a, b = [t.request_key.isin(s.request_key).to_numpy() for s in (early, late)]
    fit(early, late, ft[a], ft[b], *prior_state(early,late), "inner")
    fit(t, v, ft, fv, *prior_state(t,v), "validation")


if __name__ == "__main__":
    main()
