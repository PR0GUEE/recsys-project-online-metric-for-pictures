"""Evaluate the order obtained by averaging scores, not the mean of five metrics."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from compare import _validation_ndcg, _cluster_bootstrap
from study_data import WORK, OUT, frames
from study_results import predictions
from study_outcomes import METRICS, outcomes, contrast
from like_hits import evaluate_like_hits

SEEDS = (42, 17, 91, 123, 2026)


def score(features, post, shown, reacted, cosine, model_dir=WORK):
    """Score rows in their original order with the five saved return_cosine models."""
    x = np.column_stack((features, post, shown, reacted, cosine))
    scores = []
    for seed in SEEDS:
        suffix = "" if seed == 42 else f"_{seed}"
        model = CatBoostRegressor().load_model(str(Path(model_dir) / f"return_cosine{suffix}.cbm"))
        scores.append(model.predict(x))
    return np.mean(scores, axis=0)


def main():
    _, v = frames()
    pred, repeats = predictions()
    means = {}
    for model in ["X", "multi", "flag", "post", "post_reaction", "return_cosine",
                  "history_like_factor", "repeat_click_factor"]:
        values = [pred[model]] + [repeats[f"{model}_{seed}"] for seed in SEEDS[1:]]
        means[model] = np.mean(values, axis=0)
    state = np.load(WORK / "history/state.npz")["val"]
    reloaded = score(np.load(WORK / "xv.npy"), np.load(WORK / "funnel/xv_static.npy"),
                     state > 0, state == 3, np.load(WORK / "semantic/xv_semantic.npy")[:, 0])
    print("Maximum score difference after reload", np.max(abs(reloaded - means["return_cosine"])))
    shutil.copyfile(WORK / "funnel/static.json", OUT / "post_features.json")
    np.savez(WORK / "history/consensus.npz", **means)
    names = ["qilin", *means]
    arr, _, starts = _validation_ndcg(v, list(means.values()), labels=outcomes(v))
    users = v.user_id.iloc[starts].to_numpy()
    boot = _cluster_bootstrap(arr, np.ones((len(starts), len(METRICS))), users)
    summary = pd.DataFrame(arr.mean(axis=0), index=names, columns=METRICS)
    hits = pd.DataFrame(evaluate_like_hits(v, means))
    summary = summary.join(hits[hits.cohort == "all"].pivot(index="model", columns="metric", values="hits"))
    summary.index.name = "model"
    summary.to_csv(OUT / "consensus.csv")
    pairs = [(m, ref) for m in means for ref in names if m != ref]
    pd.DataFrame(contrast(names, arr, boot, pairs)).to_csv(OUT / "consensus_differences.csv", index=False)
    print(summary.round(6).to_string())


if __name__ == "__main__":
    main()
