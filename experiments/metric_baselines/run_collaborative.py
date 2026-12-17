"""Run after holdout preparation, e.g.
python -B run_collaborative.py --side val --output ../../results/collaborative

X is frozen. Compare each click-based method to X on all requests, and
isolate the choice of phrase against C, shown and D on matched support.
For matched deltas both policies use X outside the common support.
"""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from collaborative import COSINE, K, HINT_WEIGHT, select_hints, rerank
from compare import _cluster_bootstrap, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
from holdout_data import ROOT, WORK, SAFE, digest, inputs
from holdout_eval import arrays, summarize, METRICS
from holdout_expansion import sources
from study_personal import metadata


def extend_bank(hints, bank):
    """Keep D on its support. Try related posts before falling back to C."""
    hints = hints.copy()
    hints["mix_C"] = bank.semantic_source
    hints["mix_D"] = bank.feedback_source
    covered = bank.covered.reindex(hints.index)
    extra = ~covered & hints.item_post_click.ne("")
    hints["mix_D_item"] = hints.mix_D.where(~extra, hints.item_post_click)
    return hints, covered.to_numpy(bool)


def predict(train, target, original, posts, texts, vectors):
    bank, _ = sources(train, target, texts, vectors)
    meta = metadata()
    topics = meta.taxonomy3_id.fillna(meta.taxonomy2_id).dropna().to_dict()
    hints = select_hints(train, target, topics, pd.DataFrame(vectors, index=texts))
    hints, covered = extend_bank(hints, bank)
    model = CatBoostRegressor().load_model(str(ROOT / "models/X.cbm"))
    pred = rerank(model, target, original, posts, hints.drop(columns="pool_size"))
    return pred, hints, covered


def differences(names, scores, users, tops, hints, old_support):
    # For each masked comparison outside the mask both rankings are identical.
    pairs, deltas = [], []
    all_rows = np.ones(len(users), bool)

    def compare(method, control, mask, scope):
        i, j = names.index(method), names.index(control)
        delta = (scores[:, i, :3] - scores[:, j, :3]) * mask[:, None]
        deltas.append(delta)
        moved = (tops[:, i] != tops[:, j]).any(axis=1) & mask
        pairs.append(dict(model=method, control=control, scope=scope,
                          requests=len(users), active=int(mask.sum()),
                          different5=int(moved.sum()),
                          better=int((delta[:, 0] > 1e-12).sum()),
                          worse=int((delta[:, 0] < -1e-12).sum())))

    compare("X", "qilin", all_rows, "all")
    compare("mix_D", "mix_C", all_rows, "all")
    extra = ~old_support & hints.item_post_click.ne("").to_numpy()
    compare("mix_D_item", "mix_D", extra, "extra_only")
    compare("mix_D_item", "X", all_rows, "all")
    for name in names:
        if not name.endswith("_click"):
            continue
        shown = name.removesuffix("_click") + "_shown"
        active = hints[name].ne("").to_numpy()
        compare(name, "X", all_rows, "all")
        compare(name, "qilin", all_rows, "all")
        compare(name, "mix_C", active, "same_requests")
        compare(name, shown, active & hints[shown].ne("").to_numpy(), "same_requests")
        compare(name, "mix_D", active & old_support, "same_requests")
    delta = np.stack(deltas, axis=1)
    boot = _cluster_bootstrap(delta, np.ones((len(users), 3)), users)
    for i, row in enumerate(pairs):
        for k, metric in enumerate(METRICS[:3]):
            row[metric] = delta[:, i, k].mean()
            row[metric + "_lo"], row[metric + "_hi"] = np.quantile(boot[:, i, k], [0.025, 0.975])
            if row["active"]:
                row[metric + "_active"] = delta[:, i, k].sum() / row["active"]
    return pd.DataFrame(pairs)


def run(side, output):
    train, target, original, posts, texts, vectors, _ = inputs(side)
    pred, hints, covered = predict(train, target[SAFE], original, posts, texts, vectors)
    cache = WORK / "collaborative" / side
    cache.mkdir(parents=True, exist_ok=True)
    hints.to_parquet(cache / "hints.parquet")
    np.savez(cache / "scores.npz", **pred)
    names = ["qilin", *pred]
    a, starts, _, counts, tops = arrays(target, pred)
    users = target.iloc[starts].user_id.to_numpy()
    masks = {"all": counts >= 0, "old_D": covered, "no_old_D": ~covered}
    coverage = []
    for name in hints.columns.drop("pool_size"):
        active = hints[name].ne("").to_numpy()
        if name == "mix_D":
            active = covered
        if name == "mix_D_item":
            active = covered | hints.item_post_click.ne("").to_numpy()
        if name.endswith("_click"):
            masks[name] = active
        i = names.index(name)
        moved = (tops[:, i] != tops[:, names.index("X")]).any(axis=1)
        coverage.append(dict(model=name, total=len(a), hints=int(active.sum()),
                             beyond_D=int((active & ~covered).sum()), liked=int((active & (counts > 0)).sum()),
                             differs_C=int((active & hints[name].ne(hints.mix_C).to_numpy()).sum()),
                             changed5_on_support=int((moved & active).sum()),
                             changed5_with_like=int((moved & active & (counts > 0)).sum())))
    summary = summarize(names, a, users, masks, counts)
    contrasts = differences(names, a, users, tops, hints, covered)
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "metrics.csv", index=False)
    contrasts.to_csv(output / "differences.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    manifest = dict(split=side, train_queries=int(train.request_key.nunique()), rows=len(target),
                    requests=len(starts), users=len(np.unique(users)),
                    train_last=float(train.request_end.max()), first=float(target.request_start.min()),
                    e5_min=COSINE, k=K, weight=HINT_WEIGHT, bootstrap=BOOTSTRAP_REPLICATES,
                    seed=BOOTSTRAP_SEED, python=platform.python_version(),
                    packages={p: version(p) for p in ("catboost", "scipy", "numpy", "pandas", "pyarrow")},
                    sha256={p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("collaborative.py"),
                            ROOT / "models/X.cbm", WORK / "train.parquet", WORK / "bank/queries.npz",
                            WORK / "val.parquet" if side == "val" else WORK / "holdout/test.parquet")})
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.query('cohort == "all"')[["model", "like", "click", "long"]].to_string(index=False))
    print(pd.DataFrame(coverage).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--side", choices=["val", "test"], required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    run(args.side, args.output / args.side)
