"""Additional endpoints on the unchanged Qilin validation set, including frozen X."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from compare import _binary_signals, _cluster_bootstrap, _request_starts, _validation_ndcg
from study_data import WORK, OUT
from study_eval import PRIMARY, EXTRA, metadata
from study_expansion import expansion_features, score_variants


METRICS = ("ClickNDCG@10", "LongViewNDCG@10", "LikeNDCG@10")


def outcomes(val):
    signals = _binary_signals(val)
    return np.column_stack((signals["click"], signals["long_view"], val.like.to_numpy(bool)))


def keep_membership(val, pred):
    """Sort the original top ten by model score. Retain the whole candidate slate."""
    starts = _request_starts(val)
    group = np.repeat(np.arange(len(starts)), np.diff(starts, append=len(val)))
    tail = np.arange(len(val)) - starts[group] >= 10
    ordered = np.lexsort((np.arange(len(val)), -pred, tail, group))
    inv = np.empty(len(ordered), dtype=float)
    inv[ordered] = -np.arange(len(ordered))
    return inv


def predict(val):
    pred = {**np.load(WORK / "models.npz"), **np.load(WORK / "expansion.npz"),
            **np.load(WORK / "effects.npz")}
    bank = pd.read_csv(WORK / "bank/bank.csv", keep_default_na=False)
    z = np.load(WORK / "xv.npy")
    variants, covered = expansion_features(val, bank, z, WORK / "posts.parquet")
    print("A feature mismatches", np.count_nonzero(z != variants["A"]))
    models = {n: (CatBoostRegressor().load_model(str(WORK / f"{n}.cbm")), slice(None))
              for n in ("X", "multi")}
    additional = score_variants(variants, covered, z, models)
    additional["X_keep10"] = keep_membership(val, pred["X"])
    np.savez(WORK / "extra_predictions.npz", **additional)
    return {**pred, **additional}


def contrast(names, arr, boot, pairs):
    rows = []
    means = arr.mean(axis=0)
    for model, control in pairs:
        i, j = names.index(model), names.index(control)
        delta = arr[:, i] - arr[:, j]
        d = boot[:, i] - boot[:, j]
        lo, hi = np.quantile(d, [.025, .975], axis=0)
        q = .025 / len(METRICS)
        lo3, hi3 = np.quantile(d, [q, 1-q], axis=0)
        for k, metric in enumerate(METRICS):
            rows.append(dict(model=model, control=control, metric=metric, requests=len(arr),
                             score=means[i,k], reference=means[j,k], delta=delta[:,k].mean(),
                             lo=lo[k], hi=hi[k], lo_three=lo3[k], hi_three=hi3[k],
                             better=int((delta[:,k]>1e-12).sum()),
                             worse=int((delta[:,k]<-1e-12).sum())))
    return rows


def main():
    val = pd.read_parquet(WORK / "val.parquet")
    pred = predict(val)
    main_names = ["qilin", *pred]
    repeats = dict(np.load(WORK / "repeats.npz"))
    names = main_names + list(repeats)
    arr, counts, starts = _validation_ndcg(val, [*pred.values(), *repeats.values()], labels=outcomes(val))
    sizes = np.diff(starts, append=len(val))
    users, masks = metadata(val, starts, sizes, counts[:, 2])
    pairs = PRIMARY + EXTRA + [(m, "qilin") for m in main_names[1:]]
    pairs.extend([("X", "X_only_pos"), ("X", "X_no_pos"), ("X", "X_keep10")])
    pairs.extend((m, "X") for m in ["multi", "equal_log", "equal_flat", "equal_local",
                                     "pos_base", "pos_curve", "long", "likes", "requery"])
    for model in ["X", "multi"]:
        pairs.extend((model + "_" + tag, model) for tag in ["C", "D", "Donly", "S", "R", "Smatched"])
        pairs.extend((model + "_D", model + "_" + tag) for tag in ["C", "Smatched", "R"])
    pairs = list(dict.fromkeys(pairs))
    summary, effects = [], []
    for cohort, mask in masks.items():
        subset = arr[mask, :len(main_names)]
        for i, m in enumerate(main_names):
            entry = dict(cohort=cohort, model=m, requests=int(mask.sum()), users=len(np.unique(users[mask])))
            for k, metric in enumerate(METRICS):
                entry[metric] = subset[:,i,k].mean()
                entry[metric + "_positive_requests"] = int((counts[mask,k] > 0).sum())
            summary.append(entry)
        if cohort not in ["all", "covered"]:
            continue
        data = arr[mask]
        boot = _cluster_bootstrap(data, np.ones((len(data), len(METRICS))), users[mask])
        rows = contrast(names, data, boot, pairs)
        effects.extend(dict(cohort=cohort, **r) for r in rows)
        if cohort == "all":
            by_seed = []
            for name in ["X", "multi"]:
                for seed in [42, 17, 91, 123, 2026]:
                    key = name if seed == 42 else f"{name}_{seed}"
                    for r in contrast(names, data, boot, [(key, "qilin")]):
                        r.update(model=name, seed=seed)
                        by_seed.append(r)
            pd.DataFrame(by_seed).to_csv(OUT / "outcome_seeds.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "outcomes.csv", index=False)
    pd.DataFrame(effects).to_csv(OUT / "outcome_differences.csv", index=False)


if __name__ == "__main__":
    main()
