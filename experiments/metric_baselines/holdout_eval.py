"""One fixed family of three tests. All other contrasts are descriptive."""
import json

import numpy as np
import pandas as pd

from compare import _cluster_bootstrap, _validation_ndcg, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
from features import _normalize_text
from holdout_data import CACHE, ROOT, WORK, digest, inputs
from study_eval import PRIMARY, score_arrays

METRICS = ("like", "click", "long", "hit1", "hit3", "hit5")
SECONDARY = [
    ("Y", "X"), ("guard", "Y"), ("equal_log", "X"), ("equal_flat", "X"), ("equal_local", "X"),
    ("pair_above", "pair_below"), ("pair_above", "pair_base"), ("pair_below", "pair_base"),
    ("pos_curve", "pos_base"), ("conf_near", "conf_far"), ("conf_between", "conf_near"),
    ("conf_near", "pair_base"), ("conf_between", "pair_base"),
    ("Y_C", "Y"), ("Y_D", "Y"), ("X_C", "X"), ("X_D", "X"),
    ("X_D", "X_C"), ("X_D", "X_Smatched"), ("mix_D", "X_D"), ("mix_C", "X_C"),
    ("mix_C", "X"), ("mix_D", "X"), ("mix_D", "mix_C"), ("mix_D", "mix_Smatched"),
    ("vote_D", "mix_D"), ("vote_D", "vote_Smatched"), ("vote_D", "mix_C"), ("vote_D", "X"),
    ("click_both", "click_mark"), ("click_both", "X"), ("return_cosine", "X"),
    ("return_cosine", "click_both"),
]


def arrays(frame, pred):
    for name, scores in pred.items():
        if scores.shape != (len(frame),) or not np.isfinite(scores).all():
            raise ValueError(f"Bad predictions for {name}")
    a, starts, sizes, counts, tops = score_arrays(frame, pred)
    long_view = (frame.click.eq(1) & frame.page_time.ge(10)).to_numpy()[:, None]
    a[:, :, 2] = _validation_ndcg(frame, pred.values(), labels=long_view)[0][:, :, 0]
    return a, starts, sizes, counts, tops


def cohorts(requests, bank, freq, sizes, liked):
    n = requests["query"].map(_normalize_text).map(freq).fillna(0).to_numpy()
    meta = bank.loc[requests.request_key]
    cover = meta.covered.to_numpy(bool)
    return dict(all=liked >= 0, liked=liked > 0, unseen=n == 0, once=n == 1,
                two_to_four=(n >= 2) & (n <= 4), five_plus=n >= 5,
                up_to_10=sizes <= 10, over_10=sizes > 10, covered=cover, uncovered=~cover,
                multi=meta.n_feedback.to_numpy() > 1)


def summarize(names, a, users, masks, counts):
    rows = []
    for cohort, keep in masks.items():
        if not keep.any():
            continue
        positive = keep & (counts > 0)
        for name, scores in zip(names, a.transpose(1, 0, 2)):
            row = dict(cohort=cohort, model=name, requests=int(keep.sum()), users=len(np.unique(users[keep])),
                       liked=int(positive.sum()), likes=int(counts[keep].sum()),
                       conditional=scores[positive, 0].mean() if positive.any() else None)
            for i, metric in enumerate(METRICS):
                row[metric] = scores[keep, i].mean()
                if metric.startswith("hit"):
                    row[metric + "_count"] = int(scores[keep, i].sum())
            rows.append(row)
    return pd.DataFrame(rows)


def contrasts(names, a, users, tops, counts):
    boot = _cluster_bootstrap(a, np.ones((len(a), len(METRICS))), users)
    pairs = [*PRIMARY, *SECONDARY, *((name, "qilin") for name in names[1:])]
    rows = []
    for exp, control in pairs:
        i, j = names.index(exp), names.index(control)
        delta = a[:, i] - a[:, j]
        different = (tops[:, i] != tops[:, j]).any(axis=1)
        is_main = (exp, control) in PRIMARY
        row = dict(model=exp, control=control, primary=is_main,
                   different5=int(different.sum()), different5_liked=int((different & (counts > 0)).sum()),
                   better=int((delta[:, 0] > 1e-12).sum()), worse=int((delta[:, 0] < -1e-12).sum()))
        draws = boot[:, i] - boot[:, j]
        for k, metric in enumerate(METRICS):
            row[metric] = delta[:, k].mean()
            row[metric + "_lo"], row[metric + "_hi"] = np.quantile(draws[:, k], [0.025, 0.975])
        if is_main:
            tail = 0.025 / len(PRIMARY)
            row["adjusted_lo"], row["adjusted_hi"] = np.quantile(draws[:, 0], [tail, 1-tail])
        rows.append(row)
    return pd.DataFrame(rows)


def validation_check(summary):
    """Report CPU/MPS differences explicitly for the five-model title ensemble."""
    ref = ROOT / "results"
    old = pd.read_csv(ref / "outcomes.csv").query('cohort == "all"').set_index("model")
    rules = pd.read_csv(ref / "sparse_validation.csv").set_index("model")
    cosine = pd.read_csv(ref / "consensus.csv").set_index("model").loc[["return_cosine"]]
    expected = pd.concat([old, rules.drop(index="qilin"), cosine])
    got = summary[summary.cohort == "all"].set_index("model")
    models = got.index.intersection(expected.index)
    rows = []
    for name in models:
        for metric, col in zip(METRICS[:3], ("LikeNDCG@10", "ClickNDCG@10", "LongViewNDCG@10")):
            before, after = expected.loc[name, col], got.loc[name, metric]
            rows.append(dict(model=name, metric=metric, published=before, reproduced=after, delta=after-before))
    checks = pd.DataFrame(rows)
    required = {"X", "Y", "qilin", "click_both", *(name for pair in PRIMARY for name in pair)}
    core = checks[checks.model.isin(required)]
    if len(core) != 3 * len(required) or core.delta.abs().max() > 1e-10:
        raise ValueError("Published controls do not reproduce on validation")
    return checks


def evaluate(side, output):
    train, target, *_ = inputs(side)
    directory = CACHE / side
    pred = dict(np.load(directory / "predictions.npz"))
    pred["return_cosine"] = np.load(CACHE / (side + "_cos.npy"))
    bank = pd.read_parquet(directory / "sources.parquet")
    if len(bank) != target.request_key.nunique() or not bank.index.is_unique:
        raise ValueError("Invalid source bank for evaluation split")
    a, starts, sizes, counts, tops = arrays(target, pred)
    req = target.iloc[starts]
    freq = pd.read_parquet(WORK / "freq.parquet").freq
    masks = cohorts(req, bank, freq, sizes, counts)
    names = ["qilin", *pred]
    users = req.user_id.to_numpy()
    summary = summarize(names, a, users, masks, counts)
    table = contrasts(names, a, users, tops, counts)
    out = output / side
    out.mkdir(parents=True, exist_ok=True)
    if side == "val":
        validation_check(summary).to_csv(out / "reproduction.csv", index=False)
    summary.to_csv(out / "slices.csv", index=False)
    summary[summary.cohort == "all"].to_csv(out / "metrics.csv", index=False)
    table.to_csv(out / "differences.csv", index=False)
    audit = json.loads((directory / "expansion.json").read_text())
    audit.update(requests=len(req), users=int(req.user_id.nunique()), candidates=len(target),
                 with_like=int((counts > 0).sum()), likes=int(counts.sum()), models=len(names),
                 min_start=float(target.request_start.min()), max_end=float(target.request_end.max()),
                 common_users_train=len(set(train.user_id) & set(users)),
                 shared_sessions_train=len(set(zip(train.user_id, train.session_id)) &
                                           set(zip(req.user_id, req.session_id))),
                 bootstrap=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED, plan_sha256=digest(ROOT / "HOLDOUT_PLAN.md"))
    if side == "test":
        validation = pd.read_parquet(WORK / "val.parquet", columns=["user_id", "session_id"])
        audit["shared_sessions_val"] = len(set(zip(validation.user_id, validation.session_id)) &
                                           set(zip(req.user_id, req.session_id)))
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(side, audit)
    print(table[table.primary][["model", "control", "like", "adjusted_lo", "adjusted_hi"]])
