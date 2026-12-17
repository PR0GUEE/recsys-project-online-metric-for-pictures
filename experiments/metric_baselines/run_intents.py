"""Evaluate the frozen semantic models and fixed adjustments to return_cosine."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from compare import _cluster_bootstrap, _request_starts, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
from features import _normalize_text
from holdout_cosine import _static
from holdout_data import inputs, digest, ROOT, WORK, SAFE
from holdout_eval import arrays, summarize, METRICS
from intent_context import CACHE, MAX_INTENTS, TEMPERATURE, K, COSINE, spans, strong, titles, unit, vectors
from reformulation_signals import SESSION_KEYS, MAX_REQUERY_SECONDS
from study_ensemble import score
from study_history import prior_state

WEIGHT = .25
CONTROLS = [
    ("mean", "e5"), ("multi", "mean"), ("personal", "multi"), ("personal", "mean"),
    ("rewrite", "e5"), ("rewrite", "rewrite_all"), ("rewrite", "mean"),
    ("personal", "e5"), ("nn_query", "e5"), ("nn_own", "nn_query"),
    ("nn_positive", "e5"), ("nn_positive", "mean"), ("nn_positive", "personal"),
    ("nn_positive", "nn_own"), ("nn_positive", "nn_shown"), ("nn_positive", "nn_masked"),
    ("return_cosine", "X"), ("return_cosine", "qilin"),
    ("rank_mean", "return_cosine"), ("rank_personal", "return_cosine"),
    ("rank_personal", "rank_mean"), ("rank_nn_positive", "return_cosine"),
    ("rank_nn_positive", "rank_nn_own"), ("rank_nn_positive", "rank_nn_shown"),
    ("rank_nn_positive", "rank_nn_masked"), ("rank_nn_query", "return_cosine"),
    ("rank_nn_positive", "rank_mean"), ("rank_nn_positive", "X"),
    ("rank_rewrite", "return_cosine"),
]


def transitions(train, embeddings):
    """Adjacent train searches only. A later strong reaction is a proxy for success."""
    starts = _request_starts(train)
    r = train.iloc[starts].copy()
    hits = train.loc[strong(train)].groupby("request_key").note_id.agg(frozenset)
    r["reacted"] = [hits.get(key, frozenset()) for key in r.request_key]
    r["key"] = r["query"].map(_normalize_text)
    r = r.sort_values([*SESSION_KEYS, "request_start", "request_key"])
    r["tied"] = r.duplicated([*SESSION_KEYS, "request_start"], keep=False)
    nxt = r.groupby(SESSION_KEYS)[["request_start", "key", "reacted", "tied"]].shift(-1)
    gap = nxt.request_start - r.request_end
    valid = (~r.tied & nxt.tied.eq(False) & gap.gt(0) & gap.le(MAX_REQUERY_SECONDS)
             & r.key.ne(nxt.key) & r.key.ne("") & nxt.key.ne(""))
    edges = r.loc[valid, ["user_id", "key"]].assign(
        later=nxt.key[valid], reacted=nxt.reacted[valid])
    a = embeddings.loc[edges.key].to_numpy()
    b = embeddings.loc[edges.later].to_numpy()
    keep = (a * b).sum(1) >= COSINE
    return edges.loc[keep], a[keep], b[keep] - a[keep]


def rewrite_scores(train, target, embeddings, folder, original):
    # train is already strictly earlier than either evaluation period.
    edges, source, shift = transitions(train, embeddings)
    starts, blocks = spans(target)
    req = target.iloc[starts]
    texts = req["query"].map(_normalize_text).to_numpy()
    q = embeddings.loc[texts].to_numpy()
    table, ids = titles(folder, target.note_id)
    users = req.user_id.to_numpy()
    authors, before, after = (edges[col].to_numpy() for col in ("user_id", "key", "later"))
    reacted = edges.reacted.to_numpy()
    notes = target.note_id.to_numpy()
    result = {"rewrite_all": original.copy(), "rewrite": original.copy()}
    covered = np.zeros(len(starts), bool)
    for offset in range(0, len(q), 256):
        sims = q[offset:offset+256] @ source.T
        for i, sim in enumerate(sims, offset):
            eligible = np.flatnonzero((sim >= COSINE) & (authors != users[i])
                                      & (texts[i] != before) & (texts[i] != after))
            ranked = eligible[np.argsort(-sim[eligible], kind="stable")]
            sl = blocks[i]
            excluded = set(notes[sl])
            # A repeated candidate cannot itself justify a successful rewrite.
            successful = [j for j in ranked if reacted[j] - excluded]
            if not successful:
                continue
            covered[i] = True
            candidates = vectors(table, ids[sl])
            for name, selected in (("rewrite_all", ranked), ("rewrite", np.asarray(successful))):
                # At most one transition per other author, preserving similarity order.
                first = np.unique(authors[selected], return_index=True)[1]
                chosen = selected[np.sort(first)[:K]]
                result[name][sl] = candidates @ unit(q[i] + shift[chosen].mean(0))
    return result, covered, sum(bool(x) for x in reacted)


def predictions(train, target, original, path, raw, nn, rewrite):
    pred = dict(zip(("e5", "mean", "multi", "personal"), raw.T))
    pred.update(rewrite)
    pred.update({"nn_" + name: values.mean(0) for name, values in nn.items()})
    pred["X"] = CatBoostRegressor().load_model(str(ROOT / "models/X.cbm")).predict(original)
    posts = pd.read_parquet(path).set_index("note_idx")
    static = _static(target.note_id, posts, sorted((WORK / "notes").glob("train-*.parquet")))
    _, state = prior_state(train, target)
    base = score(original, static, state > 0, state == 3, pred["e5"], model_dir=ROOT / "models")
    pred["return_cosine"] = base
    for name in ("mean", "personal", "nn_query", "nn_own", "nn_shown", "nn_masked", "nn_positive", "rewrite"):
        # The frozen ensemble already uses E5. Add just the semantic change.
        pred["rank_" + name] = base + WEIGHT * (pred[name] - pred["e5"])
    return pred


def comparisons(names, a, tops, users):
    boot = _cluster_bootstrap(a[:, :, :3], np.ones((len(a), 3)), users)
    rows = []
    for model, baseline in CONTROLS:
        i, j = names.index(model), names.index(baseline)
        delta = a[:, i] - a[:, j]
        draws = boot[:, i] - boot[:, j]
        row = dict(model=model, control=baseline,
                   changed5=int((tops[:, i] != tops[:, j]).any(1).sum()),
                   better=int((delta[:, 0] > 1e-12).sum()), worse=int((delta[:, 0] < -1e-12).sum()))
        for k, metric in enumerate(METRICS[:3]):
            row[metric] = delta[:, k].mean()
            row[metric + "_lo"], row[metric + "_hi"] = np.quantile(draws[:, k], [.025, .975])
        rows.append(row)
    return pd.DataFrame(rows)


def run(side, output, folder):
    train, target, original, path, texts, vectors_q, _ = inputs(side)
    with np.load(CACHE / f"{side}.npz") as f:
        counts, raw = f["counts"], f["scores"]
    with np.load(CACHE / f"net_{side}.npz") as f:
        nets = {k: f[k] for k in f.files if k != "gates"}
        gates = f["gates"]
    semantic = WORK / "holdout/semantic" if side == "test" else WORK / "semantic"
    rewrite, covered, n_edges = rewrite_scores(
        train, target[SAFE], pd.DataFrame(vectors_q, index=texts), semantic, raw[:, 0])
    pred = predictions(train, target[SAFE], original, path, raw, nets, rewrite)
    np.savez(CACHE / f"predictions_{side}.npz", **pred)
    a, starts, _, likes, tops = arrays(target, pred)
    users = target.iloc[starts].user_id.to_numpy()
    names = ["qilin", *pred]
    own, peers, modes = counts.T
    masks = dict(all=likes >= 0, no_peers=peers == 0, peers=peers > 0, multiple=modes > 1,
                 personalized=(own > 0) & (modes > 1), no_history=own == 0, rewritable=covered)
    metrics = summarize(names, a, users, masks, likes)
    diff = comparisons(names, a, tops, users)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    diff.to_csv(output / "differences.csv", index=False)
    config = json.loads((folder / "training.json").read_text())
    rows = []
    for j, seed in enumerate(config["seeds"]):
        scores = {name: v[j] for name, v in nets.items()}
        by_seed = arrays(target, scores)[0].mean(0)[1:]
        for name, values in zip(scores, by_seed):
            rows.append(dict(seed=seed, model=name, **dict(zip(METRICS, values))))
    pd.DataFrame(rows).to_csv(output / "seeds.csv", index=False)
    files = [Path(__file__).with_name(k + ".py") for k in ("intent_context", "intent_net", "run_intents")]
    files += [WORK / "train.parquet", WORK / "bank/queries.npz", folder / "training.json",
              WORK / "val.parquet" if side == "val" else WORK / "holdout/test.parquet"]
    files += sorted(folder.glob("*.pt"))
    meta = dict(side=side, k=K, similarity=COSINE, clusters=MAX_INTENTS, temperature=TEMPERATURE,
                weight=WEIGHT, bootstrap=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED,
                train_end=int(train.request_end.max()), first=int(target.request_start.min()),
                requests=len(starts), rows=len(target), users=len(np.unique(users)),
                strong_transitions=n_edges, rewritable=int(covered.sum()),
                peer_gate_std=gates[:, peers > 0, 1].std(axis=1).tolist(),
                sha256={p.name: digest(p) for p in files})
    (output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(metrics.query('cohort == "all"')[["model", "like", "click", "long"]].to_string(index=False))
    print("peer gate standard deviation", meta["peer_gate_std"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("side", choices=["val", "test"])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    args = cli.parse_args()
    run(args.side, args.output / args.side, args.models)
