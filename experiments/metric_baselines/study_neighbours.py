"""Cross-user Qilin reranking from earlier train impressions on similar queries."""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.sparse import csr_matrix

from compare import CATBOOST_PARAMS, _cluster_bootstrap, _request_starts, _validation_ndcg
from features import _normalize_text
from run_engagement import COMPOSITES, composite, signals, split_calibration
from study_data import OUT, WORK, frames
from study_outcomes import METRICS, contrast, outcomes

CACHE = WORK / "neighbours"
RESULT = OUT / "neighbours"
K, COSINE = 8, 0.90
SHOWN = ["peer_count", "peer_best_cosine", "peer_shown_title", "peer_shown_format",
         "peer_shown_post"]


def peers(sources, targets, src, dst, lag=0):
    """Sparse target-request x train-request matrix. At most one request per peer."""
    users, end = sources.user_id.to_numpy(), sources.request_end.to_numpy()
    authors, start = targets.user_id.to_numpy(), targets.request_start.to_numpy()
    cols, ptr, best = [], [0], np.zeros(len(targets), np.float32)
    for begin in range(0, len(targets), 256):
        block = dst[begin:begin+256] @ src.T
        for i, scores in enumerate(block, begin):
            idx = np.flatnonzero((scores >= COSINE) & (users != authors[i]) & (end + lag < start[i]))
            chosen = set()
            for j in idx[np.argsort(-scores[idx], kind="stable")]:
                if users[j] not in chosen:
                    chosen.add(users[j])
                    cols.append(j)
                    if len(chosen) == K:
                        break
            if chosen:
                best[i] = scores[cols[ptr[-1]]]
            ptr.append(len(cols))
    return csr_matrix((np.ones(len(cols), np.float32), cols, ptr),
                      shape=(len(targets), len(sources))), best


def title_matrix(titles):
    """Binary bigram vectors with unit L2 norm. Codes only index exact strings, no IDF."""
    vocab, indices, ptr = {}, [], [0]
    for title in titles:
        text = _normalize_text(title)
        grams = dict.fromkeys(text[j:j+2] for j in range(len(text)-1))
        indices.extend(vocab.setdefault(g, len(vocab)) for g in grams)
        ptr.append(len(indices))
    sizes = np.diff(ptr)
    values = np.repeat(1 / np.sqrt(np.maximum(1, sizes)), sizes).astype(np.float32)
    return csr_matrix((values, indices, ptr), shape=(len(titles), len(vocab)))


def match(hist, row_group, documents):
    """Cosine sum against the peer posts, without a dense candidate-by-post join."""
    profile = (hist @ documents[:hist.shape[1]]).tocsr()
    profile.sort_indices()
    lengths = np.diff(documents.indptr)
    rows = np.repeat(np.arange(len(lengths)), lengths)
    if not len(rows):
        return np.zeros(len(lengths), np.float32)
    similarities = np.asarray(profile[row_group[rows], documents.indices]).ravel()
    return np.bincount(rows, weights=similarities * documents.data, minlength=len(lengths))


def features(train, target, posts, titles, vectors, lag=0, audit=None):
    """Only train provides outcomes. Both outputs preserve the original row order."""
    cols = ["request_key", "query", "user_id", "request_start", "note_id"]
    rows = pd.concat([train[cols], target[cols]], ignore_index=True)
    starts = _request_starts(rows)
    req = rows.iloc[starts]
    src = train.iloc[_request_starts(train)]
    embeddings = vectors.loc[req["query"].map(_normalize_text)].to_numpy()
    edges, best = peers(src, req, embeddings[:len(src)], embeddings, lag)
    if audit is not None:
        i, j = edges.nonzero()
        gap = req.request_start.to_numpy()[i] - src.request_end.to_numpy()[j]
        audit.append(dict(edges=len(i), min_gap_seconds=float(gap.min()),
                          own_user=int((req.user_id.to_numpy()[i] == src.user_id.to_numpy()[j]).sum()),
                          nonpast=int((gap <= lag).sum()), peers_max=int(np.diff(edges.indptr).max())))
    group = np.repeat(np.arange(len(req)), np.diff(starts, append=len(rows)))
    request_post = csr_matrix((np.ones(len(train), np.float32),
                               (group[:len(train)], np.arange(len(train)))),
                              shape=(len(src), len(train)))
    hist = edges @ request_post
    ids = posts.index.get_indexer(rows.note_id)
    kinds = posts.note_type.to_numpy()[ids].astype(int)
    docs = {"title": titles[ids]}
    for key, code in [("format", kinds), ("post", ids)]:
        docs[key] = csr_matrix((np.ones(len(code), np.float32), (np.arange(len(code)), code)),
                               shape=(len(code), int(code.max())+1))
    out = {"peer_count": np.diff(edges.indptr)[group], "peer_best_cosine": best[group]}
    count = np.asarray(hist.sum(axis=1)).ravel()[group]
    shown = {name: match(hist, group, d) for name, d in docs.items()}
    for key, val in shown.items():
        out["peer_shown_" + key] = val / np.maximum(count, 1)
    click, long_view, like = outcomes(train).T
    for name, y in [("click", click), ("strong", long_view | like | train.collect.to_numpy(bool))]:
        response = hist.multiply(y[None, :]).tocsr()
        response.eliminate_zeros()
        rate = np.asarray(response.sum(axis=1)).ravel()[group] / np.maximum(count, 1)
        for key, d in docs.items():
            # Smoothed difference from the response rate for all peer impressions.
            y_match = match(response, group, d)
            out[f"peer_{name}_{key}_lift"] = (y_match - shown[key] * rate) / (shown[key] + 1)
    matrix = np.column_stack(list(out.values())).astype(np.float32)
    return matrix[:len(train)], matrix[len(train):], list(out)


def predict(train, x, z, a, b, control=None):
    labels = signals(train)
    pred = {} if control is None else dict(control)
    for ref, y in [("X", labels["click"]), ("multi", composite(labels, COMPOSITES["strong_actions"]))]:
        for step, end in [("", 0), ("H2_shown_", len(SHOWN)), ("H2_feedback_", a.shape[1])]:
            key = step + ref
            if key not in pred:
                model = CatBoostRegressor(**CATBOOST_PARAMS)
                model.fit(np.column_stack((x, a[:, :end])), y)
                pred[key] = model.predict(np.column_stack((z, b[:, :end])))
                print("Fit", key, flush=True)
    return pred


def evaluate(split, frame, pred, history, result):
    arr, counts, starts = _validation_ndcg(frame, pred.values(), labels=outcomes(frame))
    models = ["qilin", *pred]
    users = frame.user_id.to_numpy()[starts]
    has = history[starts, 0] > 0
    repeat = np.logical_or.reduceat(history[:, 4] > 0, starts)
    text = np.logical_or.reduceat(history[:, 2] > 0, starts)
    transfer = np.logical_or.reduceat((np.abs(history[:, 5]) > 1e-7) |
                                     (np.abs(history[:, 8]) > 1e-7), starts)
    masks = {"all": np.ones(len(starts), bool), "covered": has, "uncovered": ~has,
             "with_title_match": text, "with_title_lift": transfer,
             "repeated_post": repeat, "covered_no_repeat": has & ~repeat}
    metrics = []
    for cohort, keep in masks.items():
        if not keep.any():
            continue
        for model, means in zip(models, arr[keep].mean(axis=0)):
            metrics.append(dict(cohort=cohort, model=model, requests=int(keep.sum()),
                                users=len(np.unique(users[keep])), **dict(zip(METRICS, means))))
    df = pd.DataFrame(metrics)
    df.to_csv(result / f"{split}.csv", index=False)
    scores = df[df.cohort == "all"].set_index("model")[list(METRICS)]
    print(scores.to_string(), flush=True)
    if split == "development":
        return (scores / scores.loc["X"]).mean(axis=1).idxmax()
    pairs = []
    for ref in ("X", "multi"):
        shown, full = "H2_shown_" + ref, "H2_feedback_" + ref
        pairs.extend([(shown, ref), (full, ref), (full, shown)])
    effects = []
    for cohort in ("all", "covered", "covered_no_repeat"):
        keep = masks[cohort]
        boot = _cluster_bootstrap(arr[keep], np.ones_like(counts[keep]), users[keep])
        effects.extend(dict(cohort=cohort, **row)
                       for row in contrast(models, arr[keep], boot, pairs))
    pd.DataFrame(effects).to_csv(result / "deltas.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lag", type=int, choices=[0, 7200], default=0,
                        help="Use 7200 for the separate sensitivity analysis only.")
    lag = parser.parse_args().lag
    suffix = "lag7200" if lag else ""
    cache, result, audit = CACHE / suffix, RESULT / suffix, []
    cache.mkdir(exist_ok=True, parents=True)
    result.mkdir(exist_ok=True, parents=True)
    train, val = frames()
    x, z = [np.load(WORK / f"{name}.npy") for name in ("xt", "xv")]
    posts = pd.read_parquet(WORK / "posts.parquet").set_index("note_idx")
    titles = title_matrix(posts.note_title)
    with np.load(WORK / "bank/queries.npz") as bank:
        vectors = pd.DataFrame(bank["vectors"], index=bank["texts"])
    early, late, cut = split_calibration(train)
    a, b, names = features(early, late, posts, titles, vectors, lag, audit)
    print("Development features", a.shape, b.shape, flush=True)
    pred = predict(early, x[train.request_key.isin(early.request_key)],
                   x[train.request_key.isin(late.request_key)], a, b)
    choice = evaluate("development", late, pred, b, result)
    print("Development choice:", choice, flush=True)
    a, b, names = features(train, val, posts, titles, vectors, lag, audit)
    np.save(cache / "xt_neighbours.npy", a)
    np.save(cache / "xv_neighbours.npy", b)
    (cache / "names.json").write_text(json.dumps(names, indent=2))
    with np.load(WORK / "models.npz") as base:
        controls = {k: base[k] for k in ("X", "multi")}
    pred = predict(train, x, z, a, b, controls)
    np.savez(cache / "preds.npz", **{k: p for k, p in pred.items() if k not in controls})
    evaluate("validation", val, pred, b, result)
    paths = [Path(__file__), WORK / "train.parquet", WORK / "val.parquet", WORK / "bank/queries.npz",
             WORK / "posts.parquet", WORK / "xt.npy", WORK / "xv.npy", WORK / "models.npz",
             cache / "preds.npz", cache / "xt_neighbours.npy", cache / "xv_neighbours.npy"]
    summary = dict(chosen=choice, rule="mean ratio of three NDCG@10 relative to X",
                   cutoff=cut, early=early.request_key.nunique(), late=late.request_key.nunique(),
                   params=CATBOOST_PARAMS, cosine=COSINE, k=K, lag=lag, audit=audit, features=names,
                   packages={k: version(k) for k in ["catboost", "numpy", "pandas", "pyarrow", "scipy"]},
                   python=platform.python_version(), machine=platform.machine(),
                   sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (result / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
