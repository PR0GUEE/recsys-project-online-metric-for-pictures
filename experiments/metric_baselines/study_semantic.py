"""Frozen E5 title matching and controlled Qilin reranking on fixed slates.

After study_data, study_train and expansion_bank, run the three steps in order:
  python study_semantic.py encode [--model /local/E5/snapshot]  # torch + transformers
  python study_semantic.py features
  python study_semantic.py fit
The default encoder is the checkpoint recorded in the local query bank.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

# Encoding runs in a separate environment without CatBoost.
BASE = Path(os.getenv("QILIN_ROOT") or Path(__file__).resolve().parents[5])
WORK = BASE / "work/qilin_study"
CACHE = WORK / "semantic"
OUT = BASE / "outputs/qilin-study/semantic"


def encode(model_dir):
    """Deduplicate identical titles for inference only. No fitted corpus statistics."""
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    with np.load(WORK / "bank/queries.npz") as bank:
        query_model = Path(bank["model"].item())
    model_dir = model_dir or query_model
    posts = pd.read_parquet(WORK / "posts.parquet", columns=["note_idx", "note_title"])
    titles = posts.note_title.fillna("").str.strip()
    indices, texts = pd.factorize(titles.mask(titles.eq("")), sort=False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":
        model.half()
    model.to(device)
    ids = tokenizer(["passage: " + s for s in texts], max_length=512, truncation=True)["input_ids"]
    order = np.argsort([len(row) for row in ids], kind="stable")
    vectors = np.lib.format.open_memmap(CACHE / "titles.npy", mode="w+", dtype="float16",
                                        shape=(len(texts), model.config.hidden_size))
    start = monotonic()
    with torch.inference_mode():
        for offset in range(0, len(order), 512):
            idx = order[offset:offset + 512]
            batch = tokenizer.pad({"input_ids": [ids[i] for i in idx]}, padding=True, return_tensors="pt")
            batch = batch.to(device)
            hidden = model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            vectors[idx] = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
            if offset % 16384 == 0 or offset + len(idx) == len(order):
                print(device, offset + len(idx), len(order), round(monotonic() - start, 1), flush=True)
    vectors.flush()
    np.savez(CACHE / "lookup.npz", notes=posts.note_idx.to_numpy(), index=indices)
    metadata = dict(posts=len(posts), unique=len(texts), missing=int((indices < 0).sum()),
                    model=model_dir.name, query_model=query_model.name,
                    device=device, dtype=str(model.dtype), torch=torch.__version__,
                    transformers=transformers.__version__, seconds=monotonic() - start)
    (OUT / "encoder.json").write_text(json.dumps(metadata, indent=2))


NAMES = ["e5_title_cosine", "e5_query_minus_best_above", "e5_query_minus_mean_above",
         "e5_title_nearest_above", "e5_title_mean_above", "e5_title_to_best_above"]


def slate_features(query, titles, positions, valid):
    """Use only the candidate and strictly better original positions, never the tail length."""
    out = np.zeros((len(titles), len(NAMES)), dtype=np.float32)
    scores = titles @ query
    out[valid, 0] = scores[valid]
    above = valid[None, :] & (positions[None, :] < positions[:, None])
    use = valid & above.any(axis=1)
    if use.any():
        mask = above[use]
        counts = mask.sum(axis=1)
        best = np.where(mask, scores, -np.inf).argmax(axis=1)
        similarity = titles[use] @ titles.T
        out[use, 1] = scores[use] - scores[best]
        out[use, 2] = scores[use] - (scores * mask).sum(axis=1) / counts
        out[use, 3] = np.where(mask, similarity, -np.inf).max(axis=1)
        out[use, 4] = (similarity * mask).sum(axis=1) / counts
        out[use, 5] = similarity[np.arange(len(best)), best]
    return out


def features(frame, queries, vectors, lookup, passages):
    """Both feature extraction and index alignment are independent of responses."""
    from compare import _request_starts
    from features import _normalize_text

    starts = _request_starts(frame)
    qid = queries.get_indexer(frame["query"].iloc[starts].map(_normalize_text))
    tid = lookup.reindex(frame.note_id, fill_value=-1).to_numpy()
    pos = frame.position.to_numpy()
    data = np.zeros((len(frame), len(NAMES)), dtype=np.float32)
    for qi, start, end in zip(qid, starts, np.r_[starts[1:], len(frame)]):
        if qi < 0:
            continue
        ids = tid[start:end]
        titles = passages[np.maximum(ids, 0)].astype(np.float32)
        titles /= np.maximum(np.linalg.norm(titles, axis=1, keepdims=True), 1e-12)
        data[start:end] = slate_features(vectors[qi], titles, pos[start:end], ids >= 0)
    return data


def prepare():
    with np.load(WORK / "bank/queries.npz") as bank:
        queries, vectors = pd.Index(bank["texts"]), bank["vectors"]
    with np.load(CACHE / "lookup.npz") as raw:
        lookup = pd.Series(raw["index"], index=raw["notes"])
    passages = np.load(CACHE / "titles.npy", mmap_mode="r")
    for side, name in [("train", "xt"), ("val", "xv")]:
        frame = pd.read_parquet(WORK / f"{side}.parquet",
                                columns=["request_key", "query", "note_id", "position"])
        matrix = features(frame, queries, vectors, lookup, passages)
        print(name, matrix.shape, "nonzero cosine", np.count_nonzero(matrix[:, 0]), flush=True)
        np.save(CACHE / f"{name}_semantic.npy", matrix)
    (CACHE / "names.json").write_text(json.dumps(NAMES, indent=2))


def models(train, xt, xv, extra_train, extra_val, controls=None):
    """Refit both targets on identical rows, changing only the E5 feature block."""
    from catboost import CatBoostRegressor
    from compare import CATBOOST_PARAMS
    from run_engagement import COMPOSITES, composite, signals

    labels = signals(train)
    targets = {"X": labels["click"], "multi": composite(labels, COMPOSITES["strong_actions"])}
    preds = {} if controls is None else dict(controls)
    for prefix, end in [("", 0), ("cos_", 1), ("semantic_", len(NAMES))]:
        if end == 0 and controls is not None:
            continue
        x = np.column_stack((xt, extra_train[:, :end]))
        z = np.column_stack((xv, extra_val[:, :end]))
        for target, label in targets.items():
            name = prefix + target
            print(f"Fitting {name} on {x.shape}", flush=True)
            model = CatBoostRegressor(**CATBOOST_PARAMS).fit(x, label)
            preds[name] = model.predict(z)
    return preds


def evaluate(frame, pred):
    from compare import _validation_ndcg
    from study_outcomes import METRICS, outcomes

    names = ["qilin", *pred]
    scores, counts, starts = _validation_ndcg(frame, pred.values(), labels=outcomes(frame))
    means = pd.DataFrame(scores.mean(axis=0), index=names, columns=METRICS)
    means.index.name = "model"
    means["requests"] = len(starts)
    means["users"] = frame.user_id.nunique()
    for i, metric in enumerate(METRICS):
        means[metric + "_positive_requests"] = int((counts[:, i] > 0).sum())
    return means, scores, frame.user_id.iloc[starts].to_numpy()


def fit():
    from importlib.metadata import version
    from compare import CATBOOST_PARAMS, _cluster_bootstrap, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
    from run_engagement import split_calibration
    from study_data import frames
    from study_outcomes import contrast
    from run import DATA_REVISION

    train, val = frames()
    x, z = [np.load(WORK / f"{side}.npy") for side in ("xt", "xv")]
    t, v = [np.load(CACHE / f"{side}_semantic.npy") for side in ("xt", "xv")]
    early, late, cutoff = split_calibration(train)
    a = train.request_key.isin(early.request_key)
    b = train.request_key.isin(late.request_key)
    trial = models(early, x[a], x[b], t[a], t[b])
    table, _, _ = evaluate(late, trial)
    controls = ["X", "multi"]
    choices = {target: table.loc[[target, "cos_" + target, "semantic_" + target],
                                "LikeNDCG@10"].idxmax() for target in controls}
    table["selected"] = table.index.isin(choices.values())
    table.to_csv(OUT / "calibration.csv")
    print("Selected with train only", choices, flush=True)

    with np.load(WORK / "models.npz") as cached:
        baseline = {name: cached[name] for name in controls}
    pred = models(train, x, z, t, v, baseline)
    added = {key: values for key, values in pred.items() if key not in baseline}
    np.savez(CACHE / "preds.npz", **added)
    table, scores, users = evaluate(val, pred)
    table["selected"] = table.index.isin(choices.values())
    table.to_csv(OUT / "metrics.csv")
    boot = _cluster_bootstrap(scores, np.ones((len(users), scores.shape[2])), users)
    pairs = [(m, c) for m in added for c in ["qilin", *controls]]
    pairs.extend(("semantic_" + c, "cos_" + c) for c in controls)
    pd.DataFrame(contrast(list(table.index), scores, boot, pairs)).to_csv(
        OUT / "differences.csv", index=False)
    files = [Path(__file__), WORK / "train.parquet", WORK / "val.parquet", WORK / "models.npz",
             WORK / "xt.npy", WORK / "xv.npy", WORK / "bank/queries.npz", WORK / "posts.parquet",
             CACHE / "xt_semantic.npy", CACHE / "xv_semantic.npy", CACHE / "preds.npz"]
    metadata = dict(dataset=DATA_REVISION, features=NAMES, catboost=CATBOOST_PARAMS,
                    bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_REPLICATES,
                    cutoff=cutoff, early_requests=int(early.request_key.nunique()), selected=choices,
                    packages={lib: version(lib) for lib in ("numpy", "pandas", "catboost", "pyarrow")},
                    sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT / "run.json").write_text(json.dumps(metadata, indent=2))
    print(table.to_string())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["encode", "features", "fit"])
    cli.add_argument("--model", type=Path)
    args = cli.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step == "encode":
        encode(args.model)
    elif args.step == "features":
        prepare()
    else:
        fit()
