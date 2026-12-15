"""Generate validation query expansions from historical Qilin requests and local E5."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from features import _normalize_text
from slates import load_slates_at_depths


def load_requests(train_path, test_identifiers):
    slates = load_slates_at_depths(train_path, test_identifiers, [10, 30], include_engagement=True)
    train, val = slates[30]
    val = val.loc[val.request_key.isin(slates[10][1].request_key),
                  ["request_key", "query", "user_id", "note_id"]].copy()
    train = train[["query", "user_id", "note_id", "like", "collect", "click", "page_time"]].copy()
    for frame in (train, val):
        frame["key"] = frame["query"].map(_normalize_text)
    return train.loc[train.key.ne("")], val


def encode_queries(texts, model_dir, output):
    cache = output / "queries.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if data["model"].item() == str(model_dir.resolve()) and np.array_equal(data["texts"], texts):
                return data["vectors"]

    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    ids = tokenizer(["query: " + q for q in texts], max_length=512, truncation=True)["input_ids"]
    order = np.argsort([len(row) for row in ids], kind="stable")
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    started = monotonic()
    with torch.inference_mode():
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            batch = tokenizer.pad({"input_ids": [ids[i] for i in idx]}, padding=True, return_tensors="pt")
            batch = batch.to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            vectors[idx] = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
            if start % 4096 == 0 or start + len(idx) == len(order):
                print(f"E5 {device} {start + len(idx)}/{len(order)} in {monotonic() - started:.1f}s", flush=True)
    np.savez(cache, texts=texts, vectors=vectors, model=str(model_dir.resolve()))
    return vectors


def inputs():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--test-identifiers", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train, val = load_requests(args.train, args.test_identifiers)
    texts = sorted(set(train.key) | set(val.key))
    print(f"{len(texts)} normalized queries, {val.request_key.nunique()} validation requests", flush=True)
    vectors = encode_queries(texts, args.model, args.output)
    return train, val, texts, vectors, args.output


def shared_support(train, val):
    """Count each peer at most once per text, even across several shared posts."""
    strong = (train.like == 1) | (train.collect == 1) | ((train.click == 1) & (train.page_time >= 10))
    links = train[["note_id", "user_id", "key"]].rename(columns={"user_id": "peer", "key": "source"})
    links["strong"] = strong
    pairs = val[["request_key", "note_id", "user_id", "key"]].merge(links.drop_duplicates(), on="note_id")
    pairs = pairs.loc[(pairs.peer != pairs.user_id) & (pairs.source != pairs.key)]
    peers = pairs.groupby(["request_key", "source", "peer"]).strong.max()
    return peers.groupby(level=[0, 1]).agg(shown="size", feedback="sum").reset_index()


def shuffle_sources(bank, seed=42):
    """Random cycles in adjacent length blocks preserve the covered source distribution."""
    sources = bank.feedback_source.copy()
    lengths = bank.loc[bank.covered, "key"].str.len().sort_values(kind="stable")
    rng = np.random.default_rng(seed)
    for indices in np.array_split(lengths.index.to_numpy(), max(1, len(lengths) // 32)):
        order = rng.permutation(indices)
        sources.loc[order] = bank.feedback_source.loc[np.roll(order, 1)].to_numpy()
    return sources


def build_bank(train, val, texts, vectors):
    bank = val.drop_duplicates("request_key").set_index("request_key")[["query", "key", "user_id"]]
    bank = bank.rename(columns={"query": "original"})
    history = train.groupby("key").user_id.agg(["min", "max"])
    bank["seen"] = bank.key.isin(history.index)
    index = pd.Index(texts)
    train_vectors = vectors[index.get_indexer(history.index)]
    requests = vectors[index.get_indexer(bank.key)]
    sources = history.index.to_numpy()
    only_author = history["min"].where(history["min"] == history["max"]).to_numpy()
    semantics, scores = [], []
    for start in range(0, len(bank), 256):
        block = bank.iloc[start:start + 256]
        sim = requests[start:start + len(block)] @ train_vectors.T
        sim[block.user_id.to_numpy()[:, None] == only_author] = -np.inf
        same = history.index.get_indexer(block.key)
        rows = np.flatnonzero(same >= 0)
        sim[rows, same[rows]] = -np.inf
        best = sim.argmax(axis=1)
        score = sim[np.arange(len(block)), best]
        semantics.extend(np.where(np.isfinite(score), sources[best], ""))
        scores.extend(np.where(np.isfinite(score), score, np.nan))
    bank["semantic_source"] = semantics
    bank["similarity"] = scores

    pairs = shared_support(train, val)
    q = bank.index.get_indexer(pairs.request_key)
    p = index.get_indexer(pairs.source)
    pairs["cosine"] = np.einsum("ij,ij->i", requests[q], vectors[p])
    for name in ("shown", "feedback"):
        ranked = pairs.loc[pairs[name] > 0].sort_values(
            [name, "cosine", "source"], ascending=[False, False, True]
        )
        best = ranked.drop_duplicates("request_key").set_index("request_key").reindex(bank.index)
        bank[name + "_source"] = best.source.fillna(bank.semantic_source)
        if name == "feedback":
            bank["feedback_support"] = best.feedback.fillna(0).astype(int)
            bank["covered"] = bank.feedback_support.gt(0)
            bank["feedback_similarity"] = best.cosine.fillna(bank.similarity)
    bank["shuffled_source"] = shuffle_sources(bank)
    variants = ["semantic", "shown", "feedback", "shuffled"]
    for name in variants:
        alt = bank[name + "_source"]
        bank[name] = (bank.original + " " + alt).where(alt.ne(""), bank.original)
    return bank[["original", *variants, "covered", "seen", "similarity", "feedback_similarity",
                 "feedback_support", "semantic_source", "feedback_source", "shown_source"]].reset_index()


def write_bank(train, val, texts, vectors, output):
    bank = build_bank(train, val, texts, vectors)
    bank.to_csv(output / "bank.csv", index=False)
    print(f"{len(bank)} requests, {bank.covered.sum()} covered, {bank.seen.sum()} seen")


if __name__ == "__main__":
    write_bank(*inputs())
