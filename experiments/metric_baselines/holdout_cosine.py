"""Inference on new slates with the five published return_cosine models."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from features import CONTENT_PREFIX_LENGTH, _normalize_text
from study_ensemble import score
from study_history import prior_state
from study_semantic import features


ROOT = Path(__file__).resolve().parents[2]
POST_COLUMNS = json.loads((ROOT / "results/post_features.json").read_text())
BASE_COLUMNS = json.loads((ROOT / "results/features.json").read_text())


def _static(note_ids, posts, notes_paths):
    """study_funnel.static_features with frozen train topics, no train rows or files written."""
    fields = [*POST_COLUMNS[:6], "taxonomy1_id"]
    keys = note_ids.unique()
    parts = []
    for path in notes_paths:
        part = pq.read_table(path, columns=["note_idx", *fields]).to_pandas()
        parts.append(part.loc[part.note_idx.isin(keys)])
    info = pd.concat(parts).drop_duplicates("note_idx").set_index("note_idx").reindex(note_ids)
    if info.isna().all(axis=1).any():
        raise ValueError("Missing metadata for at least one target post")
    data = info[fields[:6]].copy()
    data["aspect"] = data.video_height / data.video_width.clip(lower=1)
    text = posts.reindex(note_ids)
    title = text.note_title.fillna("")
    body = text.note_content.fillna("").str[:CONTENT_PREFIX_LENGTH]
    for name, expr in [("questions", r"[？?]"), ("emphatic", r"[！!]"), ("numbers", r"[0-9]+"),
                       ("tags", "#"), ("emoji", r"[\U0001f300-\U0001faff]")]:
        data["title_" + name] = title.str.count(expr)
        data["body_" + name] = body.str.count(expr)
    topics = [name.removeprefix("topic_") for name in POST_COLUMNS if name.startswith("topic_")]
    topic = pd.Categorical(info.taxonomy1_id, categories=topics)
    indicators = pd.get_dummies(topic, prefix="topic")
    result = pd.concat([data.reset_index(drop=True), indicators], axis=1)
    if list(result) != POST_COLUMNS:
        raise ValueError("Unexpected post feature order")
    return result.to_numpy(dtype=np.float32)


def _encode(titles, model_dir):
    """Match the passage prefix, pooling, precision and title normalization of study_semantic."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":
        model.half()
    model.to(device)
    ids = tokenizer(["passage: " + s for s in titles], max_length=512, truncation=True)["input_ids"]
    order = np.argsort([len(row) for row in ids], kind="stable")
    vectors = np.empty((len(titles), model.config.hidden_size), dtype=np.float16)
    with torch.inference_mode():
        for offset in range(0, len(order), 512):
            idx = order[offset:offset + 512]
            batch = tokenizer.pad({"input_ids": [ids[i] for i in idx]}, padding=True, return_tensors="pt")
            batch = batch.to(device)
            hidden = model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            vectors[idx] = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
            if offset % 8192 == 0 or offset + len(idx) == len(order):
                print("E5 titles", device, offset + len(idx), "/", len(order), flush=True)
    return vectors


def _passages(posts, model_dir, cache, width):
    titles = posts.note_title.fillna("").str.strip()
    codes, unique = pd.factorize(titles.mask(titles.eq("")), sort=False)
    lookup = pd.Series(codes, index=posts.index)
    if not len(unique):
        return lookup, np.zeros((1, width), dtype=np.float16)
    # Rebuild if titles, their row order, or the local encoder snapshot changed.
    snapshot = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted(model_dir.iterdir()) if p.is_file()]
    signature = json.dumps(["passage: ", str(model_dir.resolve()), snapshot, unique.tolist()],
                           ensure_ascii=False).encode()
    path = cache / ("titles_" + hashlib.sha256(signature).hexdigest() + ".npy")
    if not path.exists():
        values = _encode(unique, model_dir)
        if not np.isfinite(values).all() or values.shape != (len(unique), width):
            raise ValueError("Invalid E5 passage embeddings")
        temp = path.with_suffix(".tmp.npy")
        np.save(temp, values)
        temp.replace(path)
    passages = np.load(path, mmap_mode="r")
    if passages.shape != (len(unique), width) or passages.dtype != np.float16:
        raise ValueError("Invalid passage cache")
    return lookup, passages


def predict_return(train, target, original, posts_path, notes_paths, texts, vectors, model_dir, cache):
    """Return one score per original row. Only train supplies historical reactions."""
    if original.shape != (len(target), len(BASE_COLUMNS)) or not np.array_equal(
            original[:, -1], target.position.to_numpy()):
        raise ValueError("Expected X features in original row order, ending in Qilin position")
    queries = pd.Index(texts)
    if len(queries) != len(vectors) or not queries.is_unique or not (
            target["query"].drop_duplicates().map(_normalize_text).isin(queries).all()):
        raise ValueError("E5 query bank does not cover the target queries")
    posts = pd.read_parquet(posts_path, columns=["note_idx", "note_title", "note_content"])
    posts = posts.set_index("note_idx", verify_integrity=True)
    ids = target.note_id.unique()
    if not pd.Index(ids).isin(posts.index).all():
        raise ValueError("Missing target posts")
    posts = posts.loc[ids]
    static = _static(target.note_id, posts, notes_paths)
    _, state = prior_state(train, target)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    lookup, passages = _passages(posts, Path(model_dir), cache, vectors.shape[1])
    cosine = features(target, queries, vectors, lookup, passages)[:, 0]
    return score(original, static, state > 0, state == 3, cosine, model_dir=ROOT / "models")
