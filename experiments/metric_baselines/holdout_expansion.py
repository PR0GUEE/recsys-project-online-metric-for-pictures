"""One query, two ways to combine it with train-only evidence. No refit on evaluation data."""
import numpy as np
import pandas as pd

from expansion_bank import build_bank, shared_support
from features import _normalize_text, build_features, TEXT_FEATURE_NAMES

HINT_WEIGHT = 0.25


def sources(train, target, texts, vectors):
    train = train.assign(key=train["query"].map(_normalize_text))
    train = train[train.key.ne("")]
    target = target[["query", "request_key", "note_id", "user_id"]].copy()
    target["key"] = target["query"].map(_normalize_text)
    bank = build_bank(train, target, texts, vectors).set_index("request_key")
    support = shared_support(train, target)
    queries = target.drop_duplicates("request_key").set_index("request_key").key
    index = pd.Index(texts)
    q = index.get_indexer(queries.reindex(support.request_key))
    p = index.get_indexer(support.source)
    if (q < 0).any() or (p < 0).any():
        raise ValueError("Incomplete E5 query bank")
    support["cosine"] = np.einsum("ij,ij->i", vectors[q], vectors[p])
    return bank, support


def neighbours(bank, support, field):
    """Same eligible requests as D. One vote per (historical user, phrase)."""
    covered = bank.index[bank.covered]
    eligible = support[support.request_key.isin(covered) & (support[field] > 0)]
    rows = (eligible.sort_values([field, "cosine", "source"], ascending=[False, False, True])
            .groupby("request_key", sort=False).head(3).copy())
    raw = rows[field] * rows.cosine.clip(lower=0)
    total = raw.groupby(rows.request_key).transform("sum")
    weights = raw / total.where(total > 0)
    # Zero total cosine: retain the single best phrase as in the one-source control.
    rows["order"] = rows.groupby("request_key").cumcount()
    rows["weight"] = weights.fillna(rows["order"].eq(0).astype(float))
    if rows.request_key.nunique() != len(covered):
        raise ValueError("Unequal coverage")
    return rows


def alternate_matrix(target, original, posts, variants):
    """Compute only requested (row, alternative phrase) scores once."""
    pairs = pd.concat(variants, ignore_index=True).drop_duplicates(["row", "query"])
    rows = pairs.row.to_numpy()
    pairs["note_id"] = target.note_id.to_numpy()[rows]
    _, extra, _ = build_features(pairs.iloc[:0], pairs, [posts])
    matrix = original[rows].copy()
    n = len(TEXT_FEATURE_NAMES)
    matrix[:, :n] = extra[:, :n]
    return pairs.set_index(["row", "query"]).index, matrix


def expanded_predictions(train, target, original, posts, texts, vectors, models):
    bank, support = sources(train, target, texts, vectors)
    lookup = target[["request_key"]].assign(row=np.arange(len(target)))
    query_bank = bank.reindex(target.request_key).reset_index(drop=True)
    mask = query_bank.covered.to_numpy()
    variants, votes = {}, {}
    for key, name in (("C", "semantic"), ("Smatched", "shown"), ("D", "feedback")):
        for kind, col in (("concat", name), ("mix", name + "_source")):
            query = query_bank[col].copy()
            if key == "Smatched":
                query[~mask] = query_bank["semantic" if kind == "concat" else "semantic_source"][~mask]
            if kind == "mix":
                query = query.where(query.ne(""), query_bank.original)
            variants[kind, key] = lookup.assign(query=query.to_numpy())
    for key, field in (("Smatched", "shown"), ("D", "feedback")):
        top = neighbours(bank, support, field)
        best = top.loc[top["order"] == 0].set_index("request_key").source
        if not best.eq(bank.loc[best.index, field + "_source"]).all():
            raise ValueError("The top phrase must agree with the single-source baseline")
        bank["n_" + field] = top.groupby("request_key").size().reindex(bank.index, fill_value=0)
        votes[key] = lookup.merge(top[["request_key", "source", "weight"]], on="request_key")
        votes[key] = votes[key].rename(columns={"source": "query"})
    index, matrix = alternate_matrix(target, original, posts, [*variants.values(), *votes.values()])

    def ids(frame):
        idx = index.get_indexer(pd.MultiIndex.from_frame(frame[["row", "query"]]))
        if (idx < 0).any():
            raise ValueError("A query/candidate score is missing")
        return idx

    audit = dict(covered=int(bank.covered.sum()), multi=int((bank.n_feedback > 1).sum()),
                 different_C=int(bank.semantic_source.ne(bank.feedback_source).sum()),
                 different_Smatched=int((bank.covered & bank.shown_source.ne(bank.feedback_source)).sum()))
    exact = original[:, [4, 9]].any(axis=1)
    audit["original_exact_rows"] = int(exact.sum())
    output = {}
    for model_name, model in models.items():
        scores = model.predict(matrix)
        for key in ("C", "Smatched", "D"):
            rows = ids(variants["concat", key])
            output[f"{model_name}_{key}"] = scores[rows]
            audit[f"retained_{key}_exact_rows"] = int((exact & matrix[rows][:, [4, 9]].any(axis=1)).sum())
        if model_name == "X":
            main = model.predict(original)
            hint = {key: scores[ids(variants["mix", key])] for key in ("C", "Smatched", "D")}
            for key, score in hint.items():
                output["mix_" + key] = (1 - HINT_WEIGHT) * main + HINT_WEIGHT * score
            for key, choice in votes.items():
                alt = hint["C"].copy()
                estimates = np.bincount(choice.row, weights=choice.weight.to_numpy() * scores[ids(choice)],
                                        minlength=len(target))
                alt[mask] = estimates[mask]
                output["vote_" + key] = (1 - HINT_WEIGHT) * main + HINT_WEIGHT * alt
    return output, bank, audit
