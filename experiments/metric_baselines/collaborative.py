"""Collaborative query expansion on fixed Qilin slates.

Only train contributes interactions. The target supplies a query, author and
candidate IDs. As in study_neighbours, E5 >= 0.90 filters unrelated phrases.
The resulting phrases can be inspected before any ranking labels are loaded.
"""
from collections import Counter, defaultdict
from math import sqrt

import numpy as np
import pandas as pd

from features import _normalize_text
from holdout_expansion import HINT_WEIGHT, alternate_matrix
from study_neighbours import COSINE, K


def cosine(left, right):
    common = len(left & right)
    return common / sqrt(len(left) * len(right)) if common else 0.0


def semantic_pool(requests, history, vectors):
    """Eligible independent train authors per phrase, before any CF scoring."""
    phrases = sorted(history)
    src = vectors.loc[phrases].to_numpy()
    dst = vectors.loc[requests["query"].map(_normalize_text)].to_numpy()
    for start in range(0, len(dst), 256):
        sims = dst[start:start + 256] @ src.T
        for row, values in zip(requests.iloc[start:start + 256].itertuples(), sims):
            q = _normalize_text(row.query)
            yield {phrases[j]: float(values[j]) for j in np.flatnonzero(values >= COSINE)
                   if phrases[j] != q and history[phrases[j]] - {row.user_id}}


def winner(votes, pool):
    return min(votes, key=lambda s: (-votes[s], -pool[s], s), default="")


def user_hint(profile, profiles, phrases, pool):
    """Each of the k nearest eligible users may support a phrase only once."""
    if not profile:
        return ""
    neighbours = []
    for peer, sources in phrases.items():
        weight = cosine(profile, profiles.get(peer, set()))
        if weight:
            neighbours.append((weight, peer, sources))
    votes = Counter()
    for weight, _, sources in sorted(neighbours, key=lambda x: (-x[0], x[1]))[:K]:
        for source in sources:
            votes[source] += weight
    return winner(votes, pool)


class History:
    """Binary incidence. Repeated clicks by one person count only once."""
    def __init__(self, events, topics):
        self.items = defaultdict(set)
        self.topics = defaultdict(set)
        self.audience = defaultdict(set)
        self.authors = defaultdict(set)
        self.queries = defaultdict(dict)
        for u, i, q in events[["user_id", "note_id", "phrase"]].itertuples(index=False, name=None):
            self.items[u].add(i)
            self.audience[i].add(u)
            if i in topics:
                self.topics[u].add(topics[i])
            if q:
                self.authors[q].add(u)
                self.queries[i].setdefault(q, set()).add(u)

    def item_hint(self, user, slate, pool):
        """Transfer phrases from other posts with a shared audience.

        Anchors are unlabelled candidate IDs. A source must come from outside
        this slate. Exclude the current author on both ends of every edge.
        """
        votes = Counter()
        for i in sorted(slate):
            audience = self.audience.get(i, set()) - {user}
            related = set()
            for peer in audience:
                related.update(self.items[peer] - slate)
            neighbours = []
            for j in related:
                sources = [q for q, authors in self.queries.get(j, {}).items()
                           if q in pool and authors - {user}]
                if not sources:
                    continue
                weight = cosine(audience, self.audience[j] - {user})
                neighbours.append((weight, j, sources))
            for weight, _, sources in sorted(neighbours, key=lambda x: (-x[0], x[1]))[:K]:
                for source in sources:
                    votes[source] += weight
        return winner(votes, pool)

    def hints(self, user, slate, topics, pool):
        phrases = defaultdict(set)
        for source in pool:
            for peer in self.authors.get(source, set()) - {user}:
                phrases[peer].add(source)
        context = {topics[i] for i in slate if i in topics}
        return {
            "user_post": user_hint(self.items.get(user), self.items, phrases, pool),
            "user_topic": user_hint(self.topics.get(user), self.topics, phrases, pool),
            "slate_topic": user_hint(context, self.topics, phrases, pool),
            "item_post": self.item_hint(user, slate, pool) if phrases else "",
        }


def select_hints(train, target, topics, vectors):
    """Use only the completed training period, frozen for both future periods."""
    end = train.groupby(["user_id", "session_id"], dropna=False).request_end.transform("max")
    history = train.loc[end < target.request_start.min()].copy()
    history["phrase"] = history["query"].map(_normalize_text)
    shown = History(history, topics)
    clicked = History(history.loc[history.click.eq(1)], topics)
    requests = target.drop_duplicates("request_key")
    slates = target.groupby("request_key", sort=False).note_id.agg(set)
    pools = semantic_pool(requests, shown.authors, vectors)
    records = []
    for request, pool in zip(requests.itertuples(), pools):
        key = request.request_key
        row = {"request_key": key, "pool_size": len(pool)}
        for label, graph in (("shown", shown), ("click", clicked)):
            for method, phrase in graph.hints(request.user_id, slates[key], topics, pool).items():
                row[method + "_" + label] = phrase
        records.append(row)
    return pd.DataFrame(records).set_index("request_key")


def rerank(model, target, original, posts, hints):
    """Preserve the original text match. An empty hint is exactly the base X."""
    main = model.predict(original)
    variants = {}
    for method in hints:
        query = hints[method].reindex(target.request_key).to_numpy()
        rows = np.flatnonzero(query != "")
        if len(rows):
            variants[method] = pd.DataFrame({"row": rows, "query": query[rows]})
    scores = {name: main.copy() for name in hints}
    if variants:
        index, matrix = alternate_matrix(target, original, posts, list(variants.values()))
        alt = pd.Series(model.predict(matrix), index=index)
        for method, pairs in variants.items():
            rows = pairs.row.to_numpy()
            second = alt.loc[pd.MultiIndex.from_frame(pairs)].to_numpy()
            scores[method][rows] = (1 - HINT_WEIGHT) * main[rows] + HINT_WEIGHT * second
    return {"X": main, **scores}
