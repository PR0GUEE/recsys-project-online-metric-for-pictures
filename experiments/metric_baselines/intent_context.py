"""Build request-level semantic profiles. Only completed train sessions can donate."""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from compare import _request_starts
from features import _normalize_text
from holdout_data import SAFE, WORK
from study_neighbours import K, COSINE

CACHE = WORK / "intents"
MAX_INTENTS = 3
TEMPERATURE = 0.03


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def softmax(x):
    weights = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def strong(frame):
    return (frame.like.eq(1) | frame.collect.eq(1)
            | (frame.click.eq(1) & frame.page_time.ge(10))).to_numpy()


def spans(frame):
    start = _request_starts(frame)
    return start, [slice(a, b) for a, b in zip(start, np.r_[start[1:], len(frame)])]


def titles(folder, notes):
    with np.load(folder / "lookup.npz") as bank:
        lookup = pd.Series(bank["index"], index=bank["notes"])
    ids = lookup.reindex(notes, fill_value=-1).to_numpy()
    return np.load(folder / "titles.npy", mmap_mode="r"), ids


def vectors(table, ids):
    z = table[np.maximum(ids, 0)].astype(np.float32)
    z[ids < 0] = 0
    return unit(z)


def cluster(items, weights, k):
    """Weighted spherical k-means with deterministic farthest-first seeds."""
    seeds = [int(np.argmax(items @ (weights @ items)))]
    for _ in range(1, k):
        similarity = (items @ items[seeds].T).max(axis=1)
        if similarity.min() >= 1 - 1e-6:
            break
        seeds.append(int(similarity.argmin()))
    centers = items[seeds]
    previous = None
    for _ in range(10):
        labels = (items @ centers.T).argmax(axis=1)
        if np.array_equal(labels, previous):
            break
        previous = labels
        membership = (np.arange(len(centers))[:, None] == labels) * weights
        membership = membership[membership.sum(axis=1) > 0]
        mass = membership.sum(axis=1)
        centers = unit(membership @ items)
    return centers, mass / mass.sum()


def mixture_scores(query, candidates, centers, mass, personal):
    """A candidate can match one mode well without matching the others."""
    branches = unit(query + centers)
    prior = np.log(mass)
    personalized = prior + centers @ personal / TEMPERATURE
    logits = (candidates @ branches.T) / TEMPERATURE
    weights = softmax(np.stack((prior, personalized)))
    # Subtract row maxima for a stable log of a weighted exponential sum.
    peak = logits.max(axis=1, keepdims=True)
    return TEMPERATURE * (peak + np.log(np.exp(logits - peak) @ weights.T))


class Context:
    def __init__(self, train, embeddings, table, ids):
        self.embeddings, self.table, self.ids = embeddings, table, ids
        starts, self.spans = spans(train)
        self.notes = train.note_id.to_numpy()
        self.positions = train.position.to_numpy()
        self.good = strong(train)
        self.users = train.user_id.to_numpy()[starts]
        self.keys = train["query"].iloc[starts].map(_normalize_text).to_numpy()
        self.queries = embeddings.loc[self.keys].to_numpy()
        sessions = train.groupby(["user_id", "session_id"], dropna=False)
        self.until = sessions.request_end.transform("max").to_numpy()[starts]
        self.own = defaultdict(list)
        for i, user in enumerate(self.users):
            self.own[user].append(i)

    def past(self, user, before, excluded):
        # A previous post contributes at most once to the user's profile.
        posts = {}
        for j in self.own.get(user, ()):
            if self.until[j] >= before:
                continue
            sl = self.spans[j]
            for i in np.flatnonzero(self.good[sl]) + sl.start:
                if self.ids[i] >= 0 and self.notes[i] not in excluded:
                    posts[self.notes[i]] = self.ids[i]
        return list(posts.values())

    def neighbours(self, user, key, before, similarity):
        idx = np.flatnonzero((similarity >= COSINE) & (self.until < before)
                             & (self.users != user) & (self.keys != key))
        seen = set()
        for j in idx[np.argsort(-similarity[idx], kind="stable")]:
            if self.users[j] in seen:
                continue
            seen.add(self.users[j])
            yield j
            if len(seen) == K:
                break

    def profiles(self, neighbours, excluded):
        # One total vote per author, split over their strong interactions.
        positives, shown = [], []
        for j in neighbours:
            sl = self.spans[j]
            ix = np.array([i for i in range(sl.start, sl.stop)
                           if self.ids[i] >= 0 and self.notes[i] not in excluded], dtype=int)
            y = self.good[ix]
            if not y.any() or y.all():
                continue
            items = vectors(self.table, self.ids[ix])
            positives.append(items[y])
            # Fixed position discount, no rates fitted on future sessions.
            shown.append(np.average(items, axis=0, weights=1 / np.log2(1 + self.positions[ix])))
        return positives, shown

    def transform(self, target, table, ids):
        starts, blocks = spans(target)
        req = target.iloc[starts]
        keys = req["query"].map(_normalize_text).to_numpy()
        q = self.embeddings.loc[keys].to_numpy()
        users, notes = req.user_id.to_numpy(), target.note_id.to_numpy()
        sessions = target.groupby(["user_id", "session_id"], dropna=False)
        cutoff = sessions.request_start.transform("min").to_numpy()[starts]
        own, mean, exposure = (np.zeros_like(q) for _ in range(3))
        counts = np.zeros((len(req), 3), dtype=np.int32)
        scores = np.zeros((len(target), 4), dtype=np.float32)
        for offset in range(0, len(req), 256):
            similarities = q[offset:offset+256] @ self.queries.T
            for i, similarity in enumerate(similarities, offset):
                sl = blocks[i]
                excluded = set(notes[sl])
                past = self.past(users[i], cutoff[i], excluded)
                if past:
                    memory = vectors(self.table, np.asarray(past))
                    own[i] = unit(softmax(memory @ q[i] / TEMPERATURE) @ memory)
                neighbours = self.neighbours(users[i], keys[i], cutoff[i], similarity)
                positives, shown = self.profiles(neighbours, excluded)
                counts[i, :2] = len(past), len(positives)
                candidates = vectors(table, ids[sl])
                scores[sl] = (candidates @ unit(q[i]))[:, None]
                if not positives:
                    continue
                mean[i] = np.mean([x.mean(axis=0) for x in positives], axis=0)
                exposure[i] = np.mean(shown, axis=0)
                scores[sl, 1:] = (candidates @ unit(q[i] + mean[i]))[:, None]
                counts[i, 2] = 1
                if len(positives) < 2:
                    continue
                weights = np.concatenate([np.full(len(x), 1 / len(x), np.float32) for x in positives])
                centers, mass = cluster(np.vstack(positives), weights, min(MAX_INTENTS, len(positives)))
                counts[i, 2] = len(mass)
                if len(mass) > 1:
                    scores[sl, 2:] = mixture_scores(q[i], candidates, centers, mass, own[i])
        return dict(q=q, own=own, positive=mean, shown=exposure, counts=counts, starts=starts,
                    scores=scores, ids=ids, position=target.position.to_numpy(),
                    request=target.request_key.to_numpy(), note=notes)


def prepare(side):
    train = pd.read_parquet(WORK / "train.parquet")
    folder = WORK / "holdout" if side == "test" else WORK
    with np.load(WORK / "bank/queries.npz") as bank:
        embeddings = pd.DataFrame(bank["vectors"], index=bank["texts"])
    table, ids = titles(WORK / "semantic", train.note_id)
    context = Context(train, embeddings, table, ids)
    target = train[SAFE] if side == "train" else pd.read_parquet(folder / (side + ".parquet"), columns=SAFE)
    dest_table, dest_ids = (table, ids) if side == "train" else titles(folder / "semantic", target.note_id)
    data = context.transform(target, dest_table, dest_ids)
    if side == "train":
        data.update(like=train.like.to_numpy(bool), strong=strong(train))
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / (side + ".npz"), **data)
    counts = data["counts"]
    print(side, len(counts), "requests, own / peers / clusters", (counts > [0, 0, 1]).sum(0),
          "personalized", ((counts[:, 0] > 0) & (counts[:, 2] > 1)).sum(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("side", choices=["train", "val", "test"])
    prepare(cli.parse_args().side)
