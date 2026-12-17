"""Synthetic request-level checks for intent profiles and temporal isolation."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from holdout_data import SAFE
from intent_context import Context, cluster
from run_intents import rewrite_scores


QUERY, LEFT, RIGHT = TABLE = np.eye(3, dtype=np.float32)
EMBEDDINGS = pd.DataFrame([QUERY, QUERY], index=["target", "related"])


def request(key, user, time, notes, session=None, query="related"):
    # The final impression is negative. Note IDs modulo three select title vectors.
    return pd.DataFrame(dict(request_key=key, user_id=user, session_id=session or key,
                             request_start=time, request_end=time, query=query,
                             note_id=notes, position=np.arange(1, len(notes) + 1),
                             like=[1] * (len(notes) - 1) + [0], collect=0, click=0, page_time=0))


def evaluate(*history, user="me", candidates=(7, 8)):
    train = pd.concat(history, ignore_index=True)
    context = Context(train, EMBEDDINGS, TABLE, train.note_id.to_numpy() % 3)
    target = pd.concat([request("first", user, 10, candidates, "test", "target"),
                        request("later", user, 20, candidates, "test", "target")],
                       ignore_index=True)[SAFE]
    return context.transform(target, TABLE, target.note_id.to_numpy() % 3)


class IntentContextTest(unittest.TestCase):
    def test_rewrite_needs_a_different_successful_post(self):
        first = request("a", "peer", 1, [1, 2], "search")
        later = request("b", "peer", 5, [7, 0], "search", "revised")
        train = pd.concat([first, later], ignore_index=True)
        target = request("test", "me", 10, [7, 8], query="target")[SAFE]
        emb = EMBEDDINGS.copy()
        emb.loc["revised"] = [0.98, 0.2, 0.]
        original = np.zeros(2)
        with patch("run_intents.titles", return_value=(TABLE, np.array([1, 2]))):
            scores, mask, _ = rewrite_scores(train, target, emb, None, original)
            self.assertFalse(mask[0])
            np.testing.assert_array_equal(scores["rewrite"], original)
            train.loc[train.note_id == 7, "note_id"] = 4
            scores, mask, _ = rewrite_scores(train, target, emb, None, original)
            self.assertTrue(mask[0])
            self.assertGreater(scores["rewrite"][0], scores["rewrite"][1])

    def test_only_completed_sessions_before_target_session(self):
        data = evaluate(request("a", "me", 1, [1, 0]),
                        request("b", "me", 12, [2, 0]),
                        request("c", "peer", 3, [2, 0]),
                        request("d", "same", 4, [1, 0], query=" TARGET!"),
                        request("e", "busy", 5, [1, 0], "ongoing"),
                        request("f", "busy", 10, [1, 0], "ongoing"),
                        request("g", "future", 21, [1, 0]))
        np.testing.assert_array_equal(data["counts"], [[1, 1, 1]] * 2)
        np.testing.assert_allclose(data["own"], [LEFT] * 2)
        np.testing.assert_allclose(data["positive"], [RIGHT] * 2)

    def test_candidates_excluded_from_history_and_peer_exposure(self):
        data = evaluate(request("a", "me", 1, [7, 0]),
                        request("b", "peer", 2, [8, 0]),
                        request("c", "other", 3, [1, 7]), candidates=(7, 8, 9))
        np.testing.assert_array_equal(data["counts"], 0)
        for key in ("own", "positive", "shown"):
            np.testing.assert_array_equal(data[key], 0)
        np.testing.assert_allclose(data["scores"], [[0] * 4, [0] * 4, [1] * 4] * 2)

    def test_weighted_clusters_are_repeatable(self):
        items = np.array([LEFT, LEFT, RIGHT])
        for _ in range(2):
            centers, mass = cluster(items, np.array([0.5, 0.5, 2.0]), 3)
            np.testing.assert_allclose(centers, [RIGHT, LEFT])
            np.testing.assert_allclose(mass, [2 / 3, 1 / 3])

    def test_personalization_and_cold_start(self):
        history = [request("a", "me", 1, [2, 0], query="target"),
                   request("b", "peer", 2, [1, 4, 0]),
                   request("c", "other", 3, [2, 0])]
        warm = evaluate(*history)
        cold = evaluate(*history, user="new")
        np.testing.assert_array_equal(warm["counts"], [[1, 2, 2]] * 2)
        np.testing.assert_allclose(warm["scores"][:, :3], cold["scores"][:, :3])
        np.testing.assert_allclose(cold["scores"][:, 2], cold["scores"][:, 3])
        self.assertAlmostEqual(warm["scores"][0, 2], warm["scores"][1, 2])
        self.assertGreater(warm["scores"][1, 3], warm["scores"][0, 3])
