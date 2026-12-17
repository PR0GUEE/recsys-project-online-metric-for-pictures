import unittest

import numpy as np
import pandas as pd

from collaborative import History, cosine, rerank, select_hints, user_hint
from run_collaborative import extend_bank


class CollaborativeTests(unittest.TestCase):
    def setUp(self):
        # The last two events belong to the same session, unfinished at t=10.
        self.train = pd.DataFrame([
            (1, 1, 3, 10, "mine", 1),
            (2, 2, 4, 10, "base", 1),
            (2, 2, 4, 20, "near", 1),
            (2, 2, 4, 20, "near", 1),
            (3, 3, 5, 10, "shown", 0),
            (4, 4, 8, 10, "later", 1),
            (4, 4, 10, 30, "later", 1),
        ], columns=["user_id", "session_id", "request_end", "note_id", "query", "click"])
        self.target = pd.DataFrame({"request_key": [8], "query": ["Base!"], "note_id": [10],
                                    "request_start": [10], "user_id": [1]})
        self.topics = {10: "A", 20: "B", 30: "C"}
        self.vec = pd.DataFrame([[1., 0.]] * 5, index=["mine", "base", "near", "shown", "later"])

    def test_duplicates_time_boundary_author_and_exact_query(self):
        hints = select_hints(self.train, self.target, self.topics, self.vec)
        self.assertEqual(hints.loc[8, "pool_size"], 2)
        for key in ["user_post_click", "user_topic_click", "slate_topic_click", "item_post_click"]:
            self.assertEqual(hints.loc[8, key], "near")
        changed = self.target.assign(click=1, like=1, page_time=1000)
        other = select_hints(self.train.drop_duplicates(), changed, self.topics, self.vec)
        pd.testing.assert_frame_equal(hints, other)

    def test_cold_author_and_no_eligible_source(self):
        cold = self.target.assign(user_id=99)
        hints = select_hints(self.train, cold, self.topics, self.vec)
        self.assertEqual(hints.loc[8, "user_post_click"], "")
        self.assertEqual(hints.loc[8, "user_topic_click"], "")
        self.assertTrue(hints.loc[8, "slate_topic_click"])
        self.vec.loc["base"] = [0., 1.]
        empty = select_hints(self.train, cold, self.topics, self.vec)
        self.assertEqual(empty.loc[8, "pool_size"], 0)
        self.assertTrue(empty.drop(columns="pool_size").eq("").all().all())

    def test_item_source_outside_slate_requires_other_user(self):
        history = History(self.train.assign(phrase=self.train["query"]), self.topics)
        self.assertEqual(history.item_hint(1, {10, 20}, {"near": 1.}), "")
        self.assertEqual(history.item_hint(2, {10}, {"near": 1.}), "")
        self.assertEqual(history.item_hint(1, {10}, {"near": 1.}), "near")

    def test_weighted_vote(self):
        self.assertAlmostEqual(cosine({1}, {1, 2, 3, 4}), .5)
        self.assertEqual(user_hint({1}, {2: {1, 2}, 3: {1, 3}, 4: {1}},
                                   {2: {"a"}, 3: {"a"}, 4: {"b"}}, {"a": .91, "b": .99}), "a")

    def test_fallback_keeps_old_hints(self):
        hints = pd.DataFrame({"item_post_click": ["alt", "alt", ""]}, index=[2, 4, 1])
        bank = pd.DataFrame({"semantic_source": ["c1", "c2", "c4"],
                             "feedback_source": ["c1", "d2", "c4"],
                             "covered": [False, True, False]}, index=[1, 2, 4])
        extended, _ = extend_bank(hints, bank)
        self.assertEqual(extended.mix_D_item.tolist(), ["d2", "alt", "c1"])

    def test_empty_hints_preserve_scores(self):
        class Model:
            def predict(self, x):
                return x[:, 0]
        scores = rerank(Model(), self.target, np.array([[.73]]), None,
                        pd.DataFrame({"hint": [""]}, index=[8]))
        np.testing.assert_array_equal(scores["X"], scores["hint"])


if __name__ == "__main__":
    unittest.main()
