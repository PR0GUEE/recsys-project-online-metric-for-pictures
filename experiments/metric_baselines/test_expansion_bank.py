import unittest

import numpy as np
import pandas as pd

from expansion_bank import build_bank, shuffle_sources


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame([
            ("a", 9, 7, 1, 0, 0, -1),  # exact query
            ("b", 1, 7, 1, 0, 0, -1),  # current user only
            ("c", 2, 7, 0, 0, 1, 9.99),
            ("c", 3, 7, 0, 0, 0, 12),
            ("c", 4, 7, 0, 0, 0, -1),
            ("d", 3, 7, 0, 0, 1, 10),
            ("d", 3, 8, 1, 0, 0, -1),  # same peer, different post
            ("d", 5, 8, 0, 1, 0, -1),
            ("e", 1, 7, 1, 0, 0, -1),
            ("e", 6, 8, 1, 0, 0, -1),
        ], columns=["key", "user_id", "note_id", "like", "collect", "click", "page_time"])
        self.val = pd.DataFrame({"request_key": [10, 10, 11], "note_id": [7, 8, 9]}).assign(
            key="a", query="A!", user_id=1
        )
        self.texts = list("abcde")
        self.vectors = np.array([[1., 0.], [1., 0.], [.6, .8], [0., 1.], [.8, .6]])

    def test_support_fallback_and_exclusion(self):
        rows = build_bank(self.train, self.val, self.texts, self.vectors)
        self.assertEqual(list(rows.request_key), [10, 11])
        self.assertEqual(list(rows.semantic), ["A! e", "A! e"])
        self.assertEqual(list(rows.shown), ["A! c", "A! e"])
        self.assertEqual(list(rows.feedback), ["A! d", "A! e"])
        self.assertEqual(list(rows.feedback_support), [2, 0])
        self.assertEqual(list(rows.covered), [True, False])
        self.assertEqual(list(rows.feedback_similarity), [0., .8])
        self.assertEqual(rows.shuffled.iloc[1], rows.semantic.iloc[1])

    def test_tied_support_uses_cosine(self):
        train = self.train.loc[self.train.user_id.ne(5)]
        result = build_bank(train, self.val, self.texts, self.vectors)
        self.assertEqual(result.feedback_source.iloc[0], "e")

    def test_no_other_query(self):
        result = build_bank(self.train.iloc[:2], self.val, self.texts, self.vectors)
        for name in ("semantic", "shown", "feedback", "shuffled"):
            self.assertEqual(list(result[name]), ["A!", "A!"])

    def test_shuffle_preserves_distribution_and_length_blocks(self):
        bank = pd.DataFrame({"feedback_source": list(map(str, range(65))),
                             "covered": [True] * 64 + [False],
                             "key": ["a", "bbb"] * 32 + ["ab"]})
        shuffled = shuffle_sources(bank)
        self.assertTrue(shuffled.equals(shuffle_sources(bank)))
        self.assertEqual(shuffled.iloc[-1], "64")
        self.assertTrue((shuffled.iloc[:-1] != bank.feedback_source.iloc[:-1]).all())
        for length in (1, 3):
            subset = bank.key.str.len().eq(length)
            self.assertCountEqual(shuffled[subset], bank.feedback_source[subset])


if __name__ == "__main__":
    unittest.main()
