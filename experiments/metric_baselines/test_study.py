"""Small independent examples for the study contrasts and metrics."""
import unittest
import numpy as np
import pandas as pd
from study_eval import score_arrays
from study_train import costs
from study_mechanism import targets
from study_robustness import mirror_pairs
from study_guard import shared_bigram


def sample():
    frame = pd.DataFrame({
        "request_key": [1]*5 + [2]*3, "position": [1,2,3,4,5,1,2,3],
        "like": [1,0,1,0,0,0,0,0], "click": [0,0,1,0,1,1,0,0],
        "page_time": [0,0,14,0,1,3,0,0]})
    for col in ("collect", "comment", "share"):
        frame[col] = 0
    return frame


class StudyTests(unittest.TestCase):
    def test_ties_likes_and_short_list(self):
        val = sample()
        arr, starts, sizes, counts, top = score_arrays(val, {"same": np.zeros(len(val))})
        np.testing.assert_array_equal(arr[:, 0], arr[:, 1])
        np.testing.assert_array_equal(counts, [2,0])
        self.assertAlmostEqual(arr[0, 0, 0], 1.5 / (1 + 1/np.log2(3)))
        np.testing.assert_array_equal(arr[1, 0, [0,3,4,5]], 0)
        np.testing.assert_array_equal(top[1, 0], [5,6,7,-1,-1])

    def test_low_rank_like_counts_in_ideal(self):
        frame = pd.concat([sample().iloc[:1]]*11, ignore_index=True)
        frame["like"] = [1] + [0]*9 + [1]
        scores = score_arrays(frame, {})[0]
        self.assertAlmostEqual(scores[0, 0, 0], 1/(1+1/np.log2(3)))

    def test_equal_cost_and_active_protection(self):
        c = costs(sample())
        np.testing.assert_allclose([v.sum() for v in c.values()], c["log"].sum())
        for cost in c.values():
            self.assertEqual(cost[0], 0)
        np.testing.assert_array_equal(np.flatnonzero(c["local"]), [3])

    def test_centered_cost(self):
        frame = sample()
        means = frame.assign(**targets(frame)).groupby("position").mean()
        np.testing.assert_allclose(means.centered, means.click)

    def test_mirrored_pairs(self):
        frame = sample()
        pairs = np.array([[2,1], [2,3], [4,1], [5,6]])
        base = np.array([0.3,0.3,0.4,1])
        up, down = list(mirror_pairs(frame, pairs, base))
        self.assertEqual(up[2:], (1,1))
        self.assertEqual(down[2:], (1,1))
        np.testing.assert_allclose(up[1][[1,0,2,3]], down[1])
        self.assertAlmostEqual(up[1][:3].sum(), 1)
        self.assertEqual(up[1][-1], 1)

    def test_intent_filter(self):
        self.assertTrue(shared_bigram("Zotero", "zotero tips"))
        self.assertFalse(shared_bigram("AB", "BA"))


if __name__ == "__main__":
    unittest.main()
