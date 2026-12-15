import unittest

import numpy as np
import pandas as pd

from engagement_eval import evaluate
from like_hits import evaluate_like_hits


class LikeHitTests(unittest.TestCase):
    def test_cutoffs_cohorts_and_stable_ties(self):
        val = pd.DataFrame({
            "request_key": [1, 1, 2] + [3] * 3 + [4] * 5 + [5] * 6,
            "like": [1, 1, 0] + [0, 0, 1] + [0] * 4 + [1] + [0] * 5 + [1],
        }).assign(user_id=1, click=1, page_time=1, collect=0)
        predictions = {"tied": np.zeros(len(val)), "best": val.like.to_numpy()}
        before = evaluate(val, predictions, intervals=False)
        rows = evaluate_like_hits(val, predictions)
        self.assertEqual(evaluate(val, predictions, intervals=False), before)
        self.assertEqual(len(rows), 18)
        for row in rows:
            expected = {"LikeHit@1": 1, "LikeHit@3": 2, "LikeHit@5": 3}
            hits = 4 if row["model"] == "best" else expected[row["metric"]]
            count = {"all": 5, "like_positive": 4}[row["cohort"]]
            self.assertEqual(row["hits"], hits)
            self.assertEqual(row["evaluated_requests"], count)
            self.assertEqual(row["hit_rate"], hits / count)

    def test_no_likes(self):
        val = pd.DataFrame({"request_key": [1, 2], "like": [0, 0]})
        for row in evaluate_like_hits(val, {}):
            self.assertEqual(row["hits"], 0)
            if row["cohort"] == "all":
                self.assertEqual(row["hit_rate"], 0)
            else:
                self.assertEqual(row["evaluated_requests"], 0)
                self.assertIsNone(row["hit_rate"])


if __name__ == "__main__":
    unittest.main()
