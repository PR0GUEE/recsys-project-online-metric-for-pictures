import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from study_expansion import expansion_features, score_variants


class ExpansionStudyTests(unittest.TestCase):
    def test_feature_order_and_unchanged_columns(self):
        val = pd.DataFrame({"request_key": [4, 4, 2], "note_id": [2, 1, 3]})
        bank = pd.DataFrame({
            "request_key": [2, 4], "original": ["c", "a"], "covered": [False, True],
            "semantic": ["c x", "a b"], "shown": ["c y", "a d"],
            "feedback": ["c x", "a d"], "shuffled": ["c x", "a e"],
        })
        baseline = np.arange(48, dtype=np.float32).reshape(3, 16)
        with patch("features._candidate_notes", return_value=[
            (1, "ab", "", 1), (2, "ad", "", 1), (3, "cx", "", 2)
        ]), patch("features.pq.ParquetFile"):
            matrices, covered = expansion_features(val, bank, baseline, "posts.parquet")
        np.testing.assert_array_equal(covered, [True, True, False])
        np.testing.assert_array_equal(matrices["A"][:, 4], [1, 1, 1])
        np.testing.assert_array_equal(matrices["C"][:, 4], [0, 1, 1])
        np.testing.assert_array_equal(matrices["S"][:, 4], [1, 0, 0])
        np.testing.assert_array_equal(matrices["D"][:, 4], [1, 0, 1])
        np.testing.assert_array_equal(matrices["R"][:, 4], [0, 0, 1])
        for x in matrices.values():
            np.testing.assert_array_equal(x[:, 13:], baseline[:, 13:])

    def test_matched_controls_and_position(self):
        class Model:
            @staticmethod
            def predict(x):
                return x.sum(axis=1)

        models = {"Y": (Model(), slice(None)), "pair_base": (Model(), slice(None, -1))}
        features = {key: np.array([[i, 1], [i, 2]]) for i, key in enumerate("ACSDR")}
        result = score_variants(features, [True, False], features["A"], models)
        self.assertEqual(len(result), 12)
        np.testing.assert_array_equal(result["pair_base_Smatched"], [2, 1])
        np.testing.assert_array_equal(result["pair_base_Donly"], [3, 0])
        np.testing.assert_array_equal(result["Y_Smatched"], [3, 3])
        np.testing.assert_array_equal(result["Y_Donly"], [4, 2])


if __name__ == "__main__":
    unittest.main()
