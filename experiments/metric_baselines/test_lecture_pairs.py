import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from lecture_pairs import confidence_weights, fit_confidence
from position_free_preferences import _preference_pairs


def example():
    # 3 and 5 flank inactive position 4. The comment at 6 is active, but weak.
    # In the second request the winner has no far alternative.
    return pd.DataFrame({
        "request_key": [8] * 8 + [3] * 3,
        "position": [1, 2, 3, 4, 5, 6, 9, 10, 2, 3, 4],
        "click":    [0, 0, 1, 0, 0, 0, 0,  0, 0, 0, 0],
        "page_time":[0, 0,10, 0, 0, 0, 0,  0, 0, 0, 0],
        "collect":  [0, 0, 0, 0, 1, 0, 0,  0, 0, 0, 0],
        "comment":  [0, 0, 0, 0, 0, 1, 0,  0, 0, 0, 0],
        "like":     [0, 0, 0, 0, 0, 0, 0,  0, 0, 1, 0],
        "share": 0,
    })


class ConfidenceTests(unittest.TestCase):
    def test_matched_mass_and_exact_support(self):
        frame = example()
        reward, pairs, weights, stats = confidence_weights(frame)
        ref, original, base, _, _ = _preference_pairs(frame, {"e_by_position": np.arange(1, 31)**-0.25})
        np.testing.assert_array_equal(pairs, original)
        np.testing.assert_array_equal(reward, ref)
        self.assertEqual(stats["matched_requests"], 1)
        self.assertEqual(stats["matched_winners"], 2)
        self.assertEqual(stats["between_changed_winners"], 1)
        self.assertEqual(stats["between_changed_requests"], 1)
        self.assertEqual(stats["bracketed_pairs"], 2)
        win, lose = pairs.T
        first = win < 8
        expected = {
            "conf_far": {(2, 6), (2, 7), (4, 0), (4, 1), (4, 6), (4, 7)},
            "conf_near": {(2, 0), (2, 1), (2, 3), (4, 3)},
            "conf_between": {(2, 3), (4, 3)},
        }
        for name, mass in weights.items():
            np.testing.assert_array_equal(mass[~first], base[~first])
            self.assertAlmostEqual(mass[first].sum(), 1)
            self.assertAlmostEqual(mass[~first].sum(), 1)
            added = mass * 1.1 - base
            selected = first & (added > 1e-10)
            self.assertEqual(set(zip(win[selected], lose[selected])), expected[name])
            self.assertEqual(stats["bonus_pairs"][name], len(expected[name]))
            for winner in (2, 4):
                self.assertAlmostEqual(added[win == winner].sum(), 0.05)

    def test_fallback_is_per_winner_and_respects_request_boundaries(self):
        frame = example()
        frame.loc[4, "collect"] = 0
        frame.loc[4, "click"] = 1  # A short click cannot be the second anchor.
        _, _, weights, stats = confidence_weights(frame)
        self.assertEqual(stats["matched_winners"], 1)
        self.assertEqual(stats["bracketed_pairs"], 0)
        np.testing.assert_array_equal(weights["conf_near"], weights["conf_between"])

    def test_duplicate_positions_retain_base_pairs_only(self):
        frame = example()
        frame.loc[5, "position"] = 5
        _, pairs, weights, stats = confidence_weights(frame)
        self.assertEqual(stats["ambiguous_position_rows"], 2)
        self.assertEqual(stats["matched_winners"], 1)
        self.assertEqual(stats["bracketed_pairs"], 0)
        self.assertTrue((pairs[:, 0] == 4).any())
        np.testing.assert_array_equal(weights["conf_near"], weights["conf_between"])

    def test_only_training_rows_with_valid_inputs(self):
        frame = example()
        with self.assertRaisesRegex(ValueError, "contiguous"):
            confidence_weights(frame.iloc[[0, 8, 1]])
        with self.assertRaisesRegex(ValueError, "engaged/inactive"):
            confidence_weights(frame.iloc[:2])
        with self.assertRaisesRegex(ValueError, "original_qilin_position"):
            fit_confidence(frame, np.zeros((len(frame), 2)), ".")

    def test_saved_models_predict_without_position_or_outcomes(self):
        frame = example()
        x = np.random.default_rng(42).normal(size=(len(frame), 3))
        with TemporaryDirectory() as folder:
            path = Path(folder)
            fitted = fit_confidence(frame, np.column_stack((x, frame.position)), path)
            self.assertEqual(set(fitted), {"conf_far", "conf_near", "conf_between"})
            stats = json.loads((path / "confidence_train.json").read_text())
            self.assertEqual(stats["seed"], 42)
            for name, model in fitted.items():
                restored = CatBoostRanker().load_model(str(path / f"{name}.cbm"))
                self.assertEqual(len(restored.feature_names_), 3)
                np.testing.assert_allclose(model.predict(x), restored.predict(x))


if __name__ == "__main__":
    unittest.main()
