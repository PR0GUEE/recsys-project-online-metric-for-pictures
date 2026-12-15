import unittest

import pandas as pd

from position_mechanism import contrast, gradients, repeat_rates, symmetric_neighbors


def example():
    return pd.DataFrame([
        # Equal-time, overlapping and other-user requests cannot resolve the skip.
        (1, 1, "x", 10, 15, 2, 1, 0), (1, 1, "x", 10, 15, 3, 2, 1),
        (1, 1, "x", 10, 15, 4, 3, 0), (1, 2, "x", 15, 16, 1, 1, 1),
        (1, 3, "x", 12, 14, 1, 1, 1), (2, 4, "x", 17, 18, 1, 1, 1),
        (1, 5, "y", 19, 20, 1, 1, 1),
        (1, 6, "x", 21, 22, 6, 1, 0), (1, 6, "x", 21, 22, 8, 3, 1),
        (1, 7, "x", 25, 26, 4, 1, 1),
        # A second pair has one repeat only.
        (3, 8, "z", 10, 15, 1, 1, 0), (3, 8, "z", 10, 15, 3, 2, 1),
        (3, 8, "z", 10, 15, 5, 3, 0), (3, 9, "z", 18, 19, 1, 1, 1),
    ], columns=["user_id", "request_key", "query", "request_start", "request_end",
                "position", "note_id", "click"]).assign(like=0, share=0, collect=0, comment=0, page_time=10)


class MechanismTests(unittest.TestCase):
    def test_equal_weight_including_unclicked_units(self):
        frame = pd.DataFrame(dict(query=["x"] * 5 + ["y"], request_key=range(6),
                                  note_id=[1, 1, 1, 2, 2, 1], user_id=[1, 1, 2, 1, 1, 1],
                                  position=[1, 2, 6, 1, 10, 1], click=[1, 1, 1, 0, 0, 1]))
        _, rates = gradients(frame)
        bands = rates[(rates.cohort == "all") & (rates.band_b == "6-10") & (rates.min_per_band < 2)]
        raw, matched, personal = list(bands.itertuples())
        self.assertEqual(raw.rate_a, 0.75)
        self.assertEqual((matched.matched_units, matched.rate_a, matched.rate_b), (2, 0.5, 0.5))
        self.assertEqual((personal.matched_units, personal.rate_a), (1, 0))

    def test_clustered_pair_difference(self):
        counts = pd.DataFrame([[1, 1, 0, 1], [1, 1, 0, 1], [0, 1, 1, 1], [0, 1, 1, 1]])
        rates = contrast(counts, pd.Index([1, 1, 2, 2]))
        self.assertEqual(rates["clusters"], 2)
        self.assertAlmostEqual(rates["ci_high"], 1.96)

    def test_strict_order_same_text_and_missing_repeat(self):
        rates = repeat_rates(example())
        local = rates[(rates.distance == "1-2") & (rates.outcome == "strong")]
        same = local[local.same_query].set_index("subset")
        per_side = same.loc["per_side"]
        self.assertEqual((per_side.eligible_pairs, per_side.repeats_a, per_side.repeats_b), (2, 2, 1))
        self.assertEqual((per_side.rate_a, per_side.rate_b), (0.5, 1))
        self.assertEqual(same.loc["same_repeat_request_and_band", "difference"], -1)
        self.assertEqual(local[~local.same_query].iloc[0].rate_a, 1)

    def test_active_or_ambiguous_neighbors_are_excluded(self):
        frame = example()
        frame.loc[0, "comment"] = 1
        duplicate = frame.iloc[[-2]].assign(position=5, click=0, note_id=10)
        self.assertTrue(symmetric_neighbors(pd.concat([frame, duplicate], ignore_index=True)).empty)


if __name__ == "__main__":
    unittest.main()
