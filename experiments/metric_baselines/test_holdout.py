import unittest

import numpy as np
import pandas as pd

from holdout_data import _T1, _T2, _DETAILS, check_splits, official_frame
from holdout_eval import arrays, summarize
from holdout_expansion import neighbours, sources


def request(time, positions):
    entries = [dict(position=p, note_idx=n, click=0, collect=0, page_time=None,
                    search_timestamp=time, like=i % 2, share=0, comment=0)
               for i, (p, n) in enumerate(positions)]
    return dict(search_idx=6, user_idx=1, session_idx=10, query="q", **{_DETAILS: entries})


class TestHoldout(unittest.TestCase):
    def test_inclusion_dedup_and_boundary(self):
        rows = [request(_T2-1, [(1, 1)]), request(_T2, [(11, 1)]),
                request(_T2, [(10, 2), (25, 2), (30, 3), (31, 4)])]
        out = official_frame(rows)
        self.assertEqual(list(out.request_key), [2, 2])
        self.assertEqual(list(out.position), [10, 30])
        self.assertEqual(list(out.like), [1, 0])

    def test_shared_session_rejected_even_when_periods_are_disjoint(self):
        test = official_frame([request(_T2, [(1, 1)])])
        train = test.assign(request_start=_T1-1, request_end=_T1-1)
        val = test.assign(request_start=_T1, request_end=_T1, session_id=11)
        check_splits(train.assign(session_id=12), val, test)
        with self.assertRaisesRegex(ValueError, "session"):
            check_splits(train, val, test)

    def test_metrics_and_stable_tie(self):
        frame = official_frame([request(_T2, [(1, 1), (2, 2)]), request(_T2, [(1, 3)])])
        a, _, _, counts, tops = arrays(frame, {"tied": np.ones(3), "new": np.array([0., 1., 0.])})
        np.testing.assert_array_equal(tops[:, 0], tops[:, 1])
        table = summarize(["qilin", "tied", "new"], a, np.array([1, 1]), {"all": counts >= 0}, counts)
        self.assertAlmostEqual(table.like[0], 0.5 / np.log2(3))
        self.assertAlmostEqual(table.like[2], 0.5)
        self.assertAlmostEqual(table.conditional[2], 1)
        self.assertEqual(table.hit1_count[0], 0)
        self.assertEqual(table.hit3_count[0], 1)
        self.assertEqual(table.hit5[2], 0.5)
        self.assertEqual(table.users[0], 1)

    def test_ideal_uses_liked_rows_outside_top_ten(self):
        frame = official_frame([request(_T2, [(p, p) for p in range(1, 12)])])
        frame["like"] = frame.position.isin([1, 11]).astype(int)
        a, _, _, _, _ = arrays(frame, {})
        self.assertAlmostEqual(a[0, 0, 0], 1 / (1 + 1 / np.log2(3)))

    def test_neighbours_same_coverage_and_normalization(self):
        bank = pd.DataFrame({"covered": [True, False, True]}, index=[1, 2, 3])
        support = pd.DataFrame(dict(request_key=[1,1,1,1,2,3], source=list("abcdef"),
                                    shown=[3,2,1,4,7,1], feedback=[1,2,1,0,0,1],
                                    cosine=[.9,.8,.7,.5,.4,-.2]))
        for field in ("shown", "feedback"):
            top = neighbours(bank, support, field)
            self.assertEqual(set(top.request_key), {1, 3})
            self.assertEqual(len(top), 4)
            np.testing.assert_allclose(top.groupby("request_key").weight.sum(), 1)
            if field == "feedback":
                self.assertAlmostEqual(top.loc[top.source == "b", "weight"].item(), 1.6 / 3.2)

    def test_self_votes_duplicates_and_current_reactions(self):
        t = pd.DataFrame(dict(query=["a","b","b","a","q"], note_id=[1,1,2,1,1],
                              user_id=[1,2,2,3,4], like=[1,1,1,0,1], collect=0, click=0, page_time=0))
        v = pd.DataFrame(dict(query=["q","q"], user_id=1, note_id=[1,2], request_key=31))
        texts = ["a","b","q"]
        vectors = np.array([[1.,0.],[0.,1.],[.8,.6]])
        first, _ = sources(t, v, texts, vectors)
        other, _ = sources(t, v.assign(like=1, click=1, page_time=100.), texts, vectors)
        pd.testing.assert_frame_equal(first, other)
        self.assertEqual(first.feedback_source.item(), "b")
        self.assertEqual(first.feedback_support.item(), 1)
        self.assertEqual(first.semantic_source.item(), "a")
