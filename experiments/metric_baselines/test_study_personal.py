"""Small, synthetic point-in-time checks. No Qilin data required."""
import unittest

import numpy as np
import pandas as pd

from study_personal import history, TOPICS


def event(user, session, start, end, post=1, click=1, like=0):
    return dict(user_id=user, session_id=session, request_start=float(start),
                request_end=float(end), request_key=start, position=1, note_id=post,
                query="q", click=click, like=like, collect=0, page_time=20 * click)


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.posts = pd.DataFrame(
            {"note_type": [1, 2, 1], "size": [1, 4, 2],
             TOPICS[0]: ["a", "a", "b"], TOPICS[1]: ["c", "d", "d"],
             TOPICS[2]: [None, None, None]}, index=[1, 2, 3]
        )

    def test_strict_at_session_boundaries_and_original_order(self):
        # Session 1 ends at 6, after session 2 starts and exactly when 3 starts.
        train = pd.DataFrame([event(7, 1, 5, 6), event(7, 2, 3, 4, click=0),
                              event(7, 1, 1, 2), event(8, 1, 1, 2),
                              event(7, 3, 6, 8), event(7, 3, 9, 10)])
        val = pd.DataFrame([event(7, 4, 11, 12), event(8, 4, 11, 12),
                            event(7, 5, 14, 15), event(9, 6, 14, 15)])
        a, b, names = history(train, val, self.posts)
        np.testing.assert_array_equal(a[:, names.index("post_shows")], [0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(b[:, names.index("post_clicks")], [4, 1, 4, 0])
        np.testing.assert_array_equal(b[:, names.index("user_age")], [1, 9, 4, 0])
        # Later targets never consume any validation response.
        a2, b2, _ = history(train, val.drop(columns=["click", "page_time", "like", "collect"]), self.posts)
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(b, b2)
        np.testing.assert_array_equal(b[-1], 0)

    def test_unknown_topics_and_conditional_preference(self):
        train = pd.DataFrame([event(7, 1, 1, 2, like=1), event(7, 2, 3, 4, post=2, click=0)])
        val = pd.DataFrame([event(7, 3, 6, 7, post=i) for i in [3, 1, 2, 999]])
        _, b, names = history(train, val, self.posts)
        np.testing.assert_array_equal(b[:, names.index("topic3_shows")], 0)
        np.testing.assert_array_equal(b[:, names.index("topic1_shows")], [0, 2, 2, 0])
        np.testing.assert_array_equal(b[:, names.index("post_likes")], [0, 1, 0, 0])
        np.testing.assert_allclose(b[:, names.index("format_clicks_lift")], [1/12, 1/12, -1/12, 0])
        np.testing.assert_array_equal(b[:, names.index("user_long_per_click")], 1)
        self.assertTrue(np.isfinite(b).all())


if __name__ == "__main__":
    unittest.main()
