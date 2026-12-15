"""Small causal and numerical checks for study_neighbours."""
import unittest

import numpy as np
import pandas as pd

from study_neighbours import SHOWN, features, peers, title_matrix


class TestNeighbours(unittest.TestCase):
    def test_strict_exclusion_and_one_request_per_user(self):
        src = pd.DataFrame(dict(user_id=[1, 2, 3, 4, 4, 5], request_end=[1, 7, 9, 2, 4, 1]))
        dst = pd.DataFrame(dict(user_id=[1], request_start=[7]))
        scores = np.array([1, 1, 1, .95, .96, .88])[:, None]
        matrix, best = peers(src, dst, scores, np.ones((1, 1)))
        np.testing.assert_array_equal(matrix.toarray(), [[0, 0, 0, 0, 1, 0]])
        np.testing.assert_allclose(best, [.96])

    def setUp(self):
        self.train = pd.DataFrame(dict(
            request_key=[0, 0, 1, 1], user_id=[1, 1, 2, 2], query=["q"] * 4,
            request_start=[2, 2, 6, 6], request_end=[4, 4, 9, 9],
            note_id=[0, 1, 2, 1], click=[1, 0, 0, 0], page_time=[12, -1, -1, -1],
            like=[0]*4, collect=[0]*4))
        self.target = pd.DataFrame(dict(
            request_key=[2, 2, 3], user_id=[3, 3, 3], query=["q"]*3,
            request_start=[6, 6, 8], note_id=[2, 1, 3]))
        posts = pd.DataFrame(dict(note_type=[1, 2, 1, 1]))
        titles = title_matrix(["abc", "def", "abc", ""])
        self.args = (posts, titles, pd.DataFrame([[1.0]], index=["q"]))

    def test_numerical_matches_and_no_validation_labels(self):
        a, b, names = features(self.train, self.target, *self.args)
        self.assertEqual(names[:len(SHOWN)], SHOWN)
        np.testing.assert_array_equal(a[:2], 0)
        np.testing.assert_array_equal(a[2:], b[:2])
        np.testing.assert_allclose(b[:, names.index("peer_shown_title")], [.5, .5, 0])
        np.testing.assert_allclose(b[:, names.index("peer_click_title_lift")], [.25, -.25, 0])
        np.testing.assert_allclose(b[:, names.index("peer_strong_format_lift")], [.25, -.25, .25])
        np.testing.assert_allclose(b[:, names.index("peer_shown_post")], [0, .5, 0])

    def test_response_control_and_future_invariance(self):
        a, b, _ = features(self.train, self.target, *self.args)
        changed = self.train.copy()
        changed.loc[2:, ["click", "collect", "like"]] = 1
        c, d, _ = features(changed, self.target.assign(click=1, like=1), *self.args)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
        changed.loc[0:1, "click"] = [0, 1]
        _, e, _ = features(changed, self.target, *self.args)
        np.testing.assert_array_equal(b[:, :len(SHOWN)], e[:, :len(SHOWN)])
        self.assertFalse(np.array_equal(b, e))


if __name__ == "__main__":
    unittest.main()
