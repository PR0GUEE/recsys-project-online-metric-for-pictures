"""Small checks for candidate identity, prefix-only context and evaluation denominators."""
import unittest

import numpy as np
import pandas as pd

from study_semantic import NAMES, evaluate, features, slate_features


class SemanticTest(unittest.TestCase):
    def test_strictly_above(self):
        titles = np.array([[1., 0.], [0., 1.], [.6, .8], [1., 0.]])
        x = slate_features(titles[0], titles, np.array([1, 1, 2, 4]),
                           np.array([True, True, True, False]))
        np.testing.assert_allclose(x[:2, 1:], 0)
        np.testing.assert_allclose(x[2], [.6, -.4, .1, .8, .7, .6])
        np.testing.assert_allclose(x[3], 0)

    def test_candidate_order_and_no_feedback(self):
        frame = pd.DataFrame(dict(query=[" ABC ", " ABC ", "x", "x", "?", "?"],
                                  note_id=[4, 8, 8, 99, 4, 8],
                                  position=[1, 2, 1, 2, 1, 2], request_key=[0, 0, 1, 1, 2, 2]))
        args = (pd.Index(["abc", "x"]), np.eye(2), pd.Series({4: 1, 8: 0}), np.eye(2))
        x = features(frame, *args)
        self.assertEqual(x.shape, (6, len(NAMES)))
        np.testing.assert_array_equal(x[:, 0], [0, 1, 0, 0, 0, 0])
        np.testing.assert_allclose(x[1], [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(x[2:], 0)
        np.testing.assert_array_equal(x, features(frame.assign(click=1, like=1, page_time=90), *args))
        np.testing.assert_array_equal(x[:1], features(frame.iloc[:1], *args))

    def test_missing_title_and_tail(self):
        titles = np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
        valid = np.array([False, True, True, True])
        x = slate_features(titles[0], titles, np.arange(4), valid)
        np.testing.assert_allclose(x[0], 0)
        np.testing.assert_allclose(x[2], [1, 1, 1, 0, 0, 0])
        np.testing.assert_allclose(x[:3], slate_features(titles[0], titles[:3], np.arange(3), valid[:3]))

    def test_denominator_includes_empty_requests(self):
        frame = pd.DataFrame(dict(request_key=[1, 1, 2], user_id=[1, 1, 2], click=[0, 1, 0],
                                  page_time=[-1, 10, -1], like=[0, 1, 0], collect=[0, 0, 0]))
        table, scores, _ = evaluate(frame, {"test": np.array([0., 1., 1.])})
        np.testing.assert_allclose(scores[:, 1].mean(axis=0), [.5, .5, .5])
        self.assertEqual(table.at["test", "requests"], 2)


if __name__ == "__main__":
    unittest.main()
