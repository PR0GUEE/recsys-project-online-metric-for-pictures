"""Verify the frozen post schema and inference without any held-out labels."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import holdout_cosine as holdout
import study_funnel


class FrozenCosineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "notes").mkdir()
        (self.root / "encoder").mkdir()
        self.shard = self.root / "notes/train-0.parquet"
        self.path = self.root / "posts.parquet"
        self.posts = pd.DataFrame(dict(note_idx=[10, 11, 12], note_title=[" 🌟?1 ", "🌟?1", ""],
                                       note_content=["文2", "#", "!"]))
        self.posts.to_parquet(self.path)
        pd.DataFrame(dict(note_idx=[10, 11, 12], content_length=[2, 1, 1], commercial_flag=[0, 0, 1],
                          image_num=[1, 2, 1], video_duration=[0, 1, 0], video_height=[0, 5, 0],
                          video_width=[0, 2, 0], taxonomy1_id=[holdout.POST_COLUMNS[17][6:], "new", "nan"],
                          taxonomy2_id=[""] * 3, taxonomy3_id=[""] * 3)).to_parquet(self.shard)
        self.train = pd.DataFrame(dict(request_key=[1, 1], user_id=[1, 1], session_id=[2, 2],
                                       note_id=[10, 12], position=[1, 2], request_start=[1., 1.],
                                       request_end=[2., 2.], click=[0, 1], like=[0, 0], share=[0, 0],
                                       comment=[0, 0], collect=[0, 0]))
        self.target = pd.DataFrame(dict(request_key=[2, 2, 2, 3], user_id=[1, 1, 1, 2],
                                        session_id=[3, 3, 3, 4], note_id=[12, 11, 10, 10],
                                        request_start=[3., 3., 3., 4.], position=[1, 3, 4, 1],
                                        query=["q", "q", "q", "q"]))

    def test_feature_parity_including_unseen_topic_and_duplicates(self):
        with patch.object(study_funnel, "WORK", self.root), patch.object(study_funnel, "FOLDER", self.root):
            _, reference = study_funnel.static_features(self.train, self.target)
        small_schema = json.loads((self.root / "static.json").read_text())
        expected = pd.DataFrame(reference, columns=small_schema).reindex(columns=holdout.POST_COLUMNS,
                                                                         fill_value=0)
        actual = holdout._static(self.target.note_id, self.posts.set_index("note_idx"), [self.shard])
        np.testing.assert_array_equal(actual, expected)

    def test_five_models_with_no_target_labels_and_cached_titles(self):
        original = np.zeros((len(self.target), len(holdout.BASE_COLUMNS)), np.float32)
        original[:, -1] = self.target.position
        args = (original, self.path, [self.shard], ["q"], np.array([[1., 0.]], np.float32),
                self.root / "encoder", self.root / "cache")
        with patch.object(holdout, "_encode", return_value=np.array([[1., 0.]], np.float16)) as encode:
            scores = holdout.predict_return(self.train, self.target, *args)
            changed = holdout.predict_return(self.train, self.target.assign(click=1, like=1), *args)
            self.assertEqual(encode.call_count, 1)
            self.assertEqual(encode.call_args.args[0].tolist(), ["🌟?1"])
            self.assertEqual(scores.shape, (4,))
            self.assertTrue(np.isfinite(scores).all())
            np.testing.assert_array_equal(scores, changed)
            self.posts.assign(note_title=["x", "x", ""]).to_parquet(self.path)
            holdout.predict_return(self.train, self.target, *args)
            self.assertEqual(encode.call_count, 2)


if __name__ == "__main__":
    unittest.main()
