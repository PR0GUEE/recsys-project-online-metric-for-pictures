import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from qilin_rank import rerank, score_exceptions
from study_history import prior_state
from study_slots import lock_slots


def row(user, session, start, end, position, post, click=0, like=0):
    return dict(user_id=user, session_id=session, request_key=(user, start), request_start=start,
                request_end=end, position=position, note_id=post, click=click, like=like,
                share=0, collect=0, comment=0)


class RerankTest(unittest.TestCase):
    def test_only_completed_sessions_of_this_user(self):
        train = pd.DataFrame([row(1,1,1,3,1,100),row(1,1,1,3,2,101,click=1),
                              row(1,1,4,6,1,100),row(1,1,4,6,2,102),row(1,1,4,6,3,103,like=1)])
        check = pd.DataFrame([row(1,2,6,7,1,100),row(1,3,7,8,1,100),row(1,3,7,8,2,101),
                              row(1,3,7,8,3,102),row(1,3,7,8,4,103),row(2,1,9,10,1,101)])
        before, after = prior_state(train, check)
        np.testing.assert_array_equal(before,[0,0,0,0,0])
        np.testing.assert_array_equal(after,[0,2,3,1,3,0])

    def test_joint_is_not_product(self):
        params = dict(marked=.6,active=.9,silent=.7,both=.4)
        scores = score_exceptions([1,2,3,4,5],np.array([0,1,0,0,1],bool),
                                  np.array([0,0,1,3,2]),np.ones(5),params)
        np.testing.assert_allclose(scores["both"],[1,.6,.7,.9,.4])

    def test_stable_and_non_contiguous(self):
        params = dict(curve=[.6,.4,.4,.4,.3],factors=dict(marked=.5,active=.9,silent=.7,both=.4))
        with tempfile.TemporaryDirectory() as loc:
            file = Path(loc)/"parameters.json"
            file.write_text(json.dumps({"click":params}))
            order = rerank([1,3,4,5],[2,0,0,0],[0]*4,[0]*4,file)
            np.testing.assert_array_equal(order,[1,2,0,3])

    def test_keep_marked_rows_in_their_original_slots(self):
        locked = lock_slots(np.array([0,4]),np.array([1.,0.,3.,5.,4.,5.]),
                            np.array([False,True,False,False,True,True]))
        np.testing.assert_array_equal(np.argsort(-locked),[3,1,2,0,4,5])
