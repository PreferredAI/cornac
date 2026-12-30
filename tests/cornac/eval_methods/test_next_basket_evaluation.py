# Copyright 2023 The Cornac Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import unittest

import numpy as np
import numpy.testing as npt
import pandas as pd

from cornac.eval_methods import NextBasketEvaluation
from cornac.data import Reader
from cornac.models import GPTop, NextBasketRecommender
from cornac.metrics import HitRatio, Recall


class _FixedRanking(NextBasketRecommender):
    """Ranks the items A, C, B, D for every user, so the top 2 is always A, C."""

    def __init__(self):
        super().__init__("FixedRanking", trainable=False)

    def score(self, user_idx, history_baskets, **kwargs):
        scores = np.zeros(self.total_items)
        for position, item in enumerate("ACBD"):
            scores[self.iid_map[item]] = -position
        return scores


class TestNextBasketEvaluation(unittest.TestCase):
    def setUp(self):
        self.data = Reader().read("./tests/basket.txt", fmt="UBITJson", sep="\t")

    def test_splits(self):
        next_basket_eval = NextBasketEvaluation(
            self.data, test_size=0.1, val_size=0.1, seed=123, verbose=True
        )

        self.assertTrue(next_basket_eval.train_size == 8)
        self.assertTrue(next_basket_eval.test_size == 1)
        self.assertTrue(next_basket_eval.val_size == 1)

    def test_splits_df(self):
        df = pd.DataFrame(
            self.data, columns=["user_id", "basket_id", "item_id", "timestamp", "extra"]
        )
        next_basket_eval = NextBasketEvaluation(
            df, test_size=0.1, val_size=0.1, seed=123
        )
        ref = NextBasketEvaluation(self.data, test_size=0.1, val_size=0.1, seed=123)

        self.assertTrue(next_basket_eval.train_size == 8)
        for name in ["train_set", "test_set", "val_set"]:
            a, b = getattr(next_basket_eval, name), getattr(ref, name)
            for x, y in zip(a.uir_tuple, b.uir_tuple):
                npt.assert_array_equal(x, y)

    def test_evaluate(self):
        next_basket_eval = NextBasketEvaluation(
            self.data, exclude_unknowns=False, verbose=True
        )
        next_basket_eval.evaluate(
            GPTop(), [HitRatio(k=2), Recall(k=2)], user_based=True
        )

        next_basket_eval = NextBasketEvaluation(
            self.data,
            repetition_eval=True,
            exploration_eval=True,
            exclude_unknowns=False,
            verbose=True,
        )
        next_basket_eval.evaluate(
            GPTop(), [HitRatio(k=2), Recall(k=2)], user_based=True
        )

    def _evaluate_targets(self, targets, **flags):
        """Evaluate users who all bought A and B before, given their target baskets."""
        train_data = [("train", "t1", item) for item in "ABCD"]
        test_data = []
        for user, target in targets.items():
            test_data += [(user, user + "-history", item) for item in "AB"]
            test_data += [(user, user + "-target", item) for item in target]

        next_basket_eval = NextBasketEvaluation(train_data + test_data, **flags)
        next_basket_eval.build(train_data=train_data, test_data=test_data)
        result, _ = next_basket_eval.evaluate(
            _FixedRanking(), [HitRatio(k=2), Recall(k=2)], user_based=True
        )
        uid_map = next_basket_eval.global_uid_map
        averages = {
            name: value
            for name, value in result.metric_avg_results.items()
            if not name.endswith("(s)")
        }
        per_user = {
            name: {user: res[uid_map[user]] for user in targets if uid_map[user] in res}
            for name, res in result.metric_user_results.items()
        }
        return averages, per_user

    def test_repetition_exploration_flags(self):
        # History {A, B} and top 2 {A, C} for everyone.
        #         target | Recall@2 | -rep       | -expl
        # repeats A, B   | 1/2      | 1/2 (A, B) | not counted
        # mixed   A, D   | 1/2      | 1   (A)    | 0   (D)
        # new     C      | 1        | not counted| 1   (C)
        # new2    C, D   | 1/2      | not counted| 1/2 (C, D)
        targets = {"repeats": "AB", "mixed": "AD", "new": "C", "new2": "CD"}
        plain = {"HitRatio@2": 1, "Recall@2": 2.5 / 4}
        rep = {"HitRatio@2-rep": 1, "Recall@2-rep": 1.5 / 2}
        expl = {"HitRatio@2-expl": 2 / 3, "Recall@2-expl": 1.5 / 3}
        rep_users = {"repeats": 0.5, "mixed": 1}
        expl_users = {"mixed": 0, "new": 1, "new2": 0.5}

        for repetition_eval in (False, True):
            for exploration_eval in (False, True):
                with self.subTest(rep=repetition_eval, expl=exploration_eval):
                    expected = dict(plain)
                    if repetition_eval:
                        expected.update(rep)
                    if exploration_eval:
                        expected.update(expl)

                    averages, per_user = self._evaluate_targets(
                        targets,
                        repetition_eval=repetition_eval,
                        exploration_eval=exploration_eval,
                    )

                    self.assertEqual(list(averages), list(expected))
                    self.assertEqual(list(per_user), list(expected))
                    for name, value in expected.items():
                        self.assertAlmostEqual(averages[name], value, msg=name)
                    if repetition_eval:
                        self.assertEqual(per_user["Recall@2-rep"], rep_users)
                    if exploration_eval:
                        self.assertEqual(per_user["Recall@2-expl"], expl_users)

    def test_only_new_or_only_repeated_targets(self):
        flags = {"repetition_eval": True, "exploration_eval": True}

        # nobody repeats an item: C is found, D is not
        averages, per_user = self._evaluate_targets({"new": "CD"}, **flags)
        self.assertEqual(averages["Recall@2-rep"], 0)
        self.assertEqual(per_user["Recall@2-rep"], {})
        self.assertEqual(averages["Recall@2-expl"], 0.5)

        # nobody buys a new item: A is found, B is not
        averages, per_user = self._evaluate_targets({"repeats": "AB"}, **flags)
        self.assertEqual(averages["Recall@2-rep"], 0.5)
        self.assertEqual(averages["Recall@2-expl"], 0)
        self.assertEqual(per_user["Recall@2-expl"], {})


if __name__ == "__main__":
    unittest.main()
