# Copyright 2018 The Cornac Authors. All Rights Reserved.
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
from unittest.mock import patch

import numpy as np
import numpy.testing as npt
import pandas as pd

from cornac.eval_methods import BaseMethod, ranking_eval
from cornac.data import (
    FeatureModality,
    TextModality,
    ReviewModality,
    ImageModality,
    SentimentModality,
)
from cornac.data import Dataset, Reader
from cornac.metrics import (
    MAE, AUC, MAP, MRR, NCRR, NDCG, FMeasure, HitRatio, Precision, Recall,
    SignedNDCG,
)
from cornac.models import MF, MostPop


class TestBaseMethod(unittest.TestCase):
    def test_init(self):
        bm = BaseMethod(None, verbose=True)
        self.assertTrue(bm.exclude_unknowns)
        self.assertEqual(bm.rating_threshold, 1.0)

    def test_trainset_none(self):
        bm = BaseMethod(None, verbose=True)
        try:
            bm.evaluate(None, {}, False)
        except ValueError:
            assert True

    def test_testset_none(self):
        bm = BaseMethod(None, verbose=True)
        bm.train_set = Dataset.from_uir(data=Reader().read("./tests/data.txt"))
        try:
            bm.evaluate(None, {}, False)
        except ValueError:
            assert True

    def test_from_splits(self):
        data = Reader().read("./tests/data.txt")
        try:
            BaseMethod.from_splits(train_data=None, test_data=None)
        except ValueError:
            assert True

        try:
            BaseMethod.from_splits(train_data=data, test_data=None)
        except ValueError:
            assert True

        try:
            BaseMethod.from_splits(train_data=data, test_data=[], exclude_unknowns=True)
        except ValueError:
            assert True

        bm = BaseMethod.from_splits(train_data=data[:-1], test_data=data[-1:])
        self.assertEqual(bm.total_users, 10)
        self.assertEqual(bm.total_items, 10)

        bm = BaseMethod.from_splits(
            train_data=data[:-1],
            test_data=data[-1:],
            val_data=[(data[0][0], data[1][1], 5.0)],
            verbose=True,
        )
        self.assertEqual(bm.total_users, 10)
        self.assertEqual(bm.total_items, 10)

    def test_dataframe(self):
        data = Reader().read("./tests/data.txt")
        df = pd.DataFrame(data, columns=["user", "item", "rating"])
        self.assertEqual(BaseMethod(df).data, data)

        with self.assertRaises(ValueError):
            BaseMethod.from_splits(train_data=df, test_data=df[:0])

        bm = BaseMethod.from_splits(
            train_data=df[:-2], test_data=df[-2:], val_data=df[:1]
        )
        ref = BaseMethod.from_splits(
            train_data=data[:-2], test_data=data[-2:], val_data=data[:1]
        )
        self.assertEqual(bm.global_uid_map, ref.global_uid_map)
        self.assertEqual(bm.global_iid_map, ref.global_iid_map)
        for name in ["train_set", "test_set", "val_set"]:
            a, b = getattr(bm, name), getattr(ref, name)
            for x, y in zip(a.uir_tuple, b.uir_tuple):
                npt.assert_array_equal(x, y)

    def test_with_modalities(self):
        data = Reader().read("./tests/data.txt")
        sentiment_data = Reader().read(
            "./tests/sentiment_data.txt", fmt="UITup", sep=",", tup_sep=":"
        )
        review_data = Reader().read("./tests/review.txt", fmt="UIReview")
        bm = BaseMethod.from_splits(train_data=data[:-1], test_data=data[-1:])

        self.assertIsNone(bm.user_feature)
        self.assertIsNone(bm.user_text)
        self.assertIsNone(bm.item_feature)
        self.assertIsNone(bm.item_text)
        self.assertIsNone(bm.user_image)
        self.assertIsNone(bm.item_image)
        self.assertIsNone(bm.user_graph)
        self.assertIsNone(bm.item_graph)
        self.assertIsNone(bm.sentiment)

        bm.user_feature = FeatureModality()
        bm.user_text = TextModality()
        bm.item_text = ReviewModality(data=review_data, filter_by="item")
        bm.item_image = ImageModality()
        bm.sentiment = SentimentModality(data=sentiment_data)
        bm._build_modalities()

        try:
            bm.user_feature = ()
        except ValueError:
            assert True

        try:
            bm.item_feature = ()
        except ValueError:
            assert True

        try:
            bm.user_text = ImageModality()
        except ValueError:
            assert True

        try:
            bm.item_text = ImageModality()
        except ValueError:
            assert True

        try:
            bm.user_image = TextModality()
        except ValueError:
            assert True

        try:
            bm.item_image = TextModality()
        except ValueError:
            assert True

        try:
            bm.user_graph = TextModality()
        except ValueError:
            assert True

        try:
            bm.item_graph = ImageModality()
        except ValueError:
            assert True

        try:
            bm.sentiment = TextModality()
        except ValueError:
            assert True

        try:
            bm.sentiment = ImageModality()
        except ValueError:
            assert True

    def test_organize_metrics(self):
        rating_metrics, ranking_metrics = BaseMethod.organize_metrics([MAE(), AUC()])
        self.assertEqual(len(rating_metrics), 1)  # MAE
        self.assertEqual(len(ranking_metrics), 1)  # AUC

        try:
            BaseMethod.organize_metrics(None)
        except ValueError:
            assert True

    def test_evaluate(self):
        data = Reader().read("./tests/data.txt")
        bm = BaseMethod.from_splits(train_data=data[:-1], test_data=data[-1:])
        model = MF(k=1, max_iter=0)
        result = bm.evaluate(model, metrics=[MAE()], user_based=False)
        result.__str__()

    def test_ranking_eval_full_ranking(self):
        # several hundred candidates, so that argpartition leaves the tail unsorted
        rng = np.random.RandomState(1)
        data = [
            (str(u), str(i), float(rng.randint(1, 6)))
            for u in range(30)
            for i in rng.choice(400, 40, replace=False)
        ]
        train_data = [x for j, x in enumerate(data) if j % 40 < 38]
        test_data = [x for j, x in enumerate(data) if j % 40 >= 38]
        bm = BaseMethod.from_splits(train_data=train_data, test_data=test_data)
        model = MF(k=2, max_iter=10, seed=1).fit(bm.train_set)

        metrics = [MRR(), NDCG()]
        _, alone = ranking_eval(model, metrics, bm.train_set, bm.test_set)
        _, mixed = ranking_eval(
            model, metrics + [Recall(k=2)], bm.train_set, bm.test_set
        )
        self.assertEqual(alone[0], mixed[0])
        self.assertEqual(alone[1], mixed[1])

        # AUC does not read the ranked list, so the top-k ranking is enough
        with patch.object(model, "rank", wraps=model.rank) as rank:
            ranking_eval(model, [AUC(), Recall(k=2)], bm.train_set, bm.test_set)
        self.assertEqual(rank.call_args.kwargs["k"], 2)

    def test_ranking_eval_tied_scores(self):
        # MostPop scores items 0-4, 5-9, 10-14 and 15-19 alike, and user "p<u>"
        # rated the items from 5 * u on, so the cutoffs below fall inside ties
        train_data = [
            ("p%d" % u, str(i), 5.0) for i in range(20) for u in range(i // 5 + 1)
        ]
        test_data = [
            ("p3", "2", 5.0),
            ("p3", "7", 5.0),
            ("p3", "12", 5.0),
            ("p2", "1", 5.0),
            ("p2", "8", 5.0),
            ("p1", "3", 5.0),
        ]
        bm = BaseMethod.from_splits(train_data=train_data, test_data=test_data)
        model = MostPop().fit(bm.train_set)

        metrics = [Recall(k=2), NDCG(k=3)]
        _, alone = ranking_eval(model, metrics, bm.train_set, bm.test_set)
        for extra in (MRR(), Recall(k=7)):
            _, mixed = ranking_eval(model, metrics + [extra], bm.train_set, bm.test_set)
            self.assertEqual(alone[0], mixed[0])
            self.assertEqual(alone[1], mixed[1])

    def test_evaluate_val_only_item(self):
        # item "d" is only in the validation data, so it is outside the test item range
        bm = BaseMethod.from_splits(
            train_data=[("u", "a", 4.0), ("u", "b", 3.0), ("v", "a", 5.0), ("v", "c", 4.0)],
            test_data=[("u", "c", 5.0), ("v", "b", 5.0)],
            val_data=[("u", "d", 3.0)],
            exclude_unknowns=False,
        )
        result, _ = bm.evaluate(MostPop(), metrics=[Recall(k=3)], user_based=True, show_validation=False)
        self.assertEqual(result.metric_avg_results["Recall@3"], 1.0)

    def test_ranking_eval_existing_metrics_unchanged(self):
        rng = np.random.RandomState(7)
        data = [
            ("u{}".format(u), "i{}".format(i), float(rng.randint(1, 6)))
            for u in range(30)
            for i in rng.choice(40, size=12, replace=False)
        ]
        bm = BaseMethod.from_splits(
            train_data=data[:250], test_data=data[250:], rating_threshold=4.0,
            exclude_unknowns=False,
        )
        model = MF(k=4, max_iter=5, seed=1)
        model.fit(bm.train_set)
        existing = [
            AUC(), MAP(), MRR(), NCRR(k=5), NDCG(k=5), Precision(k=5),
            Recall(k=5), FMeasure(k=5), HitRatio(k=5),
        ]
        seen = []

        class Recorder(NDCG):
            def compute(self, gt_pos, pd_rank, gt_explicit_neg=None, **kwargs):
                seen.append(gt_explicit_neg)
                return NDCG.compute(self, gt_pos, pd_rank, **kwargs)

        avg_alone, users_alone = ranking_eval(
            model, existing + [Recorder(k=5)], bm.train_set, bm.test_set,
            rating_threshold=4.0, exclude_unknowns=False,
        )
        self.assertTrue(seen and all(neg is None for neg in seen))
        avg_with, users_with = ranking_eval(
            model, existing + [SignedNDCG(k=5)], bm.train_set, bm.test_set,
            rating_threshold=4.0, exclude_unknowns=False,
        )
        for i in range(len(existing)):
            self.assertEqual(avg_alone[i], avg_with[i])
            self.assertEqual(users_alone[i], users_with[i])

    def test_ranking_eval_explicit_negatives(self):
        train_data = [
            ("u1", "i1", 5),
            ("u1", "i2", 5),
            ("u2", "i3", 5),
            ("u2", "i4", 1),
        ]
        test_data = [("u1", "i3", 5), ("u1", "i4", 1)]
        bm = BaseMethod.from_splits(
            train_data=train_data, test_data=test_data, rating_threshold=4.0
        )
        neg_idx = bm.global_iid_map["i4"]
        seen = []

        class FixedRanker:
            def rank(self, user_idx, item_indices=None, k=-1, **kwargs):
                order = sorted(item_indices, key=lambda i: (i != neg_idx, i))
                return np.asarray(order), np.zeros(len(order))

        class Recorder(SignedNDCG):
            def compute(self, gt_pos, pd_rank, gt_explicit_neg=None, **kwargs):
                seen.append(list(gt_explicit_neg))
                return SignedNDCG.compute(self, gt_pos, pd_rank, gt_explicit_neg)

        avg, _ = ranking_eval(
            FixedRanker(),
            [NDCG(), Recorder()],
            bm.train_set,
            bm.test_set,
            rating_threshold=4.0,
        )
        self.assertEqual([[neg_idx]], seen)
        self.assertAlmostEqual(1.0 / np.log2(3), avg[0])
        self.assertAlmostEqual(1.0 / np.log2(3) - 1.0, avg[1])

        avg, _ = ranking_eval(
            FixedRanker(),
            [NDCG(), SignedNDCG()],
            bm.train_set,
            bm.test_set,
            rating_threshold=1.0,
        )
        self.assertAlmostEqual(avg[0], avg[1])


if __name__ == "__main__":
    unittest.main()
