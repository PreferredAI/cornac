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
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd

from cornac.data import FeatureModality, Reader
from cornac.eval_methods import NextItemEvaluation
from cornac.eval_methods.next_item_evaluation import ranking_eval
from cornac.metrics import AUC, MRR, NDCG, HitRatio, Recall
from cornac.models import NextItemRecommender, SemanticIDMixin, SPop

def _split_sids(dataset):
    """Raw session ids actually present in a built split."""
    inv = {v: k for k, v in dataset.sid_map.items()}
    return {inv[i] for i in dataset.sessions.keys()}


class _PerQuery(NextItemRecommender):
    def __init__(self):
        super().__init__("PerQuery")
        self.score_calls = 0

    def score(self, user_idx, history_items, **kwargs):
        self.score_calls += 1
        return np.sin(
            np.arange(self.total_items) * (len(history_items) + 1)
            + sum(history_items)
            + user_idx
        )


class _Batched(_PerQuery):
    def __init__(self):
        super().__init__()
        self.batch_calls = 0

    def score_batch(self, user_indices, history_items, **kwargs):
        self.batch_calls += 1
        return super().score_batch(user_indices, history_items, **kwargs)


class _PerQuerySID(_PerQuery, SemanticIDMixin):
    def semantic_id_catalog(self):
        return (np.arange(self.total_items) % 3).reshape(-1, 1)

    def _score_with_semantic_ids(self, user_idx, history_items, **kwargs):
        scores = self.score(user_idx, history_items)
        return scores, self._semantic_ids_from_scores(scores)


class _BatchedSID(_Batched, _PerQuerySID):
    def _score_batch_with_semantic_ids(self, user_indices, history_items, **kwargs):
        self.batch_calls += 1
        return super()._score_batch_with_semantic_ids(
            user_indices, history_items, **kwargs
        )


class TestNextItemEvaluation(unittest.TestCase):
    def setUp(self):
        self.data = Reader().read("./tests/sequence.txt", fmt="USIT", sep=" ")

    def test_from_splits(self):
        next_item_eval = NextItemEvaluation.from_splits(train_data=self.data[:50], test_data=self.data[50:], fmt="USIT")

        self.assertTrue(next_item_eval.train_set != None)
        self.assertTrue(next_item_eval.test_set != None)
        self.assertTrue(next_item_eval.val_set == None)
        self.assertTrue(next_item_eval.total_sessions == 16)

    def test_evaluate(self):
        next_item_eval = NextItemEvaluation.from_splits(train_data=self.data[:50], test_data=self.data[50:], fmt="USIT")
        result = next_item_eval.evaluate(
            SPop(), [HitRatio(k=2), Recall(k=2)], user_based=False
        )
        self.assertEqual(result[0].metric_avg_results.get('HitRatio@2'), 0)
        self.assertEqual(result[0].metric_avg_results.get('Recall@2'), 0)

        next_item_eval = NextItemEvaluation.from_splits(train_data=self.data[:50], test_data=self.data[50:], fmt="USIT")
        result = next_item_eval.evaluate(
            SPop(), [HitRatio(k=5), Recall(k=5)], user_based=True
        )
        self.assertEqual(result[0].metric_avg_results.get('HitRatio@5'), 2/3)
        self.assertEqual(result[0].metric_avg_results.get('Recall@5'), 2/3)

        next_item_eval = NextItemEvaluation.from_splits(train_data=self.data[:50], test_data=self.data[50:], fmt="USIT", mode="next")
        result = next_item_eval.evaluate(
            SPop(), [HitRatio(k=2), Recall(k=2)], user_based=False
        )

        self.assertEqual(result[0].metric_avg_results.get('HitRatio@2'), 1/8)
        self.assertEqual(result[0].metric_avg_results.get('Recall@2'), 1/8)

        next_item_eval = NextItemEvaluation.from_splits(train_data=self.data[:50], test_data=self.data[50:], fmt="USIT", mode="next")
        result = next_item_eval.evaluate(
            SPop(), [HitRatio(k=5), Recall(k=5)], user_based=True
        )
        self.assertEqual(result[0].metric_avg_results.get('HitRatio@5'), 3/4)
        self.assertEqual(result[0].metric_avg_results.get('Recall@5'), 3/4)

    def test_ranking_eval_ground_truth_paths(self):
        # "d" is unknown to the training data, so exclude_unknowns drops it from the candidates
        train_data = [("u1", "s1", "a", 1), ("u1", "s1", "b", 2), ("u2", "s2", "b", 3), ("u2", "s2", "c", 4)]
        test_data = [("u1", "s3", "a", 5), ("u1", "s3", "d", 6), ("u2", "s4", "c", 7), ("u2", "s4", "b", 8)]
        next_item_eval = NextItemEvaluation.from_splits(
            train_data=train_data, test_data=test_data, fmt="USIT", exclude_unknowns=False
        )
        train_set, test_set = next_item_eval.train_set, next_item_eval.test_set
        self.assertLess(train_set.num_items, test_set.num_items)
        model = SPop()
        model.fit(train_set)
        metrics = [HitRatio(k=2), Recall(k=2)]
        # SPop scores: train popularity a=0.5, b=1, c=0.5, d=0, plus 1 for each history item.
        # s3: history [a], target d -> a=1.5, b=1, c=0.5, d=0, so d is not in the top 2.
        # s4: history [c], target b -> c=1.5, b=1, a=0.5, d=0, so b is in the top 2.
        # With exclude_unknowns, s3 has no positive item: HitRatio is 0 and Recall is 0/0 = NaN.
        expected = {True: [0.5, np.nan], False: [0.5, 0.5]}
        u_indices, i_indices, r_values = test_set.uir_tuple
        for exclude_unknowns in (True, False):
            # a list of item ids skips the single-item path and uses the binary masks
            for item_ids in (i_indices, list(i_indices)):
                test_set.uir_tuple = (u_indices, item_ids, r_values)
                try:
                    actual = ranking_eval(model, metrics, train_set, test_set, exclude_unknowns=exclude_unknowns)
                finally:
                    test_set.uir_tuple = (u_indices, i_indices, r_values)
                np.testing.assert_array_equal(actual[0], expected[exclude_unknowns])

    def test_ranking_eval_score_batch(self):
        next_item_eval = NextItemEvaluation.from_splits(
            train_data=self.data[:50], test_data=self.data[50:], fmt="USIT"
        )
        train_set, test_set = next_item_eval.train_set, next_item_eval.test_set
        metrics = [HitRatio(k=5), Recall(k=5), AUC()]
        # 3 queries in mode "last" and 8 in mode "next"
        for mode, batch_size in (("last", 2), ("next", 3)):
            for user_based in (True, False):
                per_query = _PerQuery().fit(train_set)
                batched = _Batched().fit(train_set)
                expected = ranking_eval(
                    per_query,
                    metrics,
                    train_set,
                    test_set,
                    user_based=user_based,
                    mode=mode,
                )
                actual = ranking_eval(
                    batched,
                    metrics,
                    train_set,
                    test_set,
                    user_based=user_based,
                    mode=mode,
                    batch_size=batch_size,
                )
                np.testing.assert_equal(actual, expected)
                n_queries = per_query.score_calls
                self.assertNotEqual(n_queries % batch_size, 0)
                self.assertEqual(batched.score_calls, n_queries)
                self.assertEqual(batched.batch_calls, -(-n_queries // batch_size))

    def test_ranking_eval_top_k(self):
        # several hundred candidates, so that argpartition leaves the tail unsorted
        rng = np.random.RandomState(1)
        data = [
            (str(s % 30), str(s), str(i), s * 10 + t)
            for s in range(180)
            for t, i in enumerate(rng.choice(400, 5, replace=False))
        ]
        next_item_eval = NextItemEvaluation.from_splits(
            train_data=data[:750], test_data=data[750:], fmt="USIT"
        )
        train_set, test_set = next_item_eval.train_set, next_item_eval.test_set
        self.assertGreater(train_set.num_items, 300)
        metrics = [Recall(k=5), NDCG(k=10), AUC()]
        # MRR fails on a query whose target item is excluded as unknown
        kwargs = dict(mode="next", exclude_unknowns=False)
        for model, method in ((_PerQuery(), "rank"), (_Batched(), "_rank_from_scores")):
            model.fit(train_set)
            with patch.object(model, method, wraps=getattr(model, method)) as rank:
                _, top_k = ranking_eval(model, metrics, train_set, test_set, **kwargs)
            self.assertEqual(rank.call_args.kwargs["k"], 10)

            # MRR reads the whole ranking, and the other metrics keep their values
            with patch.object(model, method, wraps=getattr(model, method)) as rank:
                _, full = ranking_eval(model, metrics + [MRR()], train_set, test_set, **kwargs)
            self.assertEqual(rank.call_args.kwargs["k"], -1)
            np.testing.assert_equal(top_k, full[:3])

    def test_ranking_eval_score_batch_semantic_ids(self):
        next_item_eval = NextItemEvaluation.from_splits(
            train_data=self.data[:50], test_data=self.data[50:], fmt="USIT"
        )
        train_set, test_set = next_item_eval.train_set, next_item_eval.test_set
        metrics = [HitRatio(k=5), Recall(k=5), NDCG(k=5), AUC()]
        for semantic_id_metrics in (False, True):
            for mode, batch_size in (("last", 2), ("next", 3)):
                for user_based in (True, False):
                    per_query = _PerQuerySID().fit(train_set)
                    batched = _BatchedSID().fit(train_set)
                    kwargs = dict(
                        user_based=user_based,
                        mode=mode,
                        semantic_id_metrics=semantic_id_metrics,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        expected = ranking_eval(
                            per_query, metrics, train_set, test_set, **kwargs
                        )
                        actual = ranking_eval(
                            batched,
                            metrics,
                            train_set,
                            test_set,
                            batch_size=batch_size,
                            **kwargs,
                        )
                    np.testing.assert_equal(actual, expected)
                    # Recall@5 and NDCG@5 each add a SID and a CCE view
                    self.assertEqual(
                        len(actual[0]), len(metrics) + 4 * semantic_id_metrics
                    )
                    n_queries = per_query.score_calls
                    self.assertNotEqual(n_queries % batch_size, 0)
                    self.assertEqual(batched.score_calls, n_queries)
                    self.assertEqual(batched.batch_calls, -(-n_queries // batch_size))

    def test_score_batch_default(self):
        next_item_eval = NextItemEvaluation.from_splits(
            train_data=self.data[:50], test_data=self.data[50:], fmt="USIT"
        )
        model = _PerQuery().fit(next_item_eval.train_set)
        user_indices = [0, 1, 0]
        history_items = [[0], [1, 2], [2, 0, 1]]
        mapped_ids = [[0], [1, 2], [3, 4, 5]]
        rows = [
            model.score(u, history_items=h) for u, h in zip(user_indices, history_items)
        ]
        actual = model.score_batch(
            user_indices, history_items, history_mapped_ids=mapped_ids
        )
        np.testing.assert_array_equal(actual, np.stack(rows))

class TestFromTimestamps(unittest.TestCase):
    def setUp(self):
        # USIT: (user, session, item, timestamp). Rows interleaved across
        # sessions but chronological within each session. Session last-event
        # timestamps: s1=10, s2=40, s3=50, s4=70, s5=100, s6=130.
        self.usit = [
            ("u1", "s1", "a", 5),
            ("u1", "s1", "b", 10),
            ("u2", "s2", "a", 20),
            ("u2", "s2", "c", 40),
            ("u1", "s3", "b", 45),
            ("u1", "s3", "d", 50),
            ("u3", "s4", "a", 30),
            ("u3", "s4", "e", 70),
            ("u2", "s5", "c", 80),   # straddles test_timestamp=100 ...
            ("u2", "s5", "b", 100),  # ... but last event decides -> test
            ("u4", "s6", "f", 120),
            ("u4", "s6", "a", 130),
        ]

    def test_toy_assignment(self):
        m = NextItemEvaluation.from_timestamps(
            self.usit, test_timestamp=100, val_timestamp=50, fmt="USIT",
        )
        self.assertEqual(m.train_set.num_sessions, 2)
        self.assertEqual(m.val_set.num_sessions, 2)
        self.assertEqual(m.test_set.num_sessions, 2)
        self.assertEqual(_split_sids(m.train_set), {"s1", "s2"})
        self.assertEqual(_split_sids(m.val_set), {"s3", "s4"})
        # s5 straddles the cutoff (event at 80) yet lands in test by its last
        # event at 100.
        self.assertEqual(_split_sids(m.test_set), {"s5", "s6"})

    def test_dataframe(self):
        df = pd.DataFrame(self.usit, columns=["user", "session", "item", "time"])
        m = NextItemEvaluation.from_timestamps(
            df, test_timestamp=100, val_timestamp=50, fmt="USIT",
        )
        self.assertEqual(_split_sids(m.train_set), {"s1", "s2"})
        self.assertEqual(_split_sids(m.val_set), {"s3", "s4"})
        self.assertEqual(_split_sids(m.test_set), {"s5", "s6"})

    def test_boundary_equality(self):
        m = NextItemEvaluation.from_timestamps(
            self.usit, test_timestamp=100, val_timestamp=50, fmt="USIT",
        )
        # s3 last_ts == val_timestamp -> val; s5 last_ts == test_timestamp -> test
        self.assertIn("s3", _split_sids(m.val_set))
        self.assertIn("s5", _split_sids(m.test_set))

    def test_no_validation(self):
        m = NextItemEvaluation.from_timestamps(
            self.usit, test_timestamp=100, val_timestamp=None, fmt="USIT",
        )
        self.assertIsNone(m.val_set)
        # train absorbs the middle sessions (last_ts < 100)
        self.assertEqual(_split_sids(m.train_set), {"s1", "s2", "s3", "s4"})
        self.assertEqual(_split_sids(m.test_set), {"s5", "s6"})

    def test_val_ge_test_raises(self):
        with self.assertRaises(ValueError):
            NextItemEvaluation.from_timestamps(
                self.usit, test_timestamp=100, val_timestamp=100, fmt="USIT",
            )

    def test_empty_test_raises(self):
        with self.assertRaises(ValueError):
            NextItemEvaluation.from_timestamps(
                self.usit, test_timestamp=1000, val_timestamp=None, fmt="USIT",
            )

    def test_empty_train_raises(self):
        # test_timestamp below every session's last event -> nothing left for
        # train (all sessions land in test).
        with self.assertRaises(ValueError):
            NextItemEvaluation.from_timestamps(
                self.usit,
                test_timestamp=5,
                val_timestamp=None,
                fmt="USIT",
            )

    def test_empty_val_warns(self):
        # No session ends in [55, 65): train={s1,s2,s3}, test={s4,s5,s6}, val
        # empty -> warn and fall back to no validation set.
        # catch_warnings instead of assertWarns: assertWarns probes
        # __warningregistry__ on every module in sys.modules, which trips
        # transformers 5.x's lazy __getattr__ when model tests ran earlier.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m = NextItemEvaluation.from_timestamps(
                self.usit,
                test_timestamp=65,
                val_timestamp=55,
                fmt="USIT",
            )
        self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught))
        self.assertIsNone(m.val_set)

    def test_verbose(self):
        # Exercise the verbose split-summary branch.
        m = NextItemEvaluation.from_timestamps(
            self.usit,
            test_timestamp=100,
            val_timestamp=50,
            fmt="USIT",
            verbose=True,
        )
        self.assertEqual(m.test_set.num_sessions, 2)

    def test_sit_format(self):
        # SIT: (session, item, timestamp) -- no user column.
        sit = [
            ("s1", "a", 5),
            ("s1", "b", 10),
            ("s2", "a", 20),
            ("s2", "c", 40),
            ("s3", "c", 80),
            ("s3", "b", 100),
        ]
        m = NextItemEvaluation.from_timestamps(
            sit, test_timestamp=100, val_timestamp=None, fmt="SIT",
        )
        self.assertEqual(_split_sids(m.train_set), {"s1", "s2"})
        self.assertEqual(_split_sids(m.test_set), {"s3"})

    def test_sorted_input_no_warning(self):
        # Chronological-within-session input must not trigger the task-01
        # sort-order warning from SequentialDataset.build.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            NextItemEvaluation.from_timestamps(
                self.usit, test_timestamp=100, val_timestamp=50, fmt="USIT",
            )


class TestLeaveLastOut(unittest.TestCase):
    def setUp(self):
        # UIRT: (user, item, rating, timestamp). Rows deliberately unsorted
        # within users. u1 has 4 interactions, u2 has 3, u3 only 2 (dropped).
        self.uirt = [
            ("u1", "c", 1.0, 30),
            ("u1", "a", 1.0, 10),
            ("u2", "b", 1.0, 25),
            ("u1", "d", 1.0, 40),
            ("u2", "a", 1.0, 5),
            ("u1", "b", 1.0, 20),
            ("u2", "c", 1.0, 45),
            ("u3", "a", 1.0, 15),
            ("u3", "b", 1.0, 35),
        ]

    def test_split_sizes_and_users(self):
        # exclude_unknowns=False isolates the split mechanics from the
        # unknown-item filtering done by from_splits.
        m = NextItemEvaluation.leave_last_out(self.uirt, exclude_unknowns=False)
        # kept users: u1 (n=4), u2 (n=3); u3 dropped (< 3 interactions).
        # cumulative splits: train sum(n-2)=3, val sum(n-1)=5, test sum(n)=7
        self.assertEqual(len(m.train_set.uir_tuple[0]), 3)
        self.assertEqual(len(m.val_set.uir_tuple[0]), 5)
        self.assertEqual(len(m.test_set.uir_tuple[0]), 7)
        self.assertEqual(_split_sids(m.train_set), {"u1", "u2"})
        self.assertEqual(_split_sids(m.val_set), {"u1", "u2"})
        self.assertEqual(_split_sids(m.test_set), {"u1", "u2"})

    def test_dataframe(self):
        df = pd.DataFrame(self.uirt, columns=["user", "item", "rating", "time"])
        m = NextItemEvaluation.leave_last_out(df, exclude_unknowns=False)
        ref = NextItemEvaluation.leave_last_out(self.uirt, exclude_unknowns=False)
        for name in ["train_set", "val_set", "test_set"]:
            a, b = getattr(m, name), getattr(ref, name)
            for x, y in zip(a.uir_tuple, b.uir_tuple):
                np.testing.assert_array_equal(x, y)

    def test_exclude_unknowns_default(self):
        # With the default exclude_unknowns=True, val/test items that never
        # appear in train (each user's held-out tail) are filtered out:
        # train has {a, b}; val keeps 4 of 5 rows, test keeps 4 of 7.
        m = NextItemEvaluation.leave_last_out(self.uirt)
        self.assertEqual(len(m.train_set.uir_tuple[0]), 3)
        self.assertEqual(len(m.val_set.uir_tuple[0]), 4)
        self.assertEqual(len(m.test_set.uir_tuple[0]), 4)

    def test_chronological_item_order(self):
        m = NextItemEvaluation.leave_last_out(self.uirt, exclude_unknowns=False)
        # u1's test session must be [a, b, c, d] (sorted by time, not input).
        test = m.test_set
        inv_iid = {v: k for k, v in test.iid_map.items()}
        sid = test.sid_map["u1"]
        items = [inv_iid[test.uir_tuple[1][idx]] for idx in test.sessions[sid]]
        self.assertEqual(items, ["a", "b", "c", "d"])

    def test_too_few_interactions_raises(self):
        with self.assertRaises(ValueError):
            NextItemEvaluation.leave_last_out(self.uirt[-2:])  # only u3

    def test_tied_timestamps_stable(self):
        # a and b share t=10: input order must be preserved on ties.
        uirt = [
            ("u1", "a", 1.0, 10),
            ("u1", "b", 1.0, 10),
            ("u1", "c", 1.0, 20),
        ]
        m = NextItemEvaluation.leave_last_out(uirt, exclude_unknowns=False)
        test = m.test_set
        inv_iid = {v: k for k, v in test.iid_map.items()}
        sid = test.sid_map["u1"]
        items = [inv_iid[test.uir_tuple[1][idx]] for idx in test.sessions[sid]]
        self.assertEqual(items, ["a", "b", "c"])

    def test_no_warning(self):
        # Output is sorted per session; the task-01 warning must not fire.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            NextItemEvaluation.leave_last_out(self.uirt)

    def test_mode_passthrough(self):
        m = NextItemEvaluation.leave_last_out(self.uirt, mode="next")
        self.assertEqual(m.mode, "next")

    def test_verbose(self):
        # Exercise the verbose split-summary branch.
        m = NextItemEvaluation.leave_last_out(self.uirt, verbose=True)
        self.assertEqual(_split_sids(m.test_set), {"u1", "u2"})


class TestGlobalSidMap(unittest.TestCase):
    def test_val_set_shares_global_sid_map(self):
        # The same raw session (user) appears in train/val/test under
        # leave_last_out; its mapped session id must agree across splits.
        uirt = [
            ("u1", "a", 1.0, 10),
            ("u1", "b", 1.0, 20),
            ("u1", "c", 1.0, 30),
            ("u2", "b", 1.0, 15),
            ("u2", "a", 1.0, 25),
            ("u2", "d", 1.0, 35),
        ]
        m = NextItemEvaluation.leave_last_out(uirt, exclude_unknowns=False)
        for raw_sid in ["u1", "u2"]:
            self.assertEqual(m.val_set.sid_map[raw_sid], m.train_set.sid_map[raw_sid])
            self.assertEqual(m.test_set.sid_map[raw_sid], m.train_set.sid_map[raw_sid])


class TestItemFeature(unittest.TestCase):
    """Content (item_feature) support: modalities passed as kwargs must be
    built against the global item-ID map and attached to every split, so
    content-based next-item models (e.g., TIGER) can read
    ``train_set.item_feature.features`` with rows aligned to item indices."""

    def setUp(self):
        self.items = ["a", "b", "c", "d"]
        self.features = np.arange(4 * 3, dtype="float").reshape(4, 3)
        self.uirt = [
            ("u1", "a", 1.0, 10),
            ("u1", "b", 1.0, 20),
            ("u1", "c", 1.0, 30),
            ("u2", "b", 1.0, 15),
            ("u2", "d", 1.0, 25),
            ("u2", "a", 1.0, 35),
        ]

    def _modality(self):
        return FeatureModality(
            features=self.features, ids=self.items, normalized=False
        )

    def test_leave_last_out_attaches_and_aligns(self):
        m = NextItemEvaluation.leave_last_out(
            self.uirt, exclude_unknowns=False, item_feature=self._modality()
        )
        for split in [m.train_set, m.val_set, m.test_set]:
            self.assertIsNotNone(split.item_feature)
        feats = m.train_set.item_feature.features
        # row k of built features == raw features of the item mapped to index k
        for raw_id, mapped_idx in m.global_iid_map.items():
            np.testing.assert_array_equal(
                feats[mapped_idx], self.features[self.items.index(raw_id)]
            )

    def test_from_splits_attaches(self):
        usit = [(u, u, i, t) for u, i, _, t in self.uirt]
        m = NextItemEvaluation.from_splits(
            train_data=usit[:4],
            test_data=usit[4:],
            fmt="USIT",
            item_feature=self._modality(),
        )
        self.assertIsNotNone(m.train_set.item_feature)
        self.assertIsNotNone(m.test_set.item_feature)


if __name__ == "__main__":
    unittest.main()
