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

import time
import warnings
from collections import OrderedDict, defaultdict
from itertools import islice

import numpy as np
from tqdm.auto import tqdm

from ..data import SequentialDataset
from ..experiment.result import Result
from ..models import NextItemRecommender, Recommender, SemanticIDMixin
from ..metrics import Recall, NDCG
from ..metrics.ranking import SCORE_BASED_METRICS
from ..utils import validate_format
from ..utils.common import df_to_tuples
from . import BaseMethod

EVALUATION_MODES = frozenset([
    "last",
    "next",
])


def _semantic_metrics(model, metrics, enabled):
    if not enabled or not isinstance(model, SemanticIDMixin):
        return []
    return [mt for mt in metrics if type(mt) in (Recall, NDCG)
            and isinstance(mt.k, (int, np.integer)) and mt.k > 0]


def _semantic_metric_scores(predictions, target_sid, group_sizes, metrics):
    """SID matching and uniform expected item credit after compaction."""
    seen = set()
    sid_rank = None
    expanded_before = 0
    target_before = 0
    for row in predictions.tolist():
        sid = tuple(row)
        if sid not in group_sizes or sid in seen:
            continue
        if sid == target_sid:
            sid_rank = len(seen)
            target_before = expanded_before
        seen.add(sid)
        expanded_before += group_sizes[sid]

    values = []
    size = group_sizes[target_sid]
    for view in ("SID", "CCE"):
        for metric in metrics:
            if sid_rank is None:
                value = 0.0
            elif view == "SID":
                value = float(sid_rank < metric.k)
                if type(metric) is NDCG:
                    value /= np.log2(sid_rank + 2)
            else:
                included = min(size, max(0, metric.k - target_before))
                if type(metric) is Recall:
                    value = included / size
                else:
                    positions = target_before + np.arange(included) + 2
                    value = float(np.sum(1.0 / np.log2(positions)) / size)
            values.append(value)
    return values, len(seen)


def ranking_eval(
    model,
    metrics,
    train_set,
    test_set,
    user_based=False,
    exclude_unknowns=True,
    mode="last",
    verbose=False,
    semantic_id_metrics=False,
    batch_size=256,
):
    """Evaluate model on provided ranking metrics.

    Parameters
    ----------
    model: :obj:`cornac.models.NextItemRecommender`, required
        NextItemRecommender model to be evaluated.

    metrics: :obj:`iterable`, required
        List of rating metrics :obj:`cornac.metrics.RankingMetric`.

    train_set: :obj:`cornac.data.SequentialDataset`, required
        SequentialDataset to be used for model training. This will be used to exclude
        observations already appeared during training.

    test_set: :obj:`cornac.data.SequentialDataset`, required
        SequentialDataset to be used for evaluation.

    exclude_unknowns: bool, optional, default: True
        Ignore unknown users and items during evaluation.

    verbose: bool, optional, default: False
        Output evaluation progress.

    semantic_id_metrics: bool, optional, default: False
        Set True to add SID and CCE views for finite-K Recall/NDCG on
        SemanticIDMixin models.
        Returned lists contain ordinary metrics first, then supported SID metrics,
        then supported CCE metrics, in the requested metric order within each view.

    batch_size: int, optional, default: 256
        Number of queries scored together for models that override
        :meth:`cornac.models.NextItemRecommender.score_batch`, or, with
        Semantic ID metrics, ``SemanticIDMixin._score_batch_with_semantic_ids``.

    Returns
    -------
    res: (List, List)
        Tuple of two lists:
         - average result for each of the metrics
         - average result per user for each of the metrics

    """

    if len(metrics) == 0:
        return [], []

    # AUC and MAP read the scores; any other metric with k=-1 needs the full ranking
    rank_ks = [m.k for m in metrics if not isinstance(m, SCORE_BASED_METRICS)]
    max_k = max(rank_ks) if rank_ks and min(rank_ks) > 0 else -1

    semantic_metrics = _semantic_metrics(model, metrics, semantic_id_metrics)
    if isinstance(model, SemanticIDMixin) and not semantic_id_metrics:
        warnings.warn("Semantic ID metrics are disabled; reporting ordinary item metrics only.")
    result_count = len(metrics) + 2 * len(semantic_metrics)
    avg_results = []
    session_results = [defaultdict(list) for _ in range(result_count)]
    user_results = [defaultdict(list) for _ in range(result_count)]
    short_queries = 0
    if semantic_metrics:
        catalog = np.asarray(model.semantic_id_catalog())
        if (catalog.ndim != 2 or catalog.shape[0] != model.total_items or
                catalog.shape[1] == 0 or not np.issubdtype(catalog.dtype, np.integer)):
            raise ValueError("semantic_id_catalog must be an integer array (total_items, SID_length)")
        candidate_count = train_set.num_items if exclude_unknowns else test_set.num_items
        group_sizes = defaultdict(int)
        for row in catalog[:candidate_count]:
            group_sizes[tuple(row)] += 1
        max_cutoff = max(mt.k for mt in semantic_metrics)

    num_items = test_set.num_items
    num_candidates = min(train_set.num_items, num_items) if exclude_unknowns else num_items
    # ground-truth positives and negatives together always cover every candidate item
    item_indices = np.arange(num_candidates, dtype=np.intp)
    no_items = np.empty(0, dtype=np.intp)
    user_indices, item_ids = test_set.uir_tuple[:2]
    # test items are plain integer indices, so each query has a single positive item
    single_items = isinstance(item_ids, np.ndarray) and item_ids.dtype.kind in "iu"

    def ground_truth(test_pos_items):
        if single_items and 0 <= test_pos_items < num_items:
            if test_pos_items >= num_candidates:
                return no_items.copy(), item_indices.copy()
            return (item_indices[test_pos_items:test_pos_items + 1],
                    np.concatenate((item_indices[:test_pos_items], item_indices[test_pos_items + 1:])))
        # general case (e.g. several positives): build binary masks
        u_gt_pos_mask = np.zeros(num_items, dtype="int")
        u_gt_pos_mask[test_pos_items] = 1
        u_gt_neg_mask = np.ones(num_items, dtype="int")
        u_gt_neg_mask[test_pos_items] = 0
        return (np.nonzero(u_gt_pos_mask[:num_candidates])[0],
                np.nonzero(u_gt_neg_mask[:num_candidates])[0])

    rank = model.rank_with_semantic_ids if semantic_metrics else model.rank
    results = user_results if user_based else session_results
    sessions = test_set.sessions
    session_indices = test_set.session_indices
    extra_data = test_set.extra_data
    next_mode = mode == "next"

    if semantic_metrics:
        batched = (
            type(model)._score_batch_with_semantic_ids
            is not SemanticIDMixin._score_batch_with_semantic_ids
            and type(model).rank_with_semantic_ids
            is SemanticIDMixin.rank_with_semantic_ids
        )
    else:
        batched = (
            isinstance(model, NextItemRecommender)
            and type(model).score_batch is not NextItemRecommender.score_batch
            and type(model).rank is Recommender.rank
        )

    user_sessions = defaultdict(list)
    session_ids = []

    def queries():
        # iterate sessions in their stored order, as test_set.si_iter(batch_size=1) does
        for sid, mapped_ids in tqdm(
            zip(np.array(list(sessions.keys())), sessions.values()),
            total=len(sessions),
            desc="Ranking",
            disable=not verbose,
            miniters=100,
        ):
            if len(mapped_ids) < 2:  # exclude all session with size smaller than 2
                continue
            session_items = [item_ids[i] for i in mapped_ids]
            user_idx = user_indices[mapped_ids[0]]
            if user_based:
                user_sessions[user_idx].append(sid)
            session_ids.append(sid)
            key = user_idx if user_based else sid

            start_pos = 1 if next_mode else len(session_items) - 1
            for test_pos in range(start_pos, len(session_items), 1):
                yield (
                    key,
                    session_items[test_pos],
                    user_idx,
                    session_items[:test_pos],
                    mapped_ids[:test_pos],
                )

    def ranked_queries():
        query_iter = queries()
        if not batched:
            for query in query_iter:
                _, _, user_idx, history_items, history_mapped_ids = query
                predictions = rank(
                    user_idx,
                    item_indices,
                    k=max_k,
                    history_items=history_items,
                    history_mapped_ids=history_mapped_ids,
                    sessions=sessions,
                    session_indices=session_indices,
                    extra_data=extra_data,
                )
                yield query, predictions
            return
        score_batch = (
            model._score_batch_with_semantic_ids
            if semantic_metrics
            else model.score_batch
        )
        while chunk := list(islice(query_iter, batch_size)):
            _, _, chunk_users, chunk_histories, chunk_mapped_ids = zip(*chunk)
            chunk_scores = score_batch(
                list(chunk_users),
                list(chunk_histories),
                history_mapped_ids=list(chunk_mapped_ids),
                sessions=sessions,
                session_indices=session_indices,
                extra_data=extra_data,
            )
            if semantic_metrics:
                chunk_scores, chunk_ids = chunk_scores
            for i, (query, row) in enumerate(zip(chunk, chunk_scores)):
                predictions = model._rank_from_scores(row, item_indices, k=max_k)
                if semantic_metrics:
                    predictions += (chunk_ids[i],)
                yield query, predictions

    for (key, test_pos_items, *_), predictions in ranked_queries():
        u_gt_pos_items, u_gt_neg_items = ground_truth(test_pos_items)
        item_rank, item_scores = predictions[:2]
        scores = [
            mt.compute(
                gt_pos=u_gt_pos_items,
                gt_neg=u_gt_neg_items,
                pd_rank=item_rank,
                pd_scores=item_scores,
                item_indices=item_indices,
            )
            for mt in metrics
        ]
        if semantic_metrics:
            semantic_ids = np.asarray(predictions[2])
            if (semantic_ids.ndim != 2 or semantic_ids.shape[1] != catalog.shape[1] or
                    not np.issubdtype(semantic_ids.dtype, np.integer)):
                raise ValueError("predicted Semantic IDs must be an integer array (n_predictions, SID_length)")
            if len(u_gt_pos_items):
                extra_scores, distinct_count = _semantic_metric_scores(
                    semantic_ids, tuple(catalog[test_pos_items]), group_sizes, semantic_metrics)
            else:
                extra_scores = [0.0] * (2 * len(semantic_metrics))
                distinct_count = len({tuple(row) for row in semantic_ids if tuple(row) in group_sizes})
            scores.extend(extra_scores)
            short_queries += distinct_count < max_cutoff
        for result, mt_score in zip(results, scores):
            result[key].append(mt_score)

    if short_queries:
        warnings.warn(
            f"{short_queries} evaluation queries returned fewer than {max_cutoff} "
            "valid distinct Semantic IDs; SID/CCE metrics use the available predictions "
            "without increasing the decoding budget.")

    # avg results of ranking metrics
    user_ids = list(user_sessions.keys())
    for i in range(result_count):
        if user_based:
            user_avg_results = [np.mean(user_results[i][user_idx]) for user_idx in user_ids]
            avg_results.append(np.mean(user_avg_results))
        else:
            # every evaluated session has scores, stored in session_ids order
            session_result = [score for scores in session_results[i].values() for score in scores]
            avg_results.append(np.mean(session_result))
    return avg_results, user_results


class NextItemEvaluation(BaseMethod):
    """Next Item Recommendation Evaluation method

    Parameters
    ----------
    data: list, required
        Raw preference data in the tuple format [(user_id, sessions)].

    test_size: float, optional, default: 0.2
        The proportion of the test set, \
        if > 1 then it is treated as the size of the test set.

    val_size: float, optional, default: 0.0
        The proportion of the validation set, \
        if > 1 then it is treated as the size of the validation set.

    fmt: str, default: 'SIT'
        Format of the input data. Currently, we are supporting:

        'SIT': Session, Item, Timestamp
        'USIT': User, Session, Item, Timestamp
        'SITJson': Session, Item, Timestamp, Json
        'USITJson': User, Session, Item, Timestamp, Json

    seed: int, optional, default: None
        Random seed for reproducibility.

    mode: str, optional, default: 'last'
        Evaluation mode is either 'next' or 'last'.
        If 'last', only evaluate the last item.
        If 'next', evaluate every next item in the sequence,

    exclude_unknowns: bool, optional, default: True
        If `True`, unknown items will be ignored during model evaluation.

    verbose: bool, optional, default: False
        Output running log.

    semantic_id_metrics: bool, optional, default: False
        Set True for models implementing :class:`cornac.models.SemanticIDMixin`
        to report ``SID-Recall@K``, ``SID-NDCG@K``, ``CCE-Recall@K`` and
        ``CCE-NDCG@K`` for requested finite-K Recall/NDCG metrics. Ordinary item
        metrics retain their existing names and model resolution policy. Other
        metrics and non-SID models still run their ordinary item evaluation.
        False reports ordinary item metrics only and warns for SID models.

    Notes
    -----
    **Semantic IDs.** Full IDs include disambiguating suffixes. Invalid and
    repeated predictions are removed before computing compact SID ranks. CCE
    expands each surviving ID to its admitted item bucket and averages item
    Recall/NDCG under uniform order within each bucket. Thus CCE is expected
    item performance, while ordinary metrics evaluate the model's actual item
    ranking. Candidate filtering also restricts bucket sizes. Predictions are
    obtained once per query for all views; configured decoding budgets stay
    unchanged, with one warning per split when distinct valid IDs fall below
    the largest supported cutoff. No ungenerated candidates are added.

    **Item content.** Modalities (e.g.,
    ``item_feature=FeatureModality(features=..., ids=...)``) can be passed as
    keyword arguments to the constructor or any of the class-method builders
    (:meth:`from_splits`, :meth:`from_timestamps`, :meth:`leave_last_out`).
    They are built against the global item-ID map and attached to all splits,
    so content-based next-item models (e.g., TIGER) can read
    ``train_set.item_feature.features`` with rows aligned to item indices.

    **Data splitting.** Ratio-based splitting (inherited from
    :obj:`BaseMethod`) and per-user leave-last-out both leak future
    information into training: a random split trains on interactions that
    postdate the test items, while leave-last-out places each user's held-out
    item at a different absolute time, so training on one user includes other
    users' later interactions (popularity drift then distorts results). The
    recommended protocol is a single global temporal cutoff; use
    :meth:`from_timestamps` for a leakage-free, session-level split.
    Per-user leave-last-out remains available via :meth:`leave_last_out`
    for comparability with published results.

    """

    def __init__(
        self,
        data=None,
        test_size=0.2,
        val_size=0.0,
        fmt="SIT",
        seed=None,
        mode="last",
        exclude_unknowns=True,
        verbose=False,
        semantic_id_metrics=False,
        **kwargs,
    ):
        self.semantic_id_metrics = semantic_id_metrics
        super().__init__(
            data=data,
            data_size=0 if data is None else len(data),
            test_size=test_size,
            val_size=val_size,
            fmt=fmt,
            seed=seed,
            exclude_unknowns=exclude_unknowns,
            verbose=verbose,
            mode=mode,
            **kwargs,
        )
        
        if mode not in EVALUATION_MODES:
            raise ValueError(f"{mode} is not supported. ({EVALUATION_MODES})")
            
        self.mode = mode
        self.global_sid_map = kwargs.get("global_sid_map", OrderedDict())

    def _build_datasets(self, train_data, test_data, val_data=None):
        self.train_set = SequentialDataset.build(
            data=train_data,
            fmt=self.fmt,
            global_uid_map=self.global_uid_map,
            global_iid_map=self.global_iid_map,
            global_sid_map=self.global_sid_map,
            seed=self.seed,
            exclude_unknowns=False,
        )
        if self.verbose:
            print("---")
            print("Training data:")
            print("Number of users = {}".format(self.train_set.num_users))
            print("Number of items = {}".format(self.train_set.num_items))
            print("Number of sessions = {}".format(self.train_set.num_sessions))

        self.test_set = SequentialDataset.build(
            data=test_data,
            fmt=self.fmt,
            global_uid_map=self.global_uid_map,
            global_iid_map=self.global_iid_map,
            global_sid_map=self.global_sid_map,
            seed=self.seed,
            exclude_unknowns=self.exclude_unknowns,
        )
        if self.verbose:
            print("---")
            print("Test data:")
            print("Number of users = {}".format(len(self.test_set.uid_map)))
            print("Number of items = {}".format(len(self.test_set.iid_map)))
            print("Number of sessions = {}".format(self.test_set.num_sessions))
            print("Number of unknown users = {}".format(self.test_set.num_users - self.train_set.num_users))
            print("Number of unknown items = {}".format(self.test_set.num_items - self.train_set.num_items))

        if val_data is not None and len(val_data) > 0:
            self.val_set = SequentialDataset.build(
                data=val_data,
                fmt=self.fmt,
                global_uid_map=self.global_uid_map,
                global_iid_map=self.global_iid_map,
                global_sid_map=self.global_sid_map,
                seed=self.seed,
                exclude_unknowns=self.exclude_unknowns,
            )
            if self.verbose:
                print("---")
                print("Validation data:")
                print("Number of users = {}".format(len(self.val_set.uid_map)))
                print("Number of items = {}".format(len(self.val_set.iid_map)))
                print("Number of sessions = {}".format(self.val_set.num_sessions))

        self.total_sessions = 0 if self.val_set is None else self.val_set.num_sessions
        self.total_sessions += self.test_set.num_sessions + self.train_set.num_sessions
        if self.verbose:
            print("---")
            print("Total users = {}".format(self.total_users))
            print("Total items = {}".format(self.total_items))
            print("Total sessions = {}".format(self.total_sessions))

    @staticmethod
    def eval(
        model,
        train_set,
        test_set,
        exclude_unknowns,
        ranking_metrics,
        user_based=False,
        verbose=False,
        mode="last",
        semantic_id_metrics=False,
        **kwargs,
    ):
        metric_avg_results = OrderedDict()
        metric_user_results = OrderedDict()

        avg_results, user_results = ranking_eval(
            model=model,
            metrics=ranking_metrics,
            train_set=train_set,
            test_set=test_set,
            user_based=user_based,
            exclude_unknowns=exclude_unknowns,
            mode=mode,
            verbose=verbose,
            semantic_id_metrics=semantic_id_metrics,
        )

        names = [mt.name for mt in ranking_metrics]
        semantic_metrics = _semantic_metrics(model, ranking_metrics, semantic_id_metrics)
        names.extend(f"{view}-{mt.name}" for view in ("SID", "CCE") for mt in semantic_metrics)
        for i, name in enumerate(names):
            metric_avg_results[name] = avg_results[i]
            metric_user_results[name] = user_results[i]

        return Result(model.name, metric_avg_results, metric_user_results)

    def evaluate(self, model, metrics, user_based, show_validation=True):
        """Evaluate given models according to given metrics. Supposed to be called by Experiment.

        Parameters
        ----------
        model: :obj:`cornac.models.NextItemRecommender`
            NextItemRecommender model to be evaluated.

        metrics: :obj:`iterable`
            List of metrics.

        user_based: bool, required
            Evaluation strategy for the rating metrics. Whether results
            are averaging based on number of users or number of ratings.

        show_validation: bool, optional, default: True
            Whether to show the results on validation set (if exists).

        Returns
        -------
        res: :obj:`cornac.experiment.Result`
        """
        base_model = getattr(model, "model", None)
        if not isinstance(model, NextItemRecommender) and not isinstance(
            base_model, NextItemRecommender
        ):
            raise ValueError("model must be a NextItemRecommender but '%s' is provided" % type(model))

        if self.train_set is None:
            raise ValueError("train_set is required but None!")
        if self.test_set is None:
            raise ValueError("test_set is required but None!")

        self._reset()

        ###########
        # FITTING #
        ###########
        if self.verbose:
            print("\n[{}] Training started!".format(model.name))

        start = time.time()
        model.fit(self.train_set, self.val_set)
        train_time = time.time() - start

        ##############
        # EVALUATION #
        ##############
        if self.verbose:
            print("\n[{}] Evaluation started!".format(model.name))

        rating_metrics, ranking_metrics = self.organize_metrics(metrics)
        if len(rating_metrics) > 0:
            warnings.warn("NextItemEvaluation only supports ranking metrics. The given rating metrics {} will be ignored!".format([mt.name for mt in rating_metrics]))

        start = time.time()
        model.transform(self.test_set)
        test_result = self.eval(
            model=model,
            train_set=self.train_set,
            test_set=self.test_set,
            val_set=self.val_set,
            exclude_unknowns=self.exclude_unknowns,
            ranking_metrics=ranking_metrics,
            user_based=user_based,
            mode=self.mode,
            verbose=self.verbose,
            semantic_id_metrics=self.semantic_id_metrics,
        )
        test_time = time.time() - start
        test_result.metric_avg_results["Train (s)"] = train_time
        test_result.metric_avg_results["Test (s)"] = test_time

        val_result = None
        if show_validation and self.val_set is not None:
            start = time.time()
            model.transform(self.val_set)
            val_result = self.eval(
                model=model,
                train_set=self.train_set,
                test_set=self.val_set,
                val_set=None,
                exclude_unknowns=self.exclude_unknowns,
                ranking_metrics=ranking_metrics,
                user_based=user_based,
                mode=self.mode,
                verbose=self.verbose,
                semantic_id_metrics=self.semantic_id_metrics,
            )
            val_time = time.time() - start
            val_result.metric_avg_results["Time (s)"] = val_time

        return test_result, val_result

    @classmethod
    def from_splits(
        cls,
        train_data,
        test_data,
        val_data=None,
        fmt="SIT",
        exclude_unknowns=False,
        seed=None,
        verbose=False,
        **kwargs,
    ):
        """Constructing evaluation method given data.

        Parameters
        ----------
        train_data: array-like
            Training data

        test_data: array-like
            Test data

        val_data: array-like, optional, default: None
            Validation data

        fmt: str, default: 'SIT'
            Format of the input data. Currently, we are supporting:

            'SIT': Session, Item, Timestamp
            'USIT': User, Session, Item, Timestamp
            'SITJson': Session, Item, Timestamp, Json
            'USITJson': User, Session, Item, Timestamp, Json

        rating_threshold: float, default: 1.0
            Threshold to decide positive or negative preferences.

        exclude_unknowns: bool, default: False
            Whether to exclude unknown users/items in evaluation.

        seed: int, optional, default: None
            Random seed for reproduce the splitting.

        verbose: bool, default: False
            The verbosity flag.

        Returns
        -------
        method: :obj:`<cornac.eval_methods.NextItemEvaluation>`
            Evaluation method object.

        """
        method = cls(
            fmt=fmt,
            exclude_unknowns=exclude_unknowns,
            seed=seed,
            verbose=verbose,
            **kwargs,
        )

        return method.build(
            train_data=train_data,
            test_data=test_data,
            val_data=val_data,
        )

    @classmethod
    def from_timestamps(
        cls,
        data,
        test_timestamp,
        val_timestamp=None,
        fmt="USIT",
        exclude_unknowns=True,
        mode="last",
        seed=None,
        verbose=False,
        **kwargs,
    ):
        """Constructing evaluation method by a global temporal split.

        Sessions are split by a single global time horizon so that no
        training session is evaluated against future information shared across
        users. This is the leakage-free protocol recommended by the
        offline-evaluation literature (see Notes).

        Parameters
        ----------
        data: list or DataFrame, required
            Raw preference data in the tuple format given by `fmt`.
            A pandas or polars DataFrame also works: its columns are read in `fmt`
            order, not by name.

        test_timestamp: float, required
            Absolute timestamp (same unit as the timestamps in `data`) marking
            the start of the test period. Sessions whose last event is at or
            after this timestamp form the test set.

        val_timestamp: float, optional, default: None
            Absolute timestamp marking the start of the validation period. If
            None, no validation set is created and the training set absorbs
            everything before `test_timestamp`. Must be strictly smaller than
            `test_timestamp`.

        fmt: str, default: 'USIT'
            Format of the input data. Currently, we are supporting:

            'SIT': Session, Item, Timestamp
            'USIT': User, Session, Item, Timestamp
            'SITJson': Session, Item, Timestamp, Json
            'USITJson': User, Session, Item, Timestamp, Json

        exclude_unknowns: bool, optional, default: True
            Whether to exclude unknown users/items in evaluation.

        mode: str, optional, default: 'last'
            Evaluation mode is either 'next' or 'last'.
            If 'last', only evaluate the last item.
            If 'next', evaluate every next item in the sequence.

        seed: int, optional, default: None
            Random seed for reproducibility.

        verbose: bool, optional, default: False
            The verbosity flag.

        Returns
        -------
        method: :obj:`<cornac.eval_methods.NextItemEvaluation>`
            Evaluation method object.

        Notes
        -----
        Sessions are atomic: each session is assigned to exactly one split by
        the timestamp of its **last event** ``last_ts = max(t of session)``:

        - train: ``last_ts < val_timestamp``
        - val:   ``val_timestamp <= last_ts < test_timestamp``
        - test:  ``last_ts >= test_timestamp``

        ``>=`` goes to the later split (same convention as
        :obj:`cornac.eval_methods.TimestampSplit`). With
        ``val_timestamp=None``, train is ``last_ts < test_timestamp``.

        Assigning whole sessions by last event keeps sessions intact (an
        interaction-level cutoff would truncate straddling sessions), bounding
        residual leakage by session length (Hidasi & Czapp, RecSys 2023).
        Rows keep their original relative order within each partition, as
        required by :obj:`cornac.data.SequentialDataset.build`.

        References
        ----------
        Meng et al. (2020). Exploring Data Splitting Strategies for the
        Evaluation of Recommendation Models. RecSys 2020.

        Ji et al. (2023). A Critical Study on Data Leakage in Recommender
        System Offline Evaluation. ACM TOIS 2023.

        Hidasi & Czapp (2023). Widespread Flaws in Offline Evaluation of
        Recommender Systems. RecSys 2023.

        """
        fmt = validate_format(fmt, ["SIT", "USIT", "SITJson", "USITJson"])
        data = df_to_tuples(data)

        if val_timestamp is not None and val_timestamp >= test_timestamp:
            raise ValueError(
                "val_timestamp ({}) must be strictly smaller than "
                "test_timestamp ({}).".format(val_timestamp, test_timestamp)
            )

        sid_pos = 1 if fmt in ["USIT", "USITJson"] else 0
        ts_pos = 3 if fmt in ["USIT", "USITJson"] else 2

        # Pass 1: last event timestamp per session.
        last_ts = {}
        for tup in data:
            sid = tup[sid_pos]
            t = float(tup[ts_pos])
            if sid not in last_ts or t > last_ts[sid]:
                last_ts[sid] = t

        # Pass 2: route tuples, preserving original relative order.
        train_data, val_data, test_data = [], [], []
        for tup in data:
            ts = last_ts[tup[sid_pos]]
            if ts >= test_timestamp:
                test_data.append(tup)
            elif val_timestamp is not None and ts >= val_timestamp:
                val_data.append(tup)
            else:
                train_data.append(tup)

        if len(train_data) == 0:
            raise ValueError(
                "Empty train partition: no session ends before the cutoff "
                "({}).".format(test_timestamp if val_timestamp is None else val_timestamp)
            )
        if len(test_data) == 0:
            raise ValueError(
                "Empty test partition: no session ends at or after "
                "test_timestamp ({}).".format(test_timestamp)
            )
        if val_timestamp is not None and len(val_data) == 0:
            warnings.warn(
                "Empty validation partition: no session ends in "
                "[{}, {}). Proceeding with no validation set.".format(
                    val_timestamp, test_timestamp
                )
            )
            val_data = None

        if verbose:
            def _n_sessions(part):
                return len({tup[sid_pos] for tup in part}) if part else 0

            print("---")
            print("Global temporal split:")
            print(
                "Train: {} sessions, {} interactions".format(
                    _n_sessions(train_data), len(train_data)
                )
            )
            print(
                "Val: {} sessions, {} interactions".format(
                    _n_sessions(val_data), len(val_data) if val_data else 0
                )
            )
            print(
                "Test: {} sessions, {} interactions".format(
                    _n_sessions(test_data), len(test_data)
                )
            )

        return cls.from_splits(
            train_data=train_data,
            test_data=test_data,
            val_data=val_data,
            fmt=fmt,
            exclude_unknowns=exclude_unknowns,
            seed=seed,
            verbose=verbose,
            mode=mode,
            **kwargs,
        )

    @classmethod
    def leave_last_out(
        cls,
        data,
        fmt="UIRT",
        exclude_unknowns=True,
        mode="last",
        seed=None,
        verbose=False,
        **kwargs,
    ):
        """Constructing evaluation method by per-user leave-last-out.

        Each user's interactions are sorted chronologically and treated as one
        session (session id = user id). The last item is held out for testing
        and the second-to-last for validation — the common protocol in the
        sequential recommendation literature (SASRec, BERT4Rec, ...).

        Parameters
        ----------
        data: list or DataFrame, required
            Raw preference data in the quadruplet format
            [(user_id, item_id, rating, timestamp)]. Ratings are ignored
            (implicit next-item feedback). A pandas or polars DataFrame also works: its
            columns are read in `fmt` order, not by name.

        fmt: str, default: 'UIRT'
            Format of the input data. Only 'UIRT' is supported.

        exclude_unknowns: bool, optional, default: True
            Whether to exclude unknown users/items in evaluation.

        mode: str, optional, default: 'last'
            Evaluation mode is either 'next' or 'last'.
            If 'last', only evaluate the last item.
            If 'next', evaluate every next item in the sequence.

        seed: int, optional, default: None
            Random seed for reproducibility.

        verbose: bool, optional, default: False
            The verbosity flag.

        Returns
        -------
        method: :obj:`<cornac.eval_methods.NextItemEvaluation>`
            Evaluation method object.

        Notes
        -----
        Per user (chronological, stable sort — tied timestamps keep input
        order), with cumulative sequences:

        - train: ``seq[:-2]``
        - val:   ``seq[:-1]`` (target = second-to-last item)
        - test:  ``seq`` (target = last item)

        Users with fewer than 3 interactions are dropped from all splits.

        This protocol leaks future information across users: each held-out
        item sits at a different absolute time, so training includes other
        users' later interactions (Ji et al., A Critical Study on Data
        Leakage in Recommender System Offline Evaluation, ACM TOIS 2023).
        It is provided for comparability with published results; prefer
        :meth:`from_timestamps` for a leakage-free protocol.

        """
        fmt = validate_format(fmt, ["UIRT"])
        data = df_to_tuples(data)

        by_user = OrderedDict()
        for u, i, _, t in data:
            by_user.setdefault(u, []).append((float(t), i, t))

        train_data, val_data, test_data = [], [], []
        n_skipped = 0
        for u, events in by_user.items():
            if len(events) < 3:
                n_skipped += 1
                continue
            events.sort(key=lambda x: x[0])
            seq = [(u, u, i, t) for _, i, t in events]
            train_data.extend(seq[:-2])
            val_data.extend(seq[:-1])
            test_data.extend(seq)

        if len(train_data) == 0:
            raise ValueError(
                "Empty train set: no user has at least 3 interactions."
            )

        if verbose:
            print("---")
            print("Leave-last-out split (user = session):")
            print(
                "{} users kept, {} users with < 3 interactions dropped".format(
                    len(by_user) - n_skipped, n_skipped
                )
            )

        return cls.from_splits(
            train_data=train_data,
            test_data=test_data,
            val_data=val_data,
            fmt="USIT",
            exclude_unknowns=exclude_unknowns,
            seed=seed,
            verbose=verbose,
            mode=mode,
            **kwargs,
        )
