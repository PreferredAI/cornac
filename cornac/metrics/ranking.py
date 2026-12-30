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

import numpy as np


class RankingMetric:
    """Ranking Metric.

    Attributes
    ----------
    type: string, value: 'ranking'
        Type of the metric, e.g., "ranking", "rating".

    name: string, default: None
        Name of the measure.

    k: int or list, optional, default: -1 (all)
        The number of items in the top@k list.
        If None, all items will be considered.

    """

    def __init__(self, name=None, k=-1, higher_better=True):
        assert hasattr(k, "__len__") or k == -1 or k > 0

        self.type = "ranking"
        self.name = name
        self.k = k
        self.higher_better = higher_better

    def compute(self, **kwargs):
        raise NotImplementedError()


class NDCG(RankingMetric):
    """Normalized Discount Cumulative Gain.

    Parameters
    ----------
    k: int or list, optional, default: -1 (all)
        The number of items in the top@k list.
        If None, all items will be considered.

    References
    ----------
    https://en.wikipedia.org/wiki/Discounted_cumulative_gain

    """

    def __init__(self, k=-1):
        RankingMetric.__init__(self, name="NDCG@{}".format(k), k=k)

    @staticmethod
    def dcg_score(gt_pos, pd_rank, k=-1):
        """Compute Discounted Cumulative Gain score.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        k: int, optional, default: -1 (all)
            The number of items in the top@k list.
            If None, all items will be considered.

        Returns
        -------
        dcg: A scalar
            Discounted Cumulative Gain score.

        """
        if k > 0:
            truncated_pd_rank = pd_rank[:k]
        else:
            truncated_pd_rank = pd_rank

        ranked_scores = np.isin(truncated_pd_rank, gt_pos).astype(int)
        gain = 2**ranked_scores - 1
        discounts = np.log2(np.arange(len(ranked_scores)) + 2)

        return np.sum(gain / discounts)

    def compute(self, gt_pos, pd_rank, **kwargs):
        """Compute Normalized Discounted Cumulative Gain score.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        **kwargs: For compatibility

        Returns
        -------
        ndcg: A scalar
            Normalized Discounted Cumulative Gain score.

        """
        dcg = self.dcg_score(gt_pos, pd_rank, self.k)
        n_pos = min(len(gt_pos), self.k) if self.k > 0 else len(gt_pos)
        idcg = np.sum(1 / np.log2(np.arange(n_pos) + 2))
        ndcg = dcg / idcg

        return ndcg


class SignedNDCG(RankingMetric):
    r"""Signed Normalized Discount Cumulative Gain.

    Signed NDCG extends NDCG to feedback with explicit negatives. A positive item in
    the top@k list adds its discounted gain, an explicit negative item subtracts
    ``gamma`` times its discounted gain, and an unlabeled item adds nothing:

    .. math::
        \mathrm{sDCG@k} = \sum_{r=1}^{k}
        \frac{\mathbb{1}[i_r \in P] - \gamma \, \mathbb{1}[i_r \in N]}{\log_2(r + 1)}

    The score is normalized by the ideal DCG of the positive items alone,
    ``sum(1 / log2(r + 1) for r in 1..min(|P|, k))``. This equals the DCG of the
    ideal list that ranks the positives first and the explicit negatives last
    whenever the user has at least ``k`` candidate items that are not explicit
    negatives, since no explicit negative then has to appear in the ideal top@k.
    With no explicit negatives it equals :class:`NDCG`.

    The score is at most 1 but is not confined to [-1, 1]: at the same rank, one
    explicit negative cancels ``gamma`` positives. The lowest value for a user is
    ``-gamma * sum(1 / log2(r + 1) for r in 1..min(|N|, k))`` divided by the ideal
    DCG of the positives, about -7.04 for ``k=20``, ``gamma=1`` and one positive, so
    users with few positives and many explicit negatives weigh more on the mean.
    Report the mean together with the fraction of users below -1 and a lower-tail
    quantile, and state ``k``, ``gamma`` and which users are evaluated (in the
    reference paper, users with at least one positive and one explicit negative).

    The ranking evaluation of
    :class:`~cornac.eval_methods.BaseMethod` passes the test items rated below
    ``rating_threshold`` as explicit negatives.

    Parameters
    ----------
    k: int, optional, default: 20
        The number of items in the top@k list. Must be a positive integer.

    gamma: float, optional, default: 1.0
        Weight of an explicit negative item relative to a positive item.
        Must be finite and non-negative.

    References
    ----------
    Sign-aware Recommendation Needs Sign-aware Evaluation.
    NeurIPS 2026, Evaluations & Datasets Track. https://arxiv.org/abs/2609.33346

    """

    def __init__(self, k=20, gamma=1.0):
        if not (isinstance(k, (int, np.integer)) and not isinstance(k, bool) and k > 0):
            raise ValueError("k must be a positive integer")
        if not (
            isinstance(gamma, (int, float))
            and not isinstance(gamma, bool)
            and 0 <= gamma < np.inf
        ):
            raise ValueError("gamma must be a finite non-negative number")
        RankingMetric.__init__(self, name="SignedNDCG@{}".format(k), k=int(k))
        self.gamma = float(gamma)

    def compute(self, gt_pos, pd_rank, gt_explicit_neg=None, **kwargs):
        """Compute Signed Normalized Discounted Cumulative Gain score.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        gt_explicit_neg: Numpy array, optional, default: None
            Vector of explicit negative items, e.g., items rated below the
            rating threshold. If None, no item is treated as an explicit negative.

        **kwargs: For compatibility

        Returns
        -------
        sndcg: A scalar
            Signed Normalized Discounted Cumulative Gain score, 0 when there is no
            positive item.

        """
        truncated_pd_rank = pd_rank[: self.k]
        neg = [] if gt_explicit_neg is None else gt_explicit_neg
        gain = np.isin(truncated_pd_rank, gt_pos).astype(float) - self.gamma * (
            np.isin(truncated_pd_rank, neg) & ~np.isin(truncated_pd_rank, gt_pos)
        ).astype(float)
        sdcg = np.sum(gain / np.log2(np.arange(len(gain)) + 2))
        n_ideal = min(len(gt_pos), self.k)
        idcg = np.sum(1.0 / np.log2(np.arange(n_ideal) + 2))
        return sdcg / idcg if idcg > 0 else 0.0


class NCRR(RankingMetric):
    """Normalized Cumulative Reciprocal Rank.

    Parameters
    ----------
    k: int or list, optional, default: -1 (all)
        The number of items in the top@k list.
        If None, all items will be considered.

    """

    def __init__(self, k=-1):
        RankingMetric.__init__(self, name="NCRR@{}".format(k), k=k)

    def compute(self, gt_pos, pd_rank, **kwargs):
        """Compute Normalized Cumulative Reciprocal Rank score.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        **kwargs: For compatibility

        Returns
        -------
        ncrr: A scalar
            Normalized Cumulative Reciprocal Rank score.

        """
        if self.k > 0:
            truncated_pd_rank = pd_rank[: self.k]
        else:
            truncated_pd_rank = pd_rank

        # Compute CRR
        rec_rank = np.where(np.isin(truncated_pd_rank, gt_pos))[0]
        if len(rec_rank) == 0:
            return 0.0
        rec_rank = rec_rank + 1  # +1 because indices starts from 0 in python
        crr = np.sum(1.0 / rec_rank)

        # Compute Ideal CRR
        max_nb_pos = min(len(gt_pos), len(truncated_pd_rank))
        ideal_rank = np.arange(max_nb_pos)
        ideal_rank = ideal_rank + 1  # +1 because indices starts from 0 in python
        icrr = np.sum(1.0 / ideal_rank)

        # Compute nDCG
        ncrr_i = crr / icrr

        return ncrr_i


class MRR(RankingMetric):
    """Mean Reciprocal Rank.

    References
    ----------
    https://en.wikipedia.org/wiki/Mean_reciprocal_rank
    """

    def __init__(self):
        RankingMetric.__init__(self, name="MRR")

    def compute(self, gt_pos, pd_rank, **kwargs):
        """Compute Mean Reciprocal Rank score.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        **kwargs: For compatibility

        Returns
        -------
        mrr: A scalar
            Mean Reciprocal Rank score.

        """
        matched_items = np.nonzero(np.isin(pd_rank, gt_pos))[0]

        if len(matched_items) == 0:
            raise ValueError(
                "No matched between ground-truth items and recommendations"
            )

        mrr = np.divide(
            1, (matched_items[0] + 1)
        )  # +1 because indices start from 0 in python
        return mrr


class MeasureAtK(RankingMetric):
    """Measure at K.

    Attributes
    ----------
    k: int or list, optional, default: -1 (all)
        The number of items in the top@k list.
        If None, all items will be considered.

    """

    def __init__(self, name=None, k=-1):
        RankingMetric.__init__(self, name, k)

    def compute(self, gt_pos, pd_rank, **kwargs):
        """Compute TP, TP+FN, and TP+FP.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        **kwargs: For compatibility

        Returns
        -------
        tp: A scalar
            True positive.

        tp_fn: A scalar
            True positive + false negative.

        tp_fp: A scalar
            True positive + false positive.

        """
        if self.k > 0:
            truncated_pd_rank = pd_rank[: self.k]
        else:
            truncated_pd_rank = pd_rank

        tp = np.sum(np.isin(truncated_pd_rank, gt_pos))
        tp_fn = len(gt_pos)
        tp_fp = self.k if self.k > 0 else len(truncated_pd_rank)

        return tp, tp_fn, tp_fp


class HitRatio(MeasureAtK):
    """Hit Ratio.

    Parameters
    ----------
    k: int, optional, default: -1 (all)
        The number of items in the top@k list.
        If None, all items will be considered.

    """

    def __init__(self, k=-1):
        super().__init__(name="HitRatio@{}".format(k), k=k)

    def compute(self, gt_pos, pd_rank, **kwargs):
        """Compute Hit Ratio.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        **kwargs: For compatibility

        Returns
        -------
        res: A scalar
            Hit Ratio score (1.0 ground truth item(s) appear in top-k, 0 otherwise).

        """
        tp, *_ = MeasureAtK.compute(self, gt_pos, pd_rank, **kwargs)

        return 1.0 if tp > 0 else 0.0


class Precision(MeasureAtK):
    """Precision@K.

    Parameters
    ----------
    k: int or list, optional, default: -1 (all)
        The number of items in the top@k list.
        If None, all items will be considered.

    """

    def __init__(self, k=-1):
        super().__init__(name="Precision@{}".format(k), k=k)

    def compute(self, gt_pos, pd_rank, **kwargs):
        """Compute Precision score.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        **kwargs: For compatibility

        Returns
        -------
        res: A scalar
            Precision score.

        """
        tp, _, tp_fp = MeasureAtK.compute(self, gt_pos, pd_rank, **kwargs)
        return tp / tp_fp


class Recall(MeasureAtK):
    """Recall@K.

    Parameters
    ----------
    k: int or list, optional, default: -1 (all)
        The number of items in the top@k list.
        If None, all items will be considered.

    """

    def __init__(self, k=-1):
        super().__init__(name="Recall@{}".format(k), k=k)

    def compute(self, gt_pos, pd_rank, **kwargs):
        """Compute Recall score.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        **kwargs: For compatibility

        Returns
        -------
        res: A scalar
            Recall score.

        """
        tp, tp_fn, _ = MeasureAtK.compute(self, gt_pos, pd_rank, **kwargs)
        return tp / tp_fn


class FMeasure(MeasureAtK):
    """F-measure@K.

    Parameters
    ----------
    k: int or list, optional, default: -1 (all)
        The number of items in the top@k list.
        If None, all items will be considered.

    """

    def __init__(self, k=-1):
        super().__init__(name="F1@{}".format(k), k=k)

    def compute(self, gt_pos, pd_rank, **kwargs):
        """Compute F-Measure.

        Parameters
        ----------
        gt_pos: Numpy array
            Vector of positive items.

        pd_rank: Numpy array
            Item ranking prediction.

        **kwargs: For compatibility

        Returns
        -------
        res: A scalar
            F-Measure score.

        """
        tp, tp_fn, tp_fp = MeasureAtK.compute(self, gt_pos, pd_rank, **kwargs)

        prec = tp / tp_fp
        rec = tp / tp_fn
        if (prec + rec) > 0:
            f1 = 2 * (prec * rec) / (prec + rec)
        else:
            f1 = 0

        return f1


class AUC(RankingMetric):
    """Area Under the ROC Curve (AUC).

    References
    ----------
    https://arxiv.org/ftp/arxiv/papers/1205/1205.2618.pdf

    """

    def __init__(self):
        RankingMetric.__init__(self, name="AUC")

    def compute(self, item_indices, pd_scores, gt_pos, gt_neg=None, **kwargs):
        """Compute Area Under the ROC Curve (AUC).

        Parameters
        ----------
        item_indices: Numpy array
            Items being considered for evaluation.

        pd_scores: Numpy array
            Prediction scores for items in item_indices.

        gt_pos: Numpy array
            Vector of positive items.

        gt_neg: Numpy array, optional
            Vector of negative items.
            If None, negation of gt_pos will be used.

        **kwargs: For compatibility

        Returns
        -------
        res: A scalar
            AUC score.

        """

        gt_pos_mask = np.isin(item_indices, gt_pos)
        gt_neg_mask = (
            np.logical_not(gt_pos_mask)
            if gt_neg is None
            else np.isin(item_indices, gt_neg)
        )

        pos_scores = pd_scores[gt_pos_mask]
        neg_scores = np.sort(pd_scores[gt_neg_mask])
        # number of negatives scored strictly below each positive
        num_correct = np.searchsorted(neg_scores, pos_scores).sum()

        return num_correct / (len(pos_scores) * len(neg_scores))


class MAP(RankingMetric):
    """Mean Average Precision (MAP).

    References
    ----------
    https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Mean_average_precision

    """

    def __init__(self):
        RankingMetric.__init__(self, name="MAP")

    def compute(self, item_indices, pd_scores, gt_pos, **kwargs):
        """Compute Average Precision.

        Parameters
        ----------
        item_indices: Numpy array
            Items being considered for evaluation.

        pd_scores: Numpy array
            Prediction scores for items.

        gt_pos: Numpy array
            Vector of positive items.

        **kwargs: For compatibility

        Returns
        -------
        res: A scalar
            AP score.

        """
        relevant = np.isin(item_indices, gt_pos)
        rel_scores = pd_scores[relevant]
        # rank with ties counted as "max" = n - number of strictly lower scores
        rank = len(pd_scores) - np.searchsorted(np.sort(pd_scores), rel_scores)
        L = len(rel_scores) - np.searchsorted(np.sort(rel_scores), rel_scores)
        ans = (L / rank).mean()

        return ans


# metrics computed from the item scores; the others read the ranked list
SCORE_BASED_METRICS = (AUC, MAP)
