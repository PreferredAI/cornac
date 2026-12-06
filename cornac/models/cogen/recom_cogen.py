# Copyright 2026 The Cornac Authors. All Rights Reserved.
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

"""Multimodal bundle completion and user-conditioned bundle generation."""

import copy
from collections import OrderedDict
from numbers import Integral

import numpy as np
from tqdm.auto import trange

from .cogen_config import COGEN_PAPER_CONFIG
from ..recommender import BundleConstructionRecommender
from ...data import BundleConstructionDataset, FeatureModality
from ...exception import ScoreException
from ...utils import get_rng


class CoGen(BundleConstructionRecommender):
    """CoGen: Multimodal Bundle Completion with Residual Quantization.

    Media, text and CF item features are split into one shared and three
    modality-specific channels. Each channel pools the items of a bundle with
    self-attention, and an item scores the sum over channels of its dot
    products with the bundle. Stage I-a trains on continuous channels. Stage
    I-b freezes both item encoders and quantizes the channels with residual
    codebooks shared by all channels.

    Parameters
    ----------
    name: str, default: 'CoGen'
        Model name.

    feature_dims: tuple of 3 ints, required
        Widths of the media, text and CF blocks.

    emb_size: int, default: 64
        Width of every channel.

    hidden_size: int, default: 256
        Hidden width of the modality MLPs.

    cf_mlp: bool, default: True
        Project CF features with an MLP. False only applies a GELU, as the
        released code does, and needs CF features of width ``emb_size``.

    n_heads: int, default: 4
        Number of attention heads of each channel pooling.

    n_layers: int, default: 1
        Number of self-attention layers of each channel pooling.

    residual: bool, default: False
        Add a residual connection to each self-attention layer.

    max_len: int, default: 200
        Training bundles are cut to this many items before pooling. Their
        likelihood still covers all items.

    bundle_ratio: float, default: 0.5
        Approximate share of a training bundle kept in its augmented view.

    augment: str, default: 'IR'
        'ID' drops the other items of the augmented view, 'IR' replaces them.

    replace_from: {'bundle', 'catalog'}, default: 'bundle'
        Source range for IR replacement, sampled without replacement. 'bundle'
        reproduces the release: sample integers from zero to the bundle size
        minus one and use them directly as item IDs, without mapping them to
        bundle members. 'catalog' samples from all catalog item IDs. Ignored
        for ID augmentation.

    cl_alpha: float, default: 0.5
        Weight of the contrastive loss. Zero turns it off.

    cl_temp: float, default: 0.01
        Temperature of the contrastive loss.

    loss_reduction: {'paper', 'release'}, default: 'paper'
        Loss formulation and scaling, including the contrastive comparison
        bank and RQ reductions. See Notes; this changes more than averaging.

    use_rq: bool, default: True
        Run stage I-b after stage I-a.

    codebook_size: int, default: 4096
        Number of codewords per level.

    rq_depth: int, default: 3
        Number of quantization levels.

    commitment: float, default: 0.25
        Weight of the commitment loss.

    rq_gradient: {'codeword', 'straight_through'}, default: 'codeword'
        Gradient estimator for quantized outputs. 'codeword' sends task-loss
        gradients to selected codewords. 'straight_through' sends them to the
        encoder inputs, which are frozen in stage I-b; codebooks then learn
        through the explicit RQ losses.

    quantize_items: bool, default: True
        In stage I-b, score quantized candidate items. False scores continuous
        ones, as the released code does.

    quantize_views: bool, default: True
        Quantize the augmented bundle during stage I-b. The original bundle
        is always quantized in that stage. False keeps augmentation continuous.

    kmeans_items: int, default: 3000
        Number of leading items per encoder used to initialize codebooks.
        Candidate-encoder channels are included when ``quantize_items=True``.

    kmeans_iters: int, optional, default: 100
        Maximum k-means iterations per level. None runs until convergence, as
        the released code does.

    base_epochs: int, default: 200
        Maximum epochs of stage I-a; ``patience`` controls plateau stopping.

    rq_epochs: int, default: 200
        Number of epochs of stage I-b.

    rq_warmup_epochs: int, default: 0
        Leading epochs of stage I-b that train only the quantization loss.
        The released code uses 20.

    val_every: int, default: 2
        With a validation set, each stage keeps the weights with the best
        Recall@10, then NDCG@10, checked every ``val_every`` epochs and at the
        epoch budget.

    batch_size: int, default: 128
        Number of training bundles per batch.

    optimizer: {'adam', 'adamw'}, default: 'adam'
        'adam' applies ``weight_decay`` as an L2 penalty. 'adamw' uses AdamW,
        as the released code does.

    learning_rate: float, default: 1e-3
        Learning rate.

    weight_decay: float, default: 1e-5
        L2 penalty or decoupled weight decay, see ``optimizer``.

    device: str, default: 'cuda'
        PyTorch device, such as 'cpu' or 'cuda'. A requested CUDA device must
        be available; there is no automatic CPU fallback.

    trainable: bool, default: True
        Whether to train. False skips training; prediction requires previously
        fitted caches and the original instance and item mappings.

    verbose: bool, default: False
        Display training progress and epoch losses.

    seed: int, optional, default: None
        Initialization, augmentation and minibatch-order seed.

    patience: int, optional, default: 10
        Stop stage I-a after this many validation checks without improvement
        in Recall@10, then NDCG@10. Without validation, monitor epoch training
        loss instead. None disables plateau stopping. This stopping criterion
        is an implementation choice because the paper does not specify one.

    Notes
    -----
    Requires a BundleConstructionDataset built with
    BundleConstructionEvaluation and nonempty input bundles. Item features are
    a dense, finite matrix containing media, text and CF blocks side by side,
    supplied as FeatureModality with explicit item IDs. CF features must be
    prepared from training-only feedback; this model does not train LightGCN.
    Only full training bundles contribute targets to the training loss.
    Evaluation ranks the full catalog after excluding the supplied input items.

    Bundle and candidate items use separate encoders and feature tables. Each
    feature row is L2-normalized at initialization, then trained during stage
    I-a; its norm is not constrained after updates. Stage I-b freezes both
    encoders, reinitializes channel pooling and learns shared codebooks.
    Replacement follows ``replace_from``; 'bundle' preserves the release's
    bundle-size ID range, not sampling of actual bundle members. Completion
    and contrastive losses train pooling and, with ``rq_gradient='codeword'``,
    selected codewords. With 'straight_through', frozen encoders block task
    gradients and codebooks learn through explicit RQ losses instead.
    When candidates are quantized, codebooks are initialized from both
    encoders and receive reconstruction supervision
    for both roles. Candidate-role loss uses the full catalog and is averaged
    with bundle-role loss, preserving the overall regularizer scale.
    Supervision and averaging across the two encoder roles are explicit choices
    for adapting the paper's item representations to separate encoders.

    With ``loss_reduction='paper'``, Eq. (7)'s denominator compares original
    bundles with original bundles, including self-comparisons. Contrastive
    losses sum over channels. Bundle-role RQ errors sum over coordinates, levels
    and channels, then average items within each bundle. The complete objective is
    averaged over bundles for optimization and logging. With 'release', the
    denominator compares originals with augmented bundles, contrastive loss
    averages over channels, and RQ averages level errors and coordinates over
    valid item occurrences. Completion loss averages positive items per bundle
    and bundles per batch in both modes.

    Each phase with validation restores its own best Recall@10 checkpoint,
    breaking ties by NDCG@10. Without validation, base training can restore the
    lowest training loss when ``patience`` is enabled; RQ keeps final weights.
    Epoch caps do not certify convergence. Stage II generation is provided by
    CoGenGeneration and requires a separate construction evaluation.

    The paper does not fully specify feature normalization and trainability,
    encoder sharing, augmented-view RQ routing, the output gradient estimator,
    initialization or minibatch reductions of the RQ objective. These are
    explicit implementation choices. The 'straight_through' estimator follows
    the released implementation, as does the 'bundle' replacement range.
    ``COGEN_PAPER_*_CONFIG`` and ``COGEN_RELEASE_*_CONFIG`` select alternative
    objectives and settings, including 'codeword' and 'straight_through'
    gradients respectively, and 'catalog' and 'bundle' replacement ranges.
    Both retain the fixed feature and encoder policies above. Neither preset
    family is a verified numerical reproduction of the published results.
    Prediction and loading require PyTorch.

    References
    ----------
    Yang, Y., Zhang, Q., Wang, S., Zhang, Y., & Wang, C. (2026). CoGen: A
    Two-Stage Unified Multi-modal Framework for Bundle Construction via
    Discrete Semantics Transfer. KDD 2026.
    https://doi.org/10.1145/3770855.3818008

    """

    def __init__(
        self,
        name="CoGen",
        feature_dims=None,
        emb_size=64,
        hidden_size=256,
        cf_mlp=True,
        n_heads=4,
        n_layers=1,
        residual=False,
        max_len=200,
        bundle_ratio=0.5,
        augment="IR",
        replace_from="bundle",
        cl_alpha=0.5,
        cl_temp=0.01,
        loss_reduction="paper",
        use_rq=True,
        codebook_size=4096,
        rq_depth=3,
        commitment=0.25,
        rq_gradient="codeword",
        quantize_items=True,
        quantize_views=True,
        kmeans_items=3000,
        kmeans_iters=100,
        base_epochs=200,
        rq_epochs=200,
        rq_warmup_epochs=0,
        val_every=2,
        batch_size=128,
        optimizer="adam",
        learning_rate=1e-3,
        weight_decay=1e-5,
        device="cuda",
        trainable=True,
        verbose=False,
        seed=None,
        patience=10,
    ):
        super().__init__(name=name, trainable=trainable, verbose=verbose)
        if feature_dims is None:
            raise TypeError("feature_dims is required")
        if len(feature_dims) != 3:
            raise ValueError("feature_dims must give the media, text and CF widths")
        _check_choice("augment", augment, ("ID", "IR"))
        _check_choice("replace_from", replace_from, ("bundle", "catalog"))
        _check_choice("loss_reduction", loss_reduction, ("paper", "release"))
        _check_choice("rq_gradient", rq_gradient, ("codeword", "straight_through"))
        _check_choice("optimizer", optimizer, ("adam", "adamw"))
        if not 0 < bundle_ratio < 1:
            raise ValueError("bundle_ratio must be in (0, 1)")
        if emb_size % n_heads:
            raise ValueError("emb_size must be divisible by n_heads")
        if patience is not None and (
            not isinstance(patience, Integral)
            or isinstance(patience, bool)
            or patience <= 0
        ):
            raise ValueError("patience must be a positive integer or None")
        self.feature_dims = tuple(int(d) for d in feature_dims)
        self.emb_size = emb_size
        self.hidden_size = hidden_size
        self.cf_mlp = cf_mlp
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.residual = residual
        self.max_len = max_len
        self.bundle_ratio = bundle_ratio
        self.augment = augment
        self.replace_from = replace_from
        self.cl_alpha = cl_alpha
        self.cl_temp = cl_temp
        self.loss_reduction = loss_reduction
        self.use_rq = use_rq
        self.codebook_size = codebook_size
        self.rq_depth = rq_depth
        self.commitment = commitment
        self.rq_gradient = rq_gradient
        self.quantize_items = quantize_items
        self.quantize_views = quantize_views
        self.kmeans_items = kmeans_items
        self.kmeans_iters = kmeans_iters
        self.base_epochs = base_epochs
        self.rq_epochs = rq_epochs
        self.rq_warmup_epochs = rq_warmup_epochs
        self.val_every = val_every
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.device = device
        self.seed = seed
        self.patience = patience

    def fit(self, train_set, val_set=None):
        """Train stage I-a, then stage I-b when ``use_rq`` is True.

        Parameters
        ----------
        train_set: :obj:`cornac.data.BundleConstructionDataset`, required
            Full training bundles and the given items of the held-out bundles,
            with ``item_feature``. Only the full bundles are used for training.
            Every held-out bundle must have given items.

        val_set: :obj:`cornac.data.BundleConstructionDataset`, optional, default: None
            Missing items of the validation bundles, used for model selection.

        Returns
        -------
        self : object
        """
        super().fit(train_set, val_set)
        if not self.trainable:
            return self
        features = self._item_features(train_set)
        self._contexts = self._given_items(train_set)

        import torch

        self.rng = get_rng(self.seed)
        self._device = torch.device(self.device)
        devices = [self._device] if self._device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices, enabled=self.seed is not None):
            if self.seed is not None:
                torch.manual_seed(self.seed)
            self._train(train_set, val_set, features)
        return self

    def _item_features(self, train_set):
        modality = train_set.item_feature
        if modality is None or modality.features is None:
            raise ValueError(
                "CoGen requires item features, e.g. item_feature=FeatureModality(...)"
            )
        shape = np.shape(modality.features)
        if len(shape) != 2 or shape[0] < self.total_items:
            raise ValueError(
                "item features must be a matrix with one row per item, got shape "
                "{} for {} items".format(shape, self.total_items)
            )
        ids = modality.ids
        if ids is None:
            raise ValueError(
                "item_feature needs ids, e.g. FeatureModality(features, ids=item_ids), "
                "so that each row is matched to its item"
            )
        unmatched = [
            raw for i, raw in enumerate(self.item_ids) if i >= len(ids) or ids[i] != raw
        ]
        if unmatched:
            raise ValueError(
                "{} items have no row in item_feature, e.g. {}".format(
                    len(unmatched), unmatched[:5]
                )
            )
        if shape[1] != sum(self.feature_dims):
            raise ValueError(
                "item features have {} columns but feature_dims sum to {}".format(
                    shape[1], sum(self.feature_dims)
                )
            )
        if not self.cf_mlp and self.feature_dims[2] != self.emb_size:
            raise ValueError(
                "cf_mlp=False needs CF features of width emb_size={}, got {}".format(
                    self.emb_size, self.feature_dims[2]
                )
            )
        features = np.asarray(modality.features[: self.total_items], dtype=np.float32)
        if not np.isfinite(features).all():
            raise ValueError("item features contain NaN or infinite values")
        roles = 2 if self.quantize_items else 1
        init_vectors = min(self.kmeans_items, self.total_items) * 4 * roles
        if self.use_rq and init_vectors < self.codebook_size:
            raise ValueError(
                "k-means needs at least codebook_size={} vectors, but kmeans_items "
                "and the catalog give {}".format(self.codebook_size, init_vectors)
            )
        return features

    def _given_items(self, train_set):
        contexts = [
            np.unique(train_set.bundle_items(i))
            if i < train_set.num_users
            else np.zeros(0, dtype="int")
            for i in range(self.total_users)
        ]
        empty = [self.user_ids[i] for i, c in enumerate(contexts) if len(c) == 0]
        if empty:
            raise ValueError(
                "{} bundle instances have no given items, e.g. {}. CoGen completes "
                "bundles from their given items and cannot score these".format(
                    len(empty), empty[:5]
                )
            )
        return contexts

    def _train(self, train_set, val_set, features):
        import torch

        from .cogen import CoGenNet

        blocks = np.split(features, np.cumsum(self.feature_dims)[:-1], axis=1)
        media, text, cf = (torch.as_tensor(b) for b in blocks)
        self.network = CoGenNet(
            media,
            text,
            cf,
            self.emb_size,
            self.hidden_size,
            self.n_heads,
            self.n_layers,
            self.residual,
            self.cf_mlp,
            self.cl_alpha,
            self.cl_temp,
            self.loss_reduction,
        ).to(self._device)
        partial = set(train_set.partial_bundles.tolist())
        self._bundles = [
            np.unique(train_set.bundle_items(i))
            for i in np.unique(train_set.uir_tuple[0])
            if int(i) not in partial
        ]
        self._width = min(self.max_len, max(len(b) for b in self._bundles))
        self._epoch = 0

        self._run_stage("base", self.base_epochs, 0, train_set, val_set)
        if self.use_rq:
            self.network.add_quantizer(
                self.codebook_size,
                self.rq_depth,
                self.commitment,
                self.loss_reduction,
                self.quantize_items,
                self.quantize_views,
                self.rq_gradient,
            )
            self._init_codebooks()
            self._run_stage(
                "rq", self.rq_epochs, self.rq_warmup_epochs, train_set, val_set
            )

    def _init_codebooks(self):
        import torch

        with torch.no_grad():
            limit = min(self.kmeans_items, self.total_items)
            channels = self.network._channels[:limit]
            if self.quantize_items:
                channels = torch.cat((channels, self.network._items[:limit]), dim=0)
            self.network.quantizer.init_codebooks(
                channels.reshape(-1, channels.shape[-1]), self.kmeans_iters, self.rng
            )

    def _batch(self, order):
        import torch

        from .cogen import bundle_views, pad

        pairs = [
            bundle_views(
                self._bundles[i],
                self.bundle_ratio,
                self.augment,
                self.replace_from,
                self.total_items,
                self.rng,
            )
            for i in order
        ]
        full, views = zip(*pairs)
        width = min(self._width, max(len(b) for b in full))
        target_width = max(len(b) for b in full)
        arrays = (
            pad(full, width, self.total_items),
            pad(full, target_width, self.total_items),
            pad(views, width, self.total_items),
        )
        return [torch.as_tensor(a, device=self._device) for a in arrays]

    def _optimizer(self):
        import torch

        params = [p for p in self.network.parameters() if p.requires_grad]
        make = torch.optim.Adam if self.optimizer == "adam" else torch.optim.AdamW
        return make(params, lr=self.learning_rate, weight_decay=self.weight_decay)

    def _run_stage(self, stage, n_epochs, n_warmup, train_set, val_set):
        optimizer = self._optimizer()
        best_key, best_state = None, None
        stale = 0
        progress = trange(n_epochs, desc=stage, disable=not self.verbose)
        for epoch in progress:
            warmup = epoch < n_warmup
            self.network.train()
            order = self.rng.permutation(len(self._bundles))
            totals = dict(
                loss=0.0, completion_loss=0.0, contrastive_loss=0.0, rq_loss=0.0
            )
            for start in range(0, len(order), self.batch_size):
                inputs, targets, views = self._batch(
                    order[start : start + self.batch_size]
                )
                losses = self.network(inputs, targets, views)
                loss = losses[3] if warmup else losses[0]
                scale = len(inputs) if self.loss_reduction == "paper" else 1
                optimizer.zero_grad()
                (loss / scale).backward()
                optimizer.step()
                for name, value in zip(totals, (loss, *losses[1:])):
                    totals[name] += value.item() * len(inputs) / scale
            logs = dict(stage=stage, **{k: v / len(order) for k, v in totals.items()})
            key = None
            if val_set is not None and (
                (epoch + 1) % self.val_every == 0 or epoch + 1 == n_epochs
            ):
                key = self._validate(train_set, val_set)
                logs["val_score"], logs["val_ndcg"] = key
            elif val_set is None and stage == "base" and self.patience is not None:
                key = (-logs["loss"],)
            if key is not None:
                if best_key is None or key > best_key:
                    best_key, best_state = key, self._state()
                    stale = 0
                else:
                    stale += 1
            if self.verbose:
                progress.set_postfix({k: v for k, v in logs.items() if k != "stage"})
            self._epoch += 1
            self.on_epoch_end(self._epoch, **logs)
            if stage == "base" and self.patience is not None and stale >= self.patience:
                break
        if best_state is not None:
            self.network.load_state_dict(best_state)
        self._refresh_cache()

    def _state(self):
        return {
            k: v.detach().to("cpu", copy=True)
            for k, v in self.network.state_dict().items()
        }

    def _validate(self, train_set, val_set, k=10):
        """Recall@k and NDCG@k on ``val_set``, equal to ``ranking_eval`` but
        computed in batches on the training device."""
        import torch

        self._refresh_cache()
        k = min(k, self.total_items)
        users, items = val_set.uir_tuple[0], val_set.uir_tuple[1]
        order = np.argsort(users, kind="stable")
        queries, starts = np.unique(users[order], return_index=True)
        truths = np.split(items[order], starts[1:])
        discounts = 1.0 / np.log2(np.arange(k) + 2)
        recall, ndcg = [], []
        for start in range(0, len(queries), self.batch_size):
            batch = queries[start : start + self.batch_size]
            with torch.no_grad():
                scores = torch.einsum(
                    "bcd,ncd->bn", self._bundle_vectors[batch], self._item_vectors
                )
                for row, q in enumerate(batch):
                    scores[row, torch.as_tensor(self._contexts[q])] = -float("inf")
                top = scores.topk(k, dim=1).indices.cpu().numpy()
            for row, q in enumerate(batch):
                truth = np.unique(truths[start + row])
                hits = np.isin(top[row], truth)
                recall.append(hits.sum() / len(truth))
                ideal = discounts[: min(len(truth), k)].sum()
                ndcg.append((hits * discounts).sum() / ideal)
        return float(np.mean(recall)), float(np.mean(ndcg))

    def _refresh_cache(self):
        import torch

        from .cogen import pad

        self.network.eval()
        quantize = self.network.quantizer is not None
        with torch.no_grad():
            self._item_vectors = self.network.item_vectors()
            vectors = []
            for start in range(0, self.total_users, self.batch_size):
                rows = self._contexts[start : start + self.batch_size]
                width = max(1, max(len(r) for r in rows))
                ids = torch.as_tensor(
                    pad(rows, width, self.total_items), device=self._device
                )
                vectors.append(self.network.bundle_vectors(ids, quantize)[0])
            self._bundle_vectors = torch.cat(vectors)

    def score(self, user_idx, item_idx=None):
        """Score items for a partial bundle.

        Parameters
        ----------
        user_idx: int, required
            The index of the bundle instance.

        item_idx: int, optional, default: None
            The index of the item to score. If None, every item is scored.

        Returns
        -------
        scores: float or numpy.ndarray
            Item score, or scores for all catalog items with shape
            ``(total_items,)``. The evaluation method excludes input items.
        """
        import torch

        if not hasattr(self, "_bundle_vectors"):
            raise ValueError("CoGen has no trained network, fit it with trainable=True")
        if user_idx >= self.total_users:
            raise ScoreException("Can't make score prediction for bundle %d" % user_idx)
        if item_idx is not None and item_idx >= self.total_items:
            raise ScoreException("Can't make score prediction for item %d" % item_idx)
        with torch.no_grad():
            scores = torch.einsum(
                "cd,ncd->n", self._bundle_vectors[user_idx], self._item_vectors
            )
        scores = scores.cpu().numpy()
        return scores if item_idx is None else float(scores[item_idx])

    def __getstate__(self):
        """Pickle tensors on the CPU, so a model trained on a GPU loads anywhere."""
        state = self.__dict__.copy()
        network = state.get("network")
        if network is not None:
            network = copy.deepcopy(network).cpu()
            for name in ("_channels", "_items"):
                if getattr(network, name) is not None:
                    setattr(network, name, getattr(network, name).cpu())
            state["network"] = network
        for name in ("_bundle_vectors", "_item_vectors"):
            if name in state:
                state[name] = state[name].cpu()
        return state


def _check_choice(name, value, choices):
    if value not in choices:
        raise ValueError(
            "{} must be one of {}, got {!r}".format(name, ", ".join(choices), value)
        )


class CoGenGeneration(BundleConstructionRecommender):
    """CoGen: User-conditioned generation of four-item bundles.

    Stage I learns completion and shared residual codebooks on full training
    bundles. Stage II freezes the item codes, codebooks and pretrained user CF
    features, initializes trainable pooling from Stage I, and trains four parallel
    item slots with Hungarian matching and semantic anchoring.

    Parameters
    ----------
    feature_dims: tuple of 3 ints, required
        Media, text and CF widths of ``train_set.item_feature``.
    stage1_config: dict, optional, default: None
        Overrides of ``COGEN_PAPER_CONFIG`` for the internal CoGen. Pass a
        dataset-specific preset here. RQ and positive base/RQ epoch counts are
        required; embedding width must be divisible by four. Feature dimensions,
        device, seed and verbosity are supplied by this wrapper and must not be
        included. A saved Stage I checkpoint cannot be supplied.
    max_history: int, optional, default: None
        None uses all eligible training bundles. A positive limit takes the
        last bundles in stable bundle-index order, not chronological order.
    epochs: int, default: 50
        Number of Stage II epochs.
    batch_size: int, default: 128
        Number of leave-one-bundle-out examples per Stage II batch.
    learning_rate: float, default: 5e-4
        Stage II Adam learning rate.
    weight_decay: float, default: 1e-5
        Stage II L2 regularization through Adam's weight decay.
    semantic_weight: float, default: 5.0
        Weight of summed squared L2 error against matched frozen item channels,
        as in Eq. 15; the complete per-bundle objective is batch-averaged.
        Epoch logs separate classification and weighted semantic losses.
    val_every: int, default: 2
        Select Stage II weights by validation B-Pre@1 every this many epochs,
        including the final epoch. Without validation, keep final weights.
    name: str, default: 'CoGenGeneration'
        Model name.
    device: str, default: 'cuda'
        PyTorch device used for both stages. A requested CUDA device must be
        available; there is no automatic CPU fallback.
    trainable: bool, default: True
        False reuses a fitted model, requiring identical item, instance and
        owner mappings.
    verbose: bool, default: False
        Show progress and bundle filtering counts.
    seed: int, optional, default: None
        Seed for both stages, sampling and initialization.

    Notes
    -----
    Use BundleConstructionEvaluation with ``input_ratio=0``. Supply user-bundle
    links or UBI/UBIT rows, item features as for CoGen, and pretrained owner CF
    vectors through attach_owner_features. Owner IDs are separate from Cornac's
    bundle-instance/user indices. Owner vectors must cover every owner and have
    the Stage I embedding width. Both owner and item features must come from
    training-only feedback. Owners without bundle history use their CF vector.

    One fit call retrains Stage I using only full training bundles with at least
    two distinct items, then transfers codes, codebooks and pooling in memory.
    Generation validation targets are not passed to Stage I. Stage I follows
    its configured epoch budgets and training-loss stopping policy, retaining
    final RQ weights. The completion network is released before
    constructing the generator. Item codes, codebooks and owner features remain
    frozen; copied channel pooling and generation parameters are trainable.

    Leave-one-bundle-out training removes the target bundle from its owner's
    history. Bundles shorter than four distinct items are excluded from
    generator training; longer bundles contribute their first four items in
    stable dataset order. ``bundle_counts_`` reports filtering and truncation.
    Prepare validation/test bundles as exactly four distinct items before
    building the evaluation. In particular, ``min_bundle_size`` is not an
    exclusion filter: the evaluation method moves short held-out bundles into
    training. Use published generation splits for paper comparisons.

    The history encoder and decoder each use three layers and four heads.
    Historical padding is masked. Each item slot has its own MLP head with
    hidden width equal to the embedding width. Hungarian matching uses item
    classification costs; the same matched targets supervise cross-entropy and
    squared L2 semantic error. Losses sum over slots and average over bundles.
    Canonical target ordering makes tied costs independent of input order.
    Transformer settings and decoding choices are implementation defaults where
    the paper leaves details unspecified.

    ``generate`` returns ranked distinct four-item sets using a bounded beam;
    this approximates top-K set decoding. ``generation_metrics`` computes
    Jaccard-based B-Pre/B-Rec at K=1 and 5, averaging over owners. Cornac's item
    Recall/NDCG and single-bundle Set-F1/Set-Jaccard evaluate different outputs
    and must not be reported as those generation metrics. ``score`` returns
    maximum slot log probabilities for the item-ranking interface. PyTorch is
    required for training, loading and prediction. Numerical reproduction of
    the paper's generation results remains unverified.

    References
    ----------
    Yang, Y., Zhang, Q., Wang, S., Zhang, Y., & Wang, C. (2026). CoGen: A
    Two-Stage Unified Multi-modal Framework for Bundle Construction via
    Discrete Semantics Transfer. KDD 2026.
    https://doi.org/10.1145/3770855.3818008

    """

    def __init__(
        self,
        feature_dims=None,
        stage1_config=None,
        max_history=None,
        epochs=50,
        batch_size=128,
        learning_rate=5e-4,
        weight_decay=1e-5,
        semantic_weight=5.0,
        val_every=2,
        name="CoGenGeneration",
        device="cuda",
        trainable=True,
        verbose=False,
        seed=None,
    ):
        super().__init__(name=name, trainable=trainable, verbose=verbose)
        for key, value in (
            ("max_history", max_history),
            ("epochs", epochs),
            ("batch_size", batch_size),
            ("val_every", val_every),
        ):
            if key == "max_history" and value is None:
                continue
            if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
                raise ValueError("{} must be a positive integer".format(key))
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if any(not np.isfinite(v) or v < 0 for v in (weight_decay, semantic_weight)):
            raise ValueError(
                "weight_decay and semantic_weight must be finite and nonnegative"
            )
        self.feature_dims = feature_dims
        self.stage1_config = stage1_config
        self.max_history = max_history
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.semantic_weight = semantic_weight
        self.val_every = val_every
        self.device = device
        self.seed = seed

    def fit(self, train_set, val_set=None):
        """Train completion and generation using training-only bundle histories.

        Parameters
        ----------
        train_set: BundleConstructionDataset
            Full training bundles, empty construction queries, item features,
            owner features attached by ``attach_owner_features``, and user-bundle
            links to full training bundles.
        val_set: BundleConstructionDataset, optional
            Four-item targets for empty construction queries, used only to
            select Stage II weights.

        Returns
        -------
        self: CoGenGeneration
            The fitted model.
        """
        if not self.trainable:
            if not hasattr(self, "network_"):
                raise ValueError(
                    "fit with trainable=True before reusing CoGenGeneration"
                )
            if (
                list(train_set.iid_map) != self.item_ids_
                or list(train_set.uid_map) != self.instance_ids_
                or list(train_set.owner_map) != self.owner_ids_
            ):
                raise ValueError(
                    "a fitted generator requires identical item, instance and owner mappings"
                )
            super().fit(train_set, val_set)
            self.network_.eval()
            return self
        super().fit(train_set, val_set)
        config = dict(COGEN_PAPER_CONFIG)
        config.update(self.stage1_config or {})
        if (
            not config.get("use_rq", True)
            or min(config["base_epochs"], config["rq_epochs"]) <= 0
        ):
            raise ValueError("CoGenGeneration requires continuous and RQ training")
        if config["emb_size"] % 4:
            raise ValueError("Stage II embedding width must be divisible by four")
        stage1 = CoGen(
            feature_dims=self.feature_dims,
            device=self.device,
            seed=self.seed,
            verbose=self.verbose,
            **config,
        )
        self.item_ids_ = list(self.iid_map)
        self.instance_ids_ = list(self.uid_map)
        self.owner_ids_ = list(train_set.owner_map)
        owners = self._owner_features(train_set, config["emb_size"])
        stage1_set = self._prepare_data(train_set)
        validation = self._validation_targets(val_set)

        import torch

        from .cogen import CoGenGenerator

        self.rng = get_rng(self.seed)
        target_device = torch.device(self.device)
        devices = [target_device] if target_device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices, enabled=self.seed is not None):
            if self.seed is not None:
                torch.manual_seed(self.seed)
            stage1.callbacks = [self._stage1_epoch_end]
            stage1.fit(stage1_set)
            stage1_epochs = stage1._epoch
            with torch.no_grad():
                network = stage1.network
                _, codes, _ = network.quantizer(network.encoder.forward_all())
                codebooks = torch.stack(
                    [level.embeddings.weight for level in network.quantizer.levels]
                )
                bundle_pool = network.bundle_pool
                del network, stage1
                self.network_ = CoGenGenerator(
                    codes, codebooks, torch.as_tensor(owners), bundle_pool
                ).to(target_device)
            self._train_generation(validation, stage1_epochs)
        return self

    def _stage1_epoch_end(self, model, epoch, logs):
        self.on_epoch_end(epoch, **logs)

    def _owner_features(self, train_set, dim):
        modality = getattr(train_set, "owner_feature", None)
        if modality is None or modality.features is None or modality.ids is None:
            raise ValueError(
                "use attach_owner_features(evaluation, FeatureModality(...))"
            )
        if list(modality.ids) != list(train_set.owner_map):
            raise ValueError("owner_feature ids must be aligned to owner_map")
        features = np.asarray(modality.features, dtype=np.float32)
        if (
            features.shape != (train_set.num_owners, dim)
            or not np.isfinite(features).all()
        ):
            raise ValueError(
                "owner_feature must be a finite matrix of shape ({}, {})".format(
                    train_set.num_owners, dim
                )
            )
        return features

    def _prepare_data(self, train_set):
        partial = set(train_set.partial_bundles.tolist())
        self.query_owners_ = {}
        for idx in partial:
            given = train_set.bundle_items(idx) if idx < train_set.num_users else []
            owner = int(train_set.owner_indices[idx])
            if len(given) or not 0 <= owner < train_set.num_owners:
                raise ValueError(
                    "generation requires empty queries with a known owner (input_ratio=0)"
                )
            self.query_owners_[idx] = owner
        full = {
            int(idx): list(dict.fromkeys(train_set.bundle_items(int(idx)).tolist()))
            for idx in np.unique(train_set.uir_tuple[0])
            if int(idx) not in partial
        }
        self.bundle_counts_ = dict(
            total=len(full),
            stage1_excluded=sum(len(b) < 2 for b in full.values()),
            generation_excluded=sum(len(b) < 4 for b in full.values()),
            generation_truncated=sum(len(b) > 4 for b in full.values()),
        )
        if self.verbose:
            print("CoGen training bundle counts: {}".format(self.bundle_counts_))
        eligible = {idx for idx, items in full.items() if len(items) >= 4}
        self.bundle_items_ = np.full(
            (self.total_users, 4), self.total_items, dtype=np.int64
        )
        for idx in eligible:
            self.bundle_items_[idx] = full[idx][:4]
        links = train_set.user_bundle_matrix
        if links is None or links.shape != (train_set.num_owners, self.total_users):
            raise ValueError("generation requires owner-to-training-bundle links")
        links = links.tocsr()
        start = -self.max_history if self.max_history is not None else 0
        self.histories_ = [
            np.array(
                sorted(set(links.getrow(owner).indices) & eligible)[start:],
                dtype=np.int64,
            )
            for owner in range(train_set.num_owners)
        ]
        self.samples_ = [
            (owner, int(idx))
            for owner, history in enumerate(self.histories_)
            for idx in history
        ]
        if not self.samples_:
            raise ValueError(
                "generation needs an owned training bundle with at least four distinct items"
            )
        rows = [
            (self.instance_ids_[idx], self.item_ids_[item])
            for idx, items in full.items()
            if len(items) >= 2
            for item in items
        ]
        dataset = BundleConstructionDataset.build(
            rows, global_iid_map=OrderedDict(self.iid_map), seed=self.seed
        )
        dataset.add_modalities(item_feature=train_set.item_feature)
        return dataset

    def _validation_targets(self, val_set):
        if val_set is None:
            return None
        if dict(val_set.uid_map) != dict(self.uid_map) or dict(val_set.iid_map) != dict(
            self.iid_map
        ):
            raise ValueError(
                "validation must share the training instance and item mappings"
            )
        owners, targets = [], []
        for idx in np.unique(val_set.uir_tuple[0]):
            items = np.unique(val_set.bundle_items(int(idx)))
            if len(items) != 4:
                raise ValueError(
                    "prepare validation/test targets as exactly four distinct items"
                )
            owners.append(self._owner(int(idx)))
            targets.append(items)
        return np.array(owners), np.array(targets)

    def _history_batch(self, owners, targets=None):
        import torch

        rows = []
        for row, owner in enumerate(owners):
            history = self.histories_[owner]
            if targets is not None:
                history = history[history != targets[row]]
            rows.append(history)
        width = max(1, max(map(len, rows)))
        items = np.full((len(rows), width, 4), self.total_items, dtype=np.int64)
        for row, history in enumerate(rows):
            items[row, : len(history)] = self.bundle_items_[history]
        return torch.as_tensor(items, device=self.network_.item_codes.device)

    def _train_generation(self, validation, stage1_epochs):
        import torch

        from .cogen import matched_loss

        network = self.network_
        device = network.item_codes.device
        optimizer = torch.optim.Adam(
            network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        samples = np.asarray(self.samples_, dtype=np.int64)
        best_score, best_state = -np.inf, None
        progress = trange(self.epochs, desc="generation", disable=not self.verbose)
        for epoch in progress:
            network.train()
            totals = dict(loss=0.0, classification_loss=0.0, semantic_loss=0.0)
            order = self.rng.permutation(len(samples))
            for start in range(0, len(order), self.batch_size):
                owners, targets = samples[order[start : start + self.batch_size]].T
                history = self._history_batch(owners, targets)
                target_ids = torch.as_tensor(self.bundle_items_[targets], device=device)
                logits, generated = network(
                    torch.as_tensor(owners, device=device), history
                )
                loss, classification, squared_l2 = matched_loss(
                    logits,
                    generated,
                    target_ids,
                    network.item_vectors(target_ids),
                    self.semantic_weight,
                )
                if not torch.isfinite(loss):
                    raise ValueError("CoGen generation loss is not finite")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                terms = (loss, classification, self.semantic_weight * squared_l2)
                for name, value in zip(totals, terms):
                    totals[name] += value.item() * len(owners)
            logs = dict(
                stage="generation", **{k: v / len(samples) for k, v in totals.items()}
            )
            if validation is not None and (
                (epoch + 1) % self.val_every == 0 or epoch + 1 == self.epochs
            ):
                score = self._validate(validation)
                logs["val_score"] = score
                if score > best_score:
                    best_score = score
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in network.state_dict().items()
                    }
            if self.verbose:
                progress.set_postfix({k: v for k, v in logs.items() if k != "stage"})
            self.on_epoch_end(stage1_epochs + epoch + 1, **logs)
        if best_state is not None:
            network.load_state_dict(best_state)
        network.eval()

    def _validate(self, validation):
        return self._bundle_metrics(validation, (1,))["B-Pre@1"]

    def _bundle_metrics(self, targets, cutoffs):
        import torch

        owners, truths = targets
        unique_owners = np.unique(owners)
        metrics = {f"B-{name}@{k}": 0.0 for k in cutoffs for name in ("Pre", "Rec")}
        if not len(unique_owners):
            raise ValueError("generation metrics need held-out bundles with owners")
        self.network_.eval()
        with torch.no_grad():
            for start in range(0, len(unique_owners), self.batch_size):
                batch = unique_owners[start : start + self.batch_size]
                history = self._history_batch(batch)
                logits = (
                    self.network_(
                        torch.as_tensor(batch, device=history.device), history
                    )[0]
                    .cpu()
                    .numpy()
                )
                for owner, scores in zip(batch, logits):
                    bundles = self._generate(scores, max(cutoffs), 4)
                    ground_truth = truths[owners == owner]
                    hits = np.stack(
                        [np.isin(ground_truth, bundle).sum(1) for bundle in bundles]
                    )
                    similarity = hits / (8 - hits)
                    for k in cutoffs:
                        top = similarity[:k]
                        metrics[f"B-Pre@{k}"] += top.max(1).sum() / k
                        metrics[f"B-Rec@{k}"] += top.max(0).mean()
        return {name: value / len(unique_owners) for name, value in metrics.items()}

    def _owner(self, user_idx):
        if not isinstance(user_idx, Integral) or user_idx not in self.query_owners_:
            raise ScoreException(
                "unknown or nonempty construction query: {}".format(user_idx)
            )
        return self.query_owners_[user_idx]

    def _slot_scores(self, user_idx):
        import torch

        if not hasattr(self, "network_"):
            raise ValueError("CoGenGeneration has not been fitted")
        owner = self._owner(user_idx)
        history = self._history_batch([owner])
        with torch.no_grad():
            logits = self.network_(
                torch.tensor([owner], device=history.device), history
            )[0]
            return logits[0].log_softmax(-1).cpu().numpy()

    @staticmethod
    def _generate(scores, k, size):
        if not isinstance(k, Integral) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        log_probs = scores - np.logaddexp.reduce(scores, axis=-1, keepdims=True)
        # Keep the search identical for the paper's K=1 and K=5 cutoffs.
        width = max(5, k) * 4
        count = min(width + size, log_probs.shape[1])
        candidates = []
        for row in log_probs[:size]:
            threshold = np.partition(row, len(row) - count)[len(row) - count]
            better = np.flatnonzero(row > threshold)
            # Resolve boundary ties by item ID, as in the previous stable full sort.
            tied = np.flatnonzero(row == threshold)[: count - len(better)]
            chosen = np.concatenate((better, tied))
            candidates.append(chosen[np.argsort(-row[chosen], kind="stable")])
        beam = {(): 0.0}
        # shortcut: bounded beam approximates top-K sets; use exact search if optimality is required.
        for row, options in zip(log_probs[:size], candidates):
            extended = {}
            for chosen, score in beam.items():
                for item in options:
                    if item not in chosen:
                        key = tuple(sorted((*chosen, int(item))))
                        value = score + float(row[item])
                        if value > extended.get(key, -np.inf):
                            extended[key] = value
            beam = dict(
                sorted(extended.items(), key=lambda pair: (-pair[1], pair[0]))[:width]
            )
        return np.asarray(list(beam)[:k], dtype=np.int64).reshape(-1, size)

    def generate(self, user_idx, k=5):
        """Generate ranked four-item sets for one user's construction query.

        Parameters
        ----------
        user_idx: int
            Empty bundle-instance query; its owner supplies the history.
        k: int, default: 5
            Maximum number of distinct bundles to return. Items may be shared
            between different bundles, but not repeated within one bundle.

        Returns
        -------
        bundles: numpy.ndarray
            At most ``k`` distinct bundles, each containing four sorted item IDs.
            Ranked by the best summed slot log probability retained by the beam.
        """
        return self._generate(self._slot_scores(user_idx), k, 4)

    def generation_metrics(self, test_set, k=(1, 5)):
        """Compute Eqs. 19-20 with all targets grouped by owner.

        Parameters
        ----------
        test_set: BundleConstructionDataset
            Four-item targets sharing the fitted instance and item mappings.
        k: int or sequence of ints, default: (1, 5)
            Positive bundle-ranking cutoffs. Missing recommendations contribute
            zero to precision when fewer than K distinct bundles are available.

        Returns
        -------
        metrics: dict
            B-Pre@K and B-Rec@K, macro-averaged over owners, not target instances.
        """
        cutoffs = (k,) if isinstance(k, Integral) else tuple(k)
        if not cutoffs or any(
            not isinstance(v, Integral) or isinstance(v, bool) or v <= 0
            for v in cutoffs
        ):
            raise ValueError("generation metric cutoffs must be positive integers")
        cutoffs = tuple(dict.fromkeys(cutoffs))
        return self._bundle_metrics(self._validation_targets(test_set), cutoffs)

    def score(self, user_idx, item_idx=None):
        """Score catalog items by their maximum log probability across slots.

        Parameters
        ----------
        user_idx: int
            Index of an empty bundle query with a known owner.
        item_idx: int, optional, default: None
            Item index; None returns scores for the whole catalog.

        Returns
        -------
        scores: float or numpy.ndarray
            One item score or an array of shape ``(total_items,)``.
        """
        if item_idx is not None and (
            not isinstance(item_idx, Integral) or not 0 <= item_idx < self.total_items
        ):
            raise ScoreException("unknown item: {}".format(item_idx))
        scores = self._slot_scores(user_idx).max(axis=0)
        return scores if item_idx is None else float(scores[item_idx])

    def construct(self, user_idx, input_items, size, **kwargs):
        """Generate one item set for an empty input bundle using the set beam.

        Parameters
        ----------
        user_idx: int
            Index of an empty bundle query with a known owner.
        input_items: array-like
            Must be empty; this model implements construction from scratch.
        size: int
            Number of items to return, between zero and four.
        **kwargs
            Additional arguments accepted by the construction interface.

        Returns
        -------
        items: numpy.ndarray
            ``size`` distinct catalog item indices.
        """
        if len(input_items):
            raise ValueError("CoGenGeneration requires an empty input bundle")
        if (
            not isinstance(size, Integral)
            or isinstance(size, bool)
            or not 0 <= size <= 4
        ):
            raise ValueError("size must be an integer between zero and four")
        if size == 0:
            return np.empty(0, dtype=np.int64)
        return self._generate(self._slot_scores(user_idx), 1, size)[0]

    def __getstate__(self):
        """Save the generator on CPU so GPU-trained models can load on CPU."""
        state = self.__dict__.copy()
        if "network_" in state:
            state["network_"] = copy.deepcopy(state["network_"]).cpu()
        return state


def attach_owner_features(evaluation, owner_feature):
    """Attach owner-aligned CF features to an already-built evaluation.

    Parameters
    ----------
    evaluation: BundleConstructionEvaluation
        Built evaluation whose splits share an owner map. Reattach features
        after rebuilding the evaluation.
    owner_feature: FeatureModality
        Dense CF features with explicit raw owner IDs. Extra owners are allowed;
        every owner in the evaluation must have a row.

    Returns
    -------
    evaluation: BundleConstructionEvaluation
        The same evaluation with ``owner_feature`` attached to its datasets.
    """
    if not isinstance(evaluation.train_set, BundleConstructionDataset):
        raise ValueError(
            "build a BundleConstructionEvaluation before attaching features"
        )
    if not isinstance(owner_feature, FeatureModality):
        raise ValueError("owner_feature must be a FeatureModality")
    features, ids = owner_feature.features, owner_feature.ids
    if features is None or ids is None:
        raise ValueError("owner_feature needs features and explicit owner ids")
    features = np.asarray(features)
    if features.ndim != 2 or len(ids) != len(features):
        raise ValueError("owner_feature needs one id per dense feature row")
    if len(set(ids)) != len(ids):
        raise ValueError("owner_feature ids must be unique")
    positions = {raw: i for i, raw in enumerate(ids)}
    owners = list(evaluation.train_set.owner_map)
    missing = [raw for raw in owners if raw not in positions]
    if missing:
        raise ValueError("owner_feature has no row for owners: {}".format(missing[:5]))
    aligned = copy.copy(owner_feature)
    aligned.features = features[[positions[raw] for raw in owners]].copy()
    aligned.ids = owners
    aligned.build()
    for dataset in (evaluation.train_set, evaluation.val_set, evaluation.test_set):
        if dataset is not None:
            dataset.owner_feature = aligned
    return evaluation
