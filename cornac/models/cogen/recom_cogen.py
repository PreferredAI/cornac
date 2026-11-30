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

import copy

import numpy as np
from tqdm.auto import trange

from ..recommender import BundleConstructionRecommender
from ...exception import ScoreException
from ...utils import get_rng


class CoGen(BundleConstructionRecommender):
    """CoGen: A Two-Stage Unified Multi-modal Framework for Bundle Construction
    via Discrete Semantics Transfer. This class covers stage I, bundle completion.

    Media, text and CF item features are split into one shared and three
    modality-specific channels. Each channel pools the items of a bundle with
    self-attention, and an item scores the sum over channels of its dot
    products with the bundle. Stage I-a trains on continuous channels. Stage
    I-b freezes the item encoder and quantizes the channels with residual
    codebooks shared by all channels.

    The defaults follow the paper. ``cornac.models.cogen`` ships the paper and
    the released-code settings as ``COGEN_PAPER_*_CONFIG`` and
    ``COGEN_RELEASE_*_CONFIG``.

    Item features must be one matrix, the media, text and CF blocks side by
    side, provided through the evaluation method, e.g.::

        BundleConstructionEvaluation.from_splits(
            ..., item_feature=FeatureModality(
                features=np.hstack([media, text, cf]), ids=item_ids
            )
        )

    Parameters
    ----------
    name: string, default: 'CoGen'
        The name of the recommender model.

    feature_dims: tuple of 3 ints, required
        Widths of the media, text and CF blocks.

    emb_size: int, default: 64
        Width of every channel.

    hidden_size: int, default: 256
        Hidden width of the modality MLPs.

    cf_mlp: boolean, default: True
        Project CF features with an MLP. False only applies a GELU, as the
        released code does, and needs CF features of width ``emb_size``.

    train_features: boolean, default: False
        Train the feature tables, as the released code does.

    tied_items: boolean, default: True
        Use one encoder for bundles and candidate items. False adds a second
        encoder for candidate items, as the released code does.

    n_heads: int, default: 4
        Number of attention heads of each channel pooling.

    n_layers: int, default: 1
        Number of self-attention layers of each channel pooling.

    residual: boolean, default: False
        Add a residual connection to each self-attention layer.

    max_len: int, default: 200
        Training bundles are cut to this many items before pooling. Their
        likelihood still covers all items.

    bundle_ratio: float, default: 0.5
        Share of a training bundle kept in its augmented view.

    augment: str, default: 'IR'
        'ID' drops the other items of the augmented view, 'IR' replaces them.

    replace_from: str, default: 'catalog'
        'catalog' replaces with random items. 'bundle' replaces with item
        indices below the bundle size, as the released code does.

    cl_alpha: float, default: 0.5
        Weight of the contrastive loss. Zero turns it off.

    cl_temp: float, default: 0.01
        Temperature of the contrastive loss.

    loss_reduction: str, default: 'paper'
        'paper' sums the contrastive loss over the batch and the quantization
        errors over dimensions and levels. 'release' averages them, as the
        released code does.

    use_rq: boolean, default: True
        Run stage I-b after stage I-a.

    codebook_size: int, default: 4096
        Number of codewords per level.

    rq_depth: int, default: 3
        Number of quantization levels.

    commitment: float, default: 0.25
        Weight of the commitment loss.

    rq_gradient: str, default: 'codeword'
        'codeword' lets the completion loss train the codebooks.
        'straight_through' passes gradients to the frozen encoder instead, as
        the released code does.

    quantize_items: boolean, default: True
        In stage I-b, score quantized candidate items. False scores continuous
        ones, as the released code does.

    quantize_views: boolean, default: True
        In stage I-b, quantize the augmented view. False keeps it continuous,
        as the released code does.

    reset_pool: boolean, default: False
        Start stage I-b with a new pooling, as the released code does.

    kmeans_items: int, default: 3000
        Number of leading items whose channels initialize the codebooks.

    kmeans_iters: int, optional, default: 100
        Maximum k-means iterations per level. None runs until convergence, as
        the released code does.

    base_epochs: int, default: 200
        Number of epochs of stage I-a.

    rq_epochs: int, default: 200
        Number of epochs of stage I-b.

    rq_warmup_epochs: int, default: 0
        Leading epochs of stage I-b that train only the quantization loss.
        The released code uses 20.

    val_every: int, default: 2
        With a validation set, each stage keeps the weights with the best
        Recall@10, then NDCG@10, checked every ``val_every`` epochs.

    batch_size: int, default: 128
        Number of training bundles per batch.

    optimizer: str, default: 'adam'
        'adam' applies ``weight_decay`` as an L2 penalty. 'adamw' uses AdamW,
        as the released code does.

    learning_rate: float, default: 1e-3
        Learning rate.

    weight_decay: float, default: 1e-5
        L2 penalty or decoupled weight decay, see ``optimizer``.

    device: str, default: 'cpu'
        Torch device, e.g. 'cpu' or 'cuda'.

    trainable: boolean, default: True
        When False, the model is not trained.

    verbose: boolean, default: False
        When True, a progress bar is displayed.

    seed: int, optional, default: None
        Random seed.

    References
    ----------
    * Yang, Y., Zhang, Q., Wang, S., Zhang, Y. and Wang, C. CoGen: A Two-Stage
      Unified Multi-modal Framework for Bundle Construction via Discrete
      Semantics Transfer. KDD 2026. https://doi.org/10.1145/3770855.3818008
    """

    def __init__(
        self,
        name="CoGen",
        feature_dims=None,
        emb_size=64,
        hidden_size=256,
        cf_mlp=True,
        train_features=False,
        tied_items=True,
        n_heads=4,
        n_layers=1,
        residual=False,
        max_len=200,
        bundle_ratio=0.5,
        augment="IR",
        replace_from="catalog",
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
        reset_pool=False,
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
        device="cpu",
        trainable=True,
        verbose=False,
        seed=None,
    ):
        super().__init__(name=name, trainable=trainable, verbose=verbose)
        if feature_dims is None or len(feature_dims) != 3:
            raise ValueError("feature_dims must give the media, text and CF widths")
        _check_choice("augment", augment, ("ID", "IR"))
        _check_choice("replace_from", replace_from, ("catalog", "bundle"))
        _check_choice("loss_reduction", loss_reduction, ("paper", "release"))
        _check_choice("rq_gradient", rq_gradient, ("codeword", "straight_through"))
        _check_choice("optimizer", optimizer, ("adam", "adamw"))
        if not 0 < bundle_ratio < 1:
            raise ValueError("bundle_ratio must be in (0, 1)")
        if emb_size % n_heads:
            raise ValueError("emb_size must be divisible by n_heads")
        self.feature_dims = tuple(int(d) for d in feature_dims)
        self.emb_size = emb_size
        self.hidden_size = hidden_size
        self.cf_mlp = cf_mlp
        self.train_features = train_features
        self.tied_items = tied_items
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
        self.reset_pool = reset_pool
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
        if self.use_rq and min(self.kmeans_items, self.total_items) * 4 < (
            self.codebook_size
        ):
            raise ValueError(
                "k-means needs at least codebook_size={} vectors, but kmeans_items "
                "and the catalog give {}".format(
                    self.codebook_size, min(self.kmeans_items, self.total_items) * 4
                )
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
            self.train_features,
            self.tied_items,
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
                self.rq_gradient,
                self.loss_reduction,
                self.quantize_items,
                self.quantize_views,
                self.reset_pool,
            )
            self._init_codebooks()
            self._run_stage(
                "rq", self.rq_epochs, self.rq_warmup_epochs, train_set, val_set
            )

    def _init_codebooks(self):
        import torch

        with torch.no_grad():
            channels = self.network._channels[
                : min(self.kmeans_items, self.total_items)
            ]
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
        progress = trange(n_epochs, desc=stage, disable=not self.verbose)
        for epoch in progress:
            warmup = epoch < n_warmup
            self.network.train()
            order = self.rng.permutation(len(self._bundles))
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                inputs, targets, views = self._batch(
                    order[start : start + self.batch_size]
                )
                losses = self.network(inputs, targets, views)
                loss = losses[3] if warmup else losses[0]
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(inputs)
            logs = dict(stage=stage, loss=total / len(order))
            if val_set is not None and (epoch + 1) % self.val_every == 0:
                key = self._validate(train_set, val_set)
                logs["val_score"], logs["val_ndcg"] = key
                if best_key is None or key > best_key:
                    best_key, best_state = key, self._state()
            if self.verbose:
                progress.set_postfix(loss=logs["loss"])
            self._epoch += 1
            self.on_epoch_end(self._epoch, **logs)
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
        res : A scalar or a Numpy array
            Score of the item, or of every item with shape ``(total_items,)``.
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
