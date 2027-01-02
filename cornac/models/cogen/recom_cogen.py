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

"""Multimodal bundle completion."""

import numpy as np
from tqdm.auto import trange

from ..recommender import BundleConstructionRecommender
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

    cf_mlp: bool, default: False
        Project CF features with an MLP. False only applies a GELU, as the
        released code does, and needs CF features of width ``emb_size``.

    n_heads: int, default: 1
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

    replace_from: {'bundle', 'catalog'}, default: 'catalog'
        Source range for IR replacement, sampled without replacement. 'bundle'
        reproduces the release: sample integers from zero to the bundle size
        minus one and use them directly as item IDs, without mapping them to
        bundle members. 'catalog' samples from all catalog item IDs. Ignored
        for ID augmentation.

    cl_alpha: float, default: 0.5
        Weight of the contrastive loss. Zero turns it off.

    cl_temp: float, default: 0.01
        Temperature of the contrastive loss.

    use_rq: bool, default: True
        Run stage I-b after stage I-a.

    codebook_size: int, default: 4096
        Number of codewords per level.

    rq_depth: int, default: 3
        Number of quantization levels.

    commitment: float, default: 0.25
        Weight of the commitment loss.

    kmeans_items: int, default: 3000
        Number of leading items from the bundle encoder used to initialize codebooks.

    kmeans_iters: int, optional, default: None
        Maximum k-means iterations per level. None runs until convergence, as
        the released code does.

    base_epochs: int, default: 200
        Maximum number of continuous training epochs.

    rq_epochs: int, default: 200
        Number of epochs of stage I-b.

    rq_warmup_epochs: int, default: 20
        Leading epochs of stage I-b that train only the quantization loss.
        The released code uses 20.

    val_every: int, default: 2
        With a validation set, each stage keeps the weights with the best
        validation Recall@10, checked every ``val_every`` epochs and at the
        epoch budget.

    batch_size: int, default: 128
        Number of training bundles per batch.

    learning_rate: float, default: 1e-3
        Learning rate.

    weight_decay: float, default: 1e-5
        Decoupled weight decay for AdamW.

    use_gpu: bool, default: False
        Train on CPU by default. Set to True to use CUDA when available.

    trainable: bool, default: True
        Whether to train. False skips training; prediction requires previously
        fitted caches and the original instance and item mappings.

    verbose: bool, default: False
        Display training progress and epoch losses.

    seed: int, optional, default: None
        Initialization, augmentation and minibatch-order seed.

    early_stopping: dict, optional
        Cornac validation stopping settings (min_delta and patience), applied
        separately per stage. Patience is not counted during the warm-up of
        stage I-b. By default both stages run their full budget.

    Notes
    -----
    The release uses separate encoders for bundle members and candidate items.
    Only the original bundle is quantized. Candidates and augmented views stay
    continuous. With the release preset on the published POG split (seed 40),
    test Recall@20 is 0.0289 before quantization and 0.0284 after it; the
    paper reports 0.0297.

    Eq. 7 as printed includes the original bundle itself among the same-view
    comparisons in the denominator, favoring alignment of the paired views.
    CoGen follows the release in comparing original bundles against augmented
    bundles. Checkpoints are selected on validation for each stage.

    References
    ----------
    Yang, Y., Zhang, Q., Wang, S., Zhang, Y., & Wang, C. (2026). CoGen: A
    Two-Stage Unified Multi-modal Framework for Bundle Construction via
    Discrete Semantics Transfer. Proceedings of the 32nd ACM SIGKDD Conference
    on Knowledge Discovery and Data Mining V.2, pp. 6080–6091.
    https://doi.org/10.1145/3770855.3818008

    """

    def __init__(
        self,
        name="CoGen",
        feature_dims=None,
        emb_size=64,
        hidden_size=256,
        cf_mlp=False,
        n_heads=1,
        n_layers=1,
        residual=False,
        max_len=200,
        bundle_ratio=0.5,
        augment="IR",
        replace_from="catalog",
        cl_alpha=0.5,
        cl_temp=0.01,
        use_rq=True,
        codebook_size=4096,
        rq_depth=3,
        commitment=0.25,
        kmeans_items=3000,
        kmeans_iters=None,
        base_epochs=200,
        rq_epochs=200,
        rq_warmup_epochs=20,
        val_every=2,
        batch_size=128,
        learning_rate=1e-3,
        weight_decay=1e-5,
        use_gpu=False,
        trainable=True,
        verbose=False,
        seed=None,
        early_stopping=None,
    ):
        super().__init__(name=name, trainable=trainable, verbose=verbose)
        if feature_dims is None:
            raise TypeError("feature_dims is required")
        if len(feature_dims) != 3 or min(feature_dims) <= 0:
            raise ValueError(
                "feature_dims must give positive media, text and CF widths"
            )
        if augment not in ("ID", "IR") or replace_from not in ("bundle", "catalog"):
            raise ValueError(
                "use ID or IR augmentation and bundle or catalog replacement"
            )
        if not 0 < bundle_ratio < 1:
            raise ValueError("bundle_ratio must be in (0, 1)")
        if val_every < 1:
            raise ValueError("val_every must be positive")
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
        self.use_rq = use_rq
        self.codebook_size = codebook_size
        self.rq_depth = rq_depth
        self.commitment = commitment
        self.kmeans_items = kmeans_items
        self.kmeans_iters = kmeans_iters
        self.base_epochs = base_epochs
        self.rq_epochs = rq_epochs
        self.rq_warmup_epochs = rq_warmup_epochs
        self.val_every = val_every
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.use_gpu = use_gpu
        self.seed = seed
        self.early_stopping = early_stopping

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
        if self.early_stopping is not None and val_set is None:
            raise ValueError("early_stopping requires validation bundles")
        features = self._item_features(train_set)
        self._contexts = self._given_items(train_set)

        import torch

        self.rng = get_rng(self.seed)
        self._device = torch.device(
            "cuda" if self.use_gpu and torch.cuda.is_available() else "cpu"
        )
        devices = [self._device] if self._device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices, enabled=self.seed is not None):
            if self.seed is not None:
                torch.manual_seed(self.seed)
            self._train(train_set, val_set, features)
        # Keep fitted weights and scoring vectors portable through Cornac save/load.
        self._device = torch.device("cpu")
        self.network.cpu()
        self._item_vectors = self._item_vectors.cpu()
        self._bundle_vectors = self._bundle_vectors.cpu()
        return self

    def _item_features(self, train_set):
        modality = train_set.item_feature
        if modality is None or modality.features is None:
            raise ValueError(
                "CoGen requires item features, e.g. item_feature=FeatureModality(...)"
            )
        if (
            modality.ids is None
            or list(modality.ids[: self.total_items]) != self.item_ids
        ):
            raise ValueError("item feature IDs must match the catalog row order")
        features = np.asarray(modality.features[: self.total_items], dtype=np.float32)
        if features.shape != (self.total_items, sum(self.feature_dims)):
            raise ValueError(
                "item feature shape must match the catalog and feature_dims"
            )
        if not np.isfinite(features).all():
            raise ValueError("item features contain NaN or infinite values")
        if not self.cf_mlp and self.feature_dims[2] != self.emb_size:
            raise ValueError("CF feature width must equal emb_size when cf_mlp=False")
        if (
            self.use_rq
            and 4 * min(self.kmeans_items, self.total_items) < self.codebook_size
        ):
            raise ValueError(
                "too few item channels to initialize the requested codebook"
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
        ).to(self._device)
        partial = set(train_set.partial_bundles.tolist())
        self._bundles = [
            np.unique(train_set.bundle_items(i))
            for i in np.unique(train_set.uir_tuple[0])
            if int(i) not in partial
        ]
        self._width = min(self.max_len, max(len(b) for b in self._bundles))
        stages = [("base", self.base_epochs, 0)]
        if self.use_rq:
            stages.append(("rq", self.rq_epochs, self.rq_warmup_epochs))

        stopping = (
            {"patience": float("inf")}
            if self.early_stopping is None
            else self.early_stopping
        )
        for stage, epochs, warmup in stages:
            if stage == "rq":
                self.network.add_quantizer(
                    self.codebook_size, self.rq_depth, self.commitment
                )
                channels = self.network._channels[
                    : min(self.total_items, self.kmeans_items)
                ]
                self.network.quantizer.init_codebooks(
                    channels.reshape(-1, self.emb_size), self.kmeans_iters, self.rng
                )
                epoch_offset = self.current_epoch
                self.reset_info()
                self.current_epoch = epoch_offset
            best_state = None
            optimizer = torch.optim.AdamW(
                (p for p in self.network.parameters() if p.requires_grad),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            progress = trange(epochs, desc=stage, disable=not self.verbose)
            for epoch in progress:
                logs = self._train_epoch(optimizer, epoch < warmup)
                logs["stage"] = stage
                if val_set is not None and (
                    (epoch + 1) % self.val_every == 0 or epoch + 1 == epochs
                ):
                    stop = self.early_stop(train_set, val_set, **stopping, **logs)
                    if epoch < warmup:
                        # patience starts once the full loss is trained
                        self.wait = self.stopped_epoch = 0
                        stop = False
                    if self.best_epoch == self.current_epoch:
                        best_state = {
                            k: v.detach().to("cpu", copy=True)
                            for k, v in self.network.state_dict().items()
                        }
                    if stop:
                        break
                else:
                    self.current_epoch += 1
                    self.on_epoch_end(self.current_epoch, **logs)
                if self.verbose:
                    progress.set_postfix(loss=logs["loss"])
            if best_state is not None:
                self.network.load_state_dict(best_state)
        self._refresh_cache()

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

    def _train_epoch(self, optimizer, warmup):
        self.network.train()
        order = self.rng.permutation(len(self._bundles))
        totals = dict(loss=0.0, completion_loss=0.0, contrastive_loss=0.0, rq_loss=0.0)
        for start in range(0, len(order), self.batch_size):
            inputs, targets, views = self._batch(order[start : start + self.batch_size])
            losses = self.network(inputs, targets, views)
            loss = losses[3] if warmup else losses[0]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            for name, value in zip(totals, (loss, *losses[1:])):
                totals[name] += value.item() * len(inputs)
        return {name: value / len(order) for name, value in totals.items()}

    def monitor_value(self, train_set, val_set):
        """Validation Recall@10 on missing items, excluding the given items."""
        if val_set is None:
            return None
        from ...eval_methods import ranking_eval
        from ...metrics import Recall

        self._refresh_cache()
        return ranking_eval(
            self, [Recall(k=10)], train_set, val_set, exclude_unknowns=False
        )[0][0]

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
