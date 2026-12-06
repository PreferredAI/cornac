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
"""Completion, residual quantization and generation modules for CoGen."""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

N_CHANNELS = 4
N_SLOTS = 4
EPS = 1e-9


def init_linear(module):
    """Kaiming-uniform weights and zero biases for linear layers."""
    if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def mlp(in_dim, hidden_size, out_dim):
    """Two linear layers with a GELU in between."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_size), nn.GELU(), nn.Linear(hidden_size, out_dim)
    )


def squared_distances(x, centers):
    """Squared Euclidean distances, shape ``(len(x), len(centers))``."""
    return (
        x.square().sum(1, keepdim=True)
        + centers.square().sum(1).unsqueeze(0)
        - 2 * x @ centers.T
    )


@torch.no_grad()
def nearest(x, centers, chunk=16384):
    """Index of the nearest center of every row of ``x``, computed in chunks."""
    return torch.cat(
        [squared_distances(rows, centers).argmin(dim=1) for rows in x.split(chunk)]
    )


@torch.no_grad()
def kmeans_(weight, x, n_iters, rng):
    """Lloyd k-means of ``x`` into ``weight``, run on the CPU. Empty clusters
    restart from a random row."""
    device = weight.device
    x = x.detach().cpu()
    centers = x[torch.as_tensor(rng.choice(len(x), len(weight), replace=False))]
    i = 0
    while n_iters is None or i < n_iters:
        assigned = nearest(x, centers)
        counts = torch.bincount(assigned, minlength=len(centers))
        sums = torch.zeros_like(centers).index_add_(0, assigned, x)
        updated = sums / counts.clamp_min(1).unsqueeze(1).to(sums.dtype)
        empty = (counts == 0).nonzero().flatten()
        if len(empty):
            updated[empty] = x[torch.as_tensor(rng.randint(len(x), size=len(empty)))]
        moved = (updated - centers).norm(dim=1).max()
        centers = updated
        i += 1
        if moved < 1e-10:
            break
    weight.copy_(centers.to(device))


class ItemEncoder(nn.Module):
    """Item channels (shared, text, media, CF). The shared channel is a
    softmax-weighted sum of the projected modalities, each specific channel
    its modality minus the shared one. Feature rows are L2-normalized at
    initialization and stored as trainable parameters. Index ``n_items`` is
    padding."""

    def __init__(
        self,
        media,
        text,
        cf,
        dim,
        hidden_size,
        cf_mlp,
    ):
        super().__init__()
        self.padding_idx = len(media)
        tables = [
            F.pad(F.normalize(x, dim=-1), (0, 0, 0, 1)) for x in (media, text, cf)
        ]
        for name, table in zip(("media", "text", "cf"), tables):
            setattr(self, name + "_table", nn.Parameter(table))
        self.media_proj = mlp(media.shape[1], hidden_size, dim)
        self.text_proj = mlp(text.shape[1], hidden_size, dim)
        self.cf_proj = mlp(cf.shape[1], hidden_size, dim) if cf_mlp else nn.GELU()
        self.query = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1, bias=False)
        )
        self.apply(init_linear)

    def forward(self, item_ids):
        """Channels of ``item_ids``, shape ``item_ids.shape + (4, dim)``."""
        text = self.text_proj(F.embedding(item_ids, self.text_table))
        media = self.media_proj(F.embedding(item_ids, self.media_table))
        cf = self.cf_proj(F.embedding(item_ids, self.cf_table))
        modalities = torch.stack((text, media, cf), dim=-2)
        weights = self.query(modalities).squeeze(-1).softmax(dim=-1)
        shared = (weights.unsqueeze(-1) * modalities).sum(dim=-2)
        channels = torch.stack(
            (shared, text - shared, media - shared, cf - shared), dim=-2
        )
        return channels.masked_fill((item_ids == self.padding_idx)[..., None, None], 0)

    def forward_all(self):
        """Channels of every item, shape ``(n_items, 4, dim)``."""
        return self(torch.arange(self.padding_idx, device=self.media_table.device))


class SelfAttention(nn.Module):
    """Multi-head self-attention on layer-normalized input, without a value
    projection."""

    def __init__(self, dim, n_heads, residual):
        super().__init__()
        if dim % n_heads:
            raise ValueError("emb_size must be divisible by n_heads")
        self.n_heads = n_heads
        self.residual = residual
        self.norm = nn.LayerNorm(dim, eps=EPS, elementwise_affine=False)
        self.w_q = nn.Linear(dim, dim, bias=False)
        self.w_k = nn.Linear(dim, dim, bias=False)

    def forward(self, x, padding):
        b, n, d = x.shape
        h = self.n_heads
        x = self.norm(x)
        q = self.w_q(x).view(b, n, h, d // h).transpose(1, 2)
        k = self.w_k(x).view(b, n, h, d // h).transpose(1, 2)
        v = x.view(b, n, h, d // h).transpose(1, 2)
        scores = (q * (d // h) ** -0.5) @ k.transpose(-1, -2)
        weights = scores.masked_fill(padding[:, None, None, :], -1e9).softmax(-1)
        y = (weights @ v).transpose(1, 2).reshape(b, n, d)
        return y + x if self.residual else y


class ChannelPool(nn.Module):
    """Self-attention layers followed by a masked mean over the items."""

    def __init__(self, dim, n_heads, n_layers, residual):
        super().__init__()
        self.layers = nn.ModuleList(
            [SelfAttention(dim, n_heads, residual) for _ in range(n_layers)]
        )

    def forward(self, x, padding):
        for layer in self.layers:
            x = layer(x, padding)
        x = x.masked_fill(padding[..., None], 0).sum(dim=1)
        return x / ((~padding).sum(dim=1, keepdim=True) + EPS)


class VectorQuantizer(nn.Module):
    """One quantization level with codeword or straight-through gradients."""

    def __init__(self, codebook_size, dim, gradient="straight_through"):
        super().__init__()
        self.embeddings = nn.Embedding(codebook_size, dim)
        self.gradient = gradient

    def forward(self, r, valid):
        """Output, codebook and commitment errors of the valid rows, and codes
        (-1 when invalid)."""
        rv = r[valid]
        weight = self.embeddings.weight
        idx = nearest(rv.detach(), weight.detach())
        e = F.embedding(idx, weight)
        codebook = (e - rv.detach()).square().sum(-1)
        commitment = (rv - e.detach()).square().sum(-1)
        quantized = e if self.gradient == "codeword" else rv + (e - rv).detach()
        out = torch.zeros_like(r).index_put((valid.nonzero().flatten(),), quantized)
        codes = torch.full((len(r),), -1, dtype=torch.long, device=r.device)
        codes[valid] = idx
        return out, codebook, commitment, codes


class SharedResidualQuantizer(nn.Module):
    """Residual quantization with codebooks shared by all channels."""

    def __init__(
        self,
        codebook_size,
        n_levels,
        dim,
        commitment,
        reduction,
        gradient="straight_through",
    ):
        super().__init__()
        self.levels = nn.ModuleList(
            [VectorQuantizer(codebook_size, dim, gradient) for _ in range(n_levels)]
        )
        self.dim = dim
        self.commitment = commitment
        self.reduction = reduction

    @torch.no_grad()
    def init_codebooks(self, x, n_iters, rng):
        """Residual k-means over the rows of ``x``, one level after another."""
        valid = torch.ones(len(x), dtype=torch.bool, device=x.device)
        residual = x
        for level in self.levels:
            kmeans_(level.embeddings.weight, residual, n_iters, rng)
            quantized = level(residual, valid)[0]
            residual = residual - quantized

    def forward(self, channels, valid=None, per_item=False):
        """Quantized channels, codes and mean or padding-masked per-item loss."""
        if valid is None:
            valid = torch.ones(len(channels), dtype=torch.bool, device=channels.device)
        outs, codes = [], []
        per_row = channels.new_zeros(int(valid.sum()))
        for c in range(channels.shape[1]):
            z = channels[:, c]
            residual, total, errors, level_codes = z, 0, [], []
            for level in self.levels:
                q, codebook, commitment, idx = level(residual, valid)
                residual = residual - q
                total = total + q
                errors.append(codebook + self.commitment * commitment)
                level_codes.append(idx)
            recon = (z[valid] - total[valid]).square().sum(-1)
            if self.reduction == "paper":
                per_row = per_row + torch.stack(errors).sum(0) + recon
            else:
                per_row = per_row + (torch.stack(errors).mean(0) + recon) / self.dim
            outs.append(total)
            codes.append(torch.stack(level_codes, dim=-1))
        if per_item:
            loss = channels.new_zeros(len(channels)).masked_scatter(valid, per_row)
        else:
            loss = per_row.mean() if len(per_row) else channels.new_zeros(())
        return torch.stack(outs, dim=1), torch.stack(codes, dim=1), loss


class CoGenNet(nn.Module):
    """Stage I network with separate bundle and candidate item encoders, and
    residual quantization after :meth:`add_quantizer`."""

    def __init__(
        self,
        media,
        text,
        cf,
        dim,
        hidden_size,
        n_heads,
        n_layers,
        residual,
        cf_mlp,
        cl_alpha,
        cl_temp,
        loss_reduction,
    ):
        super().__init__()
        self.num_items = len(media)
        self.dim, self.n_heads, self.n_layers = dim, n_heads, n_layers
        self.residual = residual
        self.cl_alpha, self.cl_temp = cl_alpha, cl_temp
        self.loss_reduction = loss_reduction
        self.encoder = ItemEncoder(
            media,
            text,
            cf,
            dim,
            hidden_size,
            cf_mlp,
        )
        self.decoder = ItemEncoder(
            media,
            text,
            cf,
            dim,
            hidden_size,
            cf_mlp,
        )
        self.bundle_pool = self._new_pool()
        self.quantizer = None
        self.quantize_items = False
        self.quantize_views = False
        self._channels = None
        self._items = None

    def _new_pool(self):
        return nn.ModuleList(
            [
                ChannelPool(self.dim, self.n_heads, self.n_layers, self.residual)
                for _ in range(N_CHANNELS)
            ]
        )

    def add_quantizer(
        self,
        codebook_size,
        n_levels,
        commitment,
        reduction,
        quantize_items,
        quantize_views,
        rq_gradient="straight_through",
    ):
        """Start stage I-b: freeze the network, then initialize a new quantizer
        and pooling. Item channels are cached since they no longer change."""
        for p in self.parameters():
            p.requires_grad = False
            p.grad = None
        device = self.encoder.media_table.device
        self.quantizer = SharedResidualQuantizer(
            codebook_size, n_levels, self.dim, commitment, reduction, rq_gradient
        ).to(device)
        self.bundle_pool = self._new_pool().to(device)
        for p in self.bundle_pool.parameters():
            p.requires_grad = True
        self.quantize_items = quantize_items
        self.quantize_views = quantize_views
        with torch.no_grad():
            channels = self.encoder.forward_all()
            self._channels = F.pad(channels, (0, 0, 0, 0, 0, 1))
            self._items = self.decoder.forward_all()

    def channels(self, item_ids):
        """Channels of padded item sequences, from the encoder or its cache."""
        if self._channels is not None:
            return self._channels[item_ids]
        return self.encoder(item_ids)

    def bundle_vectors(self, item_ids, quantize):
        """Bundle vectors ``(batch, 4, dim)`` and quantization loss."""
        z = self.channels(item_ids)
        padding = item_ids == self.num_items
        loss = z.new_zeros(())
        if quantize:
            b, n, k, d = z.shape
            paper = self.loss_reduction == "paper"
            flat, _, loss = self.quantizer(
                z.reshape(b * n, k, d), ~padding.reshape(-1), per_item=paper
            )
            if paper:
                # Eq. 9 is per item; average members within each bundle, then sum bundles.
                loss = (
                    loss.reshape(b, n).sum(1) / (~padding).sum(1).clamp_min(1)
                ).sum()
            z = flat.reshape(b, n, k, d)
        bundles = torch.stack(
            [pool(z[:, :, c], padding) for c, pool in enumerate(self.bundle_pool)],
            dim=1,
        )
        return bundles, loss

    def item_vectors(self):
        """Channels of every item on the item side, shape ``(n_items, 4, dim)``."""
        if self._items is not None:
            items = self._items
        else:
            items = self.decoder.forward_all()
        if self.quantizer is not None and self.quantize_items:
            items = self.quantizer(items)[0]
        return items

    def forward(self, inputs, targets, views):
        """Total, completion, contrastive and quantization losses of a batch."""
        quantize = self.quantizer is not None
        bundles, rq_loss = self.bundle_vectors(inputs, quantize)
        if quantize and self.quantize_items:
            items, _, candidate_loss = self.quantizer(self._items)
            # Both frozen encoders need candidate and bundle RQ supervision.
            scale = len(inputs) if self.loss_reduction == "paper" else 1
            rq_loss = (rq_loss + scale * candidate_loss) / 2
        else:
            items = self.item_vectors()
        logits = torch.einsum("bcd,ncd->bn", bundles, items)
        hot = logits.new_zeros(len(targets), self.num_items + 1)
        hot = hot.scatter_(1, targets, 1.0)[:, :-1]
        log_likelihood = (logits.log_softmax(dim=1) * hot).sum(1) / hot.sum(1)
        completion = (
            -log_likelihood.sum()
            if self.loss_reduction == "paper"
            else -log_likelihood.mean()
        )
        contrastive = logits.new_zeros(())
        if self.cl_alpha > 0:
            others = self.bundle_vectors(views, quantize and self.quantize_views)[0]
            a = F.normalize(bundles, dim=-1)
            b = F.normalize(others, dim=-1)
            if self.loss_reduction == "paper":
                positive = (a * b).sum(dim=-1).T / self.cl_temp
                negatives = torch.einsum("icd,jcd->cij", a, a) / self.cl_temp
                ce = (negatives.logsumexp(dim=-1) - positive).sum()
            else:
                sims = torch.einsum("icd,jcd->cij", a, b) / self.cl_temp
                labels = torch.arange(len(inputs), device=inputs.device).repeat(
                    N_CHANNELS
                )
                ce = F.cross_entropy(sims.reshape(-1, len(inputs)), labels)
            contrastive = self.cl_alpha * ce
        return completion + contrastive + rq_loss, completion, contrastive, rq_loss


def bundle_views(items, ratio, mode, replace_from, num_items, rng):
    """Shuffled bundle and its augmented view, which keeps
    ``min(round(n * ratio + 0.5), n - 1)`` items and drops ("ID") or replaces
    ("IR") the others. 'bundle' samples the release's bundle-size ID range;
    'catalog' samples the full catalog."""
    items = items[rng.permutation(len(items))]
    n = len(items)
    keep = min(int(np.round(n * ratio + 0.5)), n - 1)
    if mode == "ID":
        return items, items[:keep]
    # Preserve the release's bundle-size range rather than mapping to member IDs.
    pool = n if replace_from == "bundle" else num_items
    replaced = rng.choice(pool, n - keep, replace=False)
    return items, np.concatenate([items[:keep], replaced])


def pad(rows, width, value):
    """Rows cut or padded with ``value`` to ``width``."""
    out = np.full((len(rows), width), value, dtype=np.int64)
    for i, row in enumerate(rows):
        row = row[:width]
        out[i, : len(row)] = row
    return out

class CoGenGenerator(nn.Module):
    """Frozen RQ features, a user/history encoder, and parallel item slots."""

    def __init__(self, item_codes, codebooks, owner_features, bundle_pool):
        super().__init__()
        self.num_items = len(item_codes)
        self.dim = codebooks.shape[-1]
        padding = item_codes.new_full((1, N_CHANNELS, item_codes.shape[-1]), -1)
        self.register_buffer("item_codes", torch.cat((item_codes.detach(), padding)))
        self.register_buffer("codebooks", codebooks.detach().clone())
        self.register_buffer("owner_features", owner_features.detach().clone())
        self.bundle_pool = copy.deepcopy(bundle_pool)
        self.bundle_pool.requires_grad_(True)
        self.channel_embeddings = nn.Embedding(N_CHANNELS, self.dim)
        encoder_layer = nn.TransformerEncoderLayer(
            self.dim, 4, dim_feedforward=self.dim, dropout=0.0, batch_first=True
        )
        self.history_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=3, enable_nested_tensor=False
        )
        self.slot_queries = nn.Parameter(torch.randn(1, N_SLOTS, self.dim))
        decoder_layer = nn.TransformerDecoderLayer(self.dim, 4, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=3)
        self.heads = nn.ModuleList(
            [
                mlp(N_CHANNELS * self.dim, self.dim, self.num_items)
                for _ in range(N_SLOTS)
            ]
        )

    def item_vectors(self, item_ids):
        """Reconstruct channels from all RQ levels, zeroing padding items."""
        codes = self.item_codes[item_ids]
        vectors = self.codebooks.new_zeros(*codes.shape[:-1], self.dim)
        for depth, codebook in enumerate(self.codebooks):
            vectors = vectors + F.embedding(codes[..., depth].clamp_min(0), codebook)
        return vectors.masked_fill((item_ids == self.num_items)[..., None, None], 0)

    def forward(self, owners, history):
        """Return item logits (B, 4, catalog) and channel vectors (B, 4, 4, D).

        ``history`` contains item IDs with shape (B, history length, items per
        bundle); ``num_items`` marks padding. No history positions are encoded.
        """
        batch, length, width = history.shape
        channels = self.channel_embeddings.weight
        memory = self.owner_features[owners].unsqueeze(1)
        memory_mask = torch.zeros(batch, 1, dtype=torch.bool, device=history.device)
        if length:
            padding = history == self.num_items
            items = self.item_vectors(history)
            pooled = torch.stack(
                [
                    pool(
                        items[:, :, :, c].reshape(batch * length, width, self.dim),
                        padding.reshape(batch * length, width),
                    )
                    for c, pool in enumerate(self.bundle_pool)
                ],
                dim=1,
            ).reshape(batch, length, N_CHANNELS, self.dim)
            history_tokens = (pooled + channels).reshape(batch, -1, self.dim)
            memory = torch.cat((memory, history_tokens), dim=1)
            history_mask = padding.all(-1).unsqueeze(-1).expand(-1, -1, N_CHANNELS)
            memory_mask = torch.cat((memory_mask, history_mask.reshape(batch, -1)), 1)
        memory = self.history_encoder(memory, src_key_padding_mask=memory_mask)
        queries = self.slot_queries.unsqueeze(2) + channels
        queries = queries.expand(batch, -1, -1, -1).reshape(batch, -1, self.dim)
        generated = self.decoder(
            queries, memory, memory_key_padding_mask=memory_mask
        ).reshape(batch, N_SLOTS, N_CHANNELS, self.dim)
        flat = generated.flatten(2)
        logits = torch.stack([head(flat[:, s]) for s, head in enumerate(self.heads)], 1)
        return logits, generated


def matched_loss(logits, generated, targets, target_vectors, semantic_weight):
    """Sum matched CE and squared L2 errors per bundle, then batch-mean.
    Canonical target columns make tied classification costs order-independent.
    """
    order = targets.argsort(dim=1)
    ids = targets.gather(1, order)
    log_probs = logits.log_softmax(-1)
    costs = -log_probs.detach().gather(
        2, ids[:, None, :].expand(-1, logits.shape[1], -1)
    )
    # Four targets fill all four slots, so Hungarian rows are already in slot order.
    assignments = np.stack(
        [linear_sum_assignment(cost)[1] for cost in costs.cpu().numpy()]
    )
    matched = torch.as_tensor(assignments, device=logits.device)
    columns = order.gather(1, matched)
    matched_ids = targets.gather(1, columns)
    ce = -log_probs.gather(2, matched_ids.unsqueeze(-1)).squeeze(-1).sum(1).mean()
    anchors = target_vectors.detach().gather(
        1, columns[..., None, None].expand_as(target_vectors)
    )
    squared_l2 = (generated - anchors).square().flatten(1).sum(1).mean()
    return ce + semantic_weight * squared_l2, ce, squared_l2
