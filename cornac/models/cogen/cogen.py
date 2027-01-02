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
"""Bundle completion and residual quantization for CoGen."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CHANNELS = 4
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
    # Assign distinct rows, so rounding cannot split copies of a row and keep the
    # clusters changing forever.
    rows, inverse = torch.unique(x, dim=0, return_inverse=True)
    previous = None
    i = 0
    while n_iters is None or i < n_iters:
        assigned = nearest(rows, centers)[inverse]
        # Stop when the clusters no longer change. Their labels still can: an
        # empty center re-seeded on a copy of a duplicated row takes its cluster.
        if previous is not None:
            pairs = torch.unique(previous * len(centers) + assigned)
            if len(pairs) == len(previous.unique()) == len(assigned.unique()):
                break
        previous = assigned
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
    """One quantization level with straight-through gradients."""

    def __init__(self, codebook_size, dim):
        super().__init__()
        self.embeddings = nn.Embedding(codebook_size, dim)

    def forward(self, r, valid):
        """Quantized output and codebook and commitment errors of valid rows."""
        rv = r[valid]
        weight = self.embeddings.weight
        idx = nearest(rv.detach(), weight.detach())
        e = F.embedding(idx, weight)
        codebook = (e - rv.detach()).square().sum(-1)
        commitment = (rv - e.detach()).square().sum(-1)
        quantized = rv + (e - rv).detach()
        out = torch.zeros_like(r).index_put((valid.nonzero().flatten(),), quantized)
        return out, codebook, commitment


class SharedResidualQuantizer(nn.Module):
    """Residual quantization with codebooks shared by all channels."""

    def __init__(self, codebook_size, n_levels, dim, commitment):
        super().__init__()
        self.levels = nn.ModuleList(
            [VectorQuantizer(codebook_size, dim) for _ in range(n_levels)]
        )
        self.dim = dim
        self.commitment = commitment

    @torch.no_grad()
    def init_codebooks(self, x, n_iters, rng):
        """Residual k-means over the rows of ``x``, one level after another."""
        valid = torch.ones(len(x), dtype=torch.bool, device=x.device)
        residual = x
        for level in self.levels:
            kmeans_(level.embeddings.weight, residual, n_iters, rng)
            quantized = level(residual, valid)[0]
            residual = residual - quantized

    def forward(self, channels, valid):
        """Quantized channels and mean loss over valid item occurrences."""
        outs = []
        per_row = channels.new_zeros(int(valid.sum()))
        for c in range(channels.shape[1]):
            z = channels[:, c]
            residual, total, errors = z, 0, []
            for level in self.levels:
                q, codebook, commitment = level(residual, valid)
                residual = residual - q
                total = total + q
                errors.append(codebook + self.commitment * commitment)
            recon = (z[valid] - total[valid]).square().sum(-1)
            per_row = per_row + (torch.stack(errors).mean(0) + recon) / self.dim
            outs.append(total)
        loss = per_row.mean() if len(per_row) else channels.new_zeros(())
        return torch.stack(outs, dim=1), loss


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
    ):
        super().__init__()
        self.num_items = len(media)
        self.dim, self.n_heads, self.n_layers = dim, n_heads, n_layers
        self.residual = residual
        self.cl_alpha, self.cl_temp = cl_alpha, cl_temp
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
        self.register_buffer("_channels", None, persistent=False)
        self.register_buffer("_items", None, persistent=False)

    def _new_pool(self):
        return nn.ModuleList(
            [
                ChannelPool(self.dim, self.n_heads, self.n_layers, self.residual)
                for _ in range(N_CHANNELS)
            ]
        )

    def add_quantizer(self, codebook_size, n_levels, commitment):
        """Start stage I-b: freeze the network, then initialize a new quantizer
        and pooling. Item channels are cached since they no longer change."""
        for p in self.parameters():
            p.requires_grad = False
            p.grad = None
        device = self.encoder.media_table.device
        self.quantizer = SharedResidualQuantizer(
            codebook_size, n_levels, self.dim, commitment
        ).to(device)
        self.bundle_pool = self._new_pool().to(device)
        for p in self.bundle_pool.parameters():
            p.requires_grad = True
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
            flat, loss = self.quantizer(z.reshape(b * n, k, d), ~padding.reshape(-1))
            z = flat.reshape(b, n, k, d)
        bundles = torch.stack(
            [pool(z[:, :, c], padding) for c, pool in enumerate(self.bundle_pool)],
            dim=1,
        )
        return bundles, loss

    def item_vectors(self):
        """Channels of every item on the item side, shape ``(n_items, 4, dim)``."""
        if self._items is not None:
            return self._items
        return self.decoder.forward_all()

    def forward(self, inputs, targets, views):
        """Total, completion, contrastive and quantization losses of a batch."""
        quantize = self.quantizer is not None
        bundles, rq_loss = self.bundle_vectors(inputs, quantize)
        items = self.item_vectors()
        logits = torch.einsum("bcd,ncd->bn", bundles, items)
        hot = logits.new_zeros(len(targets), self.num_items + 1)
        hot = hot.scatter_(1, targets, 1.0)[:, :-1]
        log_likelihood = (logits.log_softmax(dim=1) * hot).sum(1) / hot.sum(1)
        completion = -log_likelihood.mean()
        contrastive = logits.new_zeros(())
        if self.cl_alpha > 0:
            others = self.bundle_vectors(views, False)[0]
            a = F.normalize(bundles, dim=-1)
            b = F.normalize(others, dim=-1)
            sims = torch.einsum("icd,jcd->cij", a, b) / self.cl_temp
            labels = torch.arange(len(inputs), device=inputs.device).repeat(N_CHANNELS)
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
