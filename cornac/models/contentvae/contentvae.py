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

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def whiten_features(features, n_known, alpha=10.0):
    """ZCA/ridge-whiten item features using only known training items.

    Fitting mean and covariance strictly on ``features[:n_known]`` prevents
    data leakage from held-out cold-start items while transforming all items
    into the same whitened space.

    Parameters
    ----------
    features: numpy.ndarray, shape (total_items, feat_dim)
        Raw item content feature matrix covering known and unseen items.

    n_known: int
        Number of training items used to fit the mean and covariance.

    alpha: float, optional, default: 10.0
        Ridge stabilization added to the feature covariance diagonal.

    Returns
    -------
    whitened: numpy.ndarray, shape (total_items, feat_dim)
        ZCA/ridge-whitened float32 feature matrix.
    """
    f_tr = features[:n_known]
    mean = f_tr.mean(axis=0, keepdims=True)
    f_c = features - mean
    f_tr_c = f_c[:n_known]
    cov = f_tr_c.T @ f_tr_c + alpha * np.eye(f_tr_c.shape[1], dtype=np.float32)
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-8))) @ eigvecs.T
    return (f_c @ inv_sqrt).astype(np.float32)


class ResidualContentTower(nn.Module):
    """Residual MLP projecting item content features into the latent space."""

    def __init__(self, feat_dim, latent_dim, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, latent_dim),
        )
        self.res = (
            nn.Linear(feat_dim, latent_dim, bias=False)
            if feat_dim != latent_dim
            else nn.Identity()
        )

    def forward(self, x):
        return self.net(x) + self.res(x)


class ContentVAENet(nn.Module):
    """Dual-stream content-aware Mult-VAE with cosine-scaled decoder and masked ID residual."""

    def __init__(
        self,
        n_known,
        feat_dim,
        latent=200,
        hidden=400,
        content_hidden=256,
        input_dropout=0.5,
        content_dropout=0.2,
        init_scale=12.0,
    ):
        super().__init__()
        self.n_known = n_known
        self.input_drop = nn.Dropout(input_dropout)
        self.enc_cf = nn.Linear(n_known, hidden)
        self.enc_content = nn.Linear(feat_dim, hidden)
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)

        # Zero-initialized collaborative residuals so training starts content-driven
        self.Q = nn.Parameter(torch.zeros(n_known, latent))
        self.bi = nn.Parameter(torch.zeros(n_known))

        self.content_tower = ResidualContentTower(
            feat_dim, latent, content_hidden, dropout=content_dropout
        )
        self.content_bias = nn.Linear(feat_dim, 1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))

    def encode(self, x, f_known=None):
        x_norm = F.normalize(x, p=2, dim=-1)
        x_drop = self.input_drop(x_norm)
        h = self.enc_cf(x_drop)
        if f_known is not None:
            u_feat = F.normalize(x_drop @ f_known, p=2, dim=-1)
            h = h + self.enc_content(u_feat)
        h = torch.tanh(h)
        return self.mu(h), self.logvar(h)

    def item_params(self, features, mask):
        content_emb = self.content_tower(features)
        id_emb = torch.zeros_like(content_emb)
        known = slice(0, self.n_known)
        id_emb[known] = self.Q * mask[known].unsqueeze(-1)
        fused = content_emb + id_emb

        content_bias = self.content_bias(features).squeeze(-1)
        id_bias = torch.zeros_like(content_bias)
        id_bias[known] = self.bi * mask[known]
        bias = content_bias + id_bias
        return fused, bias
