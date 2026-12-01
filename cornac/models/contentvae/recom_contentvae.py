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

from ...exception import ScoreException
from ..recommender import Recommender


class ContentVAE(Recommender):
    """Whitened Residual Content-Aware Variational Autoencoder (ContentVAE).

    Combines leak-free ZCA/ridge item feature whitening, a dual-stream
    collaborative + content Mult-VAE with a cosine-scaled decoder and
    Bernoulli-masked collaborative item residuals, and a calibrated inductive
    collaborative-content linear bridge to score both warm and unseen
    (cold-start) items.

    Parameters
    ----------
    name: string, optional, default: 'ContentVAE'
        The name of the recommender model.

    latent_dim: int, optional, default: 200
        The dimension of the latent user and item representations.

    hidden_dim: int, optional, default: 400
        The hidden dimension of the dual-stream user encoder.

    content_hidden: int, optional, default: 256
        The hidden dimension of the residual item content tower.

    item_dropout: float, optional, default: 0.3
        Probability of masking the collaborative item ID residual during
        training. Use ``0.3`` for hybrid warm/cold mode and ``1.0`` for
        content-only mode (strongest on strict cold-start and ultra-sparse
        catalogs).

    input_dropout: float, optional, default: 0.5
        Dropout probability applied to the normalized user interaction history
        at the encoder input.

    content_dropout: float, optional, default: 0.2
        Dropout probability inside the residual content tower.

    beta: float, optional, default: 0.2
        Maximum weight of the KL divergence term, linearly annealed over the
        first half of training steps.

    n_epochs: int, optional, default: 50
        The number of training epochs.

    batch_size: int, optional, default: 256
        The number of users per mini-batch.

    learning_rate: float, optional, default: 0.001
        The initial learning rate for AdamW with cosine annealing.

    weight_decay: float, optional, default: 0.0001
        The L2 weight decay coefficient for AdamW.

    whiten_alpha: float, optional, default: 10.0
        Ridge regularization for leak-free ZCA feature whitening fitted on
        training items.

    use_bridge: boolean, optional, default: True
        When True, combines the Mult-VAE with a calibrated zero-diagonal
        collaborative-content linear bridge across warm and cold items.

    collab_lamb: float or None, optional, default: None
        L2 regularization for the collaborative Gram matrix in hybrid mode.
        When None, adapts automatically to ``max(10.0, 1.5 * mean_item_degree)``.

    vae_weight: float, optional, default: 0.30
        Weight applied to the standardized Mult-VAE score in the calibrated
        bridge. ``0.50`` is recommended when ``item_dropout=1.0``.

    content_weight: float, optional, default: 0.25
        Weight applied to the standardized whitened content-ridge score for
        warm items in hybrid mode.

    trainable: boolean, optional, default: True
        When False, the model is not trained and Cornac assumes that the model
        is already pre-trained.

    verbose: boolean, optional, default: False
        When True, training loss logs are displayed every 10 epochs.

    seed: int, optional, default: None
        Random seed for reproducibility.

    use_gpu: boolean, optional, default: False
        If True and CUDA is available, training is performed on GPU.

    References
    ----------
    * Ramagundam, Shashishekhar, and Niharika Karne. "ContentVAE: Whitened
      Residual Content-Aware Variational Autoencoder for Warm-Start and
      Cold-Start Top-N Recommendation." Preprint, 2026.
      https://github.com/shashishekhar37/contentvae
    """

    def __init__(
        self,
        name="ContentVAE",
        latent_dim=200,
        hidden_dim=400,
        content_hidden=256,
        item_dropout=0.3,
        input_dropout=0.5,
        content_dropout=0.2,
        beta=0.2,
        n_epochs=50,
        batch_size=256,
        learning_rate=1e-3,
        weight_decay=1e-4,
        whiten_alpha=10.0,
        use_bridge=True,
        collab_lamb=None,
        vae_weight=0.30,
        content_weight=0.25,
        trainable=True,
        verbose=False,
        seed=None,
        use_gpu=False,
    ):
        super().__init__(name=name, trainable=trainable, verbose=verbose)
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.content_hidden = content_hidden
        self.item_dropout = item_dropout
        self.input_dropout = input_dropout
        self.content_dropout = content_dropout
        self.beta = beta
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.whiten_alpha = whiten_alpha
        self.use_bridge = use_bridge
        self.collab_lamb = collab_lamb
        self.vae_weight = vae_weight
        self.content_weight = content_weight
        self.seed = seed
        self.use_gpu = use_gpu

    def fit(self, train_set, val_set=None):
        """Fit the model to observations and item content features.

        Parameters
        ----------
        train_set: :obj:`cornac.data.Dataset`, required
            User-Item preference data with an ``item_feature`` modality.

        val_set: :obj:`cornac.data.Dataset`, optional, default: None
            User-Item preference data for model selection purposes.

        Returns
        -------
        self : object
        """
        Recommender.fit(self, train_set, val_set)

        if not self.trainable:
            if self.verbose:
                print("%s is trained already (trainable = False)" % (self.name))
            return self

        import torch
        import torch.nn.functional as F

        from .contentvae import ContentVAENet, whiten_features

        device = torch.device(
            "cuda:0" if (self.use_gpu and torch.cuda.is_available()) else "cpu"
        )

        if self.seed is not None:
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(self.seed)

        if train_set.item_feature is None:
            raise ValueError("ContentVAE requires an `item_feature` modality.")

        feats_raw = np.asarray(train_set.item_feature.features, dtype=np.float32)
        n_items = train_set.num_items
        if feats_raw.shape[0] < n_items:
            raise ValueError(
                f"item_feature has {feats_raw.shape[0]} rows, fewer than {n_items} training items."
            )

        # Align strictly to total_items for Cornac's Recommender.rank() compatibility
        feats_raw = feats_raw[: self.total_items]
        feats_w = whiten_features(feats_raw, n_items, alpha=self.whiten_alpha)

        f_all = torch.as_tensor(feats_w, device=device)
        f_known = f_all[:n_items]
        x_csr = (train_set.csr_matrix > 0).astype(np.float32)
        x_np = x_csr.toarray() if hasattr(x_csr, "toarray") else np.asarray(x_csr)
        self._X_np = x_np
        x_tensor = torch.as_tensor(x_np, device=device)
        n_users = x_tensor.shape[0]

        self.net = ContentVAENet(
            n_known=n_items,
            feat_dim=feats_w.shape[1],
            latent=self.latent_dim,
            hidden=self.hidden_dim,
            content_hidden=self.content_hidden,
            input_dropout=self.input_dropout,
            content_dropout=self.content_dropout,
        ).to(device)

        opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        total_steps = max(1, self.n_epochs * math.ceil(n_users / self.batch_size))
        anneal_steps = max(1, total_steps // 2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, self.n_epochs), eta_min=1e-5
        )

        step = 0
        for epoch in range(self.n_epochs):
            self.net.train()
            perm = torch.randperm(n_users, device=device)
            total = 0.0
            nb = 0
            for start in range(0, n_users, self.batch_size):
                step += 1
                anneal = min(1.0, step / anneal_steps) * self.beta
                idx = perm[start : start + self.batch_size]
                x = x_tensor[idx]

                mu, logvar = self.net.encode(x, f_known)
                std = torch.exp(0.5 * logvar)
                z = mu + std * torch.randn_like(std)

                if self.item_dropout >= 1.0:
                    mask = torch.zeros(n_items, device=device)
                elif self.item_dropout <= 0.0:
                    mask = torch.ones(n_items, device=device)
                else:
                    mask = (torch.rand(n_items, device=device) > self.item_dropout).float()

                e, b = self.net.item_params(f_known, mask)
                scale = self.net.log_scale.exp().clamp(max=50.0)
                scores = (
                    scale
                    * (F.normalize(z, p=2, dim=-1) @ F.normalize(e, p=2, dim=-1).T)
                    + b
                )
                log_probs = F.log_softmax(scores, dim=-1)
                recon = -(x * log_probs).sum(dim=-1).mean()
                kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
                loss = recon + anneal * kl

                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
                nb += 1
            scheduler.step()
            if self.verbose and epoch % 10 == 0:
                print(f"epoch {epoch + 1} loss {total / max(nb, 1):.4f}")

        # Precompute evaluation representations in NumPy for fast CPU scoring & pickling
        self.net.eval()
        with torch.no_grad():
            eval_mask = torch.zeros(f_all.shape[0], device=device)
            if self.item_dropout < 1.0:
                eval_mask[:n_items] = 1.0
            e_all, b_all = self.net.item_params(f_all, eval_mask)
            scale = float(self.net.log_scale.exp().clamp(max=50.0).item())
            self._E_np = F.normalize(e_all, p=2, dim=-1).cpu().numpy()
            self._B_np = b_all.cpu().numpy()

            z_chunks = []
            for start in range(0, n_users, 512):
                m, _ = self.net.encode(x_tensor[start : start + 512], f_known)
                z_chunks.append((F.normalize(m, p=2, dim=-1) * scale).cpu().numpy())
            self._Z_np = np.concatenate(z_chunks, axis=0)
        self.net.to("cpu")

        # Calibrated inductive collaborative-content linear bridge
        self._B_cf = None
        if self.use_bridge:
            fw_tr = feats_w[:n_items]
            self._Fw_all = feats_w
            self._U_fw = x_np @ fw_tr
            self._K_warm_diag = np.sum(fw_tr * fw_tr, axis=1)

            if self.item_dropout < 1.0:
                gram = x_np.T @ x_np
                lamb = (
                    float(self.collab_lamb)
                    if self.collab_lamb is not None
                    else max(10.0, 1.5 * float(np.mean(np.diag(gram))))
                )
                gram[np.diag_indices_from(gram)] += lamb
                prec = np.linalg.inv(gram)
                b_cf = -prec / np.diag(prec)[None, :]
                np.fill_diagonal(b_cf, 0.0)
                self._B_cf = b_cf.astype(np.float32)

            s_n = min(n_users, 512)
            vae_s = self._Z_np[:s_n] @ self._E_np[:n_items].T + self._B_np[:n_items]
            self._vae_std = float(np.std(vae_s) + 1e-8)

            cr_s = self._U_fw[:s_n] @ fw_tr.T - x_np[:s_n] * self._K_warm_diag[None, :]
            self._cr_std = float(np.std(cr_s) + 1e-8)

            if self._B_cf is not None:
                cf_s = x_np[:s_n] @ self._B_cf
                self._cf_std = float(np.std(cf_s) + 1e-8)
                warm_bridge = cf_s / self._cf_std + self.content_weight * (
                    cr_s / self._cr_std
                )
                self._warm_bridge_mean = float(np.mean(warm_bridge))
                self._warm_bridge_std = float(np.std(warm_bridge) + 1e-8)
                if feats_w.shape[0] > n_items:
                    cold_s = self._U_fw[:s_n] @ feats_w[n_items:].T
                    self._cold_mean = float(np.mean(cold_s))
                    self._cold_std = float(np.std(cold_s) + 1e-8)
                else:
                    self._cold_mean = 0.0
                    self._cold_std = 1.0
        return self

    def score(self, user_idx, item_idx=None):
        """Predict the scores of a user for one item or all items.

        Parameters
        ----------
        user_idx: int, required
            The index of the user for whom to perform score prediction.

        item_idx: int, optional, default: None
            The index of the item for which to perform score prediction.
            If None, scores for all items (including unseen cold-start items
            with content features) are returned.

        Returns
        -------
        res: float or numpy.ndarray
            Predicted preference score for ``item_idx`` or array of scores for
            all items.
        """
        if self.is_unknown_user(user_idx):
            raise ScoreException(f"Can't make score prediction for (user_id={user_idx})")
        if item_idx is not None and (item_idx < 0 or item_idx >= self._E_np.shape[0]):
            raise ScoreException(f"Can't make score prediction for (item_id={item_idx})")

        z = self._Z_np[user_idx]
        if item_idx is None:
            s_vae = self._E_np @ z + self._B_np
            if not self.use_bridge:
                return s_vae

            n_known = self.num_items
            x_u = self._X_np[user_idx]
            s_out = self.vae_weight * (s_vae / self._vae_std)
            s_cr = self._Fw_all @ self._U_fw[user_idx]
            s_cr[:n_known] -= x_u * self._K_warm_diag

            if self._B_cf is not None:
                s_cf = x_u @ self._B_cf
                s_out[:n_known] += s_cf / self._cf_std + self.content_weight * (
                    s_cr[:n_known] / self._cr_std
                )
                if self._E_np.shape[0] > n_known:
                    s_cold = (
                        (s_cr[n_known:] - self._cold_mean)
                        / self._cold_std
                        * self._warm_bridge_std
                        + self._warm_bridge_mean
                    )
                    s_out[n_known:] += s_cold
            else:
                s_out += (1.0 - self.vae_weight) * (s_cr / self._cr_std)
            return s_out

        # Fast O(d + D) single-item scoring
        s_vae_i = float(self._E_np[item_idx] @ z + self._B_np[item_idx])
        if not self.use_bridge:
            return s_vae_i

        n_known = self.num_items
        x_u = self._X_np[user_idx]
        val = self.vae_weight * (s_vae_i / self._vae_std)
        s_cr_i = float(self._Fw_all[item_idx] @ self._U_fw[user_idx])
        if item_idx < n_known:
            s_cr_i -= float(x_u[item_idx] * self._K_warm_diag[item_idx])
            if self._B_cf is not None:
                s_cf_i = float(x_u @ self._B_cf[:, item_idx])
                val += s_cf_i / self._cf_std + self.content_weight * (
                    s_cr_i / self._cr_std
                )
            else:
                val += (1.0 - self.vae_weight) * (s_cr_i / self._cr_std)
        else:
            if self._B_cf is not None:
                val += (
                    (s_cr_i - self._cold_mean)
                    / self._cold_std
                    * self._warm_bridge_std
                    + self._warm_bridge_mean
                )
            else:
                val += (1.0 - self.vae_weight) * (s_cr_i / self._cr_std)
        return float(val)
