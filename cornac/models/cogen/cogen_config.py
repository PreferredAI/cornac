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
"""Recipes of CoGen on POG and Spotify.

Usage::

    from cornac.models.cogen import CoGen, COGEN_PAPER_POG_CONFIG

    model = CoGen(feature_dims=(768, 768, 64), **COGEN_PAPER_POG_CONFIG, seed=1)

``COGEN_PAPER_*`` follows the paper and ``COGEN_RELEASE_*`` the released code
(y2q109/CoGen at 0b9c65f0). Values the paper does not give come from the
released code in both, except ``kmeans_iters``: the released k-means has no
iteration limit.
"""

_COGEN_CONFIG = dict(
    emb_size=64,
    hidden_size=256,
    n_layers=1,
    max_len=200,
    cl_alpha=0.5,
    codebook_size=4096,
    rq_depth=3,
    commitment=0.25,
    kmeans_items=3000,
    kmeans_iters=100,
    base_epochs=200,
    rq_epochs=200,
    val_every=2,
    batch_size=128,
    learning_rate=1e-3,
    weight_decay=1e-5,
)

_POG = dict(bundle_ratio=0.5, augment="IR", cl_temp=0.01, residual=False)
_SPOTIFY = dict(bundle_ratio=0.05, augment="ID", cl_temp=0.2, residual=True)

COGEN_PAPER_CONFIG = dict(
    _COGEN_CONFIG,
    cf_mlp=True,
    train_features=False,
    tied_items=True,
    n_heads=4,
    replace_from="catalog",
    loss_reduction="paper",
    rq_gradient="codeword",
    quantize_items=True,
    quantize_views=True,
    reset_pool=False,
    rq_warmup_epochs=0,
    optimizer="adam",
)
COGEN_PAPER_POG_CONFIG = dict(COGEN_PAPER_CONFIG, **_POG)
COGEN_PAPER_SPOTIFY_CONFIG = dict(COGEN_PAPER_CONFIG, **_SPOTIFY)

COGEN_RELEASE_CONFIG = dict(
    _COGEN_CONFIG,
    cf_mlp=False,
    train_features=True,
    tied_items=False,
    n_heads=1,
    replace_from="bundle",
    loss_reduction="release",
    rq_gradient="straight_through",
    quantize_items=False,
    quantize_views=False,
    reset_pool=True,
    rq_warmup_epochs=20,
    optimizer="adamw",
)
COGEN_RELEASE_POG_CONFIG = dict(COGEN_RELEASE_CONFIG, **_POG)
COGEN_RELEASE_SPOTIFY_CONFIG = dict(COGEN_RELEASE_CONFIG, **_SPOTIFY)
