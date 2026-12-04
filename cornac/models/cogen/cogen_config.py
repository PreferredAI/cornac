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
"""Paper architecture settings and fixed configuration presets.

Epoch budgets, augmentation rates, contrastive weights/temperatures and k-means
settings are not specified in the paper. These presets are not verified settings
for the published numbers.

All presets use separate bundle and candidate encoders with normalized,
trainable item features, catalog item replacement, direct codeword gradients
and reinitialized pooling at the RQ transition.
Release presets retain other release-inspired settings but do not reproduce
its replacement sampling or gradient estimator.

Usage::

    from cornac.models.cogen import CoGen, COGEN_PAPER_POG_CONFIG

    model = CoGen(feature_dims=(768, 768, 64), **COGEN_PAPER_POG_CONFIG, seed=1)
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
    base_epochs=50,
    rq_epochs=50,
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
    n_heads=4,
    loss_reduction="paper",
    quantize_items=True,
    quantize_views=True,
    patience=10,
    rq_warmup_epochs=0,
    optimizer="adam",
)
COGEN_PAPER_POG_CONFIG = dict(COGEN_PAPER_CONFIG, **_POG)
COGEN_PAPER_SPOTIFY_CONFIG = dict(COGEN_PAPER_CONFIG, **_SPOTIFY)

COGEN_RELEASE_CONFIG = dict(
    _COGEN_CONFIG,
    cf_mlp=False,
    n_heads=1,
    loss_reduction="release",
    quantize_items=False,
    quantize_views=False,
    patience=None,
    rq_warmup_epochs=20,
    optimizer="adamw",
)
COGEN_RELEASE_POG_CONFIG = dict(COGEN_RELEASE_CONFIG, **_POG)
COGEN_RELEASE_SPOTIFY_CONFIG = dict(COGEN_RELEASE_CONFIG, **_SPOTIFY)
