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
"""CoGen completion presets for POG, Spotify, Polyvore-U and iFashion.

``COGEN_PAPER_*_CONFIG`` selects paper-based loss formulations and quantized
candidate and augmented representations. ``COGEN_RELEASE_*_CONFIG`` selects
alternative loss scaling, continuous candidates/augmentation and AdamW with
20 RQ-only warmup epochs. Both families use separate encoders, normalized and
trainable feature tables, catalog replacement, straight-through estimation and
reinitialized pooling. Release presets therefore do not reproduce every
behavior of the released implementation.

Presets budget 50 base epochs and 50 RQ epochs, including warmup. These differ
from CoGen's constructor defaults of 200 epochs per phase. Copy a preset before
changing epoch budgets or other settings. Dataset profiles and unspecified
training choices are starting values, not verified settings for the paper's
published results.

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
    base_epochs=200,
    rq_epochs=200,
    val_every=2,
    batch_size=128,
    learning_rate=1e-3,
    weight_decay=1e-5,
)

_POG = dict(bundle_ratio=0.5, augment="IR", cl_temp=0.01, residual=False)
_SPOTIFY = dict(bundle_ratio=0.05, augment="ID", cl_temp=0.2, residual=True)
_POLYVORE_U = dict(
    bundle_ratio=0.5, augment="IR", cl_temp=0.01, residual=True, rq_depth=3
)
_IFASHION = dict(
    bundle_ratio=0.5, augment="IR", cl_temp=0.01, residual=False, rq_depth=4
)

COGEN_PAPER_CONFIG = dict(
    _COGEN_CONFIG,
    cf_mlp=True,
    n_heads=4,
    loss_reduction="paper",
    quantize_items=True,
    quantize_views=False,
    patience=50,
    rq_warmup_epochs=0,
    optimizer="adam",
)
COGEN_PAPER_POG_CONFIG = dict(COGEN_PAPER_CONFIG, **_POG)
COGEN_PAPER_SPOTIFY_CONFIG = dict(COGEN_PAPER_CONFIG, **_SPOTIFY)
COGEN_PAPER_POLYVORE_U_CONFIG = dict(COGEN_PAPER_CONFIG, **_POLYVORE_U)
COGEN_PAPER_IFASHION_CONFIG = dict(COGEN_PAPER_CONFIG, **_IFASHION)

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
COGEN_RELEASE_POLYVORE_U_CONFIG = dict(COGEN_RELEASE_CONFIG, **_POLYVORE_U)
COGEN_RELEASE_IFASHION_CONFIG = dict(COGEN_RELEASE_CONFIG, **_IFASHION)
