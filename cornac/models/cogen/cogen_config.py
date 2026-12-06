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
"""Completion settings from the CoGen release.

The release samples replacement IDs below the bundle size. The POG example
uses the published splits. Polyvore-U and iFashion settings come from the
release configuration and have not been validated on those datasets.
"""

COGEN_RELEASE_CONFIG = dict(
    replace_from="bundle",
    base_epochs=200,
    rq_epochs=200,
    rq_warmup_epochs=20,
    kmeans_iters=None,
)

COGEN_RELEASE_POG_CONFIG = dict(
    COGEN_RELEASE_CONFIG, bundle_ratio=0.5, augment="IR", cl_temp=0.01, residual=False
)
COGEN_RELEASE_SPOTIFY_CONFIG = dict(
    COGEN_RELEASE_CONFIG, bundle_ratio=0.05, augment="ID", cl_temp=0.2, residual=True
)
COGEN_RELEASE_POLYVORE_U_CONFIG = dict(
    COGEN_RELEASE_CONFIG,
    bundle_ratio=0.5,
    augment="IR",
    cl_temp=0.01,
    residual=True,
    rq_depth=3,
)
COGEN_RELEASE_IFASHION_CONFIG = dict(
    COGEN_RELEASE_CONFIG,
    bundle_ratio=0.5,
    augment="IR",
    cl_temp=0.01,
    residual=False,
    rq_depth=4,
)
