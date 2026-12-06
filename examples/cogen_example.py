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
"""CoGen bundle completion on POG with continuous training followed by RQ.

Download the POG files from
https://huggingface.co/datasets/xhLiu/BundleConstruction/tree/main/pog
and set COGEN_DATA_DIR to that folder (default: data/pog). Install the model's
requirements, then run ``python examples/cogen_example.py`` from the repo root.

The example uses count.json, bi_train.txt, bi_valid_input.txt, bi_valid_gt.txt,
bi_test_input.txt, bi_test_gt.txt, content_feature.pt, description_feature.pt
and item_cf_feature.pt. Each text row lists a bundle ID followed by item IDs,
separated by commas. Feature row i belongs to item ID i. The supplied CF
vectors are used directly; LightGCN is not retrained.

The preset budgets 50 base and 50 RQ epochs. These are starting settings,
not verified reproduction settings for the paper's results. User-conditioned
generation additionally requires owner features and generation splits; see
CoGenGeneration's API documentation.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

import cornac
from cornac.data import FeatureModality
from cornac.eval_methods import BundleConstructionEvaluation
from cornac.metrics import NDCG, Recall
from cornac.models import CoGen
from cornac.models.cogen import COGEN_PAPER_POG_CONFIG

DATA_DIR = Path(os.environ.get("COGEN_DATA_DIR", "data/pog"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 40


def read_bundle_items(filename):
    """Expand grouped bundle rows into all (bundle, item) pairs."""
    pairs = []
    with (DATA_DIR / filename).open(encoding="utf-8-sig", newline="") as stream:
        for row in filter(None, csv.reader(stream, skipinitialspace=True)):
            bundle, *items = map(int, row)
            pairs.extend((bundle, item) for item in items)
    return pairs


# Preserve the complete catalog and its feature-row alignment.
counts = json.loads((DATA_DIR / "count.json").read_text(encoding="utf-8"))
blocks = [
    torch.load(DATA_DIR / filename, map_location="cpu", weights_only=True)
    .detach()
    .float()
    .numpy()
    for filename in (
        "content_feature.pt",
        "description_feature.pt",
        "item_cf_feature.pt",
    )
]
feature_dims = tuple(block.shape[1] for block in blocks)
features = np.concatenate(blocks, axis=1)
item_ids = list(range(counts["#I"]))
del blocks

# Use the published input/target splits without drawing another random split.
evaluation = BundleConstructionEvaluation.from_splits(
    train_data=read_bundle_items("bi_train.txt"),
    val_data=read_bundle_items("bi_valid_gt.txt"),
    test_data=read_bundle_items("bi_test_gt.txt"),
    val_input_data=read_bundle_items("bi_valid_input.txt"),
    test_input_data=read_bundle_items("bi_test_input.txt"),
    fmt="BI",
    item_ids=item_ids,
    item_feature=FeatureModality(features=features, ids=item_ids.copy()),
    exclude_unknowns=False,
    seed=SEED,
    verbose=True,
)

model = CoGen(
    feature_dims=feature_dims,
    device=DEVICE,
    seed=SEED,
    verbose=True,
    **dict(COGEN_PAPER_POG_CONFIG),
)

cornac.Experiment(
    eval_method=evaluation,
    models=[model],
    metrics=[Recall(k=10), NDCG(k=10), Recall(k=20), NDCG(k=20)],
    user_based=True,
).run()
