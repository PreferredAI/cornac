# Copyright 2018 The Cornac Authors. All Rights Reserved.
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

import random

import numpy as np
import pytest

from cornac.data import Dataset
from cornac.models import COE

torch = pytest.importorskip("torch")


def test_fit_and_score():
    random.seed(0)
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    data = [
        (str(u), str(i), float(rng.randint(1, 6)))
        for u in range(20)
        for i in rng.choice(30, 6, replace=False)
    ]
    train_set = Dataset.from_uir(data, seed=0)

    model = COE(k=5, max_iter=3, batch_size=16).fit(train_set)

    assert model.U.shape == (train_set.num_users, 5)
    assert model.V.shape == (train_set.num_items, 5)
    scores = model.score(0)
    assert scores.shape == (train_set.num_items,)
    assert np.all(np.isfinite(scores))
