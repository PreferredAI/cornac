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

import unittest

import numpy as np

from cornac.data import Dataset, SentimentModality
from cornac.models import LRPPM


class TestLRPPM(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        aspects = ["a0", "a1", "a2"]
        opinions = ["good", "bad"]
        data = [
            (str(u), str(i), float(rng.randint(1, 6)))
            for u in range(10)
            for i in rng.choice(8, 4, replace=False)
        ]
        sentiment = [
            (
                u,
                i,
                [
                    (
                        aspects[rng.randint(3)],
                        opinions[rng.randint(2)],
                        int(rng.choice([-1, 1])),
                    )
                ],
            )
            for u, i, _ in data
        ]
        self.train_set = Dataset.from_uir(data, seed=0)
        modality = SentimentModality(data=sentiment)
        modality.build(
            uid_map=self.train_set.uid_map,
            iid_map=self.train_set.iid_map,
            dok_matrix=self.train_set.dok_matrix,
        )
        self.train_set.add_modalities(sentiment=modality)

    def test_rank_with_aspects(self):
        model = LRPPM(
            n_factors=4,
            max_iter=5,
            lr=0.01,
            alpha=0.5,
            num_top_aspects=2,
            seed=1,
            verbose=False,
        )
        model.fit(self.train_set)
        ranked_items, item_scores = model.rank(0)
        self.assertEqual(len(ranked_items), self.train_set.num_items)
        self.assertEqual(len(item_scores), self.train_set.num_items)
        self.assertTrue(np.all(np.isfinite(item_scores)))


if __name__ == "__main__":
    unittest.main()
