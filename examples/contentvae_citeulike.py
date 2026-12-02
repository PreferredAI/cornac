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
"""Example for ContentVAE on CiteULike (warm-start and cold-start item ranking)."""

from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer

import cornac
from cornac.data import FeatureModality
from cornac.datasets import citeulike
from cornac.eval_methods import BaseMethod, RatioSplit
from cornac.metrics import NDCG, Recall
from cornac.models import ContentVAE, EASE, VAECF


def main():
    # Load CiteULike feedback and paper text (items with >= 15 interactions)
    feedback = citeulike.load_feedback()
    texts, item_ids = citeulike.load_text()

    valid = set(item_ids)
    feedback = [(u, i, r) for u, i, r in feedback if i in valid]
    counts = Counter(i for _, i, _ in feedback)
    kept = {i for i, c in counts.items() if c >= 15}
    feedback = [(u, i, r) for u, i, r in feedback if i in kept]

    # Encode paper titles + abstracts using all-MiniLM-L6-v2
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    id2idx = {iid: idx for idx, iid in enumerate(item_ids)}
    items = sorted(kept)
    raw_texts = [texts[id2idx[iid]] for iid in items]
    embeddings = encoder.encode(raw_texts, normalize_embeddings=True).astype(np.float32)

    umap = {u: str(idx) for idx, u in enumerate(sorted({u for u, _, _ in feedback}))}
    imap = {i: str(idx) for idx, i in enumerate(items)}
    triples = [(umap[u], imap[i], float(r)) for u, i, r in feedback]
    str_item_ids = [str(idx) for idx in range(len(items))]

    # 1. Warm-start benchmark (80/20 RatioSplit)
    print("=== Warm-Start Benchmark (CiteULike) ===")
    rs = RatioSplit(
        data=triples,
        test_size=0.2,
        seed=42,
        item_feature=FeatureModality(features=embeddings, ids=str_item_ids),
        verbose=False,
    )

    x_tr = (rs.train_set.csr_matrix > 0).astype(np.float32).toarray()
    auto_lamb = round(max(10.0, 1.5 * float(np.mean(x_tr.sum(axis=0)))), 1)

    warm_models = [
        VAECF(
            name="VAECF",
            k=200,
            autoencoder_structure=[400],
            n_epochs=50,
            batch_size=256,
            beta=0.2,
            seed=42,
            verbose=False,
        ),
        EASE(name="EASE_default(lamb=500)", lamb=500.0, posB=False, verbose=False),
        EASE(name=f"EASE_auto(lamb={auto_lamb})", lamb=auto_lamb, posB=False, verbose=False),
        ContentVAE(
            name="ContentVAE_hybrid",
            item_dropout=0.3,
            latent_dim=200,
            hidden_dim=400,
            n_epochs=50,
            seed=42,
            verbose=False,
        ),
        ContentVAE(
            name="ContentVAE_content",
            item_dropout=1.0,
            vae_weight=0.5,
            latent_dim=200,
            hidden_dim=400,
            n_epochs=50,
            seed=42,
            verbose=False,
        ),
    ]

    cornac.Experiment(
        eval_method=rs,
        models=warm_models,
        metrics=[NDCG(k=10), Recall(k=10), NDCG(k=20), Recall(k=20)],
        verbose=True,
    ).run()

    # 2. Strict cold-start benchmark (20% strictly unseen items, all-item ranking)
    print("\n=== Cold-Start Item Benchmark (20% Unseen Items) ===")
    rng = np.random.default_rng(42)
    all_iids = sorted({i for _, i, _ in triples})
    cold_iids = set(rng.choice(all_iids, size=int(0.2 * len(all_iids)), replace=False))
    train_cold = [(u, i, r) for u, i, r in triples if i not in cold_iids]
    train_users = {u for u, _, _ in train_cold}
    test_cold = [(u, i, r) for u, i, r in triples if i in cold_iids and u in train_users]

    cold_eval = BaseMethod.from_splits(
        train_data=train_cold,
        test_data=test_cold,
        exclude_unknowns=False,
        item_feature=FeatureModality(features=embeddings, ids=str_item_ids),
        verbose=False,
    )

    cold_models = [
        ContentVAE(
            name="ContentVAE_hybrid",
            item_dropout=0.3,
            latent_dim=200,
            hidden_dim=400,
            n_epochs=50,
            seed=42,
            verbose=False,
        ),
        ContentVAE(
            name="ContentVAE_content",
            item_dropout=1.0,
            vae_weight=0.5,
            latent_dim=200,
            hidden_dim=400,
            n_epochs=50,
            seed=42,
            verbose=False,
        ),
    ]

    cornac.Experiment(
        eval_method=cold_eval,
        models=cold_models,
        metrics=[NDCG(k=10), Recall(k=10), NDCG(k=20), Recall(k=20)],
        verbose=True,
    ).run()


if __name__ == "__main__":
    main()
