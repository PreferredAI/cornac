# CoGen

Cornac implementation of **CoGen** (Yang et al., KDD 2026): [paper](https://doi.org/10.1145/3770855.3818008), [code](https://github.com/y2q109/CoGen/tree/v1.0.1).

CoGen completes a partial bundle from the media, text and collaborative filtering (CF) features of its items. Each item is split into four channels: one shared by the three modalities and one specific to each. Every channel pools the given items of a bundle with self-attention, and a candidate item scores the sum over channels of its dot products with the bundle. Training has two stages. Stage I-a trains on the continuous channels, with a completion loss and a contrastive loss between a bundle and an augmented view of it. Stage I-b freezes the item encoders, quantizes the channels of the given items with residual codebooks shared by the four channels, and trains a new pooling on the quantized channels.

This model covers bundle completion, the paper's stage I. Personalized bundle generation, stage II, is not included.

## Requirements

```bash
pip install -r cornac/models/cogen/requirements.txt
```

## Usage

CoGen is a `BundleConstructionRecommender` evaluated with `BundleConstructionEvaluation`. It needs the features of every item as one `FeatureModality` whose columns are the media, text and CF blocks side by side, with row i for item i of `item_ids`. `feature_dims` gives the width of each block. The CF block is used as given; CoGen does not train a CF model. See [`examples/cogen_example.py`](../../../examples/cogen_example.py) for an end-to-end run on POG:

```python
import numpy as np

from cornac.data import FeatureModality
from cornac.eval_methods import BundleConstructionEvaluation
from cornac.experiment import Experiment
from cornac.metrics import NDCG, Recall
from cornac.models import CoGen
from cornac.models.cogen import COGEN_RELEASE_POG_CONFIG

features = np.concatenate([media, text, cf], axis=1)
eval_method = BundleConstructionEvaluation.from_splits(
    train_data=train, val_data=val_targets, test_data=test_targets,
    val_input_data=val_given, test_input_data=test_given, fmt="BI",
    item_ids=item_ids, exclude_unknowns=False, seed=40,
    item_feature=FeatureModality(features=features, ids=item_ids),
)
cogen = CoGen(
    feature_dims=(media.shape[1], text.shape[1], cf.shape[1]),
    use_gpu=True, seed=40, **COGEN_RELEASE_POG_CONFIG,
)
Experiment(eval_method, [cogen], [Recall(k=20), NDCG(k=20)]).run()
```

Every held-out bundle needs at least one given item. With `use_rq=False`, training stops after stage I-a and the model scores with the continuous channels.

## Recipes

The configs hold the settings of the release for POG and Spotify, from its [`config.yaml`](https://github.com/y2q109/CoGen/blob/0b9c65f01a94f9f5d1ad9c54d16d5c2816e9ecb7/config.yaml):

| Config | `bundle_ratio` | `augment` | `cl_temp` | `residual` | `rq_depth` |
| --- | ---: | --- | ---: | --- | ---: |
| `COGEN_RELEASE_POG_CONFIG` | 0.5 | `"IR"` | 0.01 | `False` | 3 |
| `COGEN_RELEASE_SPOTIFY_CONFIG` | 0.05 | `"ID"` | 0.2 | `True` | 3 |

Both train 200 epochs per stage, the first 20 of stage I-b on the quantization loss only, start the codebooks from k-means run until it converges, and set `replace_from="bundle"`. They give the results below.

The release also has settings for Polyvore-U and iFashion, whose processed data are not published: the POG settings with `residual=True` for Polyvore-U, and with `rq_depth=4` for iFashion.

The arguments a user is most likely to change:

- `use_gpu`: training runs on the CPU by default. The POG config takes about 35 minutes on an A40 GPU and about 5 hours on 32 CPU cores.
- `base_epochs`, `rq_epochs`, `rq_warmup_epochs`: the length of each stage.
- `early_stopping`: `dict(patience=...)` stops a stage when validation Recall@10 no longer improves. Patience is counted in validation checks, one every `val_every` epochs.
- `kmeans_iters`: a limit on the k-means iterations per level. `None` runs until the clusters stop changing.
- `cf_mlp`: `True` projects the CF features with an MLP, as Eq. 1 of the paper does, and accepts CF features of any width. The release applies only a GELU.
- `replace_from`: `"catalog"`, the constructor default, draws the replacement items of the `"IR"` view from the whole catalog.

## Implementation notes

- **Item encoders.** Bundle members and candidate items have separate encoders, as in the release. The feature tables are L2-normalized and then trained with the rest of the network.
- **Augmented view.** A bundle of n items keeps `min(round(n * bundle_ratio + 0.5), n - 1)` of them. `"ID"` drops the others and `"IR"` replaces them.
- **Contrastive loss.** Each bundle is compared with the augmented views of its batch, per channel, as in the release. Eq. 7 of the paper also has the comparisons between original bundles in its denominator.
- **Quantization.** Stage I-b quantizes the given items of the original bundle only. Candidate items and augmented views stay continuous. The codebooks start from residual k-means over the channels of the first `kmeans_items` items.
- **Model selection.** With a validation set, each stage keeps the weights with the best validation Recall@10, checked every `val_every` epochs.
- **`score`.** A bundle is encoded from its given items, the items it has in the training set, and every catalog item is scored against it.

## Main differences vs the reference code

- **Model selection.** The release keeps the checkpoint with the best test Recall@10 in both stages ([`train_vq.py`](https://github.com/y2q109/CoGen/blob/0b9c65f01a94f9f5d1ad9c54d16d5c2816e9ecb7/completion/train_vq.py#L204-L215)). This model selects on validation.
- **Replacement items.** For the `"IR"` view of a bundle of n items, the release draws the replacements from item IDs 0 to n - 1. `replace_from="bundle"` does the same, and the release configs set it.
- **k-means.** The release stops k-means when no center moves by more than 1e-10. An empty cluster restarts from a random row, so with copies of one row among the inputs the centers can keep moving. With this rule alone the loop did not end on Spotify with `rq_depth=4`. This model also stops when the clusters no longer change.
- **Stage II** is not implemented.

## Results

Test results with the evaluation of [`examples/cogen_example.py`](../../../examples/cogen_example.py), which ranks the whole catalog for each held-out bundle:

| POG | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
| --- | ---: | ---: | ---: | ---: |
| Paper, Table 2 | 0.0230 | 0.0178 | 0.0297 | 0.0199 |
| BundlePop-item | 0.0073 | 0.0045 | 0.0146 | 0.0068 |
| BundlePop-cooccurrence | **0.0225** | **0.0180** | **0.0310** | **0.0207** |
| CoGen, stage I-a only | 0.0221 | 0.0168 | 0.0289 | 0.0189 |
| CoGen | 0.0215 | 0.0166 | 0.0284 | 0.0188 |

| Spotify | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
| --- | ---: | ---: | ---: | ---: |
| Paper, Table 2 | 0.0767 | 0.2183 | 0.1197 | 0.1997 |
| BundlePop-item | 0.0072 | 0.0224 | 0.0127 | 0.0220 |
| BundlePop-cooccurrence | 0.0621 | 0.1771 | 0.0951 | 0.1598 |
| CoGen, stage I-a only | 0.0694 | 0.1995 | 0.1091 | 0.1832 |
| CoGen | **0.0725** | **0.2061** | **0.1145** | **0.1898** |

**Setting:** the `pog` and `spotify` data and the published given/target splits of [CLHE](https://huggingface.co/datasets/xhLiu/BundleConstruction) (14,000 training, 2,000 validation and 4,000 test bundles each), which the paper uses, the release config of each dataset, `seed=40`, one run. "Stage I-a only" scores the checkpoint that stage I-b starts from. Training takes about 35 minutes on POG with an A40 GPU and about 2.5 hours on Spotify with a Quadro RTX 8000.

**A few things to note:**

- On POG, CoGen is 0.0013 below the paper in Recall@20, and BundlePop-cooccurrence is above both. On Spotify, CoGen is 0.0052 below the paper in Recall@20 and above BundlePop-cooccurrence in every metric.
- The paper's rows come from the release, which selects checkpoints on test. These rows select on validation.
- Quantization adds 0.0054 Recall@20 on Spotify and changes little on POG.
- On Spotify the best checkpoints come early: epoch 16 of 200 in stage I-a and epoch 20 of 200 in stage I-b.

### Comparison with DDBC

[DDBC](../ddbc) also completes bundles on POG and Spotify, but its paper and the CoGen paper report numbers that cannot be put side by side:

| | CoGen | DDBC |
| --- | --- | --- |
| POG data | `pog`: 48,676 items, 20,000 bundles | `pog_dense`: 31,217 items, 29,686 bundles |
| Held-out bundles | all, with the published given/target split | cut to their first k items (4 on POG; 30, 60 or 90 on Spotify), the first half given; shorter bundles are left out |
| Candidates | the whole catalog | the targets and 99 random items per target |
| Metrics | Recall and NDCG of the ranking | F1 and Jaccard of the generated items |
| Item features | media, text and CF features | one 64-d vector per item |

The table below runs CoGen in the evaluation of [`examples/ddbc_pog.py`](../../../examples/ddbc_pog.py), where both models rank the whole catalog. The DDBC rows are those of the [DDBC README](../ddbc/README.md#results).

| POG (k = 4) | NDCG@20 | Recall@20 | Set-F1 | Set-Jaccard |
| --- | ---: | ---: | ---: | ---: |
| BundlePop-cooccurrence | **0.2472** | **0.3167** | **0.1654** | **0.1161** |
| CoGen, stage I-a only | 0.1940 | 0.2840 | 0.1075 | 0.0735 |
| CoGen | 0.1950 | 0.2846 | 0.1140 | 0.0784 |
| DDBC, paper recipe | 0.1048 | 0.1263 | 0.1021 | 0.0693 |
| DDBC, tuned | 0.1123 | 0.1369 | 0.1113 | 0.0762 |

| Spotify (k = 30) | NDCG@20 | Recall@20 | Set-F1 | Set-Jaccard |
| --- | ---: | ---: | ---: | ---: |
| BundlePop-cooccurrence | 0.0786 | 0.0752 | 0.0623 | 0.0341 |
| CoGen, stage I-a only | 0.0814 | 0.0814 | 0.0666 | 0.0367 |
| CoGen | **0.0849** | **0.0850** | **0.0689** | **0.0380** |
| DDBC, paper recipe | 0.0328 | 0.0334 | 0.0264 | 0.0141 |
| DDBC, tuned | 0.0421 | 0.0428 | 0.0350 | 0.0188 |

**Setting:** the CoGen rows use `COGEN_RELEASE_POG_CONFIG` on `pog_dense` and `COGEN_RELEASE_SPOTIFY_CONFIG` on Spotify, with the media, text and CF features of the CLHE files, `seed=40`, one run. The inputs are not equal: DDBC uses one 64-d vector per item.

- CoGen is above DDBC on both datasets. BundlePop-cooccurrence is above CoGen on POG, and CoGen is above it on Spotify.
