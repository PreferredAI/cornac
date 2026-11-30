# DDBC

Cornac implementation of **DDBC** (Discrete Diffusion for Bundle Construction, Tu et al., ICLR 2026): [paper](https://openreview.net/forum?id=dKyhgfe50H), [code](https://github.com/LiAi16/DDBC/tree/e1f4afc5), [checkpoints](https://huggingface.co/liaialley/DDBC/tree/f390ddead78114c703fae935c851c73eea04d8c1).

A residual quantizer turns the features of each item into a semantic ID: 3 levels of codes plus one more token that tells apart items with the same codes. A diffusion transformer (DiT) then learns to unmask the ID tokens of bundles. To complete a partial bundle, DDBC unmasks the IDs of the missing items given the IDs of the items it already has. The DiT, the loss and the ancestral sampler follow [MDLM](https://github.com/kuleshov-group/mdlm) (Sahoo et al., NeurIPS 2024), which DDBC builds on.

## Requirements

```bash
pip install -r cornac/models/ddbc/requirements.txt
```

`faiss-cpu` is only needed for `tokenizer="faiss"`.

## Usage

DDBC is a `BundleConstructionRecommender` evaluated with `BundleConstructionEvaluation`. It needs item features, supplied as a `FeatureModality`, and bundles in the `BIT` format (bundle, item, position of the item in the bundle). See [`examples/ddbc_pog.py`](../../../examples/ddbc_pog.py) for an end-to-end run:

```python
from cornac.data import FeatureModality
from cornac.eval_methods import BundleConstructionEvaluation
from cornac.experiment import Experiment
from cornac.metrics import NDCG, Recall
from cornac.models import DDBC
from cornac.models.ddbc import DDBC_PAPER_POG_CONFIG, DDBC_RELEASE_POG_CONFIG

eval_method = BundleConstructionEvaluation.from_splits(
    train_data=train, val_data=val, test_data=test, fmt="BIT",
    input_ratio=0.5, input_order="first", item_ids=item_ids, exclude_unknowns=False, seed=1,
    item_feature=FeatureModality(features=item_features, ids=item_ids),
)
paper = DDBC(**DDBC_PAPER_POG_CONFIG, device="cuda", seed=1)
release = DDBC(
    **DDBC_RELEASE_POG_CONFIG, item_sids=released_item_sids, codebooks=released_codebooks,
    pretrained="pog_dense.ckpt", device="cuda", seed=1,
)
Experiment(eval_method, [paper, release], [Recall(k=20), NDCG(k=20)]).run()
```

With `input_ratio > 0`, DDBC completes the given items of each bundle. With `input_ratio=0`, it constructs bundles from scratch by unmasking every item. DDBC does not use the user of a query, so with `confidence` decoding every from-scratch query gets the same bundle.

## Recipes

One class covers both the paper and the released code, and both ship as configs. The constructor defaults follow the paper. The example trains the paper recipe and the release recipe on the released IDs; with `DDBC_CKPT` set to the released `pog_dense.ckpt`, it evaluates that checkpoint instead of training the release recipe. The Spotify configs run the same way, with held-out bundles cut to k = 30, 60 or 90 items.

| Dataset | Paper config | Release config | `bundle_size` | `codebook_size` | `swap_ratio` |
| --- | --- | --- | ---: | ---: | ---: |
| POG | `DDBC_PAPER_POG_CONFIG` | `DDBC_RELEASE_POG_CONFIG` | 4 | 128 | 0.8 |
| Spotify | `DDBC_PAPER_SPOTIFY{30,60,90}_CONFIG` | `DDBC_RELEASE_SPOTIFY{30,60,90}_CONFIG` | 30 / 60 / 90 | 128 paper, 256 release | 0.4 |

The paper recipe uses C = 128 on both datasets, the codebook size the paper gives every level. The release recipe follows the released files: 128 on POG and 256 on Spotify. On Spotify k = 30, C = 256 with the Faiss tokenizer did better than C = 128 in the search below.

The last token of an ID, the collision digit, numbers the items that share the codes of every level, and takes `codebook_size` values as in the paper. When more items share one ID, or when `item_sids` holds a larger digit, it takes as many values as the largest digit, and DDBC warns; the release raises an error instead. With C = 128 this happens for the paper recipe on Spotify, where more than 300 items share one ID. The released IDs stay within C, so the released checkpoints load unchanged.

The recipes differ in these arguments:

| Argument | Paper recipe | Release recipe |
| --- | --- | --- |
| `tokenizer` | `"rvq"`: residual quantizer with greedy encoding, codebooks trained by gradient descent | `"faiss"`: Faiss `IndexResidualQuantizer`, inner-product metric, beam search |
| `fallback_levels` | 3: an ID that names no item is matched through the sum of its codewords | 2: levels 1 and 2 only |
| `layout` | `"joint"`: given items and masked slots in one `<bos> ... <eos>` sequence | `"split"`: `<bos>` given `<eos>` `<bos>` slots `<eos>` |
| `n_diffusion_steps` | 25: discrete t in {1, ..., T}, mask rate t / T | `None`: continuous t in [0.001, 1] |
| `time_conditioning` | `True`: the denoiser sees t | `False`: it sees 0, as the release evaluates every checkpoint (the Spotify k = 30 checkpoint was trained with it) |
| `decode` | `"confidence"`: most confident tokens first | `"ancestral"`: the release's sampler |
| `sampling_steps` | 25 | 256 |

### Sources of the release recipe

The release has no config file per dataset, so the release configs are put together from the released code, the released checkpoints and the released data:

| Source | Files | What the configs take from it |
| --- | --- | --- |
| Default config | [`configs/config.yaml`](https://github.com/LiAi16/DDBC/blob/e1f4afc59121662e626ffefde79316a5e0dde044/configs/config.yaml), with [`model/small.yaml`](https://github.com/LiAi16/DDBC/blob/e1f4afc59121662e626ffefde79316a5e0dde044/configs/model/small.yaml), [`noise/loglinear.yaml`](https://github.com/LiAi16/DDBC/blob/e1f4afc59121662e626ffefde79316a5e0dde044/configs/noise/loglinear.yaml) and [`lr_scheduler/constant_warmup.yaml`](https://github.com/LiAi16/DDBC/blob/e1f4afc59121662e626ffefde79316a5e0dde044/configs/lr_scheduler/constant_warmup.yaml) | The DiT, the optimizer and the training settings, the sampler with its 256 steps and no time conditioning, which the release evaluates every checkpoint with, and the Spotify k = 30 values (`seq_len`, `swap_ratio`, `rq_codebook_size`) |
| Scripts | [`scripts/train.sh`](https://github.com/LiAi16/DDBC/blob/e1f4afc59121662e626ffefde79316a5e0dde044/scripts/train.sh), [`scripts/test.sh`](https://github.com/LiAi16/DDBC/blob/e1f4afc59121662e626ffefde79316a5e0dde044/scripts/test.sh) | One GPU with batches of 300 |
| Checkpoints | [`pog_dense.ckpt`](https://huggingface.co/liaialley/DDBC/blob/f390ddead78114c703fae935c851c73eea04d8c1/pog_dense.ckpt), [`spotify30.ckpt`](https://huggingface.co/liaialley/DDBC/blob/f390ddead78114c703fae935c851c73eea04d8c1/spotify30.ckpt), [`spotify60.ckpt`](https://huggingface.co/liaialley/DDBC/blob/f390ddead78114c703fae935c851c73eea04d8c1/spotify60.ckpt), [`spotify90.ckpt`](https://huggingface.co/liaialley/DDBC/blob/f390ddead78114c703fae935c851c73eea04d8c1/spotify90.ckpt) | The config stored in each checkpoint. It is the only source of the POG and the Spotify k = 60 and 90 values |
| Data | `clhe.pt`, `clhe_token.json` and `clhe_weight.npy` of each dataset, in the archive linked from the release's [README](https://github.com/LiAi16/DDBC/blob/e1f4afc59121662e626ffefde79316a5e0dde044/README.md) | Item features, item IDs and codebooks |

| Stored in the checkpoint | `pog_dense` | `spotify30` | `spotify60` | `spotify90` |
| --- | ---: | ---: | ---: | ---: |
| `seq_len` | 4 | 30 | 60 | 90 |
| `swap_ratio` | 0.8 | 0.4 | 0.4 | 0.4 |
| `rq_codebook_size` | 128 | 256 | 256 | 256 |
| `time_conditioning` | False | True | False | False |
| Batches accumulated per step | 2 | 1 | 2 | 2 |
| Saved at step | 10,375 | 21,312 | 14,431 | 41,607 |

The release configs differ from these files in three places. They train for the paper's 20,000 steps, where the checkpoints had a limit of 30,000 steps (1,000,000 for `spotify90`). They accumulate 2 batches for every dataset. They keep `use_bf16=False`, where the release trains in bfloat16.

Everything else is the same in both recipes:

- **Model.** The paper's DiT (6 blocks, hidden size 64, 8 heads), with the release's conditioning size 128 and dropout 0.1.
- **Training.** The paper's 20,000 optimizer steps. The paper does not give the other settings, so they come from the released code: AdamW at 3e-4 with 500 warm-up steps and then a constant rate, gradient clipping at 1.0, EMA decay 0.9999, batches of 300 with 2 accumulation steps, and validation every 32 batches.
- **Model selection.** The averaged weights with the lowest validation loss are kept.

The `"rvq"` tokenizer starts from residual k-means and trains its codebooks with full-batch Adam. The paper gives none of these settings.

Faiss training takes no seed, so `tokenizer="faiss"` does not reproduce the released IDs. To use the released checkpoints, pass the released `clhe_token.json` as `item_sids` and `clhe_weight.npy` as `codebooks`, as the example does. `pretrained` then loads the averaged weights of the checkpoint and skips training.

The arguments a user is most likely to change:

- `decode` and `sampling_steps`: `"confidence"` decoding scores much higher than `"ancestral"` (see the notes under Results).
- `codebook_size` and `tokenizer`: the semantic IDs.
- `learning_rate`, `dropout`, `hidden_size`, `n_blocks`: the arguments the tuned rows below change.
- `max_steps`, `batch_size`, `accumulate`: the training length and batch.
- `model_selection`: `"best"` keeps the averaged weights with the lowest validation loss, `"last"` the final ones. On POG the validation loss is lowest after 3,000 to 6,000 steps.
- `use_bf16`: bfloat16 autocast, on Ampere or newer GPUs.

## Implementation notes

- **Loss.** Each masked code token costs its cross-entropy times `T / t` in discrete time and `1 / t` in continuous time, the MDLM weights. The paper prints the cross-entropy without a weight.
- **Decoding.** A code position may only take codes of its own level. `"confidence"` reveals at each step the masked positions whose best token is most probable, `ceil(remaining / steps left)` of them; the paper leaves this count open. `"ancestral"` follows the release's sampler, which draws each masked position with Gumbel-max.
- **`construct` and `score`.** `construct` turns each generated ID into a vector, the vector of the item with that ID or, for an ID that names no item, the sum of its first `fallback_levels` codewords, and takes the free catalog item closest by cosine, as the release does; `Set-F1` and `Set-Jaccard` use these items. `score` ranks the constructed items first, then every other item by its highest cosine similarity to the generated slots. It decodes `bundle_size - len(given)` slots, so held-out bundles should have `bundle_size` items, as in the release.
- **Sampling.** The decoding generator is seeded from `seed` and the query, so a query gets the same bundle whatever order the queries are evaluated in. Another item order in the evaluation gives other draws.

## Main differences vs the reference code

- **Evaluation.** `BundleConstructionEvaluation` ranks and constructs over the whole catalog, so its numbers are not comparable with those of the paper (see [Comparison with the paper](#comparison-with-the-paper)). The release scores each test bundle on a candidate pool of the targets plus 99 random items per target.
- **Validation masks.** The validation loss draws its masks with a fixed seed, so checkpoints are compared on the same masks. The release draws new masks at every validation.

## Results

Test results with the evaluation of [`examples/ddbc_pog.py`](../../../examples/ddbc_pog.py):

| POG (k = 4) | NDCG@20 | Recall@20 | Set-F1 | Set-Jaccard |
| --- | ---: | ---: | ---: | ---: |
| BundlePop-cooccurrence | **0.2472** | **0.3167** | **0.1654** | **0.1161** |
| DDBC, paper recipe | 0.1048 | 0.1263 | 0.1021 | 0.0693 |
| DDBC, release recipe | 0.0285 | 0.0383 | 0.0284 | 0.0189 |
| DDBC, released checkpoint | 0.0683 | 0.0817 | 0.0706 | 0.0477 |
| DDBC, tuned | 0.1123 | 0.1369 | 0.1113 | 0.0762 |

| Spotify (k = 30) | NDCG@20 | Recall@20 | Set-F1 | Set-Jaccard |
| --- | ---: | ---: | ---: | ---: |
| BundlePop-cooccurrence | **0.0786** | **0.0752** | **0.0623** | **0.0341** |
| DDBC, paper recipe | 0.0328 | 0.0334 | 0.0264 | 0.0141 |
| DDBC, release recipe | 0.0140 | 0.0153 | 0.0117 | 0.0062 |
| DDBC, released checkpoint | 0.0154 | 0.0174 | 0.0129 | 0.0068 |
| DDBC, tuned | 0.0421 | 0.0428 | 0.0350 | 0.0188 |

**Setting:** the released `pog_dense` and `spotify` data, held-out bundles cut to their first k items with the first ceil(k / 2) given, as in the released test files, `seed=1`, 20,000 training steps, one Quadro RTX 8000. The release recipe trains on the released IDs and codebooks, and the released checkpoint rows evaluate the released weights with the same IDs and decoding. Each row decodes with its own recipe: confidence decoding at 25 steps for the paper recipe and the tuned rows, ancestral decoding at 256 steps for the release recipe. On this GPU, 20,000 steps of the paper recipe take about 14 minutes on POG and 1.4 hours on Spotify.

The tuned rows come from an Optuna (TPE) search started at the paper recipe, over `learning_rate` (1e-4, 3e-4, 1e-3), `dropout` (0, 0.1, 0.2), `n_blocks` (4, 6, 8), `hidden_size` (64, 128), `tokenizer` (rvq, faiss) and, on Spotify, `codebook_size` (128, 256), selected on validation NDCG@20 as `cornac.hyperopt.OptunaSearch` does (see [`examples/param_search_optuna.py`](../../../examples/param_search_optuna.py)):

- POG, 20 trials of 20,000 steps, about 6.5 GPU-hours: `learning_rate=1e-3`, `dropout=0.2`, `n_blocks=8`, `hidden_size=128`, the rest as in `DDBC_PAPER_POG_CONFIG`.
- Spotify, 16 trials of 5,000 steps, the best one trained again for 20,000, about 10 GPU-hours: `codebook_size=256`, `tokenizer="faiss"`, `learning_rate=1e-3`, `dropout=0.0`, `hidden_size=128`, the rest as in `DDBC_PAPER_SPOTIFY30_CONFIG`.

The released Spotify checkpoints for k = 60 and 90, with the same evaluation, on a T4 GPU:

| Spotify | NDCG@20 | Recall@20 | Set-F1 | Set-Jaccard |
| --- | ---: | ---: | ---: | ---: |
| k = 60 | 0.0226 | 0.0156 | 0.0226 | 0.0118 |
| k = 90 | 0.0317 | 0.0141 | 0.0308 | 0.0162 |

**A few things to note:**

- BundlePop-cooccurrence beats every DDBC row on both datasets.
- The release recipe trained from scratch varies a lot between seeds and GPU types: on POG its test Set-F1 ranged from 0.028 to 0.076 over five runs (three seeds, three GPU types). The paper recipe stayed between 0.102 and 0.109 on three GPU types.
- Confidence decoding is much better than ancestral decoding on both datasets: with the paper recipe, validation Set-F1 is 0.104 against 0.066 on POG and 0.026 against 0.010 on Spotify (ancestral at 25 steps), and the released POG checkpoint gives test Set-F1 0.112 with confidence decoding against 0.071 with its own 256-step sampler.
- With the same seed, a fit repeats exactly on the same GPU type, except with `tokenizer="faiss"`, whose training takes no seed. Another GPU type gives other weights, and with the `"rvq"` tokenizer other IDs.

### Comparison with the paper

The paper and the release do not rank the whole catalog at test time. For each test bundle, the release ([`evaluator.py`](https://github.com/LiAi16/DDBC/blob/e1f4afc59121662e626ffefde79316a5e0dde044/evaluator.py)) samples 99 negative items per target item and lets every generated ID pick its closest item among the targets and these negatives only: 200 candidates on POG and 1,500 on Spotify k = 30, where the catalogs have 31,217 and 254,155 items. Cornac does not have this evaluation. To check the implementation against the paper, the released checkpoints were loaded with this model and scored with a separate reimplementation of the release's evaluation:

| Released checkpoint | Evaluation | F1 | Jaccard | OAS |
| --- | --- | ---: | ---: | ---: |
| POG (k = 4) | Paper, Table 1 | 0.139 | 0.098 | 0.526 |
| | Sampled negatives, this implementation | 0.140 | 0.099 | 0.530 |
| | Whole catalog (Set-F1, Set-Jaccard) | 0.071 | 0.048 | |
| Spotify (k = 30) | Paper, Table 1 | 0.282 | 0.176 | 0.660 |
| | Sampled negatives, this implementation | 0.277 | 0.175 | 0.615 |
| | Whole catalog (Set-F1, Set-Jaccard) | 0.013 | 0.007 | |

The sampled rows are means over 3 decoding seeds and 3 draws of the negatives, with the release recipe's sampler at 256 steps on POG and at 25 steps, the paper's T, on Spotify. F1 varies by about 0.004 around the mean on POG and 0.002 on Spotify. The release's own negatives cannot be drawn again, because their order depends on Python's string hashing.

POG matches the paper on all three metrics. On Spotify, Jaccard matches, F1 is 0.005 lower and OAS is 0.045 lower; the number of sampler steps, the seeds and time conditioning do not close the OAS gap.

The whole-catalog rows decode in the same way as the sampled rows, so the difference between them comes from the candidates. Sampling negatives at test time doubles F1 on POG and multiplies it by about 20 on Spotify.
