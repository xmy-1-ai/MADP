# MADP: Multi-Head Adversarial Debiasing for Position-Aware CTR Prediction

MADP estimates a click probability for each of K possible display slots. The
TensorFlow implementation in `madp/paper.py` follows the predictor in Sections
4.1–4.3. `madp/adversarial.py` implements the alternating updates in Algorithm 1.
The default experiment is `configs/madp_transformer.json` with K = 10.

## Quick start

Use Python 3.12 from the repository root. The commands below generate small
synthetic splits, train a model and evaluate its best validation checkpoint.
The synthetic data exercise the pipeline only. The production dataset,
production checkpoints and online experiment logs are external to this repository.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q

python -m madp.synthetic --config configs/default.json --output data/demo \
  --train-size 256 --val-size 128 --test-size 128
python -m madp.train --config configs/madp_transformer.json \
  --train data/demo/train.npz --valid data/demo/valid.npz --output runs/madp
python -m madp.evaluate --run runs/madp --data data/demo/test.npz \
  --output reports/madp
```

Use a fresh directory for each training run. The trainer records split hashes,
runtime versions and seed in `environment.json`, saves the resolved `config.json`
and writes per-epoch losses, adversarial weight and validation metrics to
`history.json`. It selects `best.weights.h5` by minimum validation log loss.
The checkpoint contains only predictor weights. For a one-epoch smoke run,
the default schedule stays in warm-up. Use the full schedule to test reversal.

## Model

* **A — Statistical encoder.** Only precomputed `x_stat` enters G. A training-only
  classifier D with hidden widths 128 and 64 predicts the logged slot from
  G's output. The gradient reversal layer sits on this branch. Candidate ID,
  text, historical clicks and slot embeddings bypass it.
* **B — Positional preference.** Add each display-slot embedding to the item
  embeddings in its group. A shared Transformer processes each group separately.
  Masked pooling yields a candidate-independent interest vector. A separate
  candidate query attends to the group's event keys and values. Empty groups
  use a trainable population vector for that slot and zero target interest.
* **C — Private predictors.** Each slot owns an MLP with two hidden layers
  and a scalar output. Its inputs are the statistical encoding, both interest
  vectors, candidate embedding, text embedding and slot embedding. Equation (7)
  selects only the observed logit for each row. Heads absent from a minibatch
  are excluded from that optimizer step, including momentum and L2 updates.

Each minibatch first updates D twice on detached encodings using one-hot slot
cross-entropy. An independent optimizer then updates G, the preference network
and the active heads using observed click BCE, the recomputed adversarial term
and L2. The positive adversarial coefficient and unit reversal give G a
negative slot-loss gradient. D is fixed during this second step.

| Setting                                        | Default               |
| ---------------------------------------------- | --------------------- |
| Predictor / discriminator Adam learning rate   | 0.001 / 0.002         |
| Warm-up / linear ramp / remaining joint epochs | 1 / 2 / 2             |
| Adversarial weights by epoch                   | 0, 0.1, 0.2, 0.2, 0.2 |
| L2 coefficient                                 | 0.0001                |
| Private head hidden widths                     | 64, 32                |

## Input contract

Each row describes one impression. Build histories and statistics strictly
before its timestamp. Fit transformations on training data and freeze them for
later chronological validation and test splits. Keep each slot's most recent
L events, ordered oldest to newest. Positions are zero-based, never wrapped.
Padding ID 0 is reserved. Real item IDs are in `[1, vocab_size)`.

| NPZ field         | Shape         | Contents                                                     |
| ----------------- | ------------- | ------------------------------------------------------------ |
| `candidate_id`    | [N]           | Integer target item ID                                       |
| `x_stat`          | [N, stat_dim] | Floating-point historical count/rate features, e.g. item CTR and user-category click rates |
| `text_embedding`  | [N, text_dim] | Floating-point target text vector supplied by the feature pipeline |
| `history_ids`     | [N, K, L]     | Integer clicked items grouped by historical slot, padded on the right |
| `raw_history_ids` | [N, K × L]    | The same retained events in global chronological order for the flat baseline |
| `position`        | [N]           | Integer observed slot in [0, K)                              |
| `label`           | [N]           | Floating-point click indicator, 0 or 1                       |

Use only policy-dependent historical statistics for `x_stat`. Keep current
position, click outcome, target identity and text out of this field. The loader
checks shapes, finite values, IDs, padding and matching event multisets.
Temporal ordering and feature provenance must be enforced upstream.

The JSONL converter accepts one object per line with history in global time
order. It creates both history arrays. This example uses the default dimensions.

```json
{"candidate_id":3,"x_stat":[0.2,0.1,0.0,0.3,0.0,0.0,0.1,0.0],"text_embedding":[0.1,0.2,0.3,0.1,0.0,0.3,0.2,0.1,0.0,0.1,0.2,0.3,0.1,0.2,0.0,0.1],"position":0,"label":1,"history":[{"item_id":8,"position":2},{"item_id":5,"position":0}]}
```

```bash
python -m madp.prepare --config configs/default.json \
  --input data/train.jsonl --output data/train.npz
```

## Scoring and evaluation

The predictor accepts four fields at inference. It returns a [batch, K] matrix
of probabilities without using the current placement or click label.

```python
from pathlib import Path
from madp.config import Config
from madp.data import iter_batches, load_npz
from madp.models import build_model

run = Path("runs/madp")
config = Config.load(run / "config.json")
batch = next(iter_batches(load_npz("data/demo/test.npz", config), 32))
inputs = {k: batch[k] for k in ("candidate_id", "x_stat", "text_embedding", "history_ids")}
model = build_model(config)
model(inputs)
model.load_weights(run / "best.weights.h5")
slot_probabilities = model(inputs, training=False)["ctr"]
```

Evaluation selects the probability of each observed slot. See `metrics.json`,
`positions.csv` and `report.md` for AUC, log loss, mean predicted and observed
CTR, ECE (15 equal-width bins), and PCOC (sum of probabilities divided by
clicks). PAUC is the impression-weighted mean of defined within-slot AUCs.
The report includes coverage and marks undefined metrics as NA. An
interventional interpretation requires consistency, conditional exchangeability
and overlap for the complete adjustment set.

## Frozen-representation probe

Fit a fresh 512–256–128–K decoder on frozen statistical encodings. Provide
dedicated probe training and evaluation splits for real experiments. The
example reuses the demo validation split for a pipeline check.

```bash
python -m madp.probe --run runs/madp --fit data/demo/valid.npz \
  --test data/demo/test.npz --epochs 5 --output reports/probe.json
```

The JSON report includes the evaluation slot histogram, majority baseline,
accuracy, cross-entropy, entropy, empirical entropy minus cross-entropy in
nats, and mean minimum predicted slot probability. A small estimated lower
bound cannot establish slot independence.

## Comparisons

```bash
python scripts/run_all.py --config configs/default.json \
  --train data/demo/train.npz --valid data/demo/valid.npz \
  --test data/demo/test.npz --output runs/comparison
```

| Variant              | Prediction                                                   |
| -------------------- | ------------------------------------------------------------ |
| `madp_transformer`   | Full MADP                                                    |
| `transformer_multi`  | Same private heads and preference module, with the adversarial branch disabled |
| `madp_din`           | MADP with pooled histories and DIN target attention          |
| `sequence_flat`      | One output from chronological history                        |
| `position_pool`      | One output from pooled slot histories                        |
| `transformer_single` | One output from Transformer group summaries                  |
| `din_single`         | One output from DIN group summaries                          |
| `pal`                | Product of relevance and observed-slot examination probability |
| `dpin`               | Context-aware pooling followed by cross-slot attention       |

The comparison runner uses identical splits and a common seed for these
configurations. It exports `overall.csv`, `position_auc.csv`, `comparison.json`
and `comparison.md`. For repeated trials vary `seed` in the base configuration
and use separate output directories. Keep the test split out of model selection.
