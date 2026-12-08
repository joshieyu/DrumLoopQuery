# The rhythm encoder (Part C)

Member C's part of the project: the neural network that maps any two-bar clip, a drum
loop or a beatbox, to a 128-dimensional unit vector so that clips of the same rhythm
land close together. Searching the library is then a nearest-neighbour lookup by cosine
similarity. This page says what the model is, where each piece lives, how to reproduce
every number in the paper, and what the numbers are.

The paper's Section 4 describes the model and Section 6.2 the front-end comparison; the
team plan is in [README.md](README.md) (sections 6 and 9).

## What the model is

```
audio (22.05 kHz mono)
  -> front-end: R1, 3 onset bands, or R3, 64-band log-mel, one frame per ~10 ms
  -> strided Conv1d (kernel 5, stride 2) + LayerNorm: one 128-d token per ~20 ms
  -> learned kind token (library / beatbox / tap) + sinusoidal positions
  -> 4 pre-norm Transformer blocks (d = 128, 4 heads, feed-forward 256, GELU, dropout 0.1)
  -> attention pooling over the audio tokens
  -> linear layer + L2 normalization: a 128-d unit vector
```

- **One network for loops and queries** (shared weights); the kind token lets it tell a
  mouth from a drum kit.
- **549,505 trainable parameters with R1, 588,545 with R3**; only the first convolution
  differs.
- **Trained with the supervised contrastive loss** (SupCon, temperature 0.1): versions of
  the same pattern ID are positives. Batches hold 32 patterns × 3 versions, with at least
  one fake beatbox per pattern.
- **AdamW** (learning rate 3e-4, weight decay 0.01), cosine decay over 30 epochs, gradient
  clipping at 1.0, seed 0. The epoch with the best validation MRR is kept.

All of these settings are in [config/models/base.yaml](../config/models/base.yaml). The
only change for experiment E7 is the loss, in
[config/models/e7_triplet.yaml](../config/models/e7_triplet.yaml).

## Where things live

| File | What it does |
|---|---|
| `src/models/config.py` | Loads and checks `config/models/*.yaml` (audio, features, encoder, loss, training) |
| `src/models/features.py` | Audio loading and resampling; the R1 and R3 front-ends |
| `src/models/data.py` | Manifests to one clip table; kit and split checks; the feature cache; the P×K batch sampler |
| `src/models/encoder.py` | The encoder (`RhythmEncoder`), padding and kind tokens |
| `src/models/losses.py` | Which pairs count as the same rhythm; SupCon; the E7 batch-hard triplet loss |
| `src/models/train.py` | Training, per-epoch validation, checkpoints (`results/runs/<name>/`) |
| `src/models/embed.py` | Embeds a test set, writes D's `.npz` file, scores it with D's code |
| `src/models/search.py` | Inference: searches the library with your own recording |
| `src/models/export.py` | Writes and checks the `.npz` embedding files (README §12 format) |
| `src/models/plot_curves.py`, `plot_frontends.py`, `plot_inputs.py` | The figures in the talk and the paper |
| `src/models/practice.py` | Small practice dataset used before the real data existed |
| `tests/test_model_*.py` | Unit and end-to-end tests for all of the above |

The rules the training code enforces before every run: library loops on held-out kits
never reach training, a query speaker appears in only one split, and a pattern found in
more than one split is left out of training. Every musical rule (what counts as the same
rhythm, the kit splits) comes from `config/music_spec.yaml` through `src/music/spec.py`.

## Reproduce the results

Everything below runs from the repository root. Audio, features, checkpoints and results
go under `data/` and `results/`, which git ignores.

**1. Environment** (Python 3.11 or later; exact versions in `requirements-lock.txt`):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev,model]"
```

**2. Data.** The manifests are in `manifests/`; the audio is rebuilt from them with B's
seeded command (downloads and steps in [v07_dataset_handoff.md](v07_dataset_handoff.md);
about 58 GB, a few hours). The team's real recordings go in `data/recordings/team/`
(shared by the music lead; not in git).

**3. Train** (about 35 minutes per model on an Apple M5 laptop GPU; `--device` picks
cuda, mps or cpu automatically):

```bash
.venv/bin/python -m src.models.train --name r1_v07 --front-end r1 \
    --library manifests/library_manifest.csv --queries manifests/query_manifest.csv
.venv/bin/python -m src.models.train --name r3_v07 --front-end r3 \
    --library manifests/library_manifest.csv --queries manifests/query_manifest.csv
.venv/bin/python -m src.models.train --name r1_v07_triplet --front-end r1 \
    --config config/models/e7_triplet.yaml \
    --library manifests/library_manifest.csv --queries manifests/query_manifest.csv
```

Add `--max-patterns 300 --epochs 5` for a quick check of new data (about a minute).

Trained checkpoints are not in the repository (the team keeps model files out of git).
These commands recreate them: each run writes `results/runs/<name>/` with `best.pt` (the
epoch kept), `last.pt`, `log.csv` (loss and validation metrics per epoch) and `run.json`
(the exact settings, data, kits and speakers used). Everything is seeded (`training.seed:
0`, and B's data build uses seed 0), so a rerun on the same machine repeats the run.

**4. Embed and score.** Fake beatboxes (test split, held-out kits):

```bash
.venv/bin/python -m src.models.embed --run results/runs/r1_v07 \
    --library manifests/library_manifest.csv --queries manifests/query_manifest.csv \
    --relevance manifests/relevance.json --query-source synthetic \
    --system r1_v07 --testset synth_beatbox
```

The team's real beatboxes (2 speakers, so intervals resample single takes):

```bash
.venv/bin/python -m src.models.embed --run results/runs/r1_v07 \
    --library manifests/library_manifest.csv --queries manifests/team_query_manifest.csv \
    --relevance manifests/relevance_team.json --query-source team --bootstrap queries \
    --system r1_v07 --testset team_beatbox
```

Repeat with `r3_v07` and `r1_v07_triplet`. Each run writes
`results/embeddings/<system>_<testset>.npz` and `results/eval/<system>_<testset>/`
(`summary.json`, `per_query.csv`). The paper's numbers come from D's scorer on those
files, which gives the same values:

```bash
.venv/bin/python -m src.eval.evaluate --system results/embeddings/r1_v07_synth_beatbox.npz \
    --query-manifest manifests/query_manifest.csv --out results/eval/official_r1_v07_synth
```

**5. Search with your own recording (inference).** Beatbox two bars (ideally with a short
lead-in, like the team's click takes) and search the test library with a trained run:

```bash
.venv/bin/python -m src.models.search --run results/runs/r1_v07 \
    --audio my_beatbox.wav --top 10
```

It prints the closest loops with their cosine similarity, pattern ID and kit; `--out
ranking.csv` saves them, and `--kits all` searches every kit. On one of the team's real
takes (`team_A_61ed52b63d5d21c8_click_2.wav`) R1 puts the right loop second out of 1,786;
first is two bars earlier in the same groove. A search takes a few seconds once the
library's features are cached.

**6. Figures:**

```bash
.venv/bin/python -m src.models.plot_curves results/runs/r1_v07 results/runs/r3_v07 \
    --labels R1 R3 --stacked --out results/figures/c_training_curves.pdf
.venv/bin/python -m src.models.plot_inputs --query v07_978072d11c422dfb_P10_Personal_seed0 \
    --kit salamander --kit-label "Salamander kit" --out results/figures/c_inputs.pdf
.venv/bin/python -m src.models.plot_frontends --system r1_v07=R1 --system r3_v07=R3 \
    --testset "synth_beatbox=Fake beatbox" --testset "team_beatbox=Real beatbox (us)" \
    --out results/figures/c_frontends.pdf
```

**7. Tests** (about 10 seconds; no audio or GPU needed):

```bash
.venv/bin/pytest tests/test_model_*.py
```

## Results

v0.7 data (spec 0.7). Test library: the 1,786 test loops on the two held-out kits
(Salamander, MuldjordKit). MRR is the mean of 1/rank of the first right loop; random
ordering scores 0.008.

**Validation** (845 unseen patterns on the training kits, 3 other speakers):

| Model | Best epoch | Validation MRR |
|---|---|---|
| R1 | 25 | 0.297 |
| R3 | 28 | 0.333 |

**Fake beatboxes** (1,786 queries from 5 held-out AVP speakers; 95% intervals resample
speakers):

| Model | MRR (95% CI) | Hit@1 | Hit@5 | Hit@10 |
|---|---|---|---|---|
| R1 | 0.294 (0.284–0.312) | 16.7% | 42.8% | 56.9% |
| R3 | 0.282 (0.248–0.316) | 15.6% | 39.9% | 56.2% |

**Real beatboxes** (the team's 14 click takes of 12 rhythms from 2 people; intervals
resample takes):

| Model | MRR (95% CI) | Hit@5 | Hit@10 | Median rank |
|---|---|---|---|---|
| R1 | 0.167 (0.093–0.248) | 6 of 14 | 7 of 14 | about 10 |
| R3 | 0.052 (0.035–0.075) | 0 of 14 | 1 of 14 | about 25 |

R1 and R3 tie on fake beatboxes (D's paired permutation test, p = 0.78). On the real
takes R1 ranks the right loop higher than R3 on 11 of 14; with two speakers this is a
first sign, not a result. The comparison with the baselines is in the paper, Table 2.

### E7: SupCon vs. triplet loss

Same model, data, batches, optimizer and 30 epochs as R1; only the loss changes, to a
batch-hard triplet loss on cosine distance with margin 0.2
([config/models/e7_triplet.yaml](../config/models/e7_triplet.yaml)).

| Loss | Validation MRR (best epoch) | Fake MRR (95% CI) | Fake Hit@10 | Real MRR | Real top 10 |
|---|---|---|---|---|---|
| SupCon | 0.297 (25) | 0.294 (0.284–0.312) | 56.9% | 0.167 | 7 of 14 |
| Triplet | 0.101 (1) | 0.082 (0.073–0.091) | 18.6% | 0.136 | 3 of 14 |

SupCon is better by 0.212 MRR on fake beatboxes (95% CI 0.192 to 0.232, D's paired
sign-flip permutation test over the 892 rhythms, p < 0.001; better for all 5 test
speakers), and ranks the right loop higher on 11 of the 14 real takes. The triplet run
partly collapsed early: its training loss sat at the margin (0.200) for the first ten
epochs, which happens when the hardest positive and the hardest negative are equally far
from the anchor, and validation MRR peaked at epoch 1. We did not tune the triplet loss
(margin, learning rate, semi-hard mining), so this shows SupCon is the more robust choice
at our settings, not that a triplet loss cannot work. Reproduce the comparison with:

```bash
.venv/bin/python -m src.eval.compare --system SupCon=results/eval/r1_v07_synth_beatbox \
    --system Triplet=results/eval/r1_v07_triplet_synth_beatbox --out results/eval/e7_compare_synth
```

## Known limitations

- Two front-ends only (R1, R3); R2 and the pretrained MERT front-end are future work.
- Standard settings, one seed per model, no hyperparameter search.
- Trained on fake beatboxes only; no fine-tuning on real recordings yet.
- Every v0 clip is two bars at its recorded tempo, so clip length reveals tempo.
- The tap kind token exists but has never been trained (v0 has no taps).
