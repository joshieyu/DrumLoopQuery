# Hum a Beat, Find a Loop

Retrieving drum loops by beatboxing them. CAP 6614 final project by Joshua Yu, Junior
Chaj-Mejia, Anika Nayak and Dylan Palmer.

You beatbox two bars into a laptop mic and get back the drum loops that play the same
rhythm, on any kit. A shared encoder maps beatboxes and drum loops into one rhythm
embedding space. It's trained on synthetic pairs: each Groove MIDI pattern is rendered
through drum kits for the library and through real amateur mouth sounds from AVP for
the queries, so the right matches are known exactly. We compare it with CLAP, an onset
baseline and transcribe-then-match on held-out rhythms, kits and voices, plus 14 real
recordings of our own. The final report has the results.

## Setup

Python 3.11 or later. Exact versions that are known to work are in `requirements-lock.txt`.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev,model]"
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

The `model` extra (PyTorch) is only needed to train and embed. The CLAP baseline also needs
the `baselines` extra, which adds Hugging Face `transformers`; the pretrained CLAP model
downloads on its first run:

```bash
.venv/bin/pip install -e ".[dev,model,baselines]"
```

## Where things are

| Part | Code | Guide |
|---|---|---|
| Team plan, roles, evaluation protocol | | [docs/README.md](docs/README.md) |
| A: rhythm and beatbox rules, listening tools, recording page | `config/music_spec.yaml`, `src/music/`, `tools/` | [docs/music_spec.md](docs/music_spec.md) |
| B: loop library, synthetic queries, splits | `src/library/`, `src/queries/`, `src/build_dataset.py` | [docs/v07_dataset_handoff.md](docs/v07_dataset_handoff.md), [docs/data_pipeline.md](docs/data_pipeline.md) |
| C: front-ends, encoder, training, embeddings | `src/models/` | [docs/model.md](docs/model.md) |
| D: answer keys, baselines, scoring, significance tests | `src/eval/` | `src/eval/evaluate.py` docstring |

`manifests/` holds the library and query manifests, the participant splits, and the answer
keys (`relevance*.json`).

## Reproducing the results

1. **Data.** Download the datasets and kits, then build the library and the queries
   ([docs/v07_dataset_handoff.md](docs/v07_dataset_handoff.md#regenerate-on-another-machine)).
2. **Models.** Train R1 and R3, then embed the test sets ([docs/model.md](docs/model.md#reproduce-the-results)).
3. **Baselines and scores.** Each baseline writes a system file to `results/embeddings/`.
   `src.eval.evaluate` scores any system file against the answer key, and
   `src.eval.compare` runs the paired tests behind the report's Table 2:

   ```bash
   .venv/bin/python -m src.eval.onset_baseline --bands 3       # onset correlation, 3 bands
   .venv/bin/python -m src.queries.index_avp                   # AVP index for the classifier
   .venv/bin/python -m src.eval.transcribe_baseline train      # hit classifier, AVP train people
   .venv/bin/python -m src.eval.transcribe_baseline tune       # onset detector, AVP validation
   .venv/bin/python -m src.eval.transcribe_baseline run        # transcribe-then-match
   .venv/bin/python -m src.eval.clap_baseline                  # needs the baselines extra
   .venv/bin/python -m src.eval.evaluate --system results/embeddings/onset3band_syn_beatbox.npz \
       --query-manifest manifests/query_manifest.csv --out results/eval/onset3band_syn_beatbox
   .venv/bin/python -m src.eval.compare --system R1=results/eval/r1_v07_synth_beatbox \
       --system Onset=results/eval/onset3band_syn_beatbox --out results/eval/compare
   ```

   The encoders' system files come from step 2. For the 14 real takes, pass
   `--queries manifests/team_query_manifest.csv --relevance manifests/relevance_team.json`
   to a baseline and `--relevance manifests/relevance_team.json` to `evaluate`.
4. **Error analysis.** `tools.loop_twins` gives the near-twin table (report Table 3), and
   `src.eval.top1_errors` gives the wrong-first-result breakdown.
5. **Inference.** Search the library with your own two-bar recording using a trained
   model; it prints the closest loops by cosine similarity
   ([docs/model.md](docs/model.md#reproduce-the-results), step 5):

   ```bash
   .venv/bin/python -m src.models.search --run results/runs/r1_v07 --audio my_beatbox.wav --top 10
   ```

## Expected outputs and results

Training writes `results/runs/<name>/` (`best.pt`, `last.pt`, `log.csv`, `run.json`).
Every system writes `results/embeddings/<system>_<testset>.npz`, and scoring writes
`results/eval/<name>/` (`summary.json` with MRR, Hit@k and mAP with 95% bootstrap
intervals, and `per_query.csv`). The main numbers (report Table 2 and Section 6.2):

| System | Fake beatbox MRR (95% CI) | Hit@10 | Real beatbox MRR | Real, right loop in top 10 |
|---|---|---|---|---|
| Random ordering | 0.008 | 1.1% | 0.008 | – |
| CLAP | 0.012 (0.010–0.015) | 2.1% | 0.007 | 0 of 14 |
| Onset baseline, 3 bands | 0.322 (0.286–0.359) | 51.7% | 0.058 | 4 of 14 |
| Transcribe, then match | 0.298 (0.238–0.361) | 44.1% | 0.077 | 1 of 14 |
| Encoder, R1 (onset front-end) | 0.294 (0.284–0.312) | 56.9% | **0.167** | **7 of 14** |
| Encoder, R3 (log-mel front-end) | 0.282 (0.248–0.316) | 56.2% | 0.052 | 1 of 14 |
| Encoder, R1 with triplet loss (E7) | 0.082 (0.073–0.091) | 18.6% | 0.136 | 3 of 14 |

Fake beatboxes: 1,786 queries from 5 held-out AVP people, searched against 1,786 loops on
the 2 held-out kits; intervals resample people. Real beatboxes: 14 takes of 12 rhythms
from two of us, reported as points. On fake beatboxes the encoders tie the best
hand-built baselines; on our own recordings R1 holds up best.

Final settings: the encoder's are in `config/models/base.yaml` (E7:
`config/models/e7_triplet.yaml`), the musical rules in `config/music_spec.yaml`, and the
data build's in `config/dataset_v0.yaml`. The data build and training both use seed 0.

## Data and licenses

Audio, datasets, features and checkpoints are not in the repo. They live under `data/` and
`results/`, which git ignores; the seeded commands above rebuild them (training takes
about 35 minutes per model on a laptop GPU, [docs/model.md](docs/model.md#reproduce-the-results)).
Everything we used is freely licensed:

- GMD and AVP: CC BY 4.0
- DRSKit and MuldjordKit: CC BY 4.0
- AVL Drumkits and the Salamander Drumkit: CC BY-SA 3.0
- CLAP baseline only: the pretrained `laion/clap-htsat-unfused` model (Apache-2.0) from
  LAION-CLAP (Wu et al., ICASSP 2023; [github.com/LAION-AI/CLAP](https://github.com/LAION-AI/CLAP),
  CC0-1.0), loaded through Hugging Face `transformers` and downloaded on first run. We use
  it as is; all other code in this repo is our own.

`tools/download_datasets.py` fetches each source and records where it came from. Our real
recordings are not released.
