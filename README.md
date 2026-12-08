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

The `model` extra (PyTorch) is only needed to train and embed.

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
3. **Scores.** `src.eval.evaluate` scores every system from its embedding or score file,
   and `src.eval.compare` runs the paired tests. The baselines are in `src/eval/`.
4. **Error analysis.** `tools.loop_twins` gives the near-twin table (report Table 3), and
   `src.eval.top1_errors` gives the wrong-first-result breakdown.
5. **Inference.** Search the library with your own two-bar recording using a trained
   model; it prints the closest loops by cosine similarity
   ([docs/model.md](docs/model.md#reproduce-the-results), step 5):

   ```bash
   .venv/bin/python -m src.models.search --run results/runs/r1_v07 --audio my_beatbox.wav --top 10
   ```

## Data and licenses

Audio, datasets, features and checkpoints are not in the repo. They live under `data/` and
`results/`, which git ignores. Everything we used is freely licensed:

- GMD and AVP: CC BY 4.0
- DRSKit and MuldjordKit: CC BY 4.0
- AVL Drumkits and the Salamander Drumkit: CC BY-SA 3.0

`tools/download_datasets.py` fetches each source and records where it came from. Our real
recordings are not released.
