"""Inference: search the drum-loop library with your own recording.

    .venv/bin/python -m src.models.search --run results/runs/r1_v07 --audio my_beatbox.wav

Give it one or more audio files (a two-bar beatbox, ideally with a short lead-in, like
the team's click takes) and a trained run. It embeds the library loops (by default the
test split on the held-out kits, the library used for every reported number), embeds
each recording as a beatbox query, and prints the closest loops by cosine similarity:

    rank  similarity  clip_id                                  pattern_id        kit
       1      0.9581  v07:drummer5/eval_session/4:bar10:...  db7d11f803e07281  muldjordkit
       2      0.9527  v07:drummer5/eval_session/4:bar12:...  61ed52b63d5d21c8  muldjordkit

(That is one of the team's real takes: the right loop, pattern 61ed52b63d5d21c8, comes
second; first is two bars earlier in the same groove.)

Library features are cached in data/features/ like everywhere else, so later searches
are fast. --out writes the full ranking as CSV. --kind tap embeds the recording as a
tap instead (the tap token is untrained in this version).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.data import REPO_ROOT as DEFAULT_AUDIO_ROOT
from src.models.data import FeatureCache, load_clips, select
from src.models.embed import embed_clips, library_kits, load_run, pick_device
from src.models.encoder import INPUT_KINDS, RhythmEncoder, kind_ids, pad_features
from src.models.features import compute_features, load_audio
from src.music.spec import MusicSpec, load_spec

DEFAULT_LIBRARY = DEFAULT_AUDIO_ROOT / "manifests" / "library_manifest.csv"


@torch.no_grad()
def embed_audio(
    model: RhythmEncoder,
    paths: list[str | Path],
    front_end: str,
    cfg,
    device: torch.device,
    kind: str = "beatbox",
) -> np.ndarray:
    """(len(paths), embed_dim) unit embeddings for audio files, all as `kind`."""
    model.eval()
    feats = [compute_features(front_end, load_audio(p, cfg.audio.sample_rate), cfg) for p in paths]
    x, lengths = pad_features(feats)
    emb = model(x.to(device), lengths.to(device), kind_ids([kind] * len(paths)).to(device))
    out = emb.float().cpu().numpy()
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def library_table(
    library_csv: str | Path, spec: MusicSpec, split: str, kits: str, audio_root: str | Path
) -> pd.DataFrame:
    """The library loops to search: one split, on the chosen kits."""
    clips = load_clips(library_csv, None, audio_root)
    rows = select(clips, split, spec, library_kits(spec, kits))
    if rows.empty:
        raise ValueError(f"no library loops in split {split!r} on kits {kits!r}")
    return rows.reset_index(drop=True)


def rank(
    query_emb: np.ndarray, library_emb: np.ndarray, library: pd.DataFrame, top: int
) -> pd.DataFrame:
    """The `top` closest loops to one query embedding, best first."""
    scores = library_emb @ query_emb
    order = np.argsort(-scores, kind="stable")[:top]
    out = library.iloc[order][["id", "pattern_id", "group"]].reset_index(drop=True)
    out.insert(0, "similarity", scores[order].round(4))
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out.rename(columns={"id": "clip_id", "group": "kit"})


def search(
    run: str | Path,
    audio: list[str | Path],
    library_csv: str | Path = DEFAULT_LIBRARY,
    split: str = "test",
    kits: str = "test",
    top: int = 10,
    kind: str = "beatbox",
    device: str = "auto",
    audio_root: str | Path = DEFAULT_AUDIO_ROOT,
    cache_root: str | Path | None = None,
    log=print,
) -> dict[str, pd.DataFrame]:
    """{audio path: its top loops} for each recording, from a trained run."""
    if kind not in INPUT_KINDS:
        raise ValueError(f"kind must be one of {INPUT_KINDS}")
    dev = pick_device(device)
    model, cfg, front_end, _ = load_run(run, "best", dev)
    library = library_table(library_csv, load_spec(), split, kits, audio_root)
    log(f"searching {len(library)} loops on kits {sorted(library.group.unique())} with {front_end}")
    cache = FeatureCache.build(library, front_end, cfg, cache_root, log=log)
    library_emb = embed_clips(model, library, cache, dev)
    query_emb = embed_audio(model, list(audio), front_end, cfg, dev, kind)
    return {
        str(p): rank(q, library_emb, library, top) for p, q in zip(audio, query_emb, strict=True)
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Search the drum-loop library with a recording.")
    parser.add_argument("--run", type=Path, required=True, help="results/runs/<name>")
    parser.add_argument("--audio", type=Path, nargs="+", required=True, help="WAV/FLAC files")
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--split", default="test", help="library split to search")
    parser.add_argument("--kits", default="test", help="test (held-out kits), all, or kit_a,kit_b")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--kind", default="beatbox", choices=list(INPUT_KINDS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--out", type=Path, help="write every ranking to this CSV")
    args = parser.parse_args(argv)

    results = search(
        args.run, args.audio, args.library, args.split, args.kits, args.top, args.kind,
        args.device, args.audio_root,
    )  # fmt: skip
    tables = []
    for path, table in results.items():
        print(f"\n{path}")
        print(table.to_string(index=False))
        tables.append(table.assign(query=path))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(tables, ignore_index=True).to_csv(args.out, index=False)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
