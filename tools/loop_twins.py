"""How many test loops have a near twin: the report's Table 3 (Section 6.3).

    .venv/bin/python -m tools.loop_twins

Reads the loop catalog that `src.library.catalog_gmd` writes (results/gmd_catalog/
loops.jsonl), rebuilds every test loop's grid with `clip_grid` (so the rules come from
config/music_spec.yaml), and finds each loop's nearest other test loop two ways:

- exact: the number of grid cells that differ (a moved hit counts twice);
- one-step tolerance: hits with no same-voice hit within one grid step in the other loop,
  counted both ways, so a hit that moved by one step costs nothing.

It prints the share of loops whose nearest twin is within 0 and 2 hits, for all three
voices and for kick and snare only, and how many close twins come from the same
performance. Analysis only: the answer key stays exact (spec §2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.music.rhythm import Note, clip_grid
from src.music.spec import MusicSpec, load_spec

REPO = Path(__file__).resolve().parents[1]
CATALOG = REPO / "results" / "gmd_catalog" / "loops.jsonl"


def load_grids(catalog: Path, spec: MusicSpec, split: str = "test"):
    """Grids (n, voices, steps), voice names, and source performances of one split."""
    grids, performances, voices = [], [], None
    with catalog.open() as f:
        for line in f:
            record = json.loads(line)
            if record["split"] != split:
                continue
            notes = [Note(n["pitch"], n["velocity"], n["beat"]) for n in record["notes"]]
            grid = clip_grid(notes, record["tempo_bpm"], spec)
            grids.append(grid.onsets)
            performances.append(record["source_performance"])
            voices = grid.voices
    if not grids:
        raise SystemExit(f"no {split} loops in {catalog}")
    return np.stack(grids), voices, np.array(performances)


def _widen(onsets: np.ndarray) -> np.ndarray:
    """Each hit also covers the steps either side of it."""
    wide = onsets.copy()
    wide[..., 1:] |= onsets[..., :-1]
    wide[..., :-1] |= onsets[..., 1:]
    return wide


def nearest_twins(onsets: np.ndarray, tolerant: bool) -> tuple[np.ndarray, np.ndarray]:
    """For each loop, the distance to its nearest other loop and that loop's index."""
    n = len(onsets)
    flat = onsets.reshape(n, -1).astype(bool)
    wide = _widen(onsets.astype(bool)).reshape(n, -1)
    dist = np.empty((n, n), dtype=np.int64)
    for i in range(n):
        if tolerant:
            dist[i] = (flat[i] & ~wide).sum(1) + (flat & ~wide[i]).sum(1)
        else:
            dist[i] = (flat[i] != flat).sum(1)
    np.fill_diagonal(dist, np.iinfo(np.int64).max)
    return dist.min(1), dist.argmin(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    spec = load_spec()
    onsets, voices, performances = load_grids(args.catalog, spec, args.split)
    kick_snare = onsets[:, [voices.index("kick"), voices.index("snare")], :]
    print(f"{len(onsets)} {args.split} loops from {len(set(performances))} performances")
    print(f"{'voices':<16} {'exact 0':>8} {'exact <=2':>10} {'tol 0':>8} {'tol <=2':>8}")
    for name, grids in [("kick+snare+hats", onsets), ("kick+snare", kick_snare)]:
        exact, _ = nearest_twins(grids, tolerant=False)
        tol, twin = nearest_twins(grids, tolerant=True)
        print(
            f"{name:<16} {np.mean(exact == 0):>8.1%} {np.mean(exact <= 2):>10.1%} "
            f"{np.mean(tol == 0):>8.1%} {np.mean(tol <= 2):>8.1%}"
        )
        if name == "kick+snare+hats":
            close = tol <= 2
            same = np.mean(performances[close] == performances[twin[close]])
            print(f"{'':<16} close twins (tolerant <= 2) from the same performance: {same:.0%}")


if __name__ == "__main__":
    main()
