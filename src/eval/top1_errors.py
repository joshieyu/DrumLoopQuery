from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.compare import parse_systems
from src.eval.evaluate import (
    EvalError,
    load_relevance,
    load_system,
    rank_relevant,
    relevant_indices,
)
from src.eval.relevance import read_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
LIBRARY_COLUMNS = (
    "clip_id",
    "split",
    "kit_id",
    "source_clip_id",
    "source_performance",
    "midi_path",
    "start_bar",
    "pattern_id",
)
## a wrong first result counts as a near twin when it differs from the right rhythm by this
## many hits or fewer (the same cutoff as the twin table in the errors section)
TWIN_HITS = 2


def grid_distances(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    ## a and b are (voices, steps) onset grids. Exact: hits that are in one grid and not the
    ## other. Tolerant: hits with no hit of the same voice within one step in the other grid,
    ## counted both ways.
    def unmatched(x: np.ndarray, y: np.ndarray) -> int:
        near = y.copy()
        near[:, 1:] |= y[:, :-1]
        near[:, :-1] |= y[:, 1:]
        return int((x & ~near).sum())

    a, b = a.astype(bool), b.astype(bool)
    return int(np.logical_xor(a, b).sum()), unmatched(a, b) + unmatched(b, a)


def wrong_first_results(
    scores: np.ndarray,
    relevant: Mapping[int, np.ndarray],
    performance: np.ndarray,
    grid_row: np.ndarray,
    onsets: np.ndarray,
) -> tuple[pd.DataFrame, int]:
    ## One row per query whose right clip is not first. The wrong first result is the best
    ## scoring clip that is not a right answer, which is what the pessimistic tie rule in
    ## evaluate.py counts as ahead. Returns (those rows, number of queries scored).
    rows = []
    for row, idx in relevant.items():
        if int(rank_relevant(scores[row], idx)[0]) == 1:
            continue
        masked = scores[row].copy()
        masked[idx] = -np.inf
        wrong = int(np.argmax(masked))
        right = int(idx[0])
        exact, tolerant = grid_distances(onsets[grid_row[right]], onsets[grid_row[wrong]])
        others = np.ones(len(performance), dtype=bool)
        others[idx] = False
        rows.append(
            {
                "query_row": row,
                "wrong_clip_row": wrong,
                "same_performance": bool(performance[wrong] == performance[right]),
                ## how often a random wrong clip would share the performance, for comparison
                "chance_same_performance": float(
                    np.mean(performance[others] == performance[right])
                ),
                "distance_exact": exact,
                "distance_tolerant": tolerant,
            }
        )
    return pd.DataFrame(rows), len(relevant)


def summarize(wrong: pd.DataFrame, n_scored: int) -> dict[str, float]:
    if wrong.empty:
        raise EvalError("no query has a wrong first result")
    return {
        "queries": n_scored,
        "wrong_first": len(wrong),
        "wrong_first_share": len(wrong) / n_scored,
        "same_performance": float(wrong["same_performance"].mean()),
        "same_performance_if_random": float(wrong["chance_same_performance"].mean()),
        "twin_exact": float((wrong["distance_exact"] <= TWIN_HITS).mean()),
        "twin_tolerant": float((wrong["distance_tolerant"] <= TWIN_HITS).mean()),
        "median_distance_exact": float(wrong["distance_exact"].median()),
        "median_distance_tolerant": float(wrong["distance_tolerant"].median()),
    }


def analyse(
    system_path: Path,
    relevance: Mapping[str, list[str]],
    library: pd.DataFrame,
    onsets: np.ndarray,
    source_ids: list[str],
) -> tuple[pd.DataFrame, int]:
    query_ids, library_ids, scores = load_system(system_path)
    info = library.set_index("clip_id")
    unknown = [c for c in library_ids if c not in info.index]
    if unknown:
        raise EvalError(f"{len(unknown)} library clips are not in the manifest, e.g. {unknown[:3]}")
    performance = info.loc[library_ids, "source_performance"].to_numpy()
    source_row = {s: i for i, s in enumerate(source_ids)}
    grid_row = np.array([source_row[s] for s in info.loc[library_ids, "source_clip_id"]])
    relevant = relevant_indices(query_ids, library_ids, relevance)
    wrong, n_scored = wrong_first_results(scores, relevant, performance, grid_row, onsets)
    wrong.insert(0, "query_id", query_ids[wrong["query_row"].to_numpy()])
    wrong["wrong_clip_id"] = np.asarray(library_ids)[wrong["wrong_clip_row"].to_numpy()]
    return wrong.drop(columns=["query_row", "wrong_clip_row"]), n_scored


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Where a wrong first result comes from: same performance? how many hits away?"
    )
    parser.add_argument("--system", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--relevance", type=Path, default=REPO_ROOT / "manifests/relevance.json")
    parser.add_argument(
        "--library", type=Path, default=REPO_ROOT / "manifests/library_manifest.csv"
    )
    parser.add_argument("--pool-kits", nargs="+", default=["salamander", "muldjordkit"])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/eval/top1_errors")
    args = parser.parse_args()
    try:
        from src.eval.library_grids import source_grids
        from src.music.spec import load_spec

        library = read_manifest(args.library, LIBRARY_COLUMNS)
        library = library[(library["split"] == "test") & library["kit_id"].isin(args.pool_kits)]
        if library.empty:
            raise EvalError("no test-split library clips on those kits")
        built = source_grids(library, load_spec())
        if built.mismatched:
            raise EvalError(f"{len(built.mismatched)} library grids do not match the manifest")
        relevance = load_relevance(args.relevance)
        rows, per_query = [], []
        for name, path in parse_systems(args.system, minimum=1).items():
            wrong, n_scored = analyse(path, relevance, library, built.onsets, built.source_ids)
            rows.append({"system": name, **summarize(wrong, n_scored)})
            per_query.append(wrong.assign(system=name))
    except (OSError, EvalError) as error:
        parser.exit(1, f"Top-1 errors failed: {error}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "summary.csv", index=False)
    pd.concat(per_query).to_csv(args.out / "wrong_first.csv", index=False)
    shown = summary.set_index("system").round(3)
    print(shown.T.to_string())
    print(f"Wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
