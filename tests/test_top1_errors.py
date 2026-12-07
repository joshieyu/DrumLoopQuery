from __future__ import annotations

import numpy as np
import pytest

from src.eval.top1_errors import grid_distances, summarize, wrong_first_results


def _grid(*cells):
    grid = np.zeros((2, 8), dtype=bool)
    for voice, step in cells:
        grid[voice, step] = True
    return grid


def test_distance_counts_hits_exactly_and_with_one_step_of_slack():
    a = _grid((0, 0), (1, 4))
    assert grid_distances(a, a) == (0, 0)
    shifted = _grid((0, 1), (1, 4))
    assert grid_distances(a, shifted) == (2, 0)
    far = _grid((0, 3), (1, 4))
    assert grid_distances(a, far) == (2, 2)
    other_voice = _grid((1, 0), (1, 4))
    assert grid_distances(a, other_voice) == (2, 2)


def test_wrong_first_results_pick_the_best_wrong_clip_and_skip_correct_queries():
    ## columns: 0 and 1 are the right rhythm (two kits), 2 shares a performance with it,
    ## 3 is from another performance
    onsets = np.stack([_grid((0, 0)), _grid((0, 1)), _grid((0, 0), (1, 4))])
    grid_row = np.array([0, 0, 1, 2])
    performance = np.array(["p", "p", "p", "q"])
    scores = np.array(
        [
            [0.9, 0.8, 0.1, 0.2],  ## right clip first: not an error
            [0.1, 0.2, 0.7, 0.3],  ## the same-performance clip wins
            [0.1, 0.2, 0.3, 0.6],  ## the other-performance clip wins
        ]
    )
    relevant = {0: np.array([0, 1]), 1: np.array([0, 1]), 2: np.array([0, 1])}
    wrong, n_scored = wrong_first_results(scores, relevant, performance, grid_row, onsets)
    assert n_scored == 3
    assert wrong["query_row"].tolist() == [1, 2]
    assert wrong["wrong_clip_row"].tolist() == [2, 3]
    assert wrong["same_performance"].tolist() == [True, False]
    assert wrong["distance_exact"].tolist() == [2, 1]
    assert wrong["chance_same_performance"].iloc[0] == pytest.approx(0.5)
    summary = summarize(wrong, n_scored)
    assert summary["wrong_first_share"] == pytest.approx(2 / 3)
    assert summary["same_performance"] == pytest.approx(0.5)
    assert summary["twin_exact"] == 1.0


def test_summary_refuses_to_run_when_nothing_is_wrong():
    onsets = np.stack([_grid((0, 0))])
    wrong, n = wrong_first_results(
        np.array([[1.0, 0.0]]), {0: np.array([0])}, np.array(["p", "q"]), np.array([0, 0]), onsets
    )
    assert wrong.empty
    with pytest.raises(Exception, match="no query has a wrong first result"):
        summarize(wrong, n)
