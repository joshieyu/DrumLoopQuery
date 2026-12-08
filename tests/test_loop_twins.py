import numpy as np

from tools.loop_twins import nearest_twins


def _grids():
    """Three 1-voice, 12-step loops: b is a with one hit moved a step; c is far away."""
    a = np.zeros((1, 12), dtype=bool)
    a[0, [0, 3, 6]] = True
    b = a.copy()
    b[0, 6], b[0, 7] = False, True
    c = np.zeros((1, 12), dtype=bool)
    c[0, [1, 10]] = True
    return np.stack([a, b, c])


def test_exact_counts_a_moved_hit_twice():
    dist, twin = nearest_twins(_grids(), tolerant=False)
    assert dist[0] == 2 and twin[0] == 1
    assert dist[1] == 2 and twin[1] == 0


def test_one_step_tolerance_forgives_a_moved_hit():
    dist, twin = nearest_twins(_grids(), tolerant=True)
    assert dist[0] == 0 and twin[0] == 1
    assert dist[2] > 0


def test_tolerance_is_symmetric():
    grids = _grids()
    forward, _ = nearest_twins(grids, tolerant=True)
    backward, _ = nearest_twins(grids[::-1].copy(), tolerant=True)
    assert np.array_equal(forward, backward[::-1])
