import numpy as np
from scipy.spatial.transform import Rotation

from rnafold.metrics import best_of_n, d0, tm_score


def _helix(n=40):
    a = np.arange(n) * 0.6
    return np.column_stack([10 * np.cos(a), 10 * np.sin(a), 2.5 * np.arange(n)])


def test_tm_score_invariant_to_rigid_motion():
    ref = _helix()
    moved = Rotation.from_euler("xyz", [10, 20, 30], degrees=True).apply(ref) - 7
    assert np.isclose(tm_score(moved, ref), 1.0)


def test_random_is_low_and_best_of_n():
    ref = _helix(60)
    rnd = np.random.default_rng(1).normal(scale=30, size=ref.shape)
    assert tm_score(rnd, ref) < 0.3
    assert np.isclose(best_of_n([rnd, ref], ref), 1.0)


def test_d0_rna_table():
    assert [d0(n) for n in (11, 15, 19, 23, 29)] == [0.3, 0.4, 0.5, 0.6, 0.7]
