import numpy as np
from scipy.spatial.transform import Rotation

from rnafold.ensemble import pairwise_rmsd, radius_of_gyration, step_lengths, summarize


def _helix(n=30):
    a = np.arange(n) * 0.6
    return np.column_stack([10 * np.cos(a), 10 * np.sin(a), 2.5 * np.arange(n)])


def test_rotated_copy_has_zero_rmsd():
    h = _helix()
    moved = Rotation.from_euler("z", 70, degrees=True).apply(h) + 5
    assert np.allclose(pairwise_rmsd([h, moved]), 0, atol=1e-6)


def test_step_lengths_and_rg():
    line = np.column_stack([np.arange(4) * 6.0, np.zeros(4), np.zeros(4)])
    assert np.allclose(step_lengths(line), 6.0)
    assert np.isclose(radius_of_gyration(line), np.std(line[:, 0]))


def test_summarize_keys():
    s = summarize([_helix(), _helix() + 1])
    assert s["length"] == 30 and s["mean_pairwise_rmsd"] < 1e-6
    assert 0 <= s["step_within_4_8A"] <= 1
