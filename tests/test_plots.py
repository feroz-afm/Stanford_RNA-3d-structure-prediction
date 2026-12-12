import numpy as np

from rnafold.plots import plot_ensemble, plot_trace


def test_plots_save(tmp_path):
    c = np.random.default_rng(0).normal(size=(20, 3))
    plot_trace(c, path=tmp_path / "t.png")
    plot_ensemble([c] * 5, "R1", tmp_path / "e.png")
    assert (tmp_path / "t.png").exists() and (tmp_path / "e.png").exists()
