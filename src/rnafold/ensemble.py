"""Diversity and sanity statistics for a set of predicted structures."""
from __future__ import annotations

import numpy as np

from .metrics import kabsch


def rmsd_after_superposition(a, b) -> float:
    R, t = kabsch(a, b)
    return float(np.sqrt(np.mean(np.sum((a @ R.T + t - b) ** 2, axis=1))))


def pairwise_rmsd(models) -> np.ndarray:
    """Symmetric matrix of superposed RMSD between all models of one target."""
    n = len(models)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = rmsd_after_superposition(models[i], models[j])
    return m
