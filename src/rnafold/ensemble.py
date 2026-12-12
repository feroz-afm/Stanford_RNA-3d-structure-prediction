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


def step_lengths(coords) -> np.ndarray:
    """Consecutive C1'-C1' distances (about 6 Å in real RNA)."""
    return np.linalg.norm(np.diff(np.asarray(coords, float), axis=0), axis=1)


def radius_of_gyration(coords) -> float:
    c = np.asarray(coords, float)
    return float(np.sqrt(np.mean(np.sum((c - c.mean(0)) ** 2, axis=1))))


def summarize(models) -> dict:
    """Per-target summary used by ``scripts/analyze_submission.py``."""
    rm = pairwise_rmsd(models)
    steps = np.concatenate([step_lengths(m) for m in models])
    iu = np.triu_indices(len(models), 1)
    return {
        "length": int(len(models[0])),
        "mean_pairwise_rmsd": float(rm[iu].mean()) if len(iu[0]) else 0.0,
        "mean_step": float(steps.mean()),
        "step_within_4_8A": float(np.mean((steps > 4) & (steps < 8))),
        "mean_rg": float(np.mean([radius_of_gyration(m) for m in models])),
    }
