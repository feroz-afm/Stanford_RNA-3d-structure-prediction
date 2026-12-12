"""Approximate TM-score for C1' traces with known residue correspondence.

The competition scores the best of 5 predictions with US-align. This module gives a
quick local estimate: Kabsch superposition, refined iteratively on the residues
closer than d0, with the RNA d0 used by the competition.
"""
from __future__ import annotations

import numpy as np


def d0(length: int) -> float:
    if length < 12:
        return 0.3
    if length < 16:
        return 0.4
    if length < 20:
        return 0.5
    if length < 24:
        return 0.6
    if length < 30:
        return 0.7
    return 0.6 * np.sqrt(length - 0.5) - 2.5


def kabsch(P, Q, weights=None):
    """Rotation R and translation t minimising ``|| (P @ R.T + t) - Q ||``."""
    w = np.ones(len(P)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    pc, qc = (w[:, None] * P).sum(0), (w[:, None] * Q).sum(0)
    H = ((P - pc) * w[:, None]).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, qc - pc @ R.T
