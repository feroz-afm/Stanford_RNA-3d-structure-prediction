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
