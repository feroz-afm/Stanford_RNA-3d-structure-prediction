"""Kaggle submission writer, reader and validator."""
from __future__ import annotations

import numpy as np
import pandas as pd


def columns(n_models: int = 5) -> list[str]:
    cols = ["ID", "resname", "resid"]
    for k in range(1, n_models + 1):
        cols += [f"x_{k}", f"y_{k}", f"z_{k}"]
    return cols


def to_rows(target_id: str, sequence: str, models) -> list[list]:
    """One row per residue: ``[<target>_<resid>, base, resid, x_1, y_1, z_1, …]``."""
    models = np.asarray(models)
    rows = []
    for j, base in enumerate(sequence):
        row = [f"{target_id}_{j + 1}", base, j + 1]
        for k in range(models.shape[0]):
            row += [float(v) for v in models[k, j]]
        rows.append(row)
    return rows
