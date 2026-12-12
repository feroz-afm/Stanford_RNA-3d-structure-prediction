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


def build(rows, n_models: int = 5) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=columns(n_models))


def models_by_target(sub: pd.DataFrame, n_models: int = 5) -> dict:
    """Inverse of :func:`to_rows`: ``{target: (n_models, L, 3)}``."""
    sub = sub.assign(_target=sub["ID"].str.rsplit("_", n=1).str[0])
    out = {}
    for tid, g in sub.groupby("_target", sort=False):
        g = g.sort_values("resid")
        out[tid] = np.stack([g[[f"x_{k}", f"y_{k}", f"z_{k}"]].to_numpy(float)
                             for k in range(1, n_models + 1)])
    return out


def validate(sub: pd.DataFrame, sequences: pd.DataFrame, n_models: int = 5) -> list[str]:
    """Return a list of problems (empty list = valid)."""
    problems = []
    if list(sub.columns) != columns(n_models):
        problems.append("columns do not match the required order")
    expected = sum(len(s) for s in sequences["sequence"])
    if len(sub) != expected:
        problems.append(f"expected {expected} rows, found {len(sub)}")
    coord = sub[[c for c in sub.columns if c[0] in "xyz" and "_" in c]]
    if coord.isna().any().any():
        problems.append("missing coordinates")
    if (coord.abs() > 1e4).any().any():
        problems.append("coordinates out of range (|v| > 10,000 Å)")
    return problems
