"""Sequence loading and tokenisation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TOKENS = {nt: i for i, nt in enumerate("ACGU")}


def tokenize(sequence: str) -> np.ndarray:
    """``'ACGU'`` -> ``[0, 1, 2, 3]``. Raises a clear error for non-ACGU characters."""
    bad = sorted(set(sequence) - set(TOKENS))
    if bad:
        raise ValueError(f"unsupported nucleotides {bad}; only A, C, G, U are tokenised")
    return np.array([TOKENS[nt] for nt in sequence], dtype=np.int64)


def load_sequences(data_dir, split: str = "test") -> pd.DataFrame:
    name = {"test": "test_sequences.csv", "valid": "validation_sequences.csv",
            "train": "train_sequences.csv"}[split]
    return pd.read_csv(Path(data_dir) / name)


def load_labels(data_dir, split: str = "valid", structure: int = 1) -> dict:
    """Reference C1' coordinates per target from ``*_labels.csv``."""
    name = {"valid": "validation_labels.csv", "train": "train_labels.csv"}[split]
    df = pd.read_csv(Path(data_dir) / name)
    df["_target"] = df["ID"].str.rsplit("_", n=1).str[0]
    cols = [f"x_{structure}", f"y_{structure}", f"z_{structure}"]
    return {t: g.sort_values("resid")[cols].to_numpy(float)
            for t, g in df.groupby("_target", sort=False)}


class RNADataset:
    """Minimal map-style dataset (works with or without ``torch.utils.data``)."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        tokens = tokenize(self.df.loc[idx, "sequence"])
        try:
            import torch

            tokens = torch.as_tensor(tokens)
        except ImportError:
            pass
        return {"target_id": self.df.loc[idx, "target_id"], "sequence": tokens}
