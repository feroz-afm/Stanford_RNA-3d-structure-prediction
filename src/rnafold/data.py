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
