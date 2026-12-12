"""Five structures per RNA: MC-dropout samples plus one deterministic prediction."""
from __future__ import annotations

import numpy as np


def predict_ensemble(model, tokens, n_models: int = 5, n_dropout: int = 4,
                     device: str = "cuda") -> np.ndarray:
    """Return an ``(n_models, L, 3)`` array of C1' coordinates.

    ``n_dropout`` passes run with ``model.train()`` so dropout makes each pass
    different (Monte-Carlo dropout); the remaining passes use ``model.eval()``.
    """
    import torch

    if n_dropout > n_models:
        raise ValueError("n_dropout cannot exceed n_models")
    src = torch.as_tensor(tokens).long().unsqueeze(0).to(device)
    out = []
    with torch.no_grad():
        model.train()
        for _ in range(n_dropout):
            out.append(model(src).squeeze(0).cpu().numpy())
        model.eval()
        for _ in range(n_models - n_dropout):
            out.append(model(src).squeeze(0).cpu().numpy())
    return np.stack(out, 0)
