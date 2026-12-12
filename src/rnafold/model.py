"""Fine-tuned RibonanzaNet with a linear C1' coordinate head (as in the notebook)."""
from __future__ import annotations

import sys

from .config import Config


def load_yaml_config(path):
    import yaml

    class _Cfg:
        def __init__(self, **entries):
            self.__dict__.update(entries)
            self.entries = entries

    with open(path) as fh:
        return _Cfg(**yaml.safe_load(fh))


def build_model(cfg: Config | None = None, load_weights: bool = True):
    """Import RibonanzaNet from ``cfg.ribonanza_dir`` and add the xyz head.

    The architecture code (``Network.py``) and the weights are public Kaggle
    resources from the RibonanzaNet authors; they are not part of this repo.
    """
    import torch
    from torch import nn

    cfg = cfg or Config()
    sys.path.append(str(cfg.ribonanza_dir))
    from Network import RibonanzaNet  # noqa: E402

    class FinetunedRibonanzaNet(RibonanzaNet):
        def __init__(self, net_cfg):
            net_cfg.dropout = cfg.dropout
            super().__init__(net_cfg)
            self.dropout = nn.Dropout(0.0)
            self.xyz_predictor = nn.Linear(256, 3)

        def forward(self, src):
            mask = torch.ones_like(src).long().to(src.device)
            sequence_features, _ = self.get_embeddings(src, mask)
            return self.xyz_predictor(sequence_features)

    model = FinetunedRibonanzaNet(load_yaml_config(cfg.config_path))
    if load_weights:
        state = torch.load(cfg.checkpoint, map_location="cpu")
        model.load_state_dict(state)
    return model.to(cfg.device)
