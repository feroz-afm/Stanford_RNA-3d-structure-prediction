"""Paths and settings used by the inference notebook."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    data_dir: Path = Path("data/stanford-rna-3d-folding")
    # RibonanzaNet source code (Network.py, configs/) from the public Kaggle dataset
    ribonanza_dir: Path = Path("models/ribonanzanet2d-final")
    model_config: str = "configs/pairwise.yaml"
    # fine-tuned 3D checkpoint
    checkpoint: Path = Path("models/ribonanzanet-3d-finetune/RibonanzaNet-3D.pt")
    output_dir: Path = Path("outputs")
    n_models: int = 5          # structures per target required by the competition
    n_dropout_samples: int = 4  # of those, sampled with dropout on (model.train())
    dropout: float = 0.2
    device: str = "cuda"
    seed: int = 0

    @property
    def config_path(self) -> Path:
        return self.ribonanza_dir / self.model_config
