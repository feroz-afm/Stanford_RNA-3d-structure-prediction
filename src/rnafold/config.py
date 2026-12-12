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


# The notebook also defines the training config of the original fine-tuning run.
# It is kept for reference only: no training happens in the notebook.
FINETUNE_REFERENCE = {
    "seed": 0, "cutoff_date": "2020-01-01", "test_cutoff_date": "2022-05-01",
    "max_len": 384, "batch_size": 1, "learning_rate": 1e-5, "weight_decay": 0.0,
    "mixed_precision": "bf16", "epochs": 10, "cos_epoch": 5, "loss_power_scale": 1.0,
    "max_cycles": 1, "grad_clip": 0.1, "gradient_accumulation_steps": 1, "d_clamp": 30,
    "structural_violation_epoch": 50, "balance_weight": False,
}
