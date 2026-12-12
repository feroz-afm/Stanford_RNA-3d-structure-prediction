#!/usr/bin/env python
"""Run the fine-tuned RibonanzaNet on test (or validation) sequences and write submission.csv.

Needs a CUDA GPU, PyTorch, the RibonanzaNet code folder and the fine-tuned checkpoint
(see docs/REPRODUCIBILITY.md). Usage:
    python scripts/predict.py [--split test|valid] [--device cuda]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rnafold.config import Config  # noqa: E402
from rnafold.data import load_sequences, tokenize  # noqa: E402
from rnafold.model import build_model  # noqa: E402
from rnafold.sampling import predict_ensemble  # noqa: E402
from rnafold.submission import build, to_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "valid"], default="test")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/submission.csv")
    args = ap.parse_args()
    cfg = Config(device=args.device)

    import torch

    torch.manual_seed(cfg.seed)
    model = build_model(cfg)
    seqs = load_sequences(cfg.data_dir, args.split)
    rows = []
    for k, (tid, seq) in enumerate(zip(seqs["target_id"], seqs["sequence"])):
        models = predict_ensemble(model, tokenize(seq), cfg.n_models,
                                  cfg.n_dropout_samples, cfg.device)
        rows += to_rows(tid, seq, models)
        print(f"[{k + 1}/{len(seqs)}] {tid} ({len(seq)} nt)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    build(rows, cfg.n_models).to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
