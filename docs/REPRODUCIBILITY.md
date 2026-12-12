# Reproducing

## On Kaggle (easiest)
1. Open [`notebooks/rna-structures-stanford-3d-folding-challenge.ipynb`](../notebooks/rna-structures-stanford-3d-folding-challenge.ipynb) on Kaggle.
2. Add inputs: the **Stanford RNA 3D Folding** competition data, **`ribonanzanet2d-final`** (RibonanzaNet code + configs) and the **`ribonanzanet-3d-finetune`** notebook output (checkpoint).
3. Enable a GPU and run all cells. This produces `submission.csv`.

## Locally
```bash
pip install -r requirements.txt          # PyTorch with CUDA recommended
make data                                 # competition CSVs → data/stanford-rna-3d-folding
# put RibonanzaNet code in models/ribonanzanet2d-final/ and the checkpoint in
# models/ribonanzanet-3d-finetune/RibonanzaNet-3D.pt   (see models/README.md)
make predict                              # outputs/submission.csv
make evaluate                             # validation best-of-5 TM-score (approx.)
make analyze                              # geometry + diversity report
```

Use `python scripts/predict.py --device cpu` for CPU inference (slow, but it works for short RNAs).

Tests do not need a GPU or the model files: `make dev && make test`. The dropout test runs when PyTorch is installed.
