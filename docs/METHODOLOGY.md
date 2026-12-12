# Methodology

```
sequence ──tokenise (A0 C1 G2 U3)──▶ RibonanzaNet encoder (9 ConvTransformer layers, pairwise config)
        ──▶ per-residue features (256-d) ──▶ Linear(256 → 3) ──▶ C1′ x, y, z
                         │
         ×4 with model.train()  (dropout 0.2 active → different samples)
         ×1 with model.eval()   (deterministic prediction)
                         ▼
                 5 structures ──▶ submission.csv
```

## 1. Tokenisation (`rnafold.data`)
Each nucleotide becomes an integer (`A=0, C=1, G=2, U=3`). The notebook has no special handling for other letters. The package raises a clear error instead of a `KeyError`.

## 2. Model (`rnafold.model`)
- `finetuned_RibonanzaNet` subclasses the public `RibonanzaNet` (from `Network.py`) built with `configs/pairwise.yaml`. The loading log reports **9 ConvTransformerEncoderLayers**.
- Dropout is set to **0.2**, and an extra `nn.Dropout(0.0)` and an **`xyz_predictor = nn.Linear(256, 3)`** head are added.
- `forward` computes `get_embeddings(src, mask=all ones)` and maps the sequence features straight to coordinates. The pairwise features are computed but not used by the head.
- Weights: `RibonanzaNet-3D.pt` from the public fine-tune run. The notebook prints "All keys matched successfully".

## 3. Five structures with MC dropout (`rnafold.sampling`)
For every target, the notebook:
1. switches to `model.train()` and runs **4 forward passes** under `torch.no_grad()`. Dropout makes each pass different.
2. switches to `model.eval()` and runs **1 deterministic pass**.

The 5 outputs become models 1–5 in the submission (models 1–4 sampled, model 5 deterministic).

## 4. Submission (`rnafold.submission`)
One row per residue with 5 × (x, y, z). The notebook output has **2,515 rows × 18 columns** for targets `R1107 … R1190`. The longest test sequence is **720 nt** (`preds[7]`), and the last one, R1190, is 118 nt.

## 5. What the notebook does not do
- **No training**: the `config` dict (lr 1e-5, 10 epochs, bf16, d_clamp 30, …) describes the original fine-tuning run and is not used.
- **No validation or TM-score.** `scripts/evaluate.py` adds an approximate one.
- **No geometric refinement** of the raw network output.

## Notebook → package

| Notebook | Package |
|---|---|
| `RNADataset` | `rnafold.data.RNADataset`, `tokenize` |
| `finetuned_RibonanzaNet` + loading | `rnafold.model.build_model` |
| prediction loop | `rnafold.sampling.predict_ensemble`, `scripts/predict.py` |
| submission loop | `rnafold.submission.to_rows`, `build` |
| plotly 3D scatter | `rnafold.plots.plotly_trace`, `scripts/plot_structure.py` |
| *(none)* | `rnafold.metrics`, `rnafold.ensemble`, `scripts/evaluate.py`, `scripts/analyze_submission.py` |
