<p align="center"><img src="assets/banner.svg" alt="RNA 3D Structure Prediction" width="100%"></p>

<h1 align="center">Stanford RNA 3D Structure Prediction</h1>

<p align="center"><b>Deep-learning RNA 3D folding: a fine-tuned RibonanzaNet predicts C1′ coordinates from sequence, with five structures per RNA from Monte-Carlo dropout</b></p>

<p align="center">
  <a href="https://github.com/feroz-afm/Stanford_RNA-3d-structure-prediction/actions/workflows/ci.yml"><img src="https://github.com/feroz-afm/Stanford_RNA-3d-structure-prediction/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-RibonanzaNet-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Kaggle-Stanford%20RNA%203D%20Folding-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow" alt="MIT"></a>
</p>

## 📌 Overview

The **Stanford RNA 3D Folding** Kaggle competition asks for the 3D position of every nucleotide's **C1′ atom**, predicted from the RNA sequence alone. Each target gets **5 candidate structures**, scored by best-of-5 **TM-score**.

This project solves it end to end with deep learning:

1. **Tokenise** the sequence (A, C, G, U → 0–3).
2. **Encode** it with **RibonanzaNet**, a transformer pre-trained on millions of RNA chemical-mapping profiles, fine-tuned for 3D.
3. **Regress coordinates** with a linear head (256 → x, y, z) for every residue.
4. **Sample 5 structures**: 4 Monte-Carlo-dropout passes plus 1 deterministic pass.
5. **Write** a ready-to-submit `submission.csv`.

The Kaggle notebook has been turned into a tested Python package (`src/rnafold`) with scripts for prediction, validation scoring, submission checks and 3D visualisation.

## 💡 Why This Project

- **Function follows shape**: RNA 3D structure drives catalysis, gene regulation and viral replication, and guides RNA-targeted drugs and mRNA design.
- **Data-poor problem**: far fewer RNA than protein structures exist, so transferring knowledge from a large pre-trained RNA model (RibonanzaNet) is a natural strategy.
- **Best-of-5 metric**: MC dropout gives a cheap, diverse ensemble from a single network.
- **Learning goal**: hands-on experience with biological sequence models, PyTorch inference on GPUs and structure metrics.

More: [`docs/MOTIVATION.md`](docs/MOTIVATION.md) · [`docs/COMPETITION.md`](docs/COMPETITION.md)

## 🔬 Method

```
RNA sequence ─▶ tokens (A0 C1 G2 U3) ─▶ RibonanzaNet encoder (9 ConvTransformer layers)
             ─▶ 256-d per-residue features ─▶ Linear(256→3) ─▶ C1′ (x, y, z)
             ─▶ ×4 model.train() [dropout 0.2]  +  ×1 model.eval()  ─▶ 5 structures ─▶ submission.csv
```

| Component | Details |
|---|---|
| Backbone | RibonanzaNet, `pairwise.yaml` config, 9 ConvTransformer encoder layers |
| Head | `nn.Linear(256, 3)` on sequence features |
| Weights | public fine-tuned checkpoint `RibonanzaNet-3D.pt` (all keys matched) |
| Ensemble | Monte-Carlo dropout (p = 0.2) for models 1–4, deterministic model 5 |
| Hardware | Kaggle GPU, internet off |

> ℹ️ **Credit:** the RibonanzaNet architecture and the 3D fine-tuned weights are public Kaggle resources from the RibonanzaNet authors (He et al., 2024). This repository builds the inference, ensemble and submission pipeline around them. The fine-tuning settings in the notebook (lr 1e-5, 10 epochs, bf16, …) are kept for reference in `configs/finetune_reference.yaml`.

Details: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)

## 📊 Results

| Output | Value |
|---|---|
| Test targets | R1107 … R1190 |
| Submission rows | **2,515** residues × 18 columns |
| Structures per target | 5 (4 MC-dropout + 1 deterministic) |
| Longest RNA predicted | 720 nt |
| Format | valid Kaggle `submission.csv` |

**Coordinate spot-check** (visible rows of the notebook output): consecutive C1′ steps range from **~2 to ~15 Å**, compared with ~6 Å in real RNA. The network predicts each residue independently, so adding **geometric refinement** is a clear next improvement.

| Model | Steps R1107 residues 1→5 (Å) |
|---|---|
| 1 (dropout) | 5.90 · 7.42 · 3.76 · 3.08 |
| 4 (dropout) | 6.21 · 3.25 · 5.47 · 6.06 |
| 5 (eval) | 8.17 · 3.50 · 3.38 · 2.02 |

> ⚠️ The notebook **did not compute a TM-score**, so there is no validation score here. This repo adds `make evaluate` (approximate best-of-5 TM-score on validation) and `make analyze` (geometry and ensemble diversity) to measure it.

Full analysis: [`docs/RESULTS.md`](docs/RESULTS.md) · preview data: [`results/submission_preview.csv`](results/submission_preview.csv)

## 🗂️ Dataset

[Stanford RNA 3D Folding competition data](https://www.kaggle.com/competitions/stanford-rna-3d-folding/data): training sequences and C1′ labels (v1 and v2), validation sequences and labels, test sequences, plus MSAs and PDB mmCIF files. The test targets (R11xx) are CASP-style RNA targets. See [`data/README.md`](data/README.md).

## 📁 Project Structure

```
Stanford_RNA-3d-structure-prediction/
├── notebooks/          # original Kaggle notebook with outputs
├── src/rnafold/        # reusable package
│   ├── data.py         #   tokenisation, dataset, label loading
│   ├── model.py        #   fine-tuned RibonanzaNet + xyz head
│   ├── sampling.py     #   5 structures via MC dropout
│   ├── submission.py   #   write / read / validate submission.csv
│   ├── ensemble.py     #   pairwise RMSD, step lengths, radius of gyration
│   ├── metrics.py      #   Kabsch + approximate TM-score
│   └── plots.py        #   matplotlib and plotly 3D views
├── scripts/            # predict · evaluate · analyze_submission · plot_structure · download_data
├── configs/            # inference.yaml · finetune_reference.yaml
├── models/  data/      # RibonanzaNet code, checkpoint and competition data (not committed)
├── results/            # submission preview from the notebook run
├── docs/               # motivation, competition, method, results, limitations, …
└── tests/              # 17 unit tests (no GPU needed)
```

## 🚀 Quick Start

```bash
git clone https://github.com/feroz-afm/Stanford_RNA-3d-structure-prediction
cd Stanford_RNA-3d-structure-prediction
pip install -r requirements.txt
make data         # competition data (Kaggle CLI)
# add RibonanzaNet code + RibonanzaNet-3D.pt under models/ (see models/README.md)
make predict      # outputs/submission.csv
make evaluate     # validation best-of-5 TM-score (approx.)
make analyze      # format, geometry and ensemble-diversity report
```

```python
from rnafold.config import Config
from rnafold.data import tokenize
from rnafold.model import build_model
from rnafold.sampling import predict_ensemble

cfg = Config()
model = build_model(cfg)
models = predict_ensemble(model, tokenize("GGGAAACCCUUUGGG"), device=cfg.device)
print(models.shape)   # (5, 15, 3)
```

The easiest route is the [notebook on Kaggle](notebooks/) with a GPU. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
make test    # tokenisation, submission round-trip and validation, TM-score, ensemble stats, MC dropout, plots
```

## ⚠️ Limitations

- The model and weights come from public RibonanzaNet resources. No training is done here.
- There is no TM-score or validation run in the original notebook.
- Raw network coordinates are not geometrically constrained, so C1′ steps can be unrealistic.
- All 5 models come from one network (dropout only), and MSAs and templates are unused.
- Dropout sampling was unseeded in the notebook; it is seeded in the package.

Details: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)

## 🛣️ Future Work

- [ ] Score validation with US-align and report best-of-5 TM-score
- [ ] Add geometric refinement (C1′ step ≈ 6 Å, clash removal)
- [ ] Use the pairwise features (distance head) and MSAs
- [ ] Diversify the ensemble: seeds, template models, other networks (RhoFold+, AlphaFold 3)
- [ ] Fine-tune further on `train_labels.v2.csv` with temporal cutoffs

## 📚 Related Work

- **RibonanzaNet**: He et al. (2024), *Ribonanza: deep learning of RNA structure through dual crowdsourcing*
- **RNA 3D deep learning**: RhoFold+ (Shen et al., 2024) · trRosettaRNA (Wang et al., 2023) · AlphaFold 3 (Abramson et al., 2024)
- **Physics / fragments**: FARFAR2 (Watkins et al., 2020) · CASP15 RNA assessment (Das et al., 2023)
- **Uncertainty**: MC dropout (Gal & Ghahramani, 2016) · **Metrics**: TM-score (Zhang & Skolnick, 2004), US-align (Zhang et al., 2022)

Full list: [`docs/RELATED_WORK.md`](docs/RELATED_WORK.md) · Companion project: [Stanford RNA 3D Folding Part 2: template-based baseline](https://github.com/feroz-afm/Stanford-RNA-3D-Folding-Part2-Baseline)

## 👨‍💻 Author

**Md Feroz Ahmed**, AI Engineer & Researcher · CSE, Pundra University of Science & Technology

🌐 [Portfolio](https://feroz-portfolio-h82y.vercel.app/) · ✉️ [ferozahmedafm@gmail.com](mailto:ferozahmedafm@gmail.com) · 💼 [LinkedIn](https://www.linkedin.com/in/md-feroz-ahmed-8126b53aa/) · 📊 [Kaggle](https://www.kaggle.com/mdferozahmedafm) · 🐙 [GitHub](https://github.com/feroz-afm)

## 📝 Citation

```bibtex
@software{ahmed2026rna3d,
  author = {Ahmed, Md Feroz},
  title  = {Stanford RNA 3D Structure Prediction with Fine-Tuned RibonanzaNet},
  year   = {2026},
  url    = {https://github.com/feroz-afm/Stanford_RNA-3d-structure-prediction}
}
```
Please also cite RibonanzaNet (He et al., 2024) when you use the model.

## 📄 License

[MIT](LICENSE) for this repository's code and docs. The RibonanzaNet code and weights and the competition data keep their own licenses and terms.

<p align="center"><sub>⭐ Star the repo if it helps your RNA structure work!</sub></p>
