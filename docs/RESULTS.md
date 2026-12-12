# Results

## What the notebook produced

| Output | Value |
|---|---|
| Model | fine-tuned RibonanzaNet-3D (9 ConvTransformer layers), weights loaded with all keys matched |
| Targets | test set `R1107 … R1190` |
| Rows | **2,515** residues × 18 columns (5 structures each) |
| Longest target | 720 nt |
| Ensemble | 4 MC-dropout samples + 1 deterministic prediction |
| Score | **not computed in the notebook** (no validation run, no TM-score) |

The first and last rows of the submission, as displayed in the notebook, are saved in [`results/submission_preview.csv`](../results/submission_preview.csv):

| ID | resname | x_1 | y_1 | z_1 |
|---|---|---:|---:|---:|
| R1107_1 | G | 25.864 | −2.892 | 0.674 |
| R1107_2 | G | 25.466 | −1.953 | 6.489 |
| R1107_3 | G | 26.964 | 1.703 | 12.774 |
| … | | | | |
| R1190_118 | U | 6.061 | 14.226 | 27.748 |

## Sanity check of the visible coordinates
Real RNA has consecutive C1′ atoms about **5.5–6.5 Å** apart. In the 10 visible rows (8 residue steps per model), the predicted steps range from **~2 Å to ~15 Å**. A few are close to 6 Å (for example R1107_1 → R1107_2 in model 1 is 5.9 Å), but many are not.

| Model | Steps R1107 1→5 (Å) | Steps R1190 114→118 (Å) |
|---|---|---|
| 1 (dropout) | 5.90, 7.42, 3.76, 3.08 | 6.63, 7.08, 3.90, 11.66 |
| 2 (dropout) | 9.13, 2.40, 14.87, 7.63 | 1.95, 8.62, 13.60, 14.13 |
| 3 (dropout) | 14.30, 9.73, 4.11, 3.53 | 7.07, 4.81, 11.36, 14.63 |
| 4 (dropout) | 6.21, 3.25, 5.47, 6.06 | 6.15, 2.38, 7.84, 2.89 |
| 5 (eval) | 8.17, 3.50, 3.38, 2.02 | 2.42, 3.20, 3.27, 10.52 |

**Interpretation.** The linear head predicts every residue's position independently, and nothing enforces chain geometry. The global fold may still be reasonable, since TM-score is tolerant of local noise. Even so, a geometric refinement step (bond-length and clash constraints, like those in the Part 2 baseline) or a structure-aware head would likely help. With only 8 steps per model this is a spot check, not a statistic. Run `make analyze` on the full submission for per-target numbers.

## How to get real scores
```bash
make predict-valid   # predict validation targets (GPU)
make evaluate        # approximate best-of-5 TM-score vs validation labels
make analyze         # format check, step lengths, ensemble RMSD, radius of gyration
```
