# Limitations & Honest Notes

1. **Model and weights are not trained here.** The architecture (RibonanzaNet) and the fine-tuned 3D checkpoint are public Kaggle resources from the RibonanzaNet authors. This project builds the inference pipeline, the ensemble sampling and the submission around them.
2. **No evaluation.** The notebook never computes a TM-score or runs on validation labels, although the old README mentioned "TM-score based evaluation". Use `make evaluate`.
3. **No geometric constraints.** The raw coordinates of the linear head can have unrealistic C1′ steps (2–15 Å in the visible rows) and possibly clashes.
4. **Limited ensemble diversity.** All 5 models come from one network, differing only through dropout. A wider spread (different seeds, templates or folds) may improve best-of-5.
5. **Long sequences.** `max_len: 384` belongs to the training config. At inference, a 720-nt target runs in full, with quadratic memory in the pairwise track. Very long RNAs may need chunking on smaller GPUs.
6. **Not reproducible bit-for-bit.** The notebook sets no torch seed for the dropout samples. `scripts/predict.py` seeds torch with `cfg.seed`.
7. **Unused resources.** The competition provides MSAs and PDB files. This pipeline is single-sequence only.
8. **Mask.** The input mask is all ones, which is fine for one sequence per batch but needs padding masks for batching.
