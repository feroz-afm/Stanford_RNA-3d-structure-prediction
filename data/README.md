# Data

Not committed. Download with `make data` (Kaggle CLI, rules accepted) from
[Stanford RNA 3D Folding](https://www.kaggle.com/competitions/stanford-rna-3d-folding/data) into `data/stanford-rna-3d-folding/`.

| File | Content |
|---|---|
| `train_sequences(.v2).csv`, `train_labels(.v2).csv` | training RNAs and C1′ coordinates |
| `validation_sequences.csv`, `validation_labels.csv` | validation targets with references |
| `test_sequences.csv` | targets to predict (R1107 … R1190 in the notebook run) |
| `sample_submission.csv` | submission template |
| `MSA/`, `PDB_RNA/` | multiple sequence alignments and raw PDB mmCIF files (not used by this notebook) |
