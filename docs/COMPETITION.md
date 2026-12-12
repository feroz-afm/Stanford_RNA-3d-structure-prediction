# The Competition

**Stanford RNA 3D Folding** (Kaggle, `stanford-rna-3d-folding`). Part 1 of the series; Part 2 is covered in a separate repository.

| Item | Details |
|---|---|
| Input | RNA sequence (A/C/G/U) and metadata such as `temporal_cutoff` |
| Output | x, y, z of the **C1′ atom** of every residue, **5 structures** per target |
| Metric | **TM-score** computed with US-align, best of 5 per target, averaged over targets |
| Submission | `ID, resname, resid, x_1, y_1, z_1, …, x_5, y_5, z_5`. The ID is `<target>_<resid>`, 1-based. |
| Extra data | `MSA/` (multiple sequence alignments) and `PDB_RNA/` (mmCIF files) |

### TM-score
After optimal superposition, each residue contributes `1/(1+(d/d0)²)`. The result is normalised by the reference length, giving a value between 0 and 1 (higher is better). Values above ~0.45 usually mean the global fold is correct. For RNA, `d0 = 0.6·√(L−0.5) − 2.5` when L ≥ 30, with small fixed values (0.3–0.7) for shorter chains. An approximation lives in [`src/rnafold/metrics.py`](../src/rnafold/metrics.py).
