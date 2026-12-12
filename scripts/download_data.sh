#!/usr/bin/env bash
# Download the Stanford RNA 3D Folding (Part 1) competition data into data/.
# Requires the Kaggle CLI, an API token and accepted competition rules.
# The RibonanzaNet code and fine-tuned checkpoint are separate public Kaggle
# resources; see docs/REPRODUCIBILITY.md for where to put them.
set -euo pipefail
mkdir -p data/stanford-rna-3d-folding
kaggle competitions download -c stanford-rna-3d-folding -p data/stanford-rna-3d-folding
unzip -o data/stanford-rna-3d-folding/stanford-rna-3d-folding.zip -d data/stanford-rna-3d-folding
ls data/stanford-rna-3d-folding
