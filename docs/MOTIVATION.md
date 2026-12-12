# Why This Project

## The problem
An RNA's **3D shape decides its function**. Ribosomes, riboswitches, ribozymes, CRISPR guide RNAs and viral RNA elements all depend on it. Knowing the structure speeds up RNA-targeted drug discovery, mRNA and RNA-therapeutic design, and basic biology. Experimental structures (X-ray, cryo-EM, NMR) are slow and expensive, so the PDB holds far fewer RNA than protein structures.

## Why this competition
The **Stanford RNA 3D Folding** challenge on Kaggle asks for the C1′ coordinates of every nucleotide, as **5 candidate structures**, scored by best-of-5 **TM-score**. It is a public benchmark for "AlphaFold for RNA" ideas, and builds on the earlier Ribonanza challenge that produced **RibonanzaNet**.

## Why a fine-tuned RibonanzaNet
- RibonanzaNet was pre-trained on millions of chemical-mapping profiles. Its sequence embeddings already encode a lot about base pairing and accessibility.
- A **light coordinate head** on top of those embeddings is the simplest deep-learning route from sequence to 3D.
- **Monte-Carlo dropout** turns one network into a cheap ensemble. That suits a metric that rewards the best of 5 models.

## Goals of this repository
1. A clean, documented **deep-learning inference pipeline** that produces a valid submission.
2. **Honest reporting** of what the notebook does and does not measure.
3. Reusable code with tests (`src/rnafold`) as a starting point for training, refinement and evaluation work.
