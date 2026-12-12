#!/usr/bin/env python
"""Approximate best-of-5 TM-score of a submission against validation labels.

Usage: python scripts/evaluate.py outputs/submission_valid.csv [--data-dir DIR]
(create the file with: python scripts/predict.py --split valid --out outputs/submission_valid.csv)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rnafold.config import Config  # noqa: E402
from rnafold.data import load_labels  # noqa: E402
from rnafold.metrics import best_of_n  # noqa: E402
from rnafold.submission import models_by_target  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--data-dir", default=str(Config.data_dir))
    args = ap.parse_args()
    preds = models_by_target(pd.read_csv(args.submission))
    refs = load_labels(args.data_dir, "valid")
    scores = {t: best_of_n(preds[t], refs[t]) for t in preds if t in refs}
    for t, s in scores.items():
        print(f"{t}: {s:.3f}")
    mean = float(np.mean(list(scores.values())))
    print(json.dumps({"targets": len(scores), "mean_best_of_5_tm": mean}))


if __name__ == "__main__":
    main()
