#!/usr/bin/env python
"""Sanity-check a submission without labels: geometry and ensemble diversity per target.

Usage: python scripts/analyze_submission.py submission.csv [--sequences test_sequences.csv]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from rnafold.ensemble import summarize  # noqa: E402
from rnafold.submission import models_by_target, validate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--sequences")
    args = ap.parse_args()
    sub = pd.read_csv(args.submission)
    if args.sequences:
        problems = validate(sub, pd.read_csv(args.sequences))
        print("format:", "OK" if not problems else problems)
    table = pd.DataFrame({t: summarize(m) for t, m in models_by_target(sub).items()}).T
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
