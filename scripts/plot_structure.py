#!/usr/bin/env python
"""Plot the predicted models of one target from a submission file.

Usage: python scripts/plot_structure.py submission.csv R1107 [--html]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from rnafold.plots import plot_ensemble, plotly_trace  # noqa: E402
from rnafold.submission import models_by_target  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("target")
    ap.add_argument("--html", action="store_true", help="also write an interactive plotly file")
    args = ap.parse_args()
    models = models_by_target(pd.read_csv(args.submission))[args.target]
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    plot_ensemble(models, args.target, out / f"{args.target}_ensemble.png")
    if args.html:
        plotly_trace(models[-1], args.target).write_html(out / f"{args.target}.html")
    print("saved to", out)


if __name__ == "__main__":
    main()
