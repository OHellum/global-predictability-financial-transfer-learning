"""Regenerate the paper's figures and tables from fitted model artifacts.

Usage:
    python make_exhibits.py                  # all exhibits
    python make_exhibits.py figure_1 table_5 # a selection
    python make_exhibits.py --force          # rebuild predictions/portfolios

Phase 1 computes the shared intermediates (out-of-sample predictions in
Data/Predictions and portfolio returns in Data/Portfolios); both are cached
on disk and only rebuilt with --force. Phase 2 renders the exhibits into
Results/Figures and Results/Tables. Exhibits whose model inputs have not
been produced yet (e.g. Data/Models/joint.pickle) are reported as skipped
together with the missing path.
"""
import argparse
import sys

from src import portfolios, predictions
from src.data_io import MissingInputError
from src.exhibits import EXHIBITS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exhibits", nargs="*", choices=[[]] + list(EXHIBITS), metavar="exhibit",
                        help=f"exhibits to build (default: all): {', '.join(EXHIBITS)}")
    parser.add_argument("--force", action="store_true", help="rebuild cached predictions and portfolios")
    args = parser.parse_args()
    selected = args.exhibits or list(EXHIBITS)

    print("Phase 1: intermediates")
    try:
        predictions.run(force=args.force)
        portfolios.run(force=args.force)
    except MissingInputError as error:
        print(f"FATAL: cannot build intermediates: {error}")
        return 1

    print("\nPhase 2: exhibits")
    written, skipped = [], []
    for name in selected:
        try:
            paths = EXHIBITS[name]()
            written += paths
            print(f"  {name}: " + ", ".join(paths))
        except MissingInputError as error:
            skipped.append((name, str(error)))
            print(f"  {name}: SKIPPED - {error}")

    print(f"\nDone: {len(written)} files written, {len(skipped)} of {len(selected)} exhibits skipped")
    if skipped:
        print("Skipped exhibits (produce the missing artifacts, then re-run):")
        for name, reason in skipped:
            print(f"  {name}: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
