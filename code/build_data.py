"""Build the project's data from contrib.global_factor on WRDS.

Usage:
    python build_data.py                      # build whatever is missing
    python build_data.py --sequential         # design matrices one at a time
    python build_data.py --wrds-username abc  # don't prompt for the username

This is the first stage of the pipeline; fit_models.py and make_exhibits.py
both read what it writes. Every step skips work already on disk, so a run can
be interrupted and resumed, and a WRDS connection is only opened if something
still needs downloading.

Writes Data/Raw, Data/Train, Data/Test, Data/DesignMatrices and four files
under Data/HelperData. Downloading all countries takes hours; see
src/data_build.py for the step-by-step description.
"""
import argparse
import sys

from src import data_build


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequential", action="store_true",
                        help="build the design matrices one at a time instead of in "
                             "parallel (lower peak memory)")
    parser.add_argument("--wrds-username", metavar="NAME",
                        help="WRDS username (prompted for if a download is needed and "
                             "this is not given)")
    args = parser.parse_args()

    data_build.build(username=args.wrds_username, sequential=args.sequential)
    print("\nNext: uv run python fit_models.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
