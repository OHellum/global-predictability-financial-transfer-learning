"""Fit the paper's models from the panels in Data/Train and Data/Test.

Usage:
    uv run python fit_models.py                            # everything, every country
    uv run python fit_models.py --models Local Soft --countries USA DNK
    uv run python fit_models.py --models Local --force     # refit even if present
    uv run python fit_models.py --dry-run                  # show the plan, write nothing

Resumable: a model/country whose artifact is already on disk is skipped, so an
interrupted run can simply be started again. Writes are atomic, so a run killed
mid-write never leaves a truncated file that would look finished.

--countries only ever restricts per-country work. It never subsets a pooled
estimation sample and never triggers one: "Global" means all 34 countries by
definition, and fitting it on a subset would silently poison every model
derived from it.

Data is read from ../Data, or from $GLM_DATA_DIR if that is set; see src/config.py.

Exit codes: 0 success (including nothing to do), 1 a fit failed or an input is
missing, 2 the command line asks for something incoherent.

The planning and execution live in src/runner.py, with the model definitions
they read in src/fitting.py.
"""
import sys

from src.runner import main

if __name__ == "__main__":
    sys.exit(main())
