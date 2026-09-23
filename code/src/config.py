"""Paths and constants shared by the replication modules.

Data and Results live *outside* this project directory. Both are located 
relative to the project root rather than to the working directory, so a run 
works from anywhere, and both can be pointed elsewhere with an environment variable:

    GLM_DATA_DIR=/scratch/panels uv run python fit_models.py

They are resolved once, at import. Do not rebind them at runtime -- a couple
of modules build paths from them at import time too (predictions.R2_SUMMARY_PATH,
portfolios.WEIGHTS_PATH), so a later change would leave those stale.
"""
import os
from collections import namedtuple

# .../code/src/config.py -> .../code -> the directory holding it
_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_DIR = os.path.dirname(_PROJECT_DIR)

DATA_DIR = os.environ.get("GLM_DATA_DIR") or os.path.join(_REPO_DIR, "Data")
RAW_DIR = os.path.join(DATA_DIR, "Raw")
TRAIN_DIR = os.path.join(DATA_DIR, "Train")
TEST_DIR = os.path.join(DATA_DIR, "Test")
HELPER_DIR = os.path.join(DATA_DIR, "HelperData")
MODEL_DIR = os.path.join(DATA_DIR, "Models")
PREDICTIONS_DIR = os.path.join(DATA_DIR, "Predictions")
PORTFOLIO_DIR = os.path.join(DATA_DIR, "Portfolios")
DESIGN_DIR = os.path.join(DATA_DIR, "DesignMatrices")

LOCAL_MODEL_DIR = os.path.join(MODEL_DIR, "Local")
SOFT_MODEL_DIR = os.path.join(MODEL_DIR, "Soft")
TWO_STAGE_MODEL_DIR = os.path.join(MODEL_DIR, "2Stage")
# 2Stage refitted on the post-2000 window; Figure 5 needs Japan estimated on
# the same period as its comparison samples.
TWO_STAGE_LATE_MODEL_DIR = os.path.join(MODEL_DIR, "2StageLate")
JOINT_TUNE_MODEL_DIR = os.path.join(MODEL_DIR, "JointTune")
BACKCAST_MODEL_DIR = os.path.join(MODEL_DIR, "Backcast")
GLOBAL_MODEL_PATH = os.path.join(MODEL_DIR, "global.pickle")
JOINT_MODEL_PATH = os.path.join(MODEL_DIR, "joint.pickle")
GLOBAL_SAMPLES_DIR = os.path.join(MODEL_DIR, "GlobalSamples")

# Nonlinear model families (Tables 9-10 and Figure 8). Each family repeats the
# linear tree one level down -- Data/Models/<family>/global.pickle and
# Data/Models/<family>/<kind>/<CCC>.pickle -- so the exhibits can parameterise
# over the family. artifacts.model_path takes an optional `family` rather than
# the registry carrying a duplicate set of paths.
NONLINEAR_FAMILIES = ("RFF", "XGB")

# Per-family kinds. Local and Global are the base fits; Soft and 2Stage
# transfer from them. Hard is Local/USA, as in the linear tree, so it is not
# fitted separately.
NONLINEAR_KINDS = ("Local", "Soft", "2Stage")


def nonlinear_dir(family):
    """Root of one family's model tree."""
    return os.path.join(MODEL_DIR, family)


# The random projection shared by every RFF fit. Each RFFRidge stores its own
# copy of `w`, but the fitter writes this one first and reuses it, so a later
# run cannot quietly fit some countries against a different projection and
# leave the family incomparable. p_ = 2**8 gives 128 directions and hence 256
# [cos, sin] features.
RFF_P = 2**8
RFF_SEED = 0
RFF_PROJECTION_PATH = os.path.join(MODEL_DIR, "RFF", "projection.npy")

# Threads for a pooled fit, which runs alone and so is the one case where
# multi-threading is wanted. NOT left unlimited: OpenBLAS sized to all 16 cores
# degrades badly under the many small matrix solves a CV search performs --
# measured on IRL, identical work slowed 9.4x over 20 repetitions and stayed
# slow for the life of the process, while 8 threads held flat. Per-country fits
# are pinned to 1 thread instead, because there the parallelism is across
# processes.
#
# 8 is a floor chosen for the ridge searches, not a ceiling for everything.
# `XGB-Global` is the longest single fit in the package and xgboost's tree
# building scales with threads without the small-matrix pathology, so on a
# machine with cores to spare raise this for that step (--pooled-threads, or
# GLM_POOLED_THREADS). The ridge-based pooled fits -- Global, Backcast,
# RFF-Global -- are the ones that want it kept low.
POOLED_BLAS_THREADS = int(os.environ.get("GLM_POOLED_THREADS") or 8)

# Threads xgboost may use, set explicitly on every fit rather than inherited
# from the environment. **This is part of the model definition, not a
# performance knob.** Unlike the ridge path -- whose CV scores were measured
# identical from 1 to 16 threads -- xgboost sums its histograms per thread, so
# the score depends on how many there are: 1/2/4/8/16 threads gave five
# distinct CV scores on IRL, spread 1.6e-3 relative. That is far more than
# enough to change which optuna trial wins, and hence the fitted model.
#
# Pinning it here means an XGB fit reproduces regardless of the machine, the
# scheduler or OMP_NUM_THREADS. Changing it invalidates every XGB artifact.
# Per-country fits run one country per process and so use 1; the pooled fit has
# no such parallelism and gets the larger count.
XGB_THREADS = 1
XGB_POOLED_THREADS = 8

# Tables 7 and 8: 2stage models whose *local* component may only use one group
# of characteristics. The global component is the ordinary global model, so
# these are the 2Stage fit with `feature_subset` applied to the boost.
#
# Table 7's three groups come from the `theory` column of FactorDetails.csv,
# the Chen et al. (2022) classification: 56 mispricing, 22 risk, 33 agnostic,
# covering all 111 characteristics with nothing left over.
THEORY_GROUPS = ("Mispricing", "Risk", "Agnostic")

# Table 8 splits the mispricing characteristics into three sub-groups drawn
# from the Jensen et al. (2023) clusters.
MISPRICING_SUBGROUP_CLUSTERS = {
    "Inv": ("accruals", "investment"),
    "Fund": ("profit_growth", "profitability", "quality", "value", "size"),
    "Misc": ("deb_issuance", "leverage", "low_risk", "momentum", "seasonality",
             "short-term_reversal"),
}

# The partition sizes the paper reports, asserted where the groups are built.
# They are a cheap guard against a data refresh silently moving a
# characteristic from one column of Table 7 to another.
THEORY_GROUP_SIZES = {"Mispricing": 56, "Risk": 22, "Agnostic": 33}
MISPRICING_SUBGROUP_SIZES = {"Inv": 18, "Fund": 19, "Misc": 19}

# Names used on the command line, in Data/Predictions and in Data/Portfolios.
# The sub-group models are e.g. 'Mispricing-Inv'.
MISPRICING_SUBGROUP_MODELS = [f"Mispricing-{name}" for name in MISPRICING_SUBGROUP_CLUSTERS]
RESTRICTED_MODELS = list(THEORY_GROUPS) + MISPRICING_SUBGROUP_MODELS


def restricted_dir(model):
    """Where one restricted model's per-country pickles live.

    Reproduces the source notebook's layout, in which Data/Models/Mispricing
    holds both the mispricing models themselves and the three sub-group
    directories. Expressed here (and reached only through
    artifacts.model_path) so that nothing else has to know about the nesting.
    """
    group, _, subgroup = model.partition("-")
    return os.path.join(MODEL_DIR, group, subgroup) if subgroup else os.path.join(MODEL_DIR, group)


# Trials per search.
NONLINEAR_LOCAL_TRIALS = 100
NONLINEAR_GLOBAL_TRIALS = 20
XGB_USA_LOCAL_TRIALS = 20

# Pooled cross-products per country, written by step (v) of data_build. The
# joint model is estimated from these rather than from the panels.
def design_matrix_paths(split):
    """[ZZs, ZYs, n] paths for split 'train' or 'test'."""
    return [os.path.join(DESIGN_DIR, f"{name}_{split}.npy") for name in ("ZZs", "ZYs", "n")]


# Joint-model coefficients and globalness fractions (produced by the Bayes
# step of the replication package).
GAMMA_PATH = os.path.join(DATA_DIR, "gamma.npy")
DELTAS_PATH = os.path.join(DATA_DIR, "deltas.npy")
MEAN_FRACS_PATH = os.path.join(DATA_DIR, "mean_fracs.npy")
GAMMA_LOWER_PATH = os.path.join(DATA_DIR, "gamma_lower.npy")
GAMMA_UPPER_PATH = os.path.join(DATA_DIR, "gamma_upper.npy")

# Posterior draws used to summarise globalness. 10,000.
BAYES_DRAWS = 10_000
BAYES_SEED = 0

# How the local block of the posterior mean's right-hand side is ordered.
# "country_major" matches the layout of the precision matrix (A22 is
# block-diagonal by country) and of JointModel.fit, and is correct.
BAYES_RHS_ORDER = "country_major"

# Figure 7: globalness recomputed on a trailing window of the test sample,
# plotted at the window's end month. Hyperparameters stay those tuned up to
# 1999 -- only the data the posterior is built on moves.
ROLLING_WINDOW_MONTHS = 60
ROLLING_DRAWS = 1_000
ROLLING_GLOBALNESS_PATH = os.path.join(DATA_DIR, "rolling_globalness.csv")

MARKET_RETURNS_PATH = os.path.join(HELPER_DIR, "market_returns.csv")
FACTOR_DETAILS_PATH = os.path.join(HELPER_DIR, "FactorDetails.csv")
FEATURE_CLUSTERS_PATH = os.path.join(HELPER_DIR, "FeaturesClustersFixed.csv")

# Written by data_build (steps (i) and (ii)).
RET_CUTOFFS_PATH = os.path.join(HELPER_DIR, "return_cutoffs.csv")
NYSE_CUTOFFS_PATH = os.path.join(HELPER_DIR, "nyse_cutoffs.csv")
COUNTRIES_PATH = os.path.join(HELPER_DIR, "Countries.csv")

RESULTS_DIR = os.environ.get("GLM_RESULTS_DIR") or os.path.join(_REPO_DIR, "Results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "Figures")
TABLES_DIR = os.path.join(RESULTS_DIR, "Tables")

# Columns in the Train/Test panels that are not stock characteristics.
NON_FEATURE_COLS = ["eom", "id", "ret_exc_lead1m", "weight", "y"]

# Model names, in presentation order used throughout the paper.
MODELS = ["Local", "Hard", "Global", "Soft", "2Stage", "Joint"]

# The same transfer settings estimated nonlinearly, one set per family
# (Tables 9 and 10). Named "<family>-<kind>" -- the same names the fitting CLI
# takes -- so a prediction directory, a portfolio file and a `--models`
# argument all spell a model the same way. `Joint` has no nonlinear
# counterpart: the joint model is linear by construction.
#
# Hard is Local/USA here too, so like its linear namesake it is a reused
# artifact rather than a fit, which is why it appears in this list but not in
# the fitting registry.
#
# NONLINEAR_KINDS above is what gets *fitted* per family; this is what gets
# *reported* -- the paper's five transfer settings, in Table 9's column order.
NONLINEAR_SETTINGS = ["Local", "Hard", "Global", "Soft", "2Stage"]

NONLINEAR_MODELS = [f"{family}-{kind}"
                    for family in NONLINEAR_FAMILIES
                    for kind in NONLINEAR_SETTINGS]


def model_name(kind, family=None):
    """'2Stage' or 'RFF-2Stage', depending on whether a family is given."""
    return kind if family is None else f"{family}-{kind}"


# Every model the prediction and portfolio steps build, linear first. Exhibits
# that are specific to the linear models iterate MODELS instead, so that
# Table 5's rows cannot silently acquire ten more.
ALL_MODELS = MODELS + NONLINEAR_MODELS + RESTRICTED_MODELS

N_TERCILES = 3
N_DECILES = 10

# The six estimation samples of the subsample global models (Figure 3,
# Figure 5 and Table 6), in the presentation order used by the paper's
# legends.
#
# Each sample is identified by a stable `key`, which is what exhibits refer to
# and what names the pickle in Data/Models/GlobalSamples. The display label is
# NOT fixed here: the year range is read off the data the model was actually
# fitted on and recorded in the manifest the fitter writes, so refreshing the
# panels can never leave a legend claiming a window that no longer matches.
#
# `universe` selects countries, `start`/`end` bound eom as start <= eom < end
# with None meaning unbounded.
GlobalSample = namedtuple("GlobalSample", "key universe start end label_prefix")

GLOBAL_SAMPLES = (
    GlobalSample("global", "all", None, None, "Global"),
    GlobalSample("us_early", "us", None, "1982-01-01", "US"),
    GlobalSample("us_mid", "us", "1982-01-01", "2000-01-01", "US"),
    GlobalSample("us_late", "us", "2000-01-01", None, "US"),
    GlobalSample("world_ex_us_mid", "world_ex_us", None, "2000-01-01", "World-Ex-US"),
    GlobalSample("world_ex_us_late", "world_ex_us", "2000-01-01", None, "World-Ex-US"),
)

GLOBAL_SAMPLE_KEYS = tuple(s.key for s in GLOBAL_SAMPLES)

# Written by the GlobalSamples fitter: {key: {label, first_eom, last_eom, n}}.
# Reading labels from here rather than recomputing them means a legend always
# describes the model that is actually on disk.
GLOBAL_SAMPLES_MANIFEST = os.path.join(GLOBAL_SAMPLES_DIR, "samples.json")

# Table 3 ("Local and Hard Transfer Models for US Stocks") runs the transfer
# backwards in time: both models are estimated on the modern sample (Data/Test,
# 2000 onwards) and evaluated on the historical US panel (Data/Train,
# 1926-1999). So it reuses the ordinary split, with the roles swapped.
BACKCAST_SAMPLES = {"us": "USA only", "world_ex_us": "all countries except USA"}
