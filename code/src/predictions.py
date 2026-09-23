"""Step 1a: out-of-sample predictions per country and model.

For every country the test panel is loaded once and predicted with every
available model---the six linear ones and, where they have been fitted, the
five settings of each nonlinear family. Predictions are written to
Data/Predictions/<Model>/<CCC>.npy (row-aligned with
Data/Test/<CCC>.parquet) and an R2 summary to Data/Predictions/r2_summary.csv
with countries as rows, models as columns, everything in percent, and the
"Pooled" across-country aggregate row above them.

The two backcast models are evaluated separately, on the historical US panel
rather than the test panels, into Data/Predictions/backcast_r2.csv.
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import artifacts, config, data_io, estimators
from .data_io import MissingInputError

R2_SUMMARY_PATH = os.path.join(config.PREDICTIONS_DIR, "r2_summary.csv")
BACKCAST_R2_PATH = os.path.join(config.PREDICTIONS_DIR, "backcast_r2.csv")

# The across-country aggregate, written above the per-country rows. "Pooled"
# weights each country by its number of observations, i.e. it is the R2 of one
# stacked panel, and it is what the paper's Section 3 defines R2_OOS to be.
# Every aggregate the package publishes uses it: Figure 1's "All" bar and
# Table 9 Panel A. The summary used to also carry a "Total" row (the
# equal-weighted average across countries); it fed nothing and quoting it in
# place of the pooled statistic is a mistake waiting to happen, so it was
# dropped. is_cached() treats a summary still containing it as stale.
AGGREGATE_ROWS = ["Pooled"]


def _nonlinear_family_fitted(family, countries):
    """True when every artifact a family's five predictors need is on disk.

    All five are checked together, including the per-country ones, because a
    family half-fitted is not a family the exhibits can use: Table 9 reports
    all five settings side by side.
    """
    paths = [artifacts.model_path("Global", family=family)]
    for kind in config.NONLINEAR_KINDS:
        paths += [artifacts.model_path(kind, c, family=family) for c in countries]
    return artifacts.is_complete(paths)


def _restricted_fitted(model, countries):
    """True when every country's copy of one restricted model is on disk.

    Checked per model rather than for the group of six: Table 7 needs three of
    them and Table 8 the other three, so half a run still builds one table.
    """
    return artifacts.is_complete(
        [artifacts.model_path(model, c) for c in countries])


def available_models(countries):
    """Model names that can be predicted from what is currently on disk.

    The linear five are assumed present---without them nothing works and the
    loaders say so. Joint, the two nonlinear families and the
    restricted-characteristic models of Tables 7 and 8 are optional, so a
    partial repository still produces the exhibits it can.
    """
    models = ["Local", "Hard", "Global", "Soft", "2Stage"]
    if os.path.exists(config.JOINT_MODEL_PATH):
        models.append("Joint")
    for family in config.NONLINEAR_FAMILIES:
        if _nonlinear_family_fitted(family, countries):
            models += [f"{family}-{kind}" for kind in config.NONLINEAR_SETTINGS]
    models += [m for m in config.RESTRICTED_MODELS if _restricted_fitted(m, countries)]
    return models


def _nonlinear_predictors(family):
    """The five predictors of one nonlinear family.

    Hard and Global are one model each, loaded once; the other three are
    per-country. Every call goes through `estimators.predict_panel` because an
    RFF model demeans its expansion within each period and so needs the period
    labels, while a boosted-tree model takes features alone---and the transfer
    artifacts are `ENBoost` wrappers that want whichever their base wants.
    """
    us_model = data_io.load_country_model("Local", "USA", family=family)
    global_model = data_io.load_global_model(family=family)

    def per_country(kind):
        return lambda c, X, eom: estimators.predict_panel(
            data_io.load_country_model(kind, c, family=family), X, eom)

    return {
        f"{family}-Local": per_country("Local"),
        f"{family}-Hard": lambda c, X, eom: estimators.predict_panel(us_model, X, eom),
        f"{family}-Global": lambda c, X, eom: estimators.predict_panel(global_model, X, eom),
        f"{family}-Soft": per_country("Soft"),
        f"{family}-2Stage": per_country("2Stage"),
    }


def _predictors(countries):
    """{model name: fn(country, X, eom) -> predictions} for available models.

    Local/Soft/2Stage load per-country models lazily; Hard and Global are
    single models. Joint and the nonlinear families are included only when
    their artifacts exist.

    Every predictor takes the period labels whether or not it uses them, so
    that the caller does not have to know which models are cross-sectional.
    """
    us_model = data_io.load_us_model()
    global_model = data_io.load_global_model()

    predictors = {
        "Local": lambda c, X, eom: data_io.load_country_model("Local", c).predict(X),
        "Hard": lambda c, X, eom: us_model.predict(X),
        "Global": lambda c, X, eom: global_model.predict(X),
        "Soft": lambda c, X, eom: data_io.load_country_model("Soft", c).predict(X),
        "2Stage": lambda c, X, eom: data_io.load_country_model("2Stage", c).predict(X),
    }
    try:
        joint_model = data_io.load_joint_model()
        predictors["Joint"] = lambda c, X, eom: np.asarray(
            joint_model.predict_group(X.to_numpy(dtype=np.float64), countries.index(c))
        ).reshape(-1)
    except MissingInputError as error:
        print(f"  Joint predictions skipped: {error}")
    for family in config.NONLINEAR_FAMILIES:
        if _nonlinear_family_fitted(family, countries):
            predictors.update(_nonlinear_predictors(family))
        else:
            print(f"  {family} predictions skipped: family not fitted "
                  f"(run fit_models.py --models {family}-Local {family}-Global "
                  f"{family}-Soft {family}-2Stage)")
    # Tables 7 and 8. These artifacts are `estimators.ENBoost` instances, not
    # plain sklearn estimators---there is no coefficient vector to fold a
    # restricted boost into---but they expose the same .predict(X), and their
    # base is the linear global ridge, so no period labels are involved.
    missing = []
    for model in config.RESTRICTED_MODELS:
        if _restricted_fitted(model, countries):
            predictors[model] = (
                lambda c, X, eom, model=model:
                data_io.load_country_model(model, c).predict(X))
        else:
            missing.append(model)
    if missing:
        print(f"  {', '.join(missing)} predictions skipped: not fitted "
              f"(run fit_models.py --models {' '.join(missing)})")
    return predictors


def newest_model_mtime():
    """Most recent mtime anywhere under Data/Models, or 0.0 if it is empty.

    Deliberately the whole tree rather than the artifacts of the currently
    available models: over-triggering a rebuild is cheap and under-triggering
    one silently publishes a stale exhibit. Walking ~200 files is instant.
    """
    newest = 0.0
    for root, _, files in os.walk(config.MODEL_DIR):
        for name in files:
            newest = max(newest, os.path.getmtime(os.path.join(root, name)))
    return newest


def stale_against_models():
    """True when a model artifact is newer than the cached summary.

    The name check below catches a model being *added*; this catches one being
    *refitted*, which changes no column name and so used to leave the cache
    looking complete.

    Copying or restoring Data/Models touches mtimes and will trigger a rebuild
    that was not strictly needed.
    """
    if not os.path.exists(R2_SUMMARY_PATH):
        return False
    return newest_model_mtime() > os.path.getmtime(R2_SUMMARY_PATH)


def _backcast_models_fitted():
    return artifacts.is_complete(
        [artifacts.model_path("Backcast", which) for which in config.BACKCAST_SAMPLES])


def is_cached():
    """Cached if the summary exists, covers every currently available model,
    and is newer than every model artifact.

    So both fitting a new family and refitting an existing one invalidate the
    cache on their own; --force remains as a manual override."""
    if not os.path.exists(R2_SUMMARY_PATH):
        return False
    if stale_against_models():
        return False
    if _backcast_models_fitted() and not os.path.exists(BACKCAST_R2_PATH):
        return False
    cached = pd.read_csv(R2_SUMMARY_PATH, index_col="country")
    if "Total" in cached.index:  # pre-2026-09 format; see AGGREGATE_ROWS
        return False
    return set(available_models(data_io.list_countries())) <= set(cached.columns)


def run(force=False):
    """Generate predictions and the R2 summary; cached unless force."""
    if is_cached() and not force:
        print(f"Predictions: {R2_SUMMARY_PATH} exists and is complete, skipping (use --force to redo)")
        return
    if stale_against_models() and not force:
        print("Predictions: model artifacts are newer than the cached summary; rebuilding")

    countries = data_io.list_countries()
    predictors = _predictors(countries)
    for model in predictors:
        os.makedirs(os.path.join(config.PREDICTIONS_DIR, model), exist_ok=True)

    mse = {model: {} for model in predictors}
    mean_sq_y = {}
    n_rows = {}
    print(f"Predictions: {len(countries)} countries x {len(predictors)} models")
    for country in tqdm(countries):
        panel = data_io.load_test_panel(country)
        X, y = data_io.features_and_target(panel)
        mean_sq_y[country] = np.mean(y**2)
        n_rows[country] = len(y)
        for model, predict in predictors.items():
            preds = predict(country, X, panel["eom"])
            np.save(os.path.join(config.PREDICTIONS_DIR, model, f"{country}.npy"), preds)
            mse[model][country] = np.mean((y - preds) ** 2)

    r2 = pd.DataFrame(
        {
            model: {c: 1 - mse[model][c] / mean_sq_y[c] for c in countries}
            for model in predictors
        }
    )
    # The pooled aggregate: each country's mean squared error scaled back up
    # by its row count, i.e. the R2 of the 34 panels stacked.
    pooled_denominator = sum(mean_sq_y[c] * n_rows[c] for c in countries)
    pooled = {
        model: 1 - sum(mse[model][c] * n_rows[c] for c in countries) / pooled_denominator
        for model in predictors
    }
    aggregates = pd.DataFrame([pooled], index=AGGREGATE_ROWS)
    _write_backcast_r2(countries)
    summary = pd.concat([aggregates, r2]) * 100
    summary.index.name = "country"
    summary.to_csv(R2_SUMMARY_PATH)
    print(f"  Saved {R2_SUMMARY_PATH}")


def _write_backcast_r2(countries):
    """R2 of the two backcast models, quoted in the paper's text near Table 3.

    Table 3's models are estimated on the modern sample and evaluated on the
    historical US panel, so they cannot join r2_summary.csv, whose rows are
    the test-panel countries. The target is y, the same convention as every
    other R2 this module reports.

    Written before the summary: the summary is the cache sentinel and must be
    the last thing this step writes.
    """
    if not _backcast_models_fitted():
        print("  Backcast R2 skipped: models not fitted "
              "(run fit_models.py --models Backcast)")
        return
    panel = data_io.backcast_panel("us", countries, "evaluate")
    X, y = data_io.features_and_target(panel)
    y = y.to_numpy(dtype=np.float64)
    r2 = {}
    for which in config.BACKCAST_SAMPLES:
        preds = data_io.load_backcast_model(which).predict(X)
        r2[which] = (1 - np.sum((y - preds) ** 2) / np.sum(y ** 2)) * 100
    frame = pd.Series(r2, name="r2_oos").rename_axis("model").to_frame()
    frame.to_csv(BACKCAST_R2_PATH)
    print(f"  Saved {BACKCAST_R2_PATH}")


def _summary_frame():
    return pd.read_csv(data_io._require(R2_SUMMARY_PATH, "run make_exhibits.py"),
                       index_col="country")


def r2_summary():
    """Per-country R2 DataFrame in percent, the aggregate row excluded."""
    summary = _summary_frame()
    return summary[~summary.index.isin(AGGREGATE_ROWS)]


def pooled_r2():
    """Across-country R2 in percent, each country weighted by its row count."""
    summary = _summary_frame()
    if "Pooled" not in summary.index:
        raise MissingInputError(R2_SUMMARY_PATH,
                                "no Pooled row; rebuild with make_exhibits.py --force")
    return summary.loc["Pooled"]


def load(model, country):
    """Predictions for one model and country, row-aligned with the test panel."""
    path = os.path.join(config.PREDICTIONS_DIR, model, f"{country}.npy")
    return np.load(data_io._require(path, f"no {model} predictions; run make_exhibits.py"))
