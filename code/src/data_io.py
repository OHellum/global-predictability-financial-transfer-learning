"""Loaders for panels, models, market returns and feature metadata.

Every loader raises MissingInputError naming the missing path, so exhibits
can be skipped with an actionable message when a model artifact has not
been produced yet.
"""
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import artifacts, config, xgb_compat


class MissingInputError(Exception):
    """A required input artifact does not exist on disk."""

    def __init__(self, path, hint=""):
        self.path = path
        message = f"missing input: {path}"
        if hint:
            message += f" ({hint})"
        super().__init__(message)


def _require(path, hint=""):
    if not os.path.exists(path):
        raise MissingInputError(path, hint)
    return path


def list_panel_countries():
    """Uppercase ISO3 codes of every country with a training panel.

    This is the universe the fitter works over, and it is deliberately
    independent of what has been fitted so far.
    """
    _require(config.TRAIN_DIR)
    return sorted(f[:3] for f in os.listdir(config.TRAIN_DIR) if f.endswith(".parquet"))


def list_countries():
    """Uppercase ISO3 codes of the countries the exhibits are built over.

    Derived from the panels, not from Data/Models/Local. Enumerating fitted
    models here would make every exhibit silently narrow to whatever the last
    fitting run happened to finish: interrupt fit_models.py with five local
    models on disk and the whole paper would quietly be rebuilt on five
    countries.
    """
    return list_panel_countries()


def load_test_panel(country):
    return pd.read_parquet(_require(os.path.join(config.TEST_DIR, f"{country}.parquet")))


def features_and_target(panel):
    """Split a Train/Test panel into (X, y)."""
    return panel.drop(columns=config.NON_FEATURE_COLS), panel["y"]


def country_train_lengths():
    """{country: number of training observations}, largest first.

    This is the sort order of the country axis in Figures 1, 6 and D.1.
    Uses parquet metadata, so no data is read.
    """
    lengths = {}
    for country in list_countries():
        path = _require(os.path.join(config.TRAIN_DIR, f"{country}.parquet"))
        lengths[country] = pq.ParquetFile(path).metadata.num_rows
    return dict(sorted(lengths.items(), key=lambda kv: kv[1], reverse=True))


def _unpickle(path):
    with warnings.catch_warnings():
        # Linear models pickled under a different sklearn minor version load fine.
        warnings.simplefilter("ignore")
        with open(path, "rb") as f:
            try:
                return pickle.load(f)
            except Exception as error:
                # An xgboost booster serialized by another platform's build of
                # the same version; retry through its portable format. Only
                # this one failure is retried, and only after the normal path
                # has been tried. See xgb_compat.
                if not xgb_compat.is_unserialize_error(error):
                    raise
            f.seek(0)
            with xgb_compat.booster_recovery():
                return pickle.load(f)


def load_country_model(kind, country, family=None):
    """kind is 'Local', 'Soft', '2Stage', 'JointTune', or a restricted model.

    `family` selects a nonlinear variant ('RFF' or 'XGB'). Those artifacts --
    and the restricted-characteristic models of Tables 7 and 8 -- are
    `estimators.RFFRidge` and `estimators.ENBoost` instances rather than plain
    sklearn estimators, so unpickling them imports replication.estimators --
    which is why that module keeps itself free of optuna.
    """
    hint = "" if family is None else f"run fit_models.py --models {family}-{kind}"
    return _unpickle(_require(artifacts.model_path(kind, country, family=family), hint))


def load_global_model(family=None):
    if family is None:
        return _unpickle(_require(config.GLOBAL_MODEL_PATH))
    return _unpickle(_require(artifacts.model_path("Global", family=family),
                              f"run fit_models.py --models {family}-Global"))


def load_backcast_model(which):
    """A Table 3 model: 'us' or 'world_ex_us'."""
    return _unpickle(_require(artifacts.model_path("Backcast", which),
                              "run fit_models.py --models Backcast"))


def backcast_panel(which, countries, purpose):
    """Rows for one side of Table 3.

    The transfer runs backwards in time, so the usual split is used with its
    roles swapped: models are *estimated* on Data/Test (2000 onwards) and
    *evaluated* on the historical US panel in Data/Train (1926-1999).

    which: 'us' (USA only) or 'world_ex_us' (everything else).
    purpose: 'estimate' or 'evaluate'.
    """
    directory = config.TEST_DIR if purpose == "estimate" else config.TRAIN_DIR
    selected = [c for c in countries if c == "USA"] if which == "us" \
        else [c for c in countries if c != "USA"]
    frames = [pd.read_parquet(_require(os.path.join(directory, f"{c}.parquet")))
              for c in selected]
    if not frames:
        raise ValueError(f"backcast panel '{which}' selected no countries")
    return pd.concat(frames, ignore_index=True)


def load_us_model():
    """The hard-transfer model: the local model fitted on US data."""
    return load_country_model("Local", "USA")


def load_joint_model():
    """The joint local-and-global model (replication.models.JointModel).
    Fitted jointly on all countries; country k in its gamma/deltas is
    position k in list_countries()."""
    path = _require(config.JOINT_MODEL_PATH, "run fit_models.py --models Joint")
    return _unpickle(path)


def load_global_sample_models():
    """{sample key: model} for the six subsample global models, in the
    presentation order of config.GLOBAL_SAMPLES.

    Keyed by the stable key ('global', 'us_early', ...), not by the display
    label; pair with global_sample_labels() for legends.
    """
    models = {}
    for sample in config.GLOBAL_SAMPLES:
        path = artifacts.model_path(sample.key)
        models[sample.key] = _unpickle(_require(path, f"subsample global model '{sample.key}'"))
    return models


def global_sample_labels():
    """{sample key: display label} read from the manifest the fitter wrote.

    The year range in each label describes the data the model on disk was
    actually fitted on, so a panel refresh cannot leave a stale window in a
    figure legend.
    """
    path = _require(config.GLOBAL_SAMPLES_MANIFEST, "run fit_models.py --models GlobalSamples")
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    missing = [s.key for s in config.GLOBAL_SAMPLES if s.key not in manifest]
    if missing:
        raise MissingInputError(path, f"manifest has no entry for {', '.join(missing)}")
    return {s.key: manifest[s.key]["label"] for s in config.GLOBAL_SAMPLES}


def load_gamma_deltas():
    gamma = np.load(_require(config.GAMMA_PATH, "joint-model global coefficients"), allow_pickle=True)
    deltas = np.load(_require(config.DELTAS_PATH, "joint-model local coefficients"), allow_pickle=True)
    return gamma, deltas


def load_rolling_globalness():
    """Figure 7's series: [eom, globalness], one point per window end."""
    path = _require(config.ROLLING_GLOBALNESS_PATH,
                    "run fit_models.py --models RollingGlobalness")
    df = pd.read_csv(path)
    df["eom"] = pd.to_datetime(df["eom"])
    return df.sort_values("eom").reset_index(drop=True)


def test_month_counts():
    """Observations per calendar month, summed across the test panels.

    The month axis is the union over countries, matching how
    `fitting._monthly_moments` builds it for the rolling globalness windows, so
    Figure D.2's windows line up with Figure 7's. Reads only the eom column, so
    it stays cheap over 9.4M rows.
    """
    counts = None
    for country in list_countries():
        eom = pd.read_parquet(
            _require(os.path.join(config.TEST_DIR, f"{country}.parquet")),
            columns=["eom"])["eom"]
        per_month = eom.value_counts()
        counts = per_month if counts is None else counts.add(per_month, fill_value=0)
    return counts.sort_index().astype("int64")


def load_mean_fracs():
    """Relative global importance G_c per country, ordered as list_countries()."""
    return np.load(_require(config.MEAN_FRACS_PATH, "relative global importance per country"))


def market_returns(universe="ex_us"):
    """Value-weighted market excess return series, aligned with the portfolio
    convention: the value dated eom is the return over the following month
    (mkt_ret_exc_lead1m), weighted by market equity at eom.

    universe: 'us', 'ex_us' or 'world'. Returns a DataFrame [eom, mkt].
    """
    df = pd.read_csv(_require(config.MARKET_RETURNS_PATH))
    df["eom"] = pd.to_datetime(df["eom"])
    if universe == "us":
        out = df.loc[df["excntry"] == "USA", ["eom", "mkt_ret_exc_lead1m"]].copy()
        return out.rename(columns={"mkt_ret_exc_lead1m": "mkt"}).sort_values("eom").reset_index(drop=True)
    if universe == "ex_us":
        df = df[df["excntry"] != "USA"]
    elif universe != "world":
        raise ValueError(f"unknown universe: {universe}")
    grouped = df.groupby("eom").apply(
        lambda g: np.average(g["mkt_ret_exc_lead1m"], weights=g["me"]), include_groups=False
    )
    return grouped.rename("mkt").reset_index().sort_values("eom").reset_index(drop=True)


def feature_directions(features):
    """Signing convention per characteristic (as in Jensen et al. (2023)),
    as a pd.Series aligned to `features`. Characteristics without a
    direction in FactorDetails.csv get +1 with a warning."""
    details = pd.read_csv(_require(config.FACTOR_DETAILS_PATH), encoding="ISO-8859-1")
    details = details[["abr_jkp", "direction"]].dropna()
    directions = details.set_index("abr_jkp")["direction"]
    directions = directions[~directions.index.duplicated()]
    # The panels name ival_me 'intrinsic_value', and rvol_252d has no entry
    # in FactorDetails.csv.
    directions["intrinsic_value"] = directions["ival_me"]
    directions["rvol_252d"] = 1.0
    missing = [f for f in features if f not in directions.index]
    if missing:
        warnings.warn(f"no direction in FactorDetails.csv for {missing}; using +1")
    return directions.reindex(features).fillna(1.0)


def feature_clusters():
    """DataFrame [Characteristic, Cluster] mapping characteristics to themes."""
    return pd.read_csv(_require(config.FEATURE_CLUSTERS_PATH))[["Characteristic", "Cluster"]]


# ------------------------------- characteristic groups for Tables 7 and 8

def _check_group_sizes(groups, expected, source):
    """Fail loudly if a partition no longer has the sizes the paper reports.

    Tables 7 and 8 argue from *which* characteristics sit in each column.
    Cheap to check, and there is no sensible way to carry on if it fails.
    """
    actual = {name: len(members) for name, members in groups.items()}
    if actual != dict(expected):
        raise ValueError(
            f"characteristic groups built from {source} are {actual}, expected "
            f"{dict(expected)}. Tables 7 and 8 partition the 111 characteristics; if the "
            "panels or the helper files have changed, re-derive the split before trusting "
            "either table.")


def feature_theory_groups(features):
    """Table 7's three groups: {'Mispricing'|'Risk'|'Agnostic': [characteristic]}.

    Read from the `theory` column of FactorDetails.csv. Two manual adjustments
    are load-bearing and come from the source notebook: the panels call
    `ival_me` `intrinsic_value`, and `rvol_252d` has no row in the file at all
    and is classified agnostic by hand. Without them the split covers 109
    characteristics rather than 111. `feature_directions` patches the same two
    names for the same reason.

    Order within a group follows FactorDetails.csv, not the panel, because that
    is the column order the notebook handed to the elastic net.
    """
    details = pd.read_csv(_require(config.FACTOR_DETAILS_PATH), encoding="ISO-8859-1")
    helper = details[["abr_jkp", "theory"]].dropna()
    helper = helper.replace("ival_me", "intrinsic_value")
    helper = pd.concat([helper, pd.DataFrame({"abr_jkp": ["rvol_252d"],
                                              "theory": ["agnostic"]})])
    helper = helper.loc[helper["abr_jkp"].isin(features)].reset_index(drop=True)

    groups = {name: list(helper.loc[helper["theory"] == name.lower(), "abr_jkp"])
              for name in config.THEORY_GROUPS}
    _check_group_sizes(groups, config.THEORY_GROUP_SIZES, config.FACTOR_DETAILS_PATH)
    return groups


def mispricing_subgroups(features):
    """Table 8's three sub-groups: {'Inv'|'Fund'|'Misc': [characteristic]}.

    The Jensen et al. (2023) clusters **intersected with** the mispricing
    subset. The intersection is what makes the counts 18/19/19; the clusters
    alone give 23/44/44.
    """
    mispricing = feature_theory_groups(features)["Mispricing"]
    clusters = feature_clusters()
    groups = {}
    for name, cluster_names in config.MISPRICING_SUBGROUP_CLUSTERS.items():
        selected = clusters.loc[clusters["Characteristic"].isin(mispricing)
                                & clusters["Cluster"].isin(cluster_names), "Characteristic"]
        groups[name] = list(selected)
    _check_group_sizes(groups, config.MISPRICING_SUBGROUP_SIZES, config.FEATURE_CLUSTERS_PATH)
    return groups


def restricted_feature_subsets(features):
    """{model name: the characteristics its local component may use}.

    One entry per model in config.RESTRICTED_MODELS, so the fitter can look up
    a subset by the same name the artifact, the prediction directory and the
    --models argument use.
    """
    subsets = feature_theory_groups(features)
    subsets.update({f"Mispricing-{name}": members
                    for name, members in mispricing_subgroups(features).items()})
    return subsets
