"""Step 1b: long-short tercile and decile portfolios per country and model.

Portfolios are formed each month within each country by sorting stocks on
their predicted returns, capped-value-weighting within portfolios (the
panel's `weight` column is market equity capped at the NYSE p80 cutoff).

Outputs, all in Data/Portfolios/:
  tercile_<Model>.parquet  wide, eom x country: top-minus-bottom tercile return
  decile_<Model>.parquet   long: [eom, country, pf (1..10), pf_ret, weight]
  weights.parquet          wide, eom x country: total country weight, used to
                           aggregate across countries
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import config, data_io, predictions

WEIGHTS_PATH = os.path.join(config.PORTFOLIO_DIR, "weights.parquet")


def _tercile_path(model):
    return os.path.join(config.PORTFOLIO_DIR, f"tercile_{model}.parquet")


def _decile_path(model):
    return os.path.join(config.PORTFOLIO_DIR, f"decile_{model}.parquet")


def _assign_portfolios(preds, n_pfs):
    """Portfolio labels 1..n_pfs by predicted return. Ties are broken by
    position (rank method 'first') so qcut never fails on duplicate edges."""
    return pd.qcut(preds.rank(method="first"), n_pfs, labels=range(1, n_pfs + 1))


def _weighted_portfolio_returns(df_pf, n_pfs):
    """Value-weighted return per (eom, pf)."""
    df = df_pf.copy()
    df["pf"] = df.groupby("eom")["preds"].transform(_assign_portfolios, n_pfs)
    df["ret_x_w"] = df["ret_exc_lead1m"] * df["weight"]
    grouped = df.groupby(["eom", "pf"], observed=False)[["ret_x_w", "weight"]].sum()
    return (grouped["ret_x_w"] / grouped["weight"]).rename("pf_ret").reset_index()


def _available_models():
    """Models with predictions on disk for every country (an existing but
    empty/partial directory, e.g. from an aborted run, does not count)."""
    countries = data_io.list_countries()
    return [
        m
        for m in config.ALL_MODELS
        if all(
            os.path.exists(os.path.join(config.PREDICTIONS_DIR, m, f"{c}.npy"))
            for c in countries
        )
    ]


def stale_against_predictions():
    """True when the prediction summary is newer than any portfolio file.

    Second link of the freshness chain Data/Models -> r2_summary.csv ->
    Data/Portfolios. `predictions.run` writes the summary last, so it is the
    sentinel for that whole step: if it postdates a portfolio file, that
    portfolio was built from predictions that have since been replaced.
    """
    if not os.path.exists(predictions.R2_SUMMARY_PATH):
        return False
    paths = [WEIGHTS_PATH]
    for model in _available_models():
        paths += [_tercile_path(model), _decile_path(model)]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        return False
    return os.path.getmtime(predictions.R2_SUMMARY_PATH) > min(
        os.path.getmtime(p) for p in paths)


def is_cached():
    """Cached if every portfolio file exists and none predates the predictions
    they were built from. --force remains as a manual override."""
    if not os.path.exists(WEIGHTS_PATH):
        return False
    if not all(os.path.exists(_tercile_path(m)) and os.path.exists(_decile_path(m))
               for m in _available_models()):
        return False
    return not stale_against_predictions()


def run(force=False):
    if is_cached() and not force:
        print(f"Portfolios: {config.PORTFOLIO_DIR} is complete, skipping (use --force to redo)")
        return
    if stale_against_predictions() and not force:
        print("Portfolios: predictions are newer than the cached portfolios; rebuilding")

    os.makedirs(config.PORTFOLIO_DIR, exist_ok=True)
    countries = data_io.list_countries()
    models = _available_models()
    tercile = {model: [] for model in models}
    decile = {model: [] for model in models}
    weights = []
    print(f"Portfolios: {len(countries)} countries x {len(models)} models")
    for country in tqdm(countries):
        panel = data_io.load_test_panel(country)
        df_pf = panel[["eom", "ret_exc_lead1m", "weight"]].copy()
        country_weight = df_pf.groupby("eom")["weight"].sum().rename(country)
        weights.append(country_weight)
        for model in models:
            df_pf["preds"] = predictions.load(model, country)
            deciles = _weighted_portfolio_returns(df_pf, config.N_DECILES)
            deciles["country"] = country
            # Weight for cross-country aggregation: the country's total
            # (capped) market equity that month, as in the notebook.
            deciles = deciles.merge(country_weight.rename("weight").reset_index(), on="eom")
            decile[model].append(deciles)

            terciles = _weighted_portfolio_returns(df_pf, config.N_TERCILES)
            terciles = terciles.pivot(index="eom", columns="pf", values="pf_ret")
            long_short = (terciles[config.N_TERCILES] - terciles[1]).rename(country)
            tercile[model].append(long_short)

    # The panels use pandas' nullable Float64; store plain float64 so the
    # downstream statistics (statsmodels, numpy) get native dtypes.
    pd.concat(weights, axis=1).sort_index().astype("float64").to_parquet(WEIGHTS_PATH)
    for model in models:
        pd.concat(tercile[model], axis=1).sort_index().astype("float64").to_parquet(_tercile_path(model))
        decile_df = pd.concat(decile[model], ignore_index=True)
        decile_df["pf"] = decile_df["pf"].astype(int)
        decile_df[["pf_ret", "weight"]] = decile_df[["pf_ret", "weight"]].astype("float64")
        decile_df.to_parquet(_decile_path(model))
    print(f"  Saved tercile/decile portfolios for {models} to {config.PORTFOLIO_DIR}")


def country_weights():
    return pd.read_parquet(data_io._require(WEIGHTS_PATH, "run make_exhibits.py"))


def _portfolio_hint(model):
    if model == "Joint":
        return f"no Joint portfolios; fit {config.JOINT_MODEL_PATH} first, then re-run"
    family = model.partition("-")[0]
    if family in config.NONLINEAR_FAMILIES:
        return (f"no {model} portfolios; fit the {family} family first "
                f"(see README.md), then run make_exhibits.py")
    if model in config.RESTRICTED_MODELS:
        return (f"no {model} portfolios; run "
                f"fit_models.py --models {model}, then make_exhibits.py")
    return f"no {model} portfolios; run make_exhibits.py"


def tercile_returns(model):
    """Wide eom x country top-minus-bottom tercile returns for one model."""
    return pd.read_parquet(data_io._require(_tercile_path(model), _portfolio_hint(model)))


def decile_returns(model):
    return pd.read_parquet(data_io._require(_decile_path(model), _portfolio_hint(model)))


def _drop_us(df, ex_us):
    return df.drop(columns="USA") if ex_us else df


def aggregate_tercile(model, ex_us):
    """Country tercile factors aggregated to one series, weighting each
    country by its total (capped) market equity that month. Months where a
    country is missing simply drop out of that month's average."""
    rets = _drop_us(tercile_returns(model), ex_us)
    weights = _drop_us(country_weights(), ex_us).reindex(rets.index)
    weights = weights.where(rets.notna())
    return (rets * weights).sum(axis=1) / weights.sum(axis=1)


def aggregate_deciles(model, ex_us):
    """Decile returns aggregated across countries (value-weighted), as a
    wide DataFrame eom x pf (1..10)."""
    df = decile_returns(model)
    if ex_us:
        df = df[df["country"] != "USA"]
    df = df.copy()
    df["ret_x_w"] = df["pf_ret"] * df["weight"]
    grouped = df.groupby(["eom", "pf"])[["ret_x_w", "weight"]].sum()
    return (grouped["ret_x_w"] / grouped["weight"]).rename("ret").reset_index().pivot(
        index="eom", columns="pf", values="ret"
    )
