"""Generate pseudo data that stands in for the proprietary WRDS download.

Usage:
    uv run python make_pseudo_data.py                 # writes ../PseudoData
    uv run python make_pseudo_data.py --out /scratch/pseudo --seed 1

The real input, contrib.global_factor on WRDS, cannot be redistributed. This
script writes a randomly generated stand-in with the same files, the same
variable names and the same dtypes as what build_data.py downloads, so the
whole pipeline can be run without WRDS access:

    export GLM_DATA_DIR="$PWD/../PseudoData" GLM_RESULTS_DIR="$PWD/../PseudoResults"
    uv run python build_data.py      # no WRDS connection is opened
    uv run python fit_models.py
    uv run python make_exhibits.py

EVERY OBSERVATION IS RANDOM. The exhibits built from it have the paper's
layout but none of its numbers.

What is written (<out>/):
    Raw/<CCC>.parquet               one per country, as download_country writes:
                                    eom, excntry, id, source_crsp,
                                    ret_exc_lead1m, me, and the 111
                                    characteristics
    HelperData/return_cutoffs.csv   } computed from the pseudo data by the
    HelperData/nyse_cutoffs.csv     } very functions build_data.py uses on the
    HelperData/Countries.csv        } WRDS queries (data_build.make_cutoffs,
    HelperData/market_returns.csv   } make_countries_and_market_returns)
    HelperData/FeaturesClustersFixed.csv, FactorDetails.csv
                                    copies of the two real reference files

What is real and what is not: the country codes, each country's first month
and the sample end (2025-12) follow the real panel, so the train/test split
and every subsample window exist. The number of stocks per country is far
smaller (25-100, against a median of 39-4,243 per month in the real panels;
large countries stay larger than small ones), stocks never enter or leave,
and returns, market equity and characteristics are draws from the
distributions below. Returns carry a weak linear signal in the
characteristics -- a random coefficient vector common to all countries plus a
random country deviation -- so that the estimators have something to fit; the
coefficients themselves are random and unrelated to any real estimate.

One artefact of the small panel: build_data.py drops non-CRSP observations
whose return lies outside that month's range of CRSP returns. In the real data
that range spans thousands of US stocks and removes only extreme outliers;
here it spans about 95, so the filter removes roughly 2% of the non-US rows.

The generator reads nothing but FeaturesClustersFixed.csv (for the variable
names) and never opens the real panels.
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

from src import config, data_build

# .../code/make_pseudo_data.py -> the package root holding code/ and Data/
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LAST_MONTH = "2025-12-31"

# country: (first month, number of pseudo stocks). CHN starts after the
# country start cutoff, as in the real data, and is kept by data_build
# regardless.
COUNTRIES = {
    "ARG": ("1988-08-31", 25), "AUS": ("1985-12-31", 57), "AUT": ("1988-12-31", 25),
    "BEL": ("1985-12-31", 26), "CAN": ("1982-02-28", 45), "CHE": ("1985-12-31", 28),
    "CHL": ("1988-12-31", 26), "CHN": ("1993-06-30", 59), "DEU": ("1985-12-31", 40),
    "DNK": ("1985-12-31", 27), "ESP": ("1985-12-31", 27), "FIN": ("1987-01-31", 26),
    "FRA": ("1985-12-31", 39), "GBR": ("1985-12-31", 60), "GRC": ("1988-08-31", 27),
    "HKG": ("1985-12-31", 47), "IDN": ("1989-10-31", 30), "IND": ("1988-08-31", 51),
    "IRL": ("1989-01-31", 25), "ITA": ("1985-12-31", 29), "JPN": ("1985-12-31", 90),
    "KOR": ("1988-06-30", 57), "LKA": ("1987-06-30", 27), "MYS": ("1988-12-31", 45),
    "NLD": ("1985-12-31", 26), "NOR": ("1985-12-31", 28), "NZL": ("1985-12-31", 26),
    "PRT": ("1988-04-30", 25), "SGP": ("1985-12-31", 34), "SWE": ("1985-12-31", 30),
    "THA": ("1988-06-30", 33), "TWN": ("1988-01-31", 53), "USA": ("1925-12-31", 100),
    "ZAF": ("1985-12-31", 30),
}

SIGNAL_SD = 0.0016        # per-characteristic coefficient, common component
LOCAL_SIGNAL_SD = 0.0005  # per-characteristic coefficient, country deviation
NOISE_SD = 0.12           # idiosyncratic monthly return
MARKET_SD = 0.045         # monthly market return
MISSING_ME_RET = 0.005    # share of rows with missing return / market equity
USA_NON_CRSP = 0.05       # share of US stocks not sourced from CRSP


def pseudo_country(country, index, chars, theta_global, market, seed, scale):
    """One country's raw panel, plus (USA only) the stocks' exchange codes."""
    rng = np.random.default_rng([seed, index])
    first, n_stocks = COUNTRIES[country]
    n_stocks = max(int(round(n_stocks * scale)), data_build.MIN_STOCKS_PER_MONTH + 5)
    months = pd.date_range(first, LAST_MONTH, freq="ME")
    T, n, p = len(months), n_stocks * len(months), len(chars)

    stock = np.tile(np.arange(n_stocks), T)
    month = np.repeat(np.arange(T), n_stocks)

    # Characteristics: standard normal to two decimals, each with its own
    # share of missing values (0-30%).
    X = np.round(rng.standard_normal((n, p)), 2)
    X[rng.random((n, p)) < rng.uniform(0.0, 0.3, p)] = np.nan

    # Market equity: a persistent lognormal size per stock with monthly noise.
    me = np.round(np.exp(rng.normal(5.0, 1.8, n_stocks)[stock] + rng.normal(0.0, 0.1, n)), 3)

    # Returns: world market + country market + weak signal + noise.
    theta = theta_global + rng.normal(0.0, LOCAL_SIGNAL_SD, p)
    country_market = market.reindex(months).to_numpy() + rng.normal(0.0, 0.02, T)
    ret = country_market[month] + np.nan_to_num(X) @ theta + rng.normal(0.0, NOISE_SD, n)
    ret = np.round(np.maximum(ret, -0.95), 6)
    ret[month == T - 1] = np.nan  # no lead return in the final month
    lost = rng.random(n) < MISSING_ME_RET
    ret[lost] = np.nan
    me[rng.random(n) < MISSING_ME_RET] = np.nan

    if country == "USA":
        crsp = (rng.random(n_stocks) >= USA_NON_CRSP).astype(float)
        exchcd = np.where(crsp == 1, rng.choice([1.0, 2.0, 3.0], n_stocks), np.nan)
    else:
        crsp, exchcd = np.zeros(n_stocks), np.full(n_stocks, np.nan)

    df = pd.DataFrame({
        "eom": months.strftime("%Y-%m-%d")[month],
        "excntry": country,
        "id": (index + 1) * 1_000_000.0 + stock,
        "source_crsp": crsp[stock],
        "ret_exc_lead1m": ret,
        "me": me,
    })
    df = pd.concat([df, pd.DataFrame(X, columns=chars)], axis=1)
    df["market_equity"] = df["me"]  # the characteristic is the same variable
    # Same dtypes as the frames wrds.Connection.raw_sql returns.
    df = df.astype({c: "string" if c in ("eom", "excntry") else "Float64" for c in df.columns})
    return df, pd.Series(exchcd[stock], dtype="Float64")


class PseudoWRDS:
    """Stands in for the WRDS connection in the two helper-file queries, so the
    helper files are computed by data_build's own code rather than a copy."""

    def __init__(self, slim):
        self.slim = slim  # eom, excntry, ret_exc_lead1m, me, source_crsp, crsp_exchcd

    def raw_sql(self, query):
        df = self.slim.sort_values("eom", kind="stable")
        if "crsp_exchcd" in query:  # data_build.make_cutoffs
            return df.loc[df["excntry"] == "USA"].drop(columns="excntry").reset_index(drop=True)
        if "excntry, ret_exc_lead1m" in query:  # make_countries_and_market_returns
            return df.dropna(subset=["me", "ret_exc_lead1m"]).drop(
                columns="crsp_exchcd").reset_index(drop=True)
        raise ValueError(f"no pseudo data for query: {query}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", metavar="DIR",
                        default=os.path.join(PACKAGE_DIR, "PseudoData"),
                        help="directory to write (default: PseudoData next to code/)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale", type=float, default=1.0,
                        help="multiplier on the number of stocks per country")
    args = parser.parse_args()

    out = os.path.abspath(args.out)
    raw_dir, helper_dir = os.path.join(out, "Raw"), os.path.join(out, "HelperData")
    # Never mix pseudo observations into an existing data directory, real or
    # pseudo: build_data.py would skip whatever is already there.
    if os.path.abspath(config.DATA_DIR) == out:
        print(f"Refusing to write pseudo data into {out}: it is the directory the "
              "pipeline currently reads (unset GLM_DATA_DIR while generating, or "
              "choose another --out).")
        return 1
    if os.path.isdir(out) and os.listdir(out):
        print(f"Refusing to write pseudo data into {out}: the directory is not empty. "
              "Remove it first or choose another --out.")
        return 1
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(helper_dir, exist_ok=True)

    chars = data_build.characteristics()
    assert "market_equity" in chars, "build_data.py expects market_equity among the characteristics"
    rng = np.random.default_rng([args.seed, 10_000])
    theta_global = rng.normal(0.0, SIGNAL_SD, len(chars))
    all_months = pd.date_range(min(first for first, _ in COUNTRIES.values()), LAST_MONTH, freq="ME")
    market = pd.Series(rng.normal(0.005, MARKET_SD, len(all_months)), index=all_months)

    slim = []
    for index, country in enumerate(sorted(COUNTRIES)):
        df, exchcd = pseudo_country(country, index, chars, theta_global, market,
                                    args.seed, args.scale)
        df.to_parquet(os.path.join(raw_dir, f"{country}.parquet"), index=False)
        slim.append(df[["eom", "excntry", "ret_exc_lead1m", "me", "source_crsp"]]
                    .assign(crsp_exchcd=exchcd))
        print(f"  {country}: {len(df):,} rows", flush=True)

    # The helper files, through data_build's own functions pointed at <out>.
    for name in ("FeaturesClustersFixed.csv", "FactorDetails.csv"):
        shutil.copyfile(os.path.join(config.HELPER_DIR, name), os.path.join(helper_dir, name))
    # Redirecting these four paths is safe: data_build reads them from config
    # at call time, and nothing else is imported here.
    for attr in ("RET_CUTOFFS_PATH", "NYSE_CUTOFFS_PATH", "COUNTRIES_PATH", "MARKET_RETURNS_PATH"):
        setattr(config, attr, os.path.join(helper_dir, os.path.basename(getattr(config, attr))))
    db = PseudoWRDS(pd.concat(slim, ignore_index=True))
    data_build.make_cutoffs(db)
    data_build.make_countries_and_market_returns(db, data_build.load_helper(config.RET_CUTOFFS_PATH))

    print(f"\nPseudo data written to {out}\n"
          "Next: set GLM_DATA_DIR to that directory and run build_data.py "
          "(see README, 'Running on pseudo data')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
