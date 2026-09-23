"""Build the project's data from contrib.global_factor on WRDS.

This is the first stage of the pipeline: everything else in the package reads
what this module writes. Steps, each skipping work already on disk so a run
can be interrupted and resumed:

  (i)   CRSP return cutoffs and NYSE market equity caps (USA data)
  (ii)  List of countries (lightweight query, no chars needed)
  (iii) Per-country chars data: parallel download to Data/Raw, then
        per-country processing into Data/Train and Data/Test
  (iv)  Market returns per country (no n >= 20 filter, but same return
        cutoffs; keeps total market equity "me")
  (v)   Train and test design matrices (ZZ, ZY, n per country)

See build_data.py for the entry point. Nothing here runs on import and no
WRDS connection is opened until a step actually needs one, so a design-matrix
rebuild works without credentials.

The only input that does not come from WRDS is HelperData/FeaturesClustersFixed.csv,
which lists the characteristics to download.
"""
import os
import threading
from functools import partial

import dask
import numpy as np
import pandas as pd
from tqdm import tqdm

from . import config

# Build parameters. These define the data itself: change any of them and every
# artifact under Data/Models is estimated on a different sample.
TRAIN_TEST_SPLIT = "2000-01-01"
COUNTRY_START_CUTOFF = "1990-01-31"
MIN_STOCKS_PER_MONTH = 20

N_DOWNLOAD_WORKERS = 4  # WRDS only allows a handful of concurrent connections
N_MATRIX_WORKERS = 2  # one worker per split (train/test)

BASE_FILTERS = "common = 1 AND exch_main = 1 AND primary_sec = 1 AND obs_main = 1"


def characteristics():
    """The stock characteristics to download, one per row of the clusters file."""
    return pd.read_csv(config.FEATURE_CLUSTERS_PATH,
                       usecols=["Characteristic"])["Characteristic"].dropna().tolist()


# ---------------------------------------------------------------- connections

def resolve_username(username=None):
    """The WRDS username, prompted for if not supplied.

    It must be passed explicitly to every connection: without it libpq
    defaults to the OS login name, which does not match the WRDS usernames in
    pgpass.conf, so every connection would fall back to an interactive prompt
    -- fatal in a dask worker. With the username set, the password is read
    from .pgpass.
    """
    return username or input("WRDS username: ").strip()


def connect(username):
    """A WRDS connection. Imported lazily so the steps that need no download
    run in an environment without the wrds package."""
    import wrds

    # If .pgpass doesn't exist yet, this prompts for the password
    # interactively (main thread, so that's fine) and wrds offers to create
    # the file.
    return wrds.Connection(wrds_username=username)


def ensure_pgpass(db):
    """Make sure worker connections can authenticate non-interactively.

    If the main connection had to prompt for a password, the .pgpass lookup
    failed (e.g. first ever run); save the credentials it holds so the dask
    workers don't hit an interactive prompt. Appends to an existing
    .pgpass/pgpass.conf without touching other entries.
    """
    if db._password:
        print("No usable .pgpass entry found; creating one for worker connections")
        db.create_pgpass_file()


_thread_local = threading.local()


def _thread_db(username):
    # wrds.Connection is not safe to share across threads; one per worker.
    if not hasattr(_thread_local, 'db'):
        _thread_local.db = connect(username)
    return _thread_local.db


# ----------------------------------------------------------- (i) cutoff files

def make_cutoffs(db):
    """(i) CRSP return cutoffs and NYSE market equity caps from USA data."""
    print("Downloading USA data for return cutoffs and NYSE caps...", flush=True)
    sql_query = f"""
        SELECT eom, ret_exc_lead1m, me, source_crsp, crsp_exchcd
        FROM contrib.global_factor
        WHERE excntry = 'USA'
        AND {BASE_FILTERS}
        ORDER BY eom
    """
    df = db.raw_sql(sql_query)
    df['eom'] = pd.to_datetime(df['eom'])
    print(f"  {len(df):,} rows, {df['eom'].nunique()} months", flush=True)

    def winsorize_rets_by_crsp(sub_df, lower_q=0.001, upper_q=0.999):
        crsp_sub = sub_df[sub_df['source_crsp'] == 1]
        lower, upper = crsp_sub['ret_exc_lead1m'].quantile([lower_q, upper_q], interpolation='nearest').values
        minimum, maximum = crsp_sub['ret_exc_lead1m'].min(), crsp_sub['ret_exc_lead1m'].max()
        return pd.Series([minimum, lower, upper, maximum])

    return_cutoffs = df.groupby('eom', group_keys=False).apply(winsorize_rets_by_crsp, include_groups=False)
    return_cutoffs.columns = ['ret_min', 'ret_0_1', 'ret_99_9', 'ret_max']
    return_cutoffs.reset_index().to_csv(config.RET_CUTOFFS_PATH, index=False)

    me_caps = df[df['crsp_exchcd'] == 1].groupby('eom')['me'].quantile(0.8, interpolation='nearest').reset_index()
    me_caps.columns = ['eom', 'nyse_p80']
    me_caps.to_csv(config.NYSE_CUTOFFS_PATH, index=False)
    print(f"  Saved {config.RET_CUTOFFS_PATH} and {config.NYSE_CUTOFFS_PATH}", flush=True)


def load_helper(path):
    df = pd.read_csv(path).dropna()
    df['eom'] = pd.to_datetime(df['eom'])
    return df


def apply_return_cutoffs(df, ret_cutoffs):
    """Drop non-CRSP observations with returns outside the CRSP range.

    The bound is the full CRSP min/max, not the 0.1%/99.9% quantiles --
    make_cutoffs stores those two columns as well, but they are deliberately
    not what filters here.
    """
    df = pd.merge(df, ret_cutoffs[['eom', 'ret_min', 'ret_max']], on='eom', how='left')
    df = df[
        (df['source_crsp'] == 1) |
        ((df['ret_exc_lead1m'] <= df['ret_max']) & (df['ret_exc_lead1m'] >= df['ret_min']))
    ].reset_index(drop=True)
    return df.drop(columns=['ret_min', 'ret_max'])


# ------------------------------------------ (ii) + (iv) countries and market

def make_countries_and_market_returns(db, ret_cutoffs):
    """(ii) + (iv) Countries list and per-country market returns.

    Uses a lightweight query (no chars). Market returns keep the total market
    equity "me" and do not apply the n >= 20 filter; the countries list does.
    """
    print("Downloading returns and market equity for all countries...", flush=True)
    sql_query = f"""
        SELECT eom, excntry, ret_exc_lead1m, me, source_crsp
        FROM contrib.global_factor
        WHERE NOT (
            me IS NULL OR
            ret_exc_lead1m IS NULL
        )
        AND {BASE_FILTERS}
        ORDER BY eom
    """
    df = db.raw_sql(sql_query)
    df['eom'] = pd.to_datetime(df['eom'])
    df = apply_return_cutoffs(df, ret_cutoffs)

    df['ret_x_me'] = df['ret_exc_lead1m'] * df['me']
    market_returns = df.groupby(['eom', 'excntry'], as_index=False).agg(
        ret_x_me=('ret_x_me', 'sum'), me=('me', 'sum'), n=('me', 'size'))
    market_returns['mkt_ret_exc_lead1m'] = market_returns['ret_x_me'] / market_returns['me']
    market_returns = market_returns.sort_values(['excntry', 'eom'])
    market_returns[['eom', 'excntry', 'mkt_ret_exc_lead1m', 'me']].to_csv(
        config.MARKET_RETURNS_PATH, index=False)
    print(f"  Saved {config.MARKET_RETURNS_PATH} "
          f"({market_returns['excntry'].nunique()} countries)", flush=True)

    valid = market_returns[market_returns['n'] >= MIN_STOCKS_PER_MONTH]
    first_month = valid.groupby('excntry')['eom'].min()
    countries = sorted(set(first_month[first_month <= pd.Timestamp(COUNTRY_START_CUTOFF)].index) | {'CHN'})
    pd.DataFrame(countries, columns=['Country']).to_csv(config.COUNTRIES_PATH, index=False)
    print(f"  Saved {config.COUNTRIES_PATH} ({len(countries)} countries): "
          f"{', '.join(countries)}", flush=True)
    return countries


def list_build_countries():
    """The countries the build covers, from the file step (ii) writes."""
    return sorted(pd.read_csv(config.COUNTRIES_PATH, usecols=["Country"])["Country"].dropna().tolist())


# ------------------------------------------------- (iii) download and process

def download_country(country, username, chars):
    print(f"  {country}: downloading...", flush=True)
    sql_query = f"""
        SELECT eom, excntry, id, source_crsp, ret_exc_lead1m, me, {', '.join(chars)}
        FROM contrib.global_factor
        WHERE excntry = '{country}'
        AND {BASE_FILTERS}
        ORDER BY eom, id
    """
    df = _thread_db(username).raw_sql(sql_query)
    # Write via a temp file so an interrupted download never leaves a
    # partial parquet that would be skipped as "done" on the next run.
    raw_path = os.path.join(config.RAW_DIR, f"{country}.parquet")
    tmp_path = f"{raw_path}.tmp"
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, raw_path)
    print(f"  {country}: done ({len(df):,} rows)", flush=True)
    return country


def missing_raw_countries(countries):
    return [c for c in countries
            if not os.path.exists(os.path.join(config.RAW_DIR, f"{c}.parquet"))]


def download_countries(missing, username, chars):
    """Download the named countries in parallel. The caller must already have
    opened a main-thread connection (see ensure_pgpass): if .pgpass is absent
    that is where the password prompt has to happen, because a dask worker
    cannot prompt."""
    # Threaded scheduler: the downloads are I/O-bound, and worker processes
    # would re-import this module on Windows (spawn) and crash.
    futures = [dask.delayed(download_country)(c, username, chars) for c in missing]
    dask.compute(*futures, scheduler='threads', num_workers=N_DOWNLOAD_WORKERS)
    print("All downloads complete", flush=True)


def process_country(country, ret_cutoffs, nyse_cutoffs, chars):
    df = pd.read_parquet(os.path.join(config.RAW_DIR, f"{country}.parquet"))
    df['eom'] = pd.to_datetime(df['eom'])
    df = df.dropna(subset=['ret_exc_lead1m', 'market_equity'])
    df = apply_return_cutoffs(df, ret_cutoffs)
    df = df.groupby('eom').filter(lambda x: len(x) >= MIN_STOCKS_PER_MONTH)

    df = pd.merge(df, nyse_cutoffs, on='eom', how='left')
    df['weight'] = df['market_equity'].clip(upper=df['nyse_p80'])
    df = df.drop(columns=['excntry', 'source_crsp', 'me', 'nyse_p80'])

    df[chars] = df.groupby('eom')[chars].rank(method='average')
    grouped = df.groupby('eom')[chars]
    counts = grouped.transform('count')
    mins = grouped.transform('min')
    maxs = grouped.transform('max')
    # Map ranks to [-1, 1]; columns with < 2 non-missing values in a month
    # become all zeros, remaining missing values become 0.
    scaled = 2 * (df[chars] - mins) / (maxs - 1) - 1
    df[chars] = scaled.where(counts >= 2, 0.0).fillna(0.0)
    df['y'] = df['ret_exc_lead1m'] - df.groupby('eom')['ret_exc_lead1m'].transform('mean')

    train = df[df['eom'] < TRAIN_TEST_SPLIT]
    test = df[df['eom'] >= TRAIN_TEST_SPLIT]
    train.to_parquet(os.path.join(config.TRAIN_DIR, f"{country}.parquet"), index=False)
    test.to_parquet(os.path.join(config.TEST_DIR, f"{country}.parquet"), index=False)
    print(f"  {country}: train {len(train):,} rows, test {len(test):,} rows", flush=True)


# --------------------------------------------------------- (v) design matrices

def create_save_design_matrices(split_dir, split, countries, sequential=False):
    """Per-country cross-products for one split, written as three .npy files.

    ZZs is (K, p, p) and ZYs is (K, p, 1), both float64, in sorted-country
    order.

    The panels are pandas nullable Float64. The original built these with
    np.matrix(df), which on nullable columns yields an *object*-dtype array,
    so every cross-product ran in Python object arithmetic -- hours rather
    than seconds, and the stored result was an object array too. Casting with
    .to_numpy(dtype=np.float64) first is the same arithmetic in BLAS. The
    explicit reshape on ZY preserves the (p, 1) element shape that np.matrix
    produced implicitly; a plain ndarray would collapse it to (p,).
    """
    print(f"  {split} design matrices: creating...", flush=True)
    ZZs = []
    ZYs = []
    n = 0
    # A progress bar in sequential mode, plain iteration under the threaded
    # scheduler.
    loop = tqdm(countries, desc=f"{split} matrices", leave=False) if sequential else countries
    for c in loop:
        df = pd.read_parquet(os.path.join(split_dir, f"{c}.parquet")).drop(
            ["eom", "id", "ret_exc_lead1m", "weight"], axis=1)
        Zc = df.drop("y", axis=1).to_numpy(dtype=np.float64)
        Yc = df["y"].to_numpy(dtype=np.float64)
        ZZs.append(Zc.T @ Zc)
        ZYs.append((Zc.T @ Yc).reshape(-1, 1))
        n += len(Yc)
    ZZs = np.array(ZZs)
    ZYs = np.array(ZYs)
    zz_path, zy_path, n_path = config.design_matrix_paths(split)
    # n is written last: the skip check requires all three files, so an
    # interrupted split is rebuilt on the next run.
    np.save(zz_path, ZZs, allow_pickle=True)
    np.save(zy_path, ZYs, allow_pickle=True)
    np.save(n_path, n, allow_pickle=True)
    print(f"  {split} design matrices: done ({n:,} rows)", flush=True)


# ------------------------------------------------------------------ the build

def build(username=None, sequential=False):
    """Run steps (i) to (v), skipping whatever is already on disk."""
    for d in [config.RAW_DIR, config.TRAIN_DIR, config.TEST_DIR,
              config.DESIGN_DIR, config.HELPER_DIR]:
        os.makedirs(d, exist_ok=True)

    chars = characteristics()
    state = {"db": None, "username": username}

    def database():
        """Connect on first use, so a run with nothing left to download never
        asks for credentials. Resolving the username here means it is prompted
        for at most once."""
        if state["db"] is None:
            state["username"] = resolve_username(state["username"])
            state["db"] = connect(state["username"])
        return state["db"]

    # (i) Return cutoffs and NYSE market equity caps
    print("Step (i): return cutoffs and NYSE market equity caps", flush=True)
    if not (os.path.exists(config.RET_CUTOFFS_PATH) and os.path.exists(config.NYSE_CUTOFFS_PATH)):
        make_cutoffs(database())
    else:
        print(f"  {config.RET_CUTOFFS_PATH} and {config.NYSE_CUTOFFS_PATH} "
              "already exist, skipping", flush=True)

    ret_cutoffs = load_helper(config.RET_CUTOFFS_PATH)
    nyse_cutoffs = load_helper(config.NYSE_CUTOFFS_PATH)

    # (ii) + (iv) Countries and market returns
    print("Step (ii) + (iv): countries list and market returns", flush=True)
    if not (os.path.exists(config.COUNTRIES_PATH) and os.path.exists(config.MARKET_RETURNS_PATH)):
        make_countries_and_market_returns(database(), ret_cutoffs)
    else:
        print(f"  {config.COUNTRIES_PATH} and {config.MARKET_RETURNS_PATH} "
              "already exist, skipping", flush=True)

    countries = list_build_countries()

    # (iii) Download raw chars data per country (parallel, resumable)
    print("Step (iii): download raw chars data per country", flush=True)
    missing = missing_raw_countries(countries)
    print(f"Downloading {len(missing)} of {len(countries)} countries "
          f"({len(countries) - len(missing)} already in {config.RAW_DIR}): "
          f"{', '.join(missing)}", flush=True)
    if missing:
        ensure_pgpass(database())
        download_countries(missing, state["username"], chars)

    # Process each country into Train/Test
    to_process = [
        c for c in countries
        if not (os.path.exists(os.path.join(config.TRAIN_DIR, f"{c}.parquet"))
                and os.path.exists(os.path.join(config.TEST_DIR, f"{c}.parquet")))
    ]
    print(f"Processing {len(to_process)} of {len(countries)} countries "
          f"({len(countries) - len(to_process)} already in "
          f"{config.TRAIN_DIR}/{config.TEST_DIR})", flush=True)
    for c in tqdm(to_process):
        process_country(c, ret_cutoffs, nyse_cutoffs, chars)

    # (v) Train and test design matrices
    print("Step (v): train and test design matrices", flush=True)
    tasks = []
    for split_dir, split in [(config.TRAIN_DIR, "train"), (config.TEST_DIR, "test")]:
        if all(os.path.exists(p) for p in config.design_matrix_paths(split)):
            print(f"  {split} design matrices already exist, skipping", flush=True)
        else:
            tasks.append(partial(create_save_design_matrices, split_dir, split,
                                 countries, sequential))

    if sequential:
        # Plain loop, not dask's synchronous scheduler: tqdm can track the
        # tasks and Ctrl+C lands between per-country BLAS products.
        for task in tqdm(tasks, desc="design matrices"):
            task()
    else:
        # Threaded scheduler, as for the downloads: parquet reads and the BLAS
        # matrix products release the GIL, and worker processes would
        # re-import this module on Windows (spawn) and crash.
        dask.compute(*[dask.delayed(task)() for task in tasks],
                     scheduler="threads", num_workers=N_MATRIX_WORKERS)
