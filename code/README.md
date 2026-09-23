# Replication package

Builds the data, fits the models, and renders every non-descriptive exhibit of
*How Global is Predictability?*-—-20 exhibits (Figures 1–8, D.1, D.2;
Tables 2–10, D.1) — from three CLIs run in order.

## The short version

**(i) Prerequisites.** A WRDS account with access to `contrib.global_factor`,
and [uv](https://docs.astral.sh/uv/) installed. (The two reference CSVs the
build needs already ship with this folder, in `Data/HelperData/`.) Details in
[Prerequisites](#prerequisites).

**(ii) Run**, from this directory:

```bash
uv sync                           # locked environment (Python 3.12)
uv run python build_data.py       # WRDS -> panels and design matrices (hours, download-bound)
uv run python fit_models.py       # every model, every country (~1 h linear, ~8 h more nonlinear)
uv run python make_exhibits.py    # predictions, portfolios, all 20 exhibits (~25 min)
```

**(iii) You have the exhibits.** Every figure is in `Results/Figures/`
(PDF + PNG) and every table in `Results/Tables/` (`.tex`); a complete run ends
`30 files written, 0 of 20 exhibits skipped`.

The rest of this document is the detail: what each stage does, what it costs,
and how to run the expensive parts well.

All three CLIs are resumable: work already on disk is skipped, writes are atomic, and
an interrupted run is restarted by re-issuing the same command. `--dry-run` on
`fit_models.py` shows what is left without writing anything.

Rough end-to-end budget: the data build is hours (WRDS download-bound); the
linear and restricted fits about an hour with the restricted families run
concurrently (\~3.5 h sequentially; add \~4.5 h more with `--no-fast-ridge`);
the nonlinear families add \~8 h as two concurrent chains (12–18 h
sequentially); the exhibits \~25 min. Per-step figures are in each stage's
section below. All the logic lives in `src/`.

## Prerequisites

**Data access.** All market data comes from one WRDS table:
`contrib.global_factor`, the Jensen–Kelly–Pedersen Global Factor Data as hosted
on WRDS. You need a WRDS account with access to that contributed dataset;
nothing else is queried. Connections go through the `wrds` Python package —
pass `--wrds-username`, and the password is prompted for once and then stored
in a `.pgpass`/`pgpass.conf` entry so parallel download workers can connect
without prompting.

**Reference files.** Two inputs do not come from WRDS; both ship with this
folder in `Data/HelperData/` — keep them in place:

| file | role |
|---|---|
| `FeaturesClustersFixed.csv` | the 111 characteristics to download, with their Jensen et al. (2023) cluster (drives the data build; Table 8) |
| `FactorDetails.csv` | the Chen et al. (2022) risk/mispricing/agnostic classification (Tables 7 and 8) |

Everything else under `Data/HelperData` is written by the build.

**Environment.** [uv](https://docs.astral.sh/uv/). `uv sync` in this directory
reproduces the environment from `pyproject.toml` + `uv.lock` (Python 3.12, via
`.python-version`). The lock is universal, so it resolves the same way on
Linux, macOS and Windows. The numerically load-bearing packages — numpy,
pandas, pyarrow, scipy, scikit-learn, matplotlib, statsmodels, stargazer,
xgboost — are pinned **exactly**, on purpose: a casual upgrade has moved
figures by pixels (matplotlib font metrics) and would move tuned
hyperparameters. Do not bump them without accepting a refit.

**Hardware.** The data build and every linear fit run fine on a laptop
(hours, dominated by the WRDS download). The nonlinear families want a server
— 12–18 h of fitting and up to \~21 GB peak for the pooled RFF fit; see
[the nonlinear section](#the-nonlinear-families-rff-and-xgb). Disk: plan on
\~20 GB under `Data/` (Raw 7.5 GB, Train 2 GB, Test 5.5 GB, Predictions
1.5 GB, the rest small).

## Layout

Everything lives in one folder:

```
GlobalPredictability/
  code/       this directory: the three CLIs and src/
  Data/       everything the pipeline downloads and fits; ships with only HelperData/
  Results/    the exhibits (created on the first make_exhibits.py run)
```

`Data/` and `Results/` are located relative to the code, not the working
directory, so the CLIs run from anywhere. To put them elsewhere:

```bash
export GLM_DATA_DIR=/scratch/panels
export GLM_RESULTS_DIR=/scratch/results
```

If you copy the folder to another machine, exclude `code/.venv/` (local
absolute paths and platform binaries; `uv sync` rebuilds it) and
`__pycache__/`.

## Stage 1 — build the data

```bash
uv run python build_data.py                      # build whatever is missing
uv run python build_data.py --wrds-username abc  # skip the username prompt
uv run python build_data.py --sequential         # design matrices one at a time (lower peak memory)
```

Five steps, each skipping work already on disk (see `src/data_build.py` for
details):

1. CRSP return cutoffs and NYSE market-equity caps → `Data/HelperData/`
   (minutes — one query over the US rows)
2. Country list → `Data/HelperData/Countries.csv` (seconds)
3. Per-country characteristics: download to `Data/Raw/`, process into
   `Data/Train/` (through 1999) and `Data/Test/` (2000 onwards), one parquet
   per country, 34 countries (**hours** — the bulk of the build, bound by the
   WRDS download; 4 parallel connections)
4. Market returns per country → `Data/HelperData/market_returns.csv` (minutes)
5. Design matrices (per-country X'X, X'y, n for both splits) →
   `Data/DesignMatrices/` (\~30 s: 9 s train + 20 s test)

A WRDS connection is only opened if a download is actually needed, so
rebuilding design matrices from existing panels asks for no credentials.

The split parameters (`TRAIN_TEST_SPLIT = 2000-01-01`, country start cutoff,
min 20 stocks/month) are constants in `src/data_build.py`. They define the
data itself: change any of them and every model artifact is estimated on a
different sample.

### Data vintage and checksums

`contrib.global_factor` is a living table — WRDS updates it, and the queries
apply no end date, so the sample ends at whatever the vintage's last month is.
The paper's artifacts were built from a download made on **2026-07-14**; its
last raw month is `eom = 2025-12-31`, and the test panels end at
`eom = 2025-11-30` (December's rows drop out for lack of a lead return).

`CHECKSUMS.sha256` in this directory lists the SHA-256 of every file the fits
and exhibits read: the 34 per-country parquets in each of `Data/Raw`,
`Data/Train` and `Data/Test`, the six `Data/HelperData` files, and the six
design matrices. To verify a build, run from the folder above this one:

```bash
sha256sum -c code/CHECKSUMS.sha256
```

All `OK` means the inputs are byte-identical to the paper's: every query has a
deterministic `ORDER BY`, the processing is deterministic, and the writers
(pandas, pyarrow, numpy) are pinned by the lock, so downloading the same
vintage reproduces the same bytes. On a newer vintage the checks will fail
because the sample is longer; if WRDS has only appended months, filtering the
raw data to `eom <= 2025-12-31` before processing recovers the paper's sample,
and the `Train`/`Test`/`DesignMatrices` hashes then verify it.

## Stage 2 — fit the models

```bash
uv run python fit_models.py                 # everything, in dependency order
uv run python fit_models.py --dry-run       # show the plan, write nothing
uv run python fit_models.py --models Local Soft --countries USA DNK
uv run python fit_models.py --models Global --no-fast-ridge   # reference slow path, ~91 min
```

Models go to `Data/Models/`. The registry (in `src/fitting.py`; `--help` lists
it) covers:

- **Linear:** `Local`, `Global`, `Soft`, `2Stage`, `JointTune`,
  `GlobalSamples`, `Joint`, `Bayes`, `2StageLate`, `Backcast`,
  `RollingGlobalness`. `Hard` is not a fit — it *is* `Local/USA`.
- **Restricted-characteristic** (Tables 7–8): `Mispricing`, `Risk`,
  `Agnostic`, `Mispricing-Inv`, `Mispricing-Fund`, `Mispricing-Misc`.
- **Nonlinear** (Tables 9–10, Figure 8): `RFF-Local`, `RFF-Global`,
  `RFF-Soft`, `RFF-2Stage`, and the same four for `XGB` — see
  [the nonlinear section](#the-nonlinear-families-rff-and-xgb).

Dependencies are declared and enforced: a fit whose prerequisite is missing
exits with the exact command that fixes it, or add `--with-deps` to have the
prerequisite fitted first. `--countries` restricts per-country work only — it
never subsets a pooled estimation sample.

Cost, as measured (per-country fits run in parallel — `--workers`, default 8;
memory-bound, not core-bound):

| fit | wall time |
|---|---|
| `Local`, `Soft`, `2Stage`, `JointTune` | seconds per small country, minutes for the largest; USA dominates each family |
| `Global` (pooled 100-trial ridge search, 4.05M rows) | **\~1 min** (\~91 min with `--no-fast-ridge`) |
| `GlobalSamples` (all six) | 42 s |
| `Joint` | 2–3 s |
| `Bayes` | \~75 s |
| `2StageLate` | \~6 s |
| `RollingGlobalness` (Figure 7) | \~3–4 min |
| `Backcast` (us + world_ex_us) | **\~1 + \~2 min** (29 + 150 min with `--no-fast-ridge`) |
| Restricted families (Tables 7–8, all six) | \~3 h sequentially; \~35–40 min run concurrently (below) |
| RFF family (Local → Global → transfers) | \~4.6 h (USA local 3.3 h, pooled 1 h) |
| XGB family (Local → Global → transfers) | \~7.9 h (pooled fit alone 4.6 h) |

The ridge searches are scored from precomputed per-fold moments by default —
verified bit-identical to refitting sklearn per (alpha, fold), and \~90x faster
on the pooled fits. The cost is memory: the fast path holds \~2x the panel
(\~14 GB peak on `Backcast/world_ex_us`), so on a tight machine pass
`--no-fast-ridge`, which runs the reference slow path — the three pooled
searches then take \~270 min between them instead of \~5. Everything linear
apart from those and the restricted families is minutes or seconds.

**The restricted families pay for USA six times.** USA is 65% of the training
rows, cannot be split, and all six families have to fit it (\~30 min each);
`fit_models.py` works through one model at a time, hence \~3 h wall on one
core. The six share no artifacts and write to disjoint paths, so run them as
concurrent commands instead (\~35–40 min):

```bash
for m in Mispricing Risk Agnostic Mispricing-Inv Mispricing-Fund Mispricing-Misc; do
  uv run python fit_models.py --models $m --workers 3 > "../fit_$m.log" 2>&1 &
done
wait
```

Read the warnings printed at the end of a run; two are expected rather than
alarming:

- *hyperparameter at a search bound* — that country's tuned penalty is pinned
  at the edge of its range, i.e. its local component is shrunk to (near)
  nothing. Happens for a handful of countries in every family.
- *elastic net zeroed every coefficient: `<model> == <nu> x base model`* — the
  transfer's local boost selected nothing, so the model is a scalar multiple
  of its base. It means nothing local was fit for that country, not that the fit failed.

## The nonlinear families (RFF and XGB)

Everything needed to produce `Data/Models/{RFF,XGB}/**` — the models behind
Tables 9, 10 and Figure 8. Budget **12–18 h** sequentially, or **\~8 h** with
the two families run as concurrent jobs. Only `Data/Train/` (2 GB, 34
parquets) is read by the fits; `Data/Test` and `Data/HelperData` are needed
later, for `make_exhibits.py`.

The run, in order (a bare `uv run python fit_models.py` does the same in
dependency order):

```bash
# smoke test, ~15 min: three small countries end to end before committing
uv run python fit_models.py --models RFF-Local --countries IRL ARG PRT

uv run python fit_models.py --models RFF-Local  --workers 34
uv run python fit_models.py --models RFF-Global
uv run python fit_models.py --models XGB-Local  --workers 34
uv run python fit_models.py --models XGB-Global
uv run python fit_models.py --models RFF-Soft RFF-2Stage XGB-Soft XGB-2Stage --workers 34
```

Measured cost of the expensive pieces (per-country searches are 100 optuna
trials; the pooled fits and the USA XGB local fit are cut to 20):

| fit | rows | wall |
|---|---|---|
| `RFF-Local` USA | 2,642,280 | **3.3 h** (JPN, next largest: 27 min) |
| `RFF-Global` | 4,051,633 | \~1 h; the feature expansion is 8.3 GB, peak \~21 GB |
| `XGB-Local` USA | 2,642,280 | **3.0 h** (JPN: 2.1 h) |
| `XGB-Global` | 4,051,633 | **\~4.6 h** |
| all four transfer models, 136 artifacts | — | \~1 h |

`<family>-Soft/USA` is not searched: the soft model shrinks a country toward
the US local model, so for the US it *is* that model and the runner copies it
(reported as `copied, not fitted`).

### Threads and reproducibility

The ridge-based fits (`Local`, `Global`, `Backcast`, all of RFF) are
thread-invariant: CV scores come out identical from 1 to 16 BLAS threads, so
scheduler, worker count and `OMP_NUM_THREADS` cannot change a result. The
elastic-net transfers are effectively immune too.

**xgboost is the opposite.** It accumulates histograms per thread, and the
thread count moves the CV score by \~1.6e-3 relative-—-easily enough to change
which optuna trial wins, and therefore the model. Every XGB fit therefore sets
`nthread` explicitly: `config.XGB_THREADS = 1` per-country,
`XGB_POOLED_THREADS = 8` for the pooled fit. **These are part of the model
definition, not performance knobs**-—-changing either invalidates every XGB
artifact, which is why neither is a command-line flag. Do not "speed up"
`XGB-Global` with threads; the return is small anyway (25.6 s vs 25.9 s per
panel between 8 and 16 threads).

Even so, XGB is bit-reproducible only **on the same platform build**: a
different CPU/BLAS reduces histograms in a different order, moves the CV score
by \~1e-3, and the search is an argmin over trials separated by less than that.
Refitting XGB on different hardware produces a different, equally valid family
-—-small changes in tuned parameters, same qualitative results. Fit the whole
XGB family on one machine and keep it there.

`--pooled-threads` (default 8, or `$GLM_POOLED_THREADS`) sets BLAS threads for
a pooled *ridge* fit and is a pure speed knob-—-safe to raise, but keep it
well under the core count: OpenBLAS sized to all cores degrades \~9x under the
many small solves a CV search performs. Optionally cap the interpreter too:

```bash
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
```

### Workers and memory

Per-country fits are parallelised across processes (`--workers`); each worker
is pinned to one BLAS thread, so more workers is more countries in flight, not
more threads per fit. An RFF fit needs \~3 GB per million rows, so what bounds
a run is **total** memory, not cores:

| `--workers` | countries in flight | \~total memory |
|---|---|---|
| 34 | all | \~20 GB |
| 16 | USA + 15 next largest | \~14 GB |
| 8 | USA + 7 next largest | \~11 GB |

By default each worker may use the whole machine's memory, so a legitimately
large fit (USA RFF wants \~8 GB) is never killed mid-run; size `--workers`
against total memory rather than capping workers. If you do pass
`--worker-memory` (a size string like `'200GB'`), make it larger than the
biggest single fit — never the node's memory divided by worker count.

The two `*-Global` steps ignore `--workers` — each is one pooled fit and runs
alone; give them memory (32 GB), not cores.

More workers buys less than it looks like, because **USA is the long pole and
cannot be split**: `RFF-Local` is 3.3 h of USA plus 33 much smaller fits, so
34 workers finish in \~3.3 h against \~3.5 h on 8. What does pay is running the
two families as concurrent jobs-—-they share no artifacts:

| chain | steps | \~wall |
|---|---|---|
| RFF | `RFF-Local` → `RFF-Global` → `RFF-Soft RFF-2Stage` | 4.6 h |
| XGB | `XGB-Local` → `XGB-Global` → `XGB-Soft XGB-2Stage` | 7.9 h |

With \~16 workers each, wall time is set by the XGB chain: about **8 h against
12.4 h** sequentially. Start the XGB chain first, it is the longer one.

### On a cluster (SLURM sketch)

Sync on the login node if compute nodes have no internet (the xgboost wheel
and its CUDA dependency are a few hundred MB), and point `UV_CACHE_DIR` at
scratch if `$HOME` is small.

```bash
#!/bin/bash
#SBATCH --job-name=rff-local
#SBATCH --cpus-per-task=34
#SBATCH --mem=64G
#SBATCH --time=08:00:00

cd /work/GlobalPredictability/code
export UV_CACHE_DIR=/scratch/$USER/uv-cache

uv run python fit_models.py --models RFF-Local --workers 34
```

Chain the steps so a failure stops the rest:

```bash
jid1=$(sbatch --parsable rff_local.sh)
jid2=$(sbatch --parsable --dependency=afterok:$jid1 rff_global.sh)
sbatch --dependency=afterok:$jid2 rff_transfers.sh
```

| step | `--workers` | memory | wall |
|---|---|---|---|
| `RFF-Local` | 34 | 64 G | \~3.3 h |
| `RFF-Global` | — runs alone | 32 G | \~1 h |
| `XGB-Local` | 34 | 32 G | \~3 h |
| `XGB-Global` | — runs alone | 32 G | \~4.6 h |
| transfer fits | 34 | 32 G | \~1 h |

Set `--workers` to the cores you were allocated, not the node's core count.

### If a run dies

Re-issue the same command; finished artifacts are skipped and writes are
atomic, so nothing half-written is ever mistaken for done. A genuine memory
shortage shows up in the pooled fits (`RFF-Global`, `XGB-Global`)-—-they
already run one at a time, so the lever there is node memory, not `--workers`.
Expected warnings: a few countries tune their RFF penalty to the top of its
range (CHL, IRL, TWN-—-their local models are shrunk to nothing, as in the
linear family), and the zeroed-elastic-net notice described in Stage 2.

## Stage 3 — exhibits

```bash
uv run python make_exhibits.py                    # all exhibits
uv run python make_exhibits.py figure_1 table_5   # a selection
```

Needs `Data/Test` and `Data/HelperData` in addition to the models. Phase 1
computes out-of-sample predictions (`Data/Predictions/`) and portfolio returns
(`Data/Portfolios/`); phase 2 renders the exhibits into `Results/Figures/` and
`Results/Tables/`. About 25 minutes from cold; seconds when the intermediates
are cached.

The caches invalidate themselves: refitting any model marks the predictions
stale, and stale predictions mark the portfolios stale, so after a refit a
plain re-run rebuilds what is needed. `--force` is only for rebuilding
intermediates that are already current. An exhibit whose model inputs are
missing is reported `SKIPPED` with the missing path and the command that
produces it-—-a half-fitted model family is skipped rather than half-used-—-
and everything else still builds.

A complete run ends with `30 files written, 0 of 20 exhibits skipped`-—-each
figure writes a PDF and a PNG, each table a `.tex`.

The R² numbers quoted in the paper's text are written under
`Data/Predictions/`: `r2_summary.csv` holds every model's per-country R² plus
the `Pooled` aggregate row (the paper's R²_OOS definition-—-one stacked
panel, which is what Figure 1's "All" bar, Table 9 and Table D.1 use), and
`backcast_r2.csv` holds Table 3's two models, evaluated on the US 1926–1999
panel. All figures are in percent.

## Checking where a run stands

```bash
uv run python fit_models.py --dry-run     # per-artifact: on disk or still to fit
```

Exit codes on `fit_models.py`: 0 success (including nothing to do), 1 a fit
failed or an input is missing, 2 the command line is incoherent.

Reproducibility expectations: under the locked environment, repeated runs
reproduce the linear artifacts to ≤1e-15 relative (many bit-identically) and
RFF tunes to identical hyperparameters; XGB reproduces bit-identically on the
same platform only (see [Threads and reproducibility](#threads-and-reproducibility)).
