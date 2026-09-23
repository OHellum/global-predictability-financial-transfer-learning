"""Planning and execution for the model fitting CLI.

Turns a selection of models and countries into an ordered list of artifacts to
produce, resolves what each one needs first, runs them, and reports. Lives in
the package rather than beside the CLI because it is registry logic: what
depends on what, what is already on disk, and what order things may run in are
all properties of `fitting.REGISTRY`, and keeping them apart is how the
dependency-ordering race in `execute` went unnoticed.

`fit_models.py` is the command-line front end: it exists so the documented
`uv run python fit_models.py` works, and defers to `main` here.
"""
import argparse
import os
import sys
import time
import traceback
from dataclasses import dataclass

from . import artifacts, config, data_io, fitting
from .data_io import MissingInputError
from .fitting import ALL_COUNTRIES, POOLED, REGISTRY

USAGE_ERROR = 2


@dataclass
class Context:
    """Everything a fit needs that is not the unit itself.

    `trials` is the resolved count the linear searches use. `trials_override`
    is None unless --trials was passed explicitly, which is what lets the
    nonlinear fits keep their own per-model defaults: the pooled RFF and XGB 
    searches at 20 trials rather than 100, and the USA local XGB search at 20,
    because a single pooled trial is a 10-fold refit over 4.05M rows.
    """

    countries: list
    trials: int
    verbose: bool
    fast_ridge: bool = True
    trials_override: int = None
    pooled_threads: int = None


@dataclass
class Unit:
    """One artifact to produce."""

    kind: str
    unit: str = None          # country code, or None for a pooled fit
    is_dependency: bool = False

    @property
    def label(self):
        return self.kind if self.unit is None else f"{self.kind}/{self.unit}"


# ------------------------------------------------------------------ planning

def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", metavar="MODEL", default=None,
                        help=f"models to fit (default: all): {', '.join(REGISTRY)}")
    parser.add_argument("--countries", nargs="+", metavar="CCC", default=None,
                        help="restrict per-country work (default: every panel in Data/Train)")
    parser.add_argument("--with-deps", action="store_true",
                        help="fit missing prerequisites too, instead of stopping")
    parser.add_argument("--force", action="store_true",
                        help="refit artifacts in the current selection even if they exist")
    parser.add_argument("--force-deps", action="store_true",
                        help="let --force apply to prerequisites as well")
    parser.add_argument("--scheduler", choices=["processes", "threads", "sync"],
                        default="processes", help="how to run per-country fits (default: processes)")
    parser.add_argument("--sequential", action="store_true",
                        help="alias for --scheduler sync")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="parallel workers; memory-bound, not core-bound (default: %(default)s)")
    parser.add_argument("--trials", type=int, default=None,
                        help=f"optuna trials per search (default: {fitting.DEFAULT_TRIALS}; "
                             f"the pooled nonlinear fits default to "
                             f"{config.NONLINEAR_GLOBAL_TRIALS}, as in the paper)")
    parser.add_argument("--worker-memory", default=None, metavar="SIZE",
                        help="per-worker memory cap for the process scheduler, e.g. '8GB'. "
                             "Defaults to the machine's total memory, i.e. effectively no "
                             "cap. Do NOT leave it to dask: its default is system memory / "
                             "--workers and it KILLS a worker that exceeds it -- at 34 "
                             "workers that is ~2 GB each, against ~8 GB for the USA RFF "
                             "fit. Size --workers against total memory instead (~3 GB per "
                             "million rows for RFF)")
    parser.add_argument("--pooled-threads", type=int, default=None, metavar="N",
                        help=f"threads for a pooled fit, which runs alone (default: "
                             f"{config.POOLED_BLAS_THREADS}, or $GLM_POOLED_THREADS). Raise "
                             "it for XGB-Global, the longest fit, whose trees scale with "
                             "cores; keep it low for the ridge searches, where a large "
                             "OpenBLAS pool degrades badly")
    parser.add_argument("--fast-ridge", action=argparse.BooleanOptionalAction, default=True,
                        help="score the ridge search from precomputed per-fold moments: "
                             "bit-identical, ~90x on the pooled fits (Global, Backcast), "
                             "so it is the default. --no-fast-ridge refits per (alpha, fold) "
                             "instead, halving peak memory -- the fast path holds ~2x the "
                             "panel (~14 GB on Backcast/world_ex_us)")
    parser.add_argument("--verbose", action="store_true", help="show optuna progress bars")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    return parser.parse_args(argv)


def resolve_selection(args, panel_countries):
    """(models, countries) or exit 2 with an explanation."""
    if args.models is None:
        models = list(REGISTRY)
    else:
        models = []
        for name in args.models:
            if name == "all":
                models = list(REGISTRY)
                break
            if name in fitting.ALIASES:
                fail_usage(fitting.ALIASES[name])
            if name not in REGISTRY:
                fail_usage(f"unknown model {name!r}. Choose from: {', '.join(REGISTRY)}")
            if name not in models:
                models.append(name)
        models = [m for m in REGISTRY if m in models]  # registry order

    if args.countries is None or args.countries == ["all"]:
        return models, panel_countries, False

    countries = []
    for code in args.countries:
        code = code.upper()
        if code not in panel_countries:
            fail_usage(f"no panel for country {code!r}. Available: {', '.join(panel_countries)}")
        if code not in countries:
            countries.append(code)
    countries = [c for c in panel_countries if c in countries]

    # An explicit pooled model plus a country filter is unresolvable: the
    # filter cannot mean "fit Global on DNK alone", and silently ignoring it
    # would produce a global.pickle that poisons everything downstream.
    if args.models is not None:
        pooled = [m for m in models if REGISTRY[m].scope == POOLED]
        if pooled:
            fail_usage(
                f"{', '.join(pooled)} {'is a' if len(pooled) == 1 else 'are'} pooled "
                f"fit{'s' if len(pooled) > 1 else ''} over all {len(panel_countries)} "
                "countries; --countries cannot subset that. Drop --countries, or drop "
                f"{'it' if len(pooled) == 1 else 'them'} from --models.")
    return models, countries, True


def fail_usage(message):
    print(f"error: {message}", file=sys.stderr)
    sys.exit(USAGE_ERROR)


def plan(models, countries, filtered, args):
    """Units to fit, units already done, and notices about what was left out."""
    todo, done, notices = [], [], []

    selected = list(models)
    if filtered:
        skipped_pooled = [m for m in selected if REGISTRY[m].scope == POOLED]
        if skipped_pooled:
            notices.append(
                f"{', '.join(skipped_pooled)}: skipped (pooled fits; --countries does not "
                "apply). Re-run without --countries to build them.")
            selected = [m for m in selected if REGISTRY[m].scope != POOLED]

    wanted = set()
    for kind in selected:
        spec = REGISTRY[kind]
        units = spec.units(countries)
        if spec.scope != POOLED and not units and countries:
            notices.append(
                f"{kind}: nothing to do for the selected countries "
                f"(not defined for {', '.join(sorted(spec.excludes))}).")
        for unit in units:
            item = Unit(kind, unit)
            wanted.add((kind, unit))
            if artifacts.is_complete(fitting.outputs(kind, unit)) and not args.force:
                done.append(item)
            else:
                todo.append(item)

    dependencies, missing = resolve_dependencies(todo, wanted, countries, args)
    return dependencies + todo, done, notices, missing


def resolve_dependencies(todo, wanted, countries, args):
    """Prerequisite units to fit first, and unsatisfiable ones."""
    extra, missing, seen = [], [], set()
    for item in todo:
        for dep_kind, dep_unit in REGISTRY[item.kind].deps:
            for unit in _dep_units(dep_kind, dep_unit, countries):
                key = (dep_kind, unit)
                if key in wanted or key in seen:
                    continue
                if artifacts.is_complete(fitting.outputs(dep_kind, unit)):
                    if not (args.force and args.force_deps):
                        continue
                seen.add(key)
                label = dep_kind if unit is None else f"{dep_kind}/{unit}"
                if args.with_deps:
                    extra.append(Unit(dep_kind, unit, is_dependency=True))
                else:
                    command = f"--models {dep_kind}"
                    if unit is not None:
                        command += f" --countries {unit}"
                    missing.append((item.label, label, fitting.outputs(dep_kind, unit)[0], command))
    # Prerequisites first, in registry order.
    order = list(REGISTRY)
    extra.sort(key=lambda u: (order.index(u.kind), u.unit or ""))
    return extra, missing


def _dep_units(dep_kind, dep_unit, countries):
    if dep_unit == ALL_COUNTRIES:
        return REGISTRY[dep_kind].units(countries)
    return [dep_unit]


# ----------------------------------------------------------------- execution

def run_unit(kind, unit, ctx, limit_blas):
    """Fit one unit in whatever process the scheduler put us in."""
    import optuna
    from threadpoolctl import threadpool_limits

    if not ctx.verbose:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    started = time.time()
    # With several worker processes each BLAS pool would otherwise size itself
    # to the whole machine and the workers would fight over the cores, so
    # per-country fits get one thread each.
    #
    # A pooled fit runs alone and does want several threads---but not all of
    # them. OpenBLAS sized to every core degrades sharply under the many small
    # solves a CV search performs, and does not recover within the process, so
    # the count is capped rather than left to default.
    threads = ctx.pooled_threads or config.POOLED_BLAS_THREADS
    with threadpool_limits(limits=1 if limit_blas else threads):
        result = fitting.RUNNERS[kind](unit, ctx)
    result.notes = list(result.notes)
    return result, time.time() - started


def execute(units, ctx, args):
    """Fit every unit, returning per-unit outcomes. Failures do not abort.

    Work is done one model at a time, in REGISTRY order, because that order is
    a topological sort of the dependency graph: a model never appears before
    something it needs. Within a model the units are independent, so they run
    together.

    Doing it any other way races. `resolve_dependencies` treats a prerequisite
    as satisfied when it is in the same run's plan, which is only true if the
    plan is actually executed in order---and running every per-country unit
    concurrently is not. `--models Local Soft` would start Soft/ARG before
    Local/USA existed, and `--models JointTune Joint` would run the pooled
    Joint before any of the per-country JointTune fits it consumes.
    """
    scheduler = "sync" if args.sequential else args.scheduler
    workers = 1 if scheduler == "sync" else max(1, args.workers)

    by_kind = {}
    for item in units:
        by_kind.setdefault(item.kind, []).append(item)

    outcomes = []
    for kind in REGISTRY:
        items = by_kind.get(kind)
        if not items:
            continue
        if REGISTRY[kind].scope == POOLED:
            # Pooled fits run alone: they are bounded by memory, not by cores.
            for item in items:
                outcomes.append(_run_one(item, ctx, limit_blas=False))
        else:
            outcomes += _run_many(items, ctx, scheduler, workers, args.worker_memory)
    return outcomes


def _run_one(item, ctx, limit_blas):
    print(f"  {item.label}: fitting...", flush=True)
    try:
        result, elapsed = run_unit(item.kind, item.unit, ctx, limit_blas)
    except Exception:
        print(f"  {item.label}: FAILED\n{traceback.format_exc()}", flush=True)
        return item, None, None
    print(f"  {item.label}: {result.describe()}  [{elapsed:.0f}s]", flush=True)
    return item, result, elapsed


def _worker_memory_limit(requested):
    """What to pass LocalCluster as `memory_limit`.

    Defaults to the machine's whole memory *per worker*: no fit will approach
    it, so dask never pauses or kills, but it is still a normal limit rather
    than the disabled path.

    NOT `memory_limit=0`. That nominally means "no limit" and is the obvious
    way to express this, but it hangs the cluster.
    """
    if requested is not None:
        return requested
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        return "1TB"


def _run_many(items, ctx, scheduler, workers, memory_limit=None):
    """Per-country fits, largest panel first so the long poles start early.

    The rule is: **processes across fits, threads within one fit**. There is
    never a reason to do both---workers competing for the same cores is how
    the OpenBLAS degradation gets triggered.

    So the worker count is capped at the amount of work. `--countries USA` is
    one fit; spinning up a cluster for it would leave workers idle, each having
    paid for its own numpy/sklearn/xgboost import, and would still confine the
    fit to a single thread.
    """
    memory_limit = _worker_memory_limit(memory_limit)
    lengths = data_io.country_train_lengths()
    items = sorted(items, key=lambda u: -lengths.get(u.unit, 0))

    workers = max(1, min(workers, len(items)))

    if scheduler == "sync" or workers == 1:
        # One fit at a time, so nothing contends and it may use several BLAS
        # threads. Safe for reproducibility, and each half of that was
        # measured rather than assumed: ridge and elastic-net results are
        # thread-count invariant, and xgboost---which is not---pins its own
        # `nthread` in the model parameters, which overrides the surrounding
        # threadpool_limits. So a country fitted alone and the same country
        # fitted among 34 produce the same artifact.
        return [_run_one(item, ctx, limit_blas=False) for item in items]

    import dask

    print(f"  ({len(items)} fits on {workers} {scheduler}, largest panel first)", flush=True)
    tasks = [dask.delayed(_run_one)(item, ctx, True) for item in items]
    if scheduler == "threads":
        return list(dask.compute(*tasks, scheduler="threads", num_workers=workers))

    from dask.distributed import Client, LocalCluster

    # Process workers are safe here because the fit functions live in the
    # importable replication.fitting, so workers import it rather than
    # re-executing this script. data_build deliberately sticks to threads
    # instead: its downloads are I/O-bound and hold a WRDS connection.
    #
    # memory_limit must be set, and set high---see _worker_memory_limit.
    # dask's default is 'auto' = system memory / n_workers, which at 34 workers
    # on a 68 GB box is 2.0 GB each: it pauses a worker at 1.4 GB and kills it
    # at 1.9 GB, while the USA RFF fit legitimately needs ~8 GB. The big
    # countries get killed for doing their job, and it looks like a crash
    # rather than a limit.
    #
    # Spilling would not save it either: the memory is numpy arrays live inside
    # a running task, not graph data dask can move to disk, so pausing and
    # killing are the only levers it has, and both are wrong here.
    #
    # What actually bounds a run is total memory across workers---roughly
    # 3 GB per million rows for RFF, summed over the countries in flight. Size
    # --workers against that, not against the core count.
    with LocalCluster(n_workers=workers, threads_per_worker=1, processes=True,
                      dashboard_address=None,
                      memory_limit=memory_limit) as cluster, Client(cluster) as client:
        return list(dask.compute(*tasks))


# ------------------------------------------------------------------ reporting

def print_plan(units, done, notices, countries, args):
    for notice in notices:
        print(f"  {notice}")
    by_kind = {}
    for item in units:
        by_kind.setdefault(item.kind, []).append(item)
    total = len(units) + len(done)
    print(f"Plan: {total} artifacts in scope, {len(done)} already on disk, {len(units)} to fit")
    for kind, items in by_kind.items():
        deps = sum(1 for i in items if i.is_dependency)
        suffix = f" ({deps} as prerequisites)" if deps else ""
        names = ", ".join(i.unit or "pooled" for i in items)
        print(f"  {kind}: {len(items)}{suffix} - {names}")
    if args.trials is not None and args.trials != fitting.DEFAULT_TRIALS:
        print(f"\n  !! --trials {args.trials} (not {fitting.DEFAULT_TRIALS}): "
              "the artifacts will NOT match the paper.")


def report(outcomes):
    """Summary, warnings and the next command. Returns the exit code."""
    written = [o for o in outcomes if o[1] is not None]
    failed = [o for o in outcomes if o[1] is None]

    print(f"\nDone: {len(written)} fitted, {len(failed)} failed")

    warnings = []
    for item, result, _ in written:
        warnings += [f"{item.label}: {note}" for note in result.notes]
    if warnings:
        print("Warnings:")
        for line in warnings:
            print(f"  {line}")
    if failed:
        print("Failed:")
        for item, _, _ in failed:
            print(f"  {item.label}")
    if written:
        print("\nNext: uv run python make_exhibits.py"
              "   (Data/Predictions and Data/Portfolios are now stale, and will"
              " rebuild themselves; --force is only needed to redo work that is"
              " already current)")
    return 1 if failed else 0


# ----------------------------------------------------------------------- main

def main(argv=None):
    args = parse_args(argv)

    try:
        panel_countries = data_io.list_panel_countries()
    except MissingInputError as error:
        print(f"FATAL: {error}; run build_data.py first", file=sys.stderr)
        return 1

    models, countries, filtered = resolve_selection(args, panel_countries)
    units, done, notices, missing = plan(models, countries, filtered, args)

    if missing:
        print("FATAL: missing prerequisites (add --with-deps to fit them):", file=sys.stderr)
        for needed_by, label, path, command in missing:
            print(f"  {label} (prerequisite of {needed_by})\n"
                  f"    missing input: {path}\n"
                  f"    run: uv run python fit_models.py {command}", file=sys.stderr)
        return 1

    print_plan(units, done, notices, countries, args)
    if args.dry_run:
        print("\n(dry run; nothing written)")
        return 0
    if not units:
        print("\nNothing to do.")
        return 0

    ctx = Context(countries=panel_countries,
                  trials=fitting.DEFAULT_TRIALS if args.trials is None else args.trials,
                  verbose=args.verbose, fast_ridge=args.fast_ridge,
                  trials_override=args.trials, pooled_threads=args.pooled_threads)
    print()
    outcomes = execute(units, ctx, args)
    return report(outcomes)
