"""Optuna hyperparameter searches producing the paper's fitted models.

Fit functions are pure: they return the fitted model plus a summary record and
leave saving to the caller, so a refit can be diffed against a committed
artifact without touching it. `fit_models.py` does the saving, through
`artifacts.save_pickle`.

This module imports optuna and must never be imported by data_io or exhibits.
"""
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge

from . import artifacts, config, data_io, estimators
from .estimators import ENBoostPanelCV, RidgePanelCV, ridge_cv_score, ridge_fold_moments

DEFAULT_TRIALS = 100
CV_FOLDS = 10
EN_TOL = 1e-7


@dataclass
class FitResult:
    """What a fit produced, for the run summary."""

    kind: str
    unit: str
    params: dict
    cv_mse: float
    notes: list = field(default_factory=list)

    def describe(self):
        params = "  ".join(f"{k}={v:.4g}" for k, v in self.params.items())
        if self.cv_mse != self.cv_mse:  # NaN: untuned models have no CV score
            return params
        return f"{params}  cv_mse={self.cv_mse:.6g}"


def _study(name, trials, verbose):
    study = optuna.create_study(study_name=name, sampler=optuna.samplers.TPESampler(seed=0))
    return study


def _optimize(study, objective, trials, verbose):
    study.optimize(objective, n_trials=trials, n_jobs=1, show_progress_bar=verbose)


def load_panel(split_dir, country):
    """One country's panel, as the fitters consume it: (X, y, eom)."""
    panel = pd.read_parquet(os.path.join(split_dir, f"{country}.parquet"))
    X, y = data_io.features_and_target(panel)
    return X, y, panel["eom"]


def _pooled_panel(split_dir, countries):
    """Countries concatenated in sorted order.

    The concatenation order is load-bearing and must not be "improved":
    `RidgePanelCV` derives its folds from `pd.unique(eom)`, which preserves
    order of appearance, so with panels stacked country-by-country the fold
    boundaries fall on country runs rather than on calendar time.
    """
    frames = [pd.read_parquet(os.path.join(split_dir, f"{c}.parquet")) for c in countries]
    return pd.concat(frames, ignore_index=True)


def _tune_ridge(X, y, eom, name, trials, verbose, fast=True):
    """The shared ridge search: log-uniform alpha over 10^[-3, 5].

    With `fast`, the search scores each trial against per-fold moments
    precomputed once (`estimators.ridge_fold_moments`) instead of refitting a
    fresh sklearn `Ridge` for every (alpha, fold). Measured bit-identical---
    18 of 18 CV scores across 10^[-3, 5] on DNK and IRL compared exactly
    (`==`) against the slow path---because it reproduces the same centring,
    cross-products and `solve(assume_a='pos')` that sklearn's cholesky solver
    uses. 53-71x per trial.

    The search runs on plain float64 arrays. The panels are pandas nullable
    `Float64`, which sklearn re-converts on every one of the 1000 fits, and
    boolean-masking a masked frame per fold is the dominant cost on the large
    pooled samples; converting once roughly halves the wall time on a small
    country and helps more as the sample grows.

    Not quite bit-identical: measured on DNK, CV scores match exactly at
    alpha = 1 and 1e3 but differ in the last two digits (~2e-16 relative) at
    alpha = 1e-2, presumably a different BLAS reduction order on the converted
    array. The tuned alpha and the fitted coefficients were unchanged
    (IRL: same lambda_, 7.2e-16 relative on coef_).

    The final model is still fitted on the DataFrame, so it keeps
    `feature_names_in_`, which the exhibits rely on.
    """
    X_cv = X.to_numpy(dtype=np.float64)
    y_cv = y.to_numpy(dtype=np.float64)

    if fast:
        folds = ridge_fold_moments(X_cv, y_cv, eom, K=CV_FOLDS)

        def objective(trial):
            return ridge_cv_score(folds, 10 ** trial.suggest_float("alpha", -3, 5))
    else:
        def objective(trial):
            alpha_log = trial.suggest_float("alpha", -3, 5)
            model = RidgePanelCV(10**alpha_log, K=CV_FOLDS)
            model.fit(X_cv, y_cv, eom)
            return model.score

    study = _study(name, trials, verbose)
    _optimize(study, objective, trials, verbose)

    alpha = 10 ** study.best_params["alpha"]
    model = Ridge(alpha=alpha * len(y))
    model.fit(X, y)
    model.lambda_ = alpha
    return model, alpha, study.best_value


def _boundary_notes(params, bounds):
    """Warn when a tuned value is sitting on the edge of its search range."""
    notes = []
    for key, (low, high) in bounds.items():
        value = params[key]
        span = high - low
        if value <= low + 0.01 * span:
            notes.append(f"{key} at lower bound of [{low:g}, {high:g}]")
        elif value >= high - 0.01 * span:
            notes.append(f"{key} at upper bound of [{low:g}, {high:g}]")
    return notes


# ------------------------------------------------------------------ Local

def fit_local(country, trials=DEFAULT_TRIALS, verbose=False, fast_ridge=True):
    """Per-country ridge, tuned by blocked panel CV on the training panel."""
    X, y, eom = load_panel(config.TRAIN_DIR, country)
    model, alpha, best = _tune_ridge(X, y, eom, country, trials, verbose, fast_ridge)
    notes = _boundary_notes({"alpha": np.log10(alpha)}, {"alpha": (-3, 5)})
    return model, FitResult("Local", country, {"alpha": alpha}, best, notes)


# ----------------------------------------------------------------- Global

def fit_global(countries, trials=DEFAULT_TRIALS, verbose=False, fast_ridge=True):
    """One ridge fitted to every country's training panel pooled together."""
    pooled = _pooled_panel(config.TRAIN_DIR, countries)
    X, y = data_io.features_and_target(pooled)
    model, alpha, best = _tune_ridge(X, y, pooled["eom"], "global", trials, verbose, fast_ridge)
    notes = _boundary_notes({"alpha": np.log10(alpha)}, {"alpha": (-3, 5)})
    return model, FitResult("Global", "pooled", {"alpha": alpha}, best, notes)


# ------------------------------------------------------- transfer learning

def fit_transfer(country, base_model, kind, trials=DEFAULT_TRIALS, verbose=False):
    """Elastic net on the residual of a shrunken base model.

    Tunes (alpha, l1_ratio, nu) jointly, then folds `nu * base.coef_` into the
    fitted coefficients so the saved artifact is a plain sklearn estimator
    that `predictions.py` can call `.predict(X)` on with no extra machinery.
    """
    X, y, eom = load_panel(config.TRAIN_DIR, country)
    return _fit_transfer_on(X, y, eom, country, base_model, kind, trials, verbose)


def _fit_transfer_on(X, y, eom, country, base_model, kind, trials, verbose):
    """The transfer search itself, on an explicitly supplied panel.

    As in `_tune_ridge`, the search runs on float64 arrays to avoid
    re-converting and masking the nullable-`Float64` panel on all 1000 fits;
    the final ElasticNet is still fitted on the DataFrame.
    """
    base_preds = base_model.predict(X)
    X_cv = X.to_numpy(dtype=np.float64)
    y_cv = y.to_numpy(dtype=np.float64)

    def objective(trial):
        alpha_log = trial.suggest_float("alpha", -3, 0)
        l1_ratio = trial.suggest_float("l1_ratio", 0, 1)
        nu = trial.suggest_float("nu", 0, 1)
        model = ENBoostPanelCV(10**alpha_log, l1_ratio, nu, EN_TOL, base_preds, K=CV_FOLDS)
        model.fit(X_cv, y_cv, eom)
        return model.score

    study = _study(f"{kind} - {country}", trials, verbose)
    _optimize(study, objective, trials, verbose)

    alpha = 10 ** study.best_params["alpha"]
    l1_ratio = study.best_params["l1_ratio"]
    nu = study.best_params["nu"]

    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, tol=EN_TOL)
    model.fit(X, y - nu * base_preds)
    # Measured before the fold, so it is the size of the boost alone.
    max_coef = np.abs(model.coef_).max()

    model.lambda_ = alpha
    model.nu_ = nu
    model.coef_ += nu * base_model.coef_

    notes = _boundary_notes(
        {"alpha": np.log10(alpha), "l1_ratio": l1_ratio, "nu": nu},
        {"alpha": (-3, 0), "l1_ratio": (0, 1), "nu": (0, 1)},
    )
    if max_coef == 0.0:
        notes.append(f"elastic net zeroed every coefficient: {kind} == {nu:.4g} x base model")

    params = {"alpha": alpha, "l1_ratio": l1_ratio, "nu": nu}
    return model, FitResult(kind, country, params, study.best_value, notes)


def fit_restricted_transfer(country, base_model, name, feature_subset,
                            trials=DEFAULT_TRIALS, verbose=False):
    """2Stage with the local component restricted to one group of characteristics.

    Tables 7 and 8. Identical to `fit_transfer` off the global model---same
    (alpha, l1_ratio, nu) search over the same bounds, same 100 trials, same
    tol---except that the elastic net may only use `feature_subset`. The
    global component is untouched, so what the table measures is how much of
    the local correction one group of characteristics can carry.

    Like the nonlinear transfers and unlike `fit_transfer`, the artifact is the
    `ENBoost` itself rather than a plain estimator with `nu * base.coef_`
    folded in: the coefficient vectors have different lengths, so there is
    nothing to fold.
    """
    X, y, eom = load_panel(config.TRAIN_DIR, country)
    base_preds = base_model.predict(X)
    X_cv = X[list(feature_subset)].to_numpy(dtype=np.float64)
    y_cv = y.to_numpy(dtype=np.float64)

    def objective(trial):
        alpha_log = trial.suggest_float("alpha", -3, 0)
        l1_ratio = trial.suggest_float("l1_ratio", 0, 1)
        nu = trial.suggest_float("nu", 0, 1)
        model = ENBoostPanelCV(10**alpha_log, l1_ratio, nu, EN_TOL, base_preds, K=CV_FOLDS)
        model.fit(X_cv, y_cv, eom)
        return model.score

    study = _study(f"{name} - {country}", trials, verbose)
    _optimize(study, objective, trials, verbose)

    alpha = 10 ** study.best_params["alpha"]
    l1_ratio = study.best_params["l1_ratio"]
    nu = study.best_params["nu"]

    model = estimators.ENBoost(alpha=alpha, l1_ratio=l1_ratio, nu=nu, tol=EN_TOL,
                               base_model=base_model,
                               feature_subset=list(feature_subset))
    model.fit(X, y)

    notes = _boundary_notes(
        {"alpha": np.log10(alpha), "l1_ratio": l1_ratio, "nu": nu},
        {"alpha": (-3, 0), "l1_ratio": (0, 1), "nu": (0, 1)},
    )
    params = {"alpha": alpha, "l1_ratio": l1_ratio, "nu": nu}
    return model, FitResult(name, country, params, study.best_value, notes)


def fit_joint_tune(country, base_model, trials=DEFAULT_TRIALS, verbose=False):
    """Ridge on the residual of the global model, at nu fixed to 1.

    The tuned per-country penalty is what the joint model later uses as its
    tau, which is why this runs even though nothing predicts with the
    artifact directly.
    """
    X, y, eom = load_panel(config.TRAIN_DIR, country)
    base_preds = base_model.predict(X)
    X_cv = X.to_numpy(dtype=np.float64)
    y_cv = y.to_numpy(dtype=np.float64)

    def objective(trial):
        alpha_log = trial.suggest_float("alpha", -3, 5)
        model = ENBoostPanelCV(10**alpha_log, 0.0, 1.0, EN_TOL, base_preds, K=CV_FOLDS)
        model.fit(X_cv, y_cv, eom)
        return model.score

    study = _study(f"JointTune - {country}", trials, verbose)
    _optimize(study, objective, trials, verbose)

    alpha = 10 ** study.best_params["alpha"]
    model = Ridge(alpha=alpha * len(y))
    model.fit(X, y - base_preds)
    model.lambda_ = alpha
    model.coef_ += base_model.coef_

    notes = _boundary_notes({"alpha": np.log10(alpha)}, {"alpha": (-3, 5)})
    return model, FitResult("JointTune", country, {"alpha": alpha}, study.best_value, notes)


# --------------------------------------------------- subsample global fits

def _sample_countries(sample, countries):
    if sample.universe == "us":
        return [c for c in countries if c == "USA"]
    if sample.universe == "world_ex_us":
        return [c for c in countries if c != "USA"]
    return list(countries)


class _Moments:
    """Running X'X, X'y, column sums and row count for one sample.
    """

    def __init__(self, p):
        self.xtx = np.zeros((p, p))
        self.xty = np.zeros(p)
        self.x_sum = np.zeros(p)
        self.y_sum = 0.0
        self.n = 0
        self.first_eom = None
        self.last_eom = None

    def add(self, X, y, eom):
        if len(X) == 0:
            return
        self.xtx += X.T @ X
        self.xty += X.T @ y
        self.x_sum += X.sum(axis=0)
        self.y_sum += y.sum()
        self.n += len(X)
        lo, hi = eom.min(), eom.max()
        self.first_eom = lo if self.first_eom is None else min(self.first_eom, lo)
        self.last_eom = hi if self.last_eom is None else max(self.last_eom, hi)

    def ridge(self, lambda_, features):
        """Closed-form ridge with intercept, at penalty `lambda_ * n`.

        Identical arithmetic to what sklearn's default solver does for dense
        n > p: centre, form the Gram matrix, then a positive-definite solve.
        """
        mean_x = self.x_sum / self.n
        mean_y = self.y_sum / self.n
        gram = self.xtx - self.n * np.outer(mean_x, mean_x)
        rhs = self.xty - self.n * mean_x * mean_y
        coef = np.linalg.solve(gram + lambda_ * self.n * np.eye(len(features)), rhs)

        model = Ridge(alpha=lambda_ * self.n)
        model.coef_ = coef
        model.intercept_ = mean_y - mean_x @ coef
        model.n_features_in_ = len(features)
        model.feature_names_in_ = np.asarray(features, dtype=object)
        model.lambda_ = lambda_
        return model


def fit_global_samples(countries, lambda_, verbose=False):
    """The six subsample global models, plus the manifest describing them.

    All six share the global model's penalty; none is tuned. Each is fitted on
    Train and Test pooled, restricted to its own countries and date window.
    """
    features = None
    accumulators = {}
    for sample in config.GLOBAL_SAMPLES:
        accumulators[sample.key] = None

    for country in countries:
        for split_dir in (config.TRAIN_DIR, config.TEST_DIR):
            panel = pd.read_parquet(os.path.join(split_dir, f"{country}.parquet"))
            X_df, y_s = data_io.features_and_target(panel)
            if features is None:
                features = list(X_df.columns)
                for key in accumulators:
                    accumulators[key] = _Moments(len(features))
            X = X_df.to_numpy(dtype=np.float64)
            y = y_s.to_numpy(dtype=np.float64)
            eom = panel["eom"]

            for sample in config.GLOBAL_SAMPLES:
                if country not in _sample_countries(sample, countries):
                    continue
                keep = np.ones(len(panel), dtype=bool)
                if sample.start is not None:
                    keep &= (eom >= sample.start).to_numpy()
                if sample.end is not None:
                    keep &= (eom < sample.end).to_numpy()
                if keep.any():
                    accumulators[sample.key].add(X[keep], y[keep], eom[keep])
        if verbose:
            print(f"    {country} accumulated", flush=True)

    models, manifest = {}, {}
    for sample in config.GLOBAL_SAMPLES:
        moments = accumulators[sample.key]
        if moments.n == 0:
            raise ValueError(f"subsample '{sample.key}' selected no observations")
        models[sample.key] = moments.ridge(lambda_, features)
        first, last = moments.first_eom, moments.last_eom
        # An observation dated eom carries the *following* month's return, so
        # the sample's first return lands the month after its first eom. The
        # paper labels windows by that first return year and by the last
        # observation year: the US panel starting 1925-12-31 is "1926-1981",
        # not "1925-1981". Reproducing that convention exactly.
        first_return = first + pd.DateOffset(months=1)
        manifest[sample.key] = {
            "label": f"{sample.label_prefix} ({first_return.year}-{last.year})",
            "first_eom": str(first.date()),
            "last_eom": str(last.date()),
            "n": int(moments.n),
            "universe": sample.universe,
        }
    return models, manifest


# ------------------------------------------------------------------- joint

def _load_design_matrices(split):
    """(ZZs, ZYs, n) for a split, in sorted-country order.

    Written by step (v) of data_build, which iterates the same sorted country
    list, so index k here is the same country as index k everywhere else.
    """
    zz_path, zy_path, n_path = config.design_matrix_paths(split)
    for path in (zz_path, zy_path, n_path):
        data_io._require(path, "run build_data.py to build the design matrices")
    return (np.load(zz_path, allow_pickle=True),
            np.load(zy_path, allow_pickle=True),
            np.load(n_path, allow_pickle=True))


def fit_joint(countries, split="train"):
    """The joint local-and-global ridge, as a *predictive* model.

    No tuning: the global penalty is the global model's, and each country's
    tau is the penalty its JointTune model settled on.

    Fitted on the **training** design matrices.

    This is a different object from the posterior in `fit_bayes`, which
    deliberately uses the test design matrices because it measures how global
    the coefficients are over the test sample rather than predicting with
    them.
    """
    from .models import JointModel

    global_model = data_io.load_global_model()
    tau = np.array([data_io.load_country_model("JointTune", c).lambda_ for c in countries])
    ZZs, ZYs, n = _load_design_matrices(split)
    if len(ZZs) != len(countries):
        raise ValueError(
            f"design matrices cover {len(ZZs)} countries but {len(countries)} panels "
            "exist; rebuild them with build_data.py")

    model = JointModel(global_model.lambda_, tau)
    model.fit(ZZs, ZYs, n)

    globalness = np.linalg.norm(model.gamma) / (
        np.linalg.norm(model.gamma) + np.mean([np.linalg.norm(d) for d in model.deltas]))
    notes = [f"|gamma| share of |gamma|+mean|delta_c| = {globalness:.3f}"]
    params = {"lambda": global_model.lambda_, "tau_min": tau.min(), "tau_max": tau.max()}
    return model, FitResult("Joint", "pooled", params, float("nan"), notes)


# ------------------------------------------------------------------- bayes

def _joint_residual_variance(model, countries):
    """sigma^2 of the joint model's residuals over the training panels.
    """
    total, count = 0.0, 0
    values = []
    for k, country in enumerate(countries):
        X, y, _ = load_panel(config.TRAIN_DIR, country)
        pred = model.predict_group(X.to_numpy(dtype=np.float64), k)
        values.append(y.to_numpy(dtype=np.float64) - pred)
    residuals = np.concatenate(values)
    return float(np.var(residuals)), len(residuals)


def _posterior_rhs(ZYs, p, K, order):
    """Right-hand side of the posterior mean system.

    `order` selects between the notebook's construction and the one that
    matches the precision matrix.
    """
    head = np.sum(ZYs, axis=0, dtype=np.float64).reshape(p, 1)
    if order == "notebook":
        tail = np.concatenate(ZYs.reshape(K, p).T).reshape(K * p, 1)
    elif order == "country_major":
        tail = ZYs.reshape(K * p, 1).astype(np.float64)
    else:
        raise ValueError(f"unknown rhs order: {order}")
    return np.concatenate([head, tail]).reshape((K + 1) * p).astype(np.float64)


def fit_bayes(countries, rhs_order=None, draws=None, verbose=False,
              model=None, sigma_2=None):
    """Posterior mean and globalness of the joint model's coefficients.

    This is a measurement, not a predictive model, and the distinction matters:
    `fit_joint` produces a train-fitted model used to predict returns and form
    portfolios, whereas this builds the posterior **over the test sample** to
    ask how global the coefficients are there. Only the penalties (lambda,
    tau) and the residual variance come from the joint model; the precision
    matrix is built from the test design matrices.

    Treats the joint ridge as the posterior mode of a normal model and
    summarises how much of each country's total coefficient vector is global:

        G_c = ||theta_g|| / (||theta_g|| + ||theta_l,c||)

    averaged over posterior draws. Produces gamma.npy, deltas.npy,
    mean_fracs.npy and the gamma credible band.
    """
    from scipy.linalg import block_diag
    from scipy.stats import multivariate_normal

    draws = config.BAYES_DRAWS if draws is None else draws
    rhs_order = config.BAYES_RHS_ORDER if rhs_order is None else rhs_order
    # `model` and `sigma_2` are injectable so alternative joint fits can be
    # compared without writing any of them to disk.
    model = data_io.load_joint_model() if model is None else model
    K = len(countries)

    _, _, n_train = _load_design_matrices("train")
    n_train = float(n_train)
    if sigma_2 is None:
        sigma_2, n_resid = _joint_residual_variance(model, countries)
        if verbose:
            print(f"    sigma^2={sigma_2:.6g} over {n_resid:,} training residuals", flush=True)

    ZZs, ZYs, _ = _load_design_matrices("test")
    p = ZZs[0].shape[0]

    # Prior precisions implied by the ridge penalties.
    tau_0 = 1.0 / (model.lambda_ * n_train)
    tau = 1.0 / (np.asarray(model.tau, dtype=np.float64) * n_train)

    A11 = np.sum(ZZs, axis=0, dtype=np.float64) + (1.0 / tau_0) * np.eye(p)
    A21 = np.asarray(np.concatenate(ZZs), dtype=np.float64)
    A22 = np.asarray(block_diag(*ZZs), dtype=np.float64) + block_diag(
        *[(1.0 / tau[c]) * np.eye(p) for c in range(K)])
    A = np.block([[A11, A21.T], [A21, A22]])

    S = np.linalg.inv(A)
    rhs = _posterior_rhs(ZYs, p, K, rhs_order)
    g = S @ rhs

    # Symmetrise: inv() leaves asymmetry at round-off that rvs rejects.
    cov = ((S + S.T) / 2.0) * sigma_2
    samples = multivariate_normal.rvs(mean=g, cov=cov, size=draws,
                                      random_state=config.BAYES_SEED)

    gammas = samples[:, :p]
    global_norm = np.linalg.norm(gammas, axis=1)
    local_norms = np.linalg.norm(
        samples[:, p:].reshape(draws, K, p), axis=2)
    fracs = global_norm[:, None] / (global_norm[:, None] + local_norms)
    mean_fracs = fracs.mean(axis=0)

    outputs_ = {
        config.GAMMA_PATH: g[:p],
        config.DELTAS_PATH: np.array(np.split(g[p:], K)),
        config.MEAN_FRACS_PATH: mean_fracs,
        config.GAMMA_LOWER_PATH: np.quantile(gammas, 0.025, axis=0),
        config.GAMMA_UPPER_PATH: np.quantile(gammas, 0.975, axis=0),
    }
    notes = [
        f"sigma^2={sigma_2:.4g}, {draws:,} posterior draws, rhs order '{rhs_order}'",
        f"mean globalness G={mean_fracs.mean():.3f} "
        f"[{np.quantile(fracs.mean(axis=1), 0.025):.3f}, "
        f"{np.quantile(fracs.mean(axis=1), 0.975):.3f}]",
    ]
    result = FitResult("Bayes", "pooled", {"sigma_2": sigma_2}, float("nan"), notes)
    return outputs_, result


# -------------------------------------------------- rolling globalness (F7)

def _monthly_moments(countries, features=None):
    """Cumulative per-country cross-products by month over the test panels.

    Returns (months, cum_zz, cum_zy) where `cum_zz[c][i]` is the sum of X'X
    over the first i months for country c. A window's moments are then one
    subtraction, which is what makes ~250 rolling windows tractable: the
    alternative is re-reading 34 panels per window.
    """
    panels = {}
    all_months = set()
    for country in countries:
        panel = pd.read_parquet(os.path.join(config.TEST_DIR, f"{country}.parquet"))
        panels[country] = panel
        all_months.update(panel["eom"].unique())
    months = np.array(sorted(all_months), dtype="datetime64[ns]")

    p = len(features) if features else None
    cum_zz, cum_zy = {}, {}
    for country in countries:
        panel = panels.pop(country)
        X_df, y_s = data_io.features_and_target(panel)
        if p is None:
            features, p = list(X_df.columns), X_df.shape[1]
        X = X_df.to_numpy(dtype=np.float64)
        y = y_s.to_numpy(dtype=np.float64)
        eom = panel["eom"].to_numpy()

        zz = np.zeros((len(months) + 1, p, p))
        zy = np.zeros((len(months) + 1, p))
        order = np.argsort(eom, kind="stable")
        X, y, eom = X[order], y[order], eom[order]
        bounds = np.searchsorted(eom, months, side="left")
        bounds = np.append(bounds, len(eom))
        for i in range(len(months)):
            lo, hi = bounds[i], bounds[i + 1]
            if hi > lo:
                Xi = X[lo:hi]
                zz[i + 1] = zz[i] + Xi.T @ Xi
                zy[i + 1] = zy[i] + Xi.T @ y[lo:hi]
            else:
                zz[i + 1], zy[i + 1] = zz[i], zy[i]
        cum_zz[country], cum_zy[country] = zz, zy
    return months, cum_zz, cum_zy, features


def _globalness_from_moments(ZZs, ZYs, tau_0, tau, sigma_2, draws, rng_seed):
    """Mean G_c over posterior draws for one set of design matrices.

    Factorises A once and samples through the factor rather than forming
    inv(A): if A = L L', then L^-T z has covariance A^-1.
    """
    from scipy.linalg import block_diag, cho_factor, cho_solve, solve_triangular

    K, p = len(ZZs), ZZs[0].shape[0]
    A11 = np.sum(ZZs, axis=0, dtype=np.float64) + (1.0 / tau_0) * np.eye(p)
    A21 = np.asarray(np.concatenate(ZZs), dtype=np.float64)
    A22 = np.asarray(block_diag(*ZZs), dtype=np.float64) + block_diag(
        *[(1.0 / tau[c]) * np.eye(p) for c in range(K)])
    A = np.block([[A11, A21.T], [A21, A22]])

    rhs = _posterior_rhs(np.array([z.reshape(p, 1) for z in ZYs], dtype=object),
                         p, K, config.BAYES_RHS_ORDER)
    factor = cho_factor(A, lower=True)
    mean = cho_solve(factor, rhs)

    rng = np.random.default_rng(rng_seed)
    z = rng.standard_normal((len(mean), draws))
    draws_mat = mean[:, None] + np.sqrt(sigma_2) * solve_triangular(
        factor[0], z, lower=True, trans="T")

    global_norm = np.linalg.norm(draws_mat[:p], axis=0)
    local_norm = np.linalg.norm(draws_mat[p:].reshape(K, p, draws), axis=1)
    return float((global_norm / (global_norm + local_norm)).mean())


def fit_rolling_globalness(countries, window=None, draws=None, verbose=False):
    """Figure 7: globalness over a trailing window of the test sample.

    The hyperparameters stay those tuned up to 1999---the same lambda and tau
    the full-sample Bayes step uses---and only the data the posterior is built
    on moves. Each point is plotted at its window's final month.
    """
    window = config.ROLLING_WINDOW_MONTHS if window is None else window
    draws = config.ROLLING_DRAWS if draws is None else draws

    joint = data_io.load_joint_model()
    sigma_2, _ = _joint_residual_variance(joint, countries)
    _, _, n_train = _load_design_matrices("train")
    n_train = float(n_train)
    tau_0 = 1.0 / (joint.lambda_ * n_train)
    tau = 1.0 / (np.asarray(joint.tau, dtype=np.float64) * n_train)

    months, cum_zz, cum_zy, _ = _monthly_moments(countries)
    if verbose:
        print(f"    {len(months)} test months, window {window}, "
              f"{len(months) - window + 1} points, sigma^2={sigma_2:.6g}", flush=True)

    rows = []
    for end in range(window, len(months) + 1):
        start = end - window
        ZZs = [cum_zz[c][end] - cum_zz[c][start] for c in countries]
        ZYs = [cum_zy[c][end] - cum_zy[c][start] for c in countries]
        g = _globalness_from_moments(ZZs, ZYs, tau_0, tau, sigma_2, draws,
                                     config.BAYES_SEED + end)
        rows.append({"eom": months[end - 1], "globalness": g})
        if verbose and len(rows) % 25 == 0:
            print(f"    {rows[-1]['eom']} -> {g:.4f}  ({len(rows)} points)", flush=True)

    series = pd.DataFrame(rows)
    notes = [f"{len(series)} windows of {window} months, {draws:,} draws each",
             f"globalness mean {series['globalness'].mean():.4f}, "
             f"range [{series['globalness'].min():.4f}, {series['globalness'].max():.4f}]"]
    return series, FitResult("RollingGlobalness", "pooled", {"sigma_2": sigma_2},
                             float("nan"), notes)


# ------------------------------------------------- nonlinear: RFF and XGB
#
# Tables 9-10 and Figure 8.
#
def rff_projection(n_features):
    """The random projection `w`, shared by every RFF fit.

    Deterministic in `config.RFF_SEED`, so load-or-create is race-safe: two
    workers reaching this at once write identical bytes through an atomic
    save. Persisted anyway, because a fit is only reproducible alongside the
    projection it used, and each RFFRidge carrying its own copy is no help if
    the family ever has to be extended with a new country.
    """
    path = config.RFF_PROJECTION_PATH
    expected = (n_features, config.RFF_P // 2)

    stored = _load_projection(path)
    if stored is not None:
        if stored.shape != expected:
            raise ValueError(
                f"{path} is {stored.shape}, expected {expected}; "
                "delete it to regenerate"
            )
        return stored

    np.random.seed(config.RFF_SEED)
    w = np.random.normal(loc=0, scale=1, size=n_features * int(config.RFF_P / 2))
    w = w.reshape(n_features, int(config.RFF_P / 2))
    try:
        artifacts.save_npy(w, path)
    except OSError:
        # The one artifact several workers write to the same path: on a cold
        # start every RFF fit finds no projection and saves one. Losing that
        # race is harmless, because the draw is seeded and whoever won wrote
        # these exact bytes.
        pass
    return w


def _load_projection(path, attempts=8, pause=0.1):
    """The stored projection, or None if there is not one yet.

    Retries rather than failing on a transient read error. Several workers
    reach this at once on a cold start, and Windows denies opening a file
    while another process is replacing it---so a bare `np.load` fails
    intermittently, taking an otherwise fine country fit down with it. Only a
    file that stays unreadable is an error, and that is a real one worth
    raising.
    """
    for attempt in range(attempts):
        if not os.path.exists(path):
            return None
        try:
            return np.load(path)
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(pause)
    return None


def _tune_rff(X, y, eom, name, w, countries, trials, verbose):
    """Search over the ridge penalty and the kernel bandwidth.

    alpha is log-uniform over 10^[-5, 10] and eta over exp[-3, 0].

    `X @ w` does not depend on either parameter, so it is computed once and
    only rescaled per trial.
    """
    S = estimators._float_matrix(X) @ w
    y_cv = y.to_numpy(dtype=np.float64)
    time = np.asarray(eom)
    keys = (time,) if countries is None else (time, np.asarray(countries))

    # The expansion is rebuilt every trial (it depends on eta) but never
    # changes shape, so it is allocated once and overwritten. On the pooled fit
    # it is 4.05M x 256 float64 = 8.3 GB; building it as
    # hstack(cos(S*eta), sin(S*eta)) would hold the scaled projection, the two
    # halves and the result at once. Filling it in row chunks keeps only a
    # small temporary beside it.
    n, k = S.shape
    block = np.empty((n, 2 * k), dtype=np.float64)
    chunk = max(1, 4_000_000 // max(k, 1))

    def objective(trial):
        alpha = 10 ** trial.suggest_float("alpha", -5, 10)
        eta = np.exp(trial.suggest_float("log_eta", -3, 0))

        for lo in range(0, n, chunk):
            hi = min(lo + chunk, n)
            scaled = S[lo:hi] * eta
            np.cos(scaled, out=block[lo:hi, :k])
            np.sin(scaled, out=block[lo:hi, k:])
        features = estimators.demean_within(block, *keys, inplace=True)

        model = RidgePanelCV(alpha, K=CV_FOLDS)
        model.fit(features, y_cv, eom)
        return model.score

    study = _study(name, trials, verbose)
    _optimize(study, objective, trials, verbose)

    alpha = 10 ** study.best_params["alpha"]
    eta = np.exp(study.best_params["log_eta"])

    model = estimators.RFFRidge(w=w, alpha=alpha, eta=eta)
    model.fit(X, y, eom, countries)

    notes = _boundary_notes(
        {"alpha": np.log10(alpha), "log_eta": np.log(eta)},
        {"alpha": (-5, 10), "log_eta": (-3, 0)},
    )
    return model, {"alpha": alpha, "eta": eta}, study.best_value, notes


def fit_rff_local(country, trials=None, verbose=False):
    """Per-country RFF ridge, demeaned within each month."""
    trials = config.NONLINEAR_LOCAL_TRIALS if trials is None else trials
    X, y, eom = load_panel(config.TRAIN_DIR, country)
    w = rff_projection(X.shape[1])
    model, params, best, notes = _tune_rff(X, y, eom, country, w, None, trials, verbose)
    return model, FitResult("RFF-Local", country, params, best, notes)


def fit_rff_global(countries, trials=None, verbose=False):
    """One RFF ridge over every country's training panel pooled together.

    Demeaned within each month *and country*. It matters only at fitting time:
    predicting one country at a time, as the exhibits do, makes date-country 
    groups identical to date groups.
    """
    trials = config.NONLINEAR_GLOBAL_TRIALS if trials is None else trials
    frames = [pd.read_parquet(os.path.join(config.TRAIN_DIR, f"{c}.parquet"))
              for c in countries]
    # Sorted-country concatenation order, as _pooled_panel does; it is
    # load-bearing for the fold split.
    country_col = np.repeat(countries, [len(f) for f in frames])
    pooled = pd.concat(frames, ignore_index=True)
    del frames
    X, y = data_io.features_and_target(pooled)
    w = rff_projection(X.shape[1])
    model, params, best, notes = _tune_rff(X, y, pooled["eom"], "rff_global", w,
                                           country_col, trials, verbose)
    notes.append(f"pooled over {len(countries)} countries, {len(y):,} rows")
    return model, FitResult("RFF-Global", "pooled", params, best, notes)


def _tune_xgb(X, y, eom, name, trials, verbose, nthread=None):
    """Search over the five gradient-boosting parameters.

    `nthread` is set explicitly on every fit and defaults to
    `config.XGB_THREADS`. It belongs to the model definition rather than to the
    environment: xgboost accumulates its histograms per thread, so the CV score
    moves with the thread count (five distinct scores across 1-16 threads on
    IRL, 1.6e-3 relative), enough to change which trial wins. Pinning it is
    what makes an XGB fit reproduce on another machine. The ridge searches need
    no such care---their scores were measured identical from 1 to 16 threads.
    """
    n_features = X.shape[1]
    nthread = config.XGB_THREADS if nthread is None else nthread

    def objective(trial):
        params = {
            "colsample_bytree": trial.suggest_int("colsample_bytree", 1, n_features) / n_features,
            "max_depth": trial.suggest_int("max_depth", 1, 7),
            "subsample": trial.suggest_float("subsample", 0.2, 1),
            "lambda": 10 ** trial.suggest_float("lambda", -2, 2),
            "eta": trial.suggest_float("eta", 0.01, 0.15),
            "nthread": nthread,
        }
        model = estimators.XGBPanelCV(params, K=CV_FOLDS)
        model.fit(X, y, eom)
        return model.score

    study = _study(name, trials, verbose)
    _optimize(study, objective, trials, verbose)

    tuned = dict(study.best_params)
    params = dict(tuned)
    params["colsample_bytree"] /= n_features
    params["lambda"] = 10 ** params["lambda"]
    params["nthread"] = nthread

    import xgboost as xgb

    fitted = xgb.XGBRegressor(**params)
    fitted.fit(X, y)
    # Wrapped, never saved bare: an XGBRegressor pickles its booster through a
    # checkpoint format that does not survive a move between platform builds.
    model = estimators.XGBPanelModel(fitted, params=params, tuned_params=tuned)

    notes = _boundary_notes(
        {"max_depth": tuned["max_depth"], "subsample": tuned["subsample"],
         "lambda": tuned["lambda"], "eta": tuned["eta"]},
        {"max_depth": (1, 7), "subsample": (0.2, 1), "lambda": (-2, 2), "eta": (0.01, 0.15)},
    )
    notes.append(f"nthread={nthread} (part of the model definition; xgboost scores "
                 "depend on it)")
    return model, params, study.best_value, notes


def fit_xgb_local(country, trials=None, verbose=False):
    """Per-country gradient-boosted trees on the raw characteristics."""
    if trials is None:
        trials = (config.XGB_USA_LOCAL_TRIALS if country == "USA"
                  else config.NONLINEAR_LOCAL_TRIALS)
    X, y, eom = load_panel(config.TRAIN_DIR, country)
    model, params, best, notes = _tune_xgb(X, y, eom, country, trials, verbose)
    if country == "USA":
        notes.append(f"{trials} trials, cut from {config.NONLINEAR_LOCAL_TRIALS} "
                     "for the largest panel, as in the paper")
    return model, FitResult("XGB-Local", country, params, best, notes)


def fit_xgb_global(countries, trials=None, verbose=False):
    """One gradient-boosted model over the pooled training panels."""
    trials = config.NONLINEAR_GLOBAL_TRIALS if trials is None else trials
    pooled = _pooled_panel(config.TRAIN_DIR, countries)
    X, y = data_io.features_and_target(pooled)
    model, params, best, notes = _tune_xgb(X, y, pooled["eom"], "xgb_global", trials, verbose,
                                           nthread=config.XGB_POOLED_THREADS)
    notes.append(f"pooled over {len(countries)} countries, {len(y):,} rows")
    return model, FitResult("XGB-Global", "pooled", params, best, notes)


# Whether a base model's predict wants the period labels, and the call that
# threads them through only when it does. Both live in `estimators` because the
# prediction step needs the same dispatch and must stay clear of optuna.
_takes_time = estimators.takes_time
_nonlinear_base_predictions = estimators.predict_panel


def fit_nonlinear_transfer(country, base_model, family, kind, trials=None, verbose=False):
    """Elastic net boosted off a nonlinear base model.

    The local component stays linear in the raw characteristics---only the
    base is nonlinear---and the search is the same (alpha, l1_ratio, nu) over
    the same bounds as the linear transfer.

    Unlike `fit_transfer`, the saved artifact is the `ENBoost` itself rather
    than a plain sklearn estimator with `nu * base.coef_` folded in, because a
    kernel ridge or a tree ensemble has no coefficient vector to fold. Two
    consequences: unpickling needs `replication.estimators` importable, and
    each artifact embeds its own copy of the base model. It also means the
    nonlinear fits do NOT carry discrepancies 1 and 2---ENBoost fits its
    final elastic net with the same `random_state`/`max_iter` the CV used, and
    there is no coefficient fold to leave the intercept behind.
    """
    trials = config.NONLINEAR_LOCAL_TRIALS if trials is None else trials
    X, y, eom = load_panel(config.TRAIN_DIR, country)

    base_preds = _nonlinear_base_predictions(base_model, X, eom)
    X_cv = X.to_numpy(dtype=np.float64)
    y_cv = y.to_numpy(dtype=np.float64)

    def objective(trial):
        alpha_log = trial.suggest_float("alpha", -3, 0)
        l1_ratio = trial.suggest_float("l1_ratio", 0, 1)
        nu = trial.suggest_float("nu", 0, 1)
        model = ENBoostPanelCV(10**alpha_log, l1_ratio, nu, EN_TOL, base_preds, K=CV_FOLDS)
        model.fit(X_cv, y_cv, eom)
        return model.score

    name = f"{family}-{kind}"
    study = _study(f"{name} - {country}", trials, verbose)
    _optimize(study, objective, trials, verbose)

    alpha = 10 ** study.best_params["alpha"]
    l1_ratio = study.best_params["l1_ratio"]
    nu = study.best_params["nu"]

    model = estimators.ENBoost(alpha=alpha, l1_ratio=l1_ratio, nu=nu, tol=EN_TOL,
                               base_model=base_model)
    if _takes_time(base_model):
        model.fit(X, y, eom)
    else:
        model.fit(X, y)

    max_coef = np.abs(model.coef_).max()
    notes = _boundary_notes(
        {"alpha": np.log10(alpha), "l1_ratio": l1_ratio, "nu": nu},
        {"alpha": (-3, 0), "l1_ratio": (0, 1), "nu": (0, 1)},
    )
    if max_coef == 0.0:
        notes.append(f"elastic net zeroed every coefficient: {name} == {nu:.4g} x base model")

    params = {"alpha": alpha, "l1_ratio": l1_ratio, "nu": nu}
    return model, FitResult(name, country, params, study.best_value, notes)


# ---------------------------------------------------------------- registry

PER_COUNTRY = "per-country"
POOLED = "pooled"

ALL_COUNTRIES = "*"  # dependency on every country's copy of a model


@dataclass(frozen=True)
class ModelSpec:
    """How the CLI should treat one model.

    `scope` decides whether --countries applies. `deps` are (kind, unit)
    pairs that must exist first, where unit is None for a pooled
    prerequisite, ALL_COUNTRIES for every country's copy, or a fixed country
    code. `excludes` names countries the model is not defined for.
    """

    name: str
    scope: str
    deps: tuple = ()
    excludes: frozenset = frozenset()
    summary: str = ""
    fixed_units: tuple = ()

    def units(self, countries):
        # A pooled model can still produce several artifacts (Backcast fits
        # one model per universe); those units are fixed, not country codes,
        # so --countries still does not apply to them.
        if self.fixed_units:
            return list(self.fixed_units)
        if self.scope == POOLED:
            return [None]
        return [c for c in countries if c not in self.excludes]


def _run_local(unit, ctx):
    model, result = fit_local(unit, ctx.trials, ctx.verbose, ctx.fast_ridge)
    artifacts.save_pickle(model, artifacts.model_path("Local", unit))
    return result


def _run_global(unit, ctx):
    model, result = fit_global(ctx.countries, ctx.trials, ctx.verbose, ctx.fast_ridge)
    artifacts.save_pickle(model, config.GLOBAL_MODEL_PATH)
    return result


def _run_two_stage_late(unit, ctx):
    """2Stage re-estimated on the post-2000 window, for Figure 5.

    The hyperparameters are NOT re-tuned: alpha, l1_ratio and nu are taken
    from the country's train-fitted 2Stage model and held fixed, exactly as
    GlobalSamples reuses the global model's penalty and the joint model reuses
    the penalties tuned up to 1999. Re-tuning on the post-2000 sample would
    make Japan inconsistent with the very series it is plotted against.
    """
    base = data_io.load_global_model()
    tuned = data_io.load_country_model("2Stage", unit)
    panel = pd.read_parquet(os.path.join(config.TEST_DIR, f"{unit}.parquet"))
    X, y = data_io.features_and_target(panel)

    model = refit_transfer(X, y, base, tuned.alpha, tuned.l1_ratio, tuned.nu_)
    artifacts.save_pickle(model, artifacts.model_path("2StageLate", unit))

    params = {"alpha": tuned.alpha, "l1_ratio": tuned.l1_ratio, "nu": tuned.nu_}
    notes = [f"hyperparameters reused from 2Stage/{unit} (tuned on Data/Train); "
             f"re-estimated on {len(y):,} rows "
             f"{panel['eom'].min().date()} to {panel['eom'].max().date()}"]
    return FitResult("2StageLate", unit, params, float("nan"), notes)


def refit_transfer(X, y, base_model, alpha, l1_ratio, nu):
    """Transfer fit at fixed hyperparameters, no search.

    Same construction as the final step of `_fit_transfer_on`, including the
    coefficient fold that keeps the artifact a plain sklearn estimator.
    """
    base_preds = base_model.predict(X)
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, tol=EN_TOL)
    model.fit(X, y - nu * base_preds)
    model.lambda_ = alpha
    model.nu_ = nu
    model.coef_ += nu * base_model.coef_
    return model


def _soft_is_local(kind, unit, base, path):
    """Soft transfer for the US itself is the US local model, copied not fitted.

    There is nothing to transfer from: the soft model shrinks a country toward
    the US local model, so for the US it *is* that model.
    """
    artifacts.save_pickle(base, path)
    return FitResult(kind, unit, {}, float("nan"),
                     ["soft transfer from the US model is the US local model itself; "
                      "copied, not fitted"])


def _run_soft(unit, ctx):
    base = data_io.load_us_model()
    path = artifacts.model_path("Soft", unit)
    if unit == "USA":
        return _soft_is_local("Soft", unit, base, path)
    model, result = fit_transfer(unit, base, "Soft", ctx.trials, ctx.verbose)
    artifacts.save_pickle(model, path)
    return result


def _run_two_stage(unit, ctx):
    base = data_io.load_global_model()
    model, result = fit_transfer(unit, base, "2Stage", ctx.trials, ctx.verbose)
    artifacts.save_pickle(model, artifacts.model_path("2Stage", unit))
    return result


def _run_joint_tune(unit, ctx):
    base = data_io.load_global_model()
    model, result = fit_joint_tune(unit, base, ctx.trials, ctx.verbose)
    artifacts.save_pickle(model, artifacts.model_path("JointTune", unit))
    return result


def _run_global_samples(unit, ctx):
    base = data_io.load_global_model()
    models, manifest = fit_global_samples(ctx.countries, base.lambda_, ctx.verbose)
    for key, model in models.items():
        artifacts.save_pickle(model, artifacts.model_path(key))
    artifacts.save_text(json.dumps(manifest, indent=2, sort_keys=True),
                        config.GLOBAL_SAMPLES_MANIFEST)
    notes = [f"{key}: {entry['label']}, n={entry['n']:,}" for key, entry in manifest.items()]
    return FitResult("GlobalSamples", "pooled", {"alpha": base.lambda_}, float("nan"), notes)


def _run_joint(unit, ctx):
    model, result = fit_joint(ctx.countries)
    artifacts.save_pickle(model, config.JOINT_MODEL_PATH)
    return result


def fit_backcast(which, countries, trials=DEFAULT_TRIALS, verbose=False, fast_ridge=True):
    """Ridge for Table 3, estimated on the modern sample.

    One model on US data (the "local" column), one on everything outside the
    US (the "hard transfer" column). Both are then evaluated on US stocks
    1926-1999, so the transfer runs backwards in time.
    """
    pooled = data_io.backcast_panel(which, countries, "estimate")
    X, y = data_io.features_and_target(pooled)
    model, alpha, best = _tune_ridge(X, y, pooled["eom"], f"backcast_{which}",
                                     trials, verbose, fast_ridge)
    notes = _boundary_notes({"alpha": np.log10(alpha)}, {"alpha": (-3, 5)})
    notes.append(f"trained on {len(y):,} rows from "
                 f"{pooled['eom'].min().date()} to {pooled['eom'].max().date()}")
    return model, FitResult("Backcast", which, {"alpha": alpha}, best, notes)


def _run_backcast(unit, ctx):
    model, result = fit_backcast(unit, ctx.countries, ctx.trials, ctx.verbose, ctx.fast_ridge)
    artifacts.save_pickle(model, artifacts.model_path("Backcast", unit))
    return result


def _run_rolling_globalness(unit, ctx):
    series, result = fit_rolling_globalness(ctx.countries, verbose=ctx.verbose)
    artifacts.save_text(series.to_csv(index=False), config.ROLLING_GLOBALNESS_PATH)
    return result


def _run_bayes(unit, ctx):
    files, result = fit_bayes(ctx.countries, verbose=ctx.verbose)
    for path, array in files.items():
        artifacts.save_npy(array, path)
    return result


def _run_rff_local(unit, ctx):
    model, result = fit_rff_local(unit, ctx.trials_override, ctx.verbose)
    artifacts.save_pickle(model, artifacts.model_path("Local", unit, family="RFF"))
    return result


def _run_rff_global(unit, ctx):
    model, result = fit_rff_global(ctx.countries, ctx.trials_override, ctx.verbose)
    artifacts.save_pickle(model, artifacts.model_path("Global", family="RFF"))
    return result


def _run_xgb_local(unit, ctx):
    model, result = fit_xgb_local(unit, ctx.trials_override, ctx.verbose)
    artifacts.save_pickle(model, artifacts.model_path("Local", unit, family="XGB"))
    return result


def _run_xgb_global(unit, ctx):
    model, result = fit_xgb_global(ctx.countries, ctx.trials_override, ctx.verbose)
    artifacts.save_pickle(model, artifacts.model_path("Global", family="XGB"))
    return result


def _nonlinear_transfer_runner(family, kind):
    """Runner for one (family, kind) transfer fit.

    Each family transfers off its **own** base---Soft from that family's US
    local model, 2Stage from its pooled global one.
    """
    def run(unit, ctx):
        if kind == "Soft":
            base = data_io.load_country_model("Local", "USA", family=family)
        else:
            base = data_io.load_global_model(family=family)
        path = artifacts.model_path(kind, unit, family=family)
        if kind == "Soft" and unit == "USA":
            return _soft_is_local(f"{family}-Soft", unit, base, path)
        model, result = fit_nonlinear_transfer(unit, base, family, kind,
                                               ctx.trials_override, ctx.verbose)
        artifacts.save_pickle(model, path)
        return result

    return run


REGISTRY = {
    "Local": ModelSpec(
        "Local", PER_COUNTRY,
        summary="per-country ridge, tuned on the training panel",
    ),
    "Global": ModelSpec(
        "Global", POOLED,
        summary="one ridge over all countries' training panels pooled",
    ),
    "Soft": ModelSpec(
        "Soft", PER_COUNTRY,
        deps=(("Local", "USA"),),
        summary="elastic net boosted off the US local model (USA: the US model itself)",
    ),
    "2Stage": ModelSpec(
        "2Stage", PER_COUNTRY,
        deps=(("Global", None),),
        summary="elastic net boosted off the global model",
    ),
    "2StageLate": ModelSpec(
        "2StageLate", POOLED,
        deps=(("Global", None),),
        fixed_units=("JPN",),
        summary="2Stage refitted on the post-2000 window (Figure 5's Japan series)",
    ),
    "JointTune": ModelSpec(
        "JointTune", PER_COUNTRY,
        deps=(("Global", None),),
        summary="ridge boosted off the global model; supplies tau for Joint",
    ),
    "GlobalSamples": ModelSpec(
        "GlobalSamples", POOLED,
        deps=(("Global", None),),
        summary="six subsample global ridges at the global penalty, no tuning",
    ),
    "Joint": ModelSpec(
        "Joint", POOLED,
        deps=(("Global", None), ("JointTune", ALL_COUNTRIES)),
        summary="joint local-and-global ridge, untuned",
    ),
    "Bayes": ModelSpec(
        "Bayes", POOLED,
        deps=(("Joint", None),),
        summary="posterior mean, credible band and globalness of the joint model",
    ),
    "Backcast": ModelSpec(
        "Backcast", POOLED,
        fixed_units=("us", "world_ex_us"),
        summary="US and World-Ex-US ridges fitted on the test window",
    ),
    "RollingGlobalness": ModelSpec(
        "RollingGlobalness", POOLED,
        deps=(("Joint", None),),
        summary="globalness on a trailing 5-year window of the test sample",
    ),
}


def _restricted_runner(model):
    """Runner for one restricted-characteristic 2stage fit (Tables 7 and 8).

    The subset is looked up from the global model's own feature names, so the
    columns the boost may use are in the same order the panels store them and
    no panel has to be read to find out what they are.
    """
    def run(unit, ctx):
        base = data_io.load_global_model()
        subset = data_io.restricted_feature_subsets(list(base.feature_names_in_))[model]
        fitted, result = fit_restricted_transfer(unit, base, model, subset,
                                                 ctx.trials, ctx.verbose)
        artifacts.save_pickle(fitted, artifacts.model_path(model, unit))
        return result

    return run


def _register_restricted():
    """Add Tables 7 and 8's six model families to REGISTRY and RUNNERS.

    All six are the same fit with a different column subset, so they are
    described once. They come after `Global` in the registry because they boost
    off it.
    """
    what = {
        "Mispricing": "the 56 mispricing characteristics",
        "Risk": "the 22 risk characteristics",
        "Agnostic": "the 33 agnostic characteristics",
        "Mispricing-Inv": "the 18 investment mispricing characteristics",
        "Mispricing-Fund": "the 19 fundamental mispricing characteristics",
        "Mispricing-Misc": "the 19 miscellaneous mispricing characteristics",
    }
    for model in config.RESTRICTED_MODELS:
        REGISTRY[model] = ModelSpec(
            model, PER_COUNTRY,
            deps=(("Global", None),),
            summary=f"2Stage with the local component restricted to {what[model]}",
        )
        RUNNERS[model] = _restricted_runner(model)


def _register_nonlinear():
    """Add the RFF and XGB families to REGISTRY and RUNNERS.

    Built in a loop rather than written out eight times: the two families have
    the same shape, and the paths they differ in are already expressed once, in
    `artifacts.model_path`.
    """
    kernel = {"RFF": "random Fourier features", "XGB": "gradient-boosted trees"}
    for family in config.NONLINEAR_FAMILIES:
        what = kernel[family]
        REGISTRY[f"{family}-Local"] = ModelSpec(
            f"{family}-Local", PER_COUNTRY,
            summary=f"per-country {what}, tuned on the training panel",
        )
        REGISTRY[f"{family}-Global"] = ModelSpec(
            f"{family}-Global", POOLED,
            summary=f"one {what} model over all countries' training panels pooled",
        )
        REGISTRY[f"{family}-Soft"] = ModelSpec(
            f"{family}-Soft", PER_COUNTRY,
            deps=((f"{family}-Local", "USA"),),
            summary=f"elastic net boosted off the {family} US local model "
                    "(USA: the US model itself)",
        )
        REGISTRY[f"{family}-2Stage"] = ModelSpec(
            f"{family}-2Stage", PER_COUNTRY,
            deps=((f"{family}-Global", None),),
            summary=f"elastic net boosted off the {family} global model",
        )

    RUNNERS["RFF-Local"] = _run_rff_local
    RUNNERS["RFF-Global"] = _run_rff_global
    RUNNERS["XGB-Local"] = _run_xgb_local
    RUNNERS["XGB-Global"] = _run_xgb_global
    for family in config.NONLINEAR_FAMILIES:
        for kind in ("Soft", "2Stage"):
            RUNNERS[f"{family}-{kind}"] = _nonlinear_transfer_runner(family, kind)


RUNNERS = {
    "Local": _run_local,
    "Global": _run_global,
    "Soft": _run_soft,
    "2Stage": _run_two_stage,
    "2StageLate": _run_two_stage_late,
    "JointTune": _run_joint_tune,
    "GlobalSamples": _run_global_samples,
    "Joint": _run_joint,
    "Bayes": _run_bayes,
    "Backcast": _run_backcast,
    "RollingGlobalness": _run_rolling_globalness,
}

_register_restricted()
_register_nonlinear()


def _assert_registry_is_topological():
    """REGISTRY order must list a model after everything it depends on.

    `fit_models.execute` relies on this: it works through the registry in order
    so that a prerequisite is finished before anything consuming it starts.
    Checked at import because the nonlinear families are appended dynamically,
    and because getting it wrong produces a race that only shows up under
    parallel execution, as a handful of confusing "missing input" failures
    partway through a long run.
    """
    seen = set()
    for name, spec in REGISTRY.items():
        for dep_kind, _ in spec.deps:
            if dep_kind not in seen:
                raise RuntimeError(
                    f"REGISTRY is not in dependency order: {name} depends on "
                    f"{dep_kind}, which is listed later"
                )
        seen.add(name)


_assert_registry_is_topological()


def split_family(kind):
    """('RFF', 'Local') for 'RFF-Local'; (None, kind) for a linear model."""
    family, _, rest = kind.partition("-")
    if family in config.NONLINEAR_FAMILIES:
        return family, rest
    return None, kind


def outputs(kind, unit):
    """Every file `kind`/`unit` writes. Present == already fitted.

    Multi-file artifacts list every file, so an interrupted group is rebuilt
    whole rather than resumed into a half-written state.
    """
    family, base_kind = split_family(kind)
    if family is not None:
        if base_kind == "Global":
            return [artifacts.model_path("Global", family=family)]
        return [artifacts.model_path(base_kind, unit, family=family)]
    if kind == "Global":
        return [config.GLOBAL_MODEL_PATH]
    if kind == "GlobalSamples":
        return [artifacts.model_path(k) for k in config.GLOBAL_SAMPLE_KEYS] + [
            config.GLOBAL_SAMPLES_MANIFEST]
    if kind == "Joint":
        return [config.JOINT_MODEL_PATH]
    if kind == "Bayes":
        return [config.GAMMA_PATH, config.DELTAS_PATH, config.MEAN_FRACS_PATH,
                config.GAMMA_LOWER_PATH, config.GAMMA_UPPER_PATH]
    if kind == "Backcast":
        return [artifacts.model_path("Backcast", unit)]
    if kind == "RollingGlobalness":
        return [config.ROLLING_GLOBALNESS_PATH]
    if kind in artifacts.COUNTRY_MODEL_DIRS:
        return [artifacts.model_path(kind, unit)]
    raise ValueError(f"unknown model kind: {kind}")


# `Hard` is not a fit; it is Local/USA reused. Named here so the CLI can say
# so instead of reporting an unknown model.
ALIASES = {
    "Hard": "Hard is not a fit; it is Data/Models/Local/USA.pickle reused. "
            "Run: --models Local --countries USA",
}
