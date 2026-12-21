"""Cross-validation estimators used by the hyperparameter searches.

Imports depend on numpy, pandas and scikit-learn only — no optuna, and xgboost
only inside the functions that use it — so that data_io and the exhibits can
import the package without pulling in the fitting stack. That matters because
data_io unpickles `RFFRidge` and `ENBoost` artifacts from this module.
"""
import inspect
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge


def takes_time(model):
    """Whether `model.predict` wants the period labels.

    Decided from the signature of `predict` rather than from the model's
    class, so it holds for any model that takes the labels.

    `ENBoost` is the case the signature alone gets wrong. Its `predict` always
    accepts `time`, but it only forwards it to the base model, so whether the
    argument is wanted is the base model's answer, not its own: an `ENBoost`
    over `RFFRidge` needs it and one over boosted trees breaks on it.
    Hence the recursion through `base_model`.
    """
    base = getattr(model, "base_model", None)
    if base is not None:
        return takes_time(base)
    try:
        return "time" in inspect.signature(model.predict).parameters
    except (TypeError, ValueError):
        return False


def predict_panel(model, X, time):
    """`model.predict(...)`, threading `time` through only when it is wanted.

    RFFRidge demeans within each period, so its predict takes the period
    labels; ridges, elastic nets and boosted trees take features alone. Every
    generic caller -- the transfer fits and the prediction step -- goes
    through here rather than branching on the model class.
    """
    if takes_time(model):
        return model.predict(X, time)
    return model.predict(X)


def _float_matrix(X):
    """`X` as a plain float64 array, whatever it arrives as.

    The panels are pandas nullable `Float64`. Converted without an explicit
    dtype, such a frame becomes an **object** array, on which every operation
    runs in Python object arithmetic and `np.cos` raises a `TypeError`.
    """
    if hasattr(X, "to_numpy"):
        return X.to_numpy(dtype=np.float64)
    return np.asarray(X, dtype=np.float64)


def _fold_dates(dates, i, K, idx):
    """Validation dates of fold `i`.
    """
    if i == 0:
        return dates[: idx * (i + 1)]
    if i < K - 1:
        return dates[idx * i : idx * (i + 1)]
    return dates[idx * i : -1]


class RidgePanelCV:
    """Blocked-by-date panel CV score for one ridge penalty.

    `alpha` is per-observation: the sklearn penalty is `alpha * len(y)`, so
    the tuned value does not depend on sample size.
    """

    def __init__(self, alpha, K=5):
        self.alpha = alpha
        self.K = K

        self.score = None

    def fit(self, X, y, time):
        dates = pd.unique(time)
        K = self.K

        idx = int(np.ceil(len(dates) / K))
        scores = np.zeros(K)
        for i in range(K):
            sdf_dates = _fold_dates(dates, i, K, idx)

            # As a numpy mask, so X may be either a DataFrame or a plain
            # array. The panels are always positionally indexed 0..n-1, so
            # this selects the same rows either way.
            in_val = np.asarray(time.isin(sdf_dates))
            X_t, X_val = X[~in_val], X[in_val]
            y_t, y_val = y[~in_val], y[in_val]

            model = Ridge(alpha=self.alpha * len(y_t))
            model.fit(X_t, y_t)

            scores[i] = np.mean((y_val - model.predict(X_val)) ** 2)

        self.score = np.mean(scores)


class _RidgeFold:
    """One fold's penalty-independent quantities. See ridge_fold_moments."""

    __slots__ = ("A", "Xy", "X_offset", "y_offset", "n_train", "X_val", "y_val")

    def __init__(self, A, Xy, X_offset, y_offset, n_train, X_val, y_val):
        self.A = A
        self.Xy = Xy
        self.X_offset = X_offset
        self.y_offset = y_offset
        self.n_train = n_train
        self.X_val = X_val
        self.y_val = y_val


def ridge_fold_moments(X, y, time, K=5):
    """Everything RidgePanelCV recomputes per penalty that does not depend on it.

    `RidgePanelCV.fit` refits a fresh sklearn `Ridge` for every (alpha, fold),
    which is 1000 fits per country over a search, even though the fold split
    and the Gram matrix are fixed and only the penalty moves. This hoists the
    invariant part out; `ridge_cv_score` then scores one alpha against it.

    The arithmetic is the same one sklearn performs. For dense X with
    n_samples > n_features and fit_intercept=True, `Ridge` centres X and y,
    dispatches its 'auto' solver to 'cholesky', and that path forms `X'X` and
    `X'y` on the centred data, adds the penalty to the diagonal and calls
    `scipy.linalg.solve(..., assume_a='pos')`. All of that is reproduced in
    `ridge_cv_score`; only the two cross-products move out of the loop.

    MEMORY: this holds every fold's validation slice at once, and those
    partition the panel, so it keeps roughly **2x the panel** resident where
    the slow path keeps one copy plus one fold at a time. The per-fold Grams
    are p x p and negligible beside that. On the largest samples this is the
    binding constraint rather than the speed: Global (4.05M x 111) peaks near
    7 GB and Backcast/world_ex_us (7.87M x 111) near 14 GB. Holding the slices
    is what keeps the scoring bit-identical -- scoring from precomputed
    validation moments instead would drop the memory back to the Grams alone
    but reorders the arithmetic, so it is deliberately not done.
    """
    dates = pd.unique(time)
    idx = int(np.ceil(len(dates) / K))

    folds = []
    for i in range(K):
        sdf_dates = _fold_dates(dates, i, K, idx)
        in_val = np.asarray(time.isin(sdf_dates))
        X_t, X_val = X[~in_val], X[in_val]
        y_t, y_val = y[~in_val], y[in_val]

        X_offset = X_t.mean(axis=0)
        y_offset = y_t.mean()
        X_centered = X_t - X_offset
        y_centered = y_t - y_offset

        folds.append(_RidgeFold(
            A=X_centered.T @ X_centered,
            Xy=X_centered.T @ y_centered,
            X_offset=X_offset,
            y_offset=y_offset,
            n_train=len(y_t),
            X_val=X_val,
            y_val=y_val,
        ))
    return folds


def ridge_cv_score(folds, alpha):
    """Mean validation MSE at one per-observation penalty `alpha`.

    Equivalent to `RidgePanelCV(alpha, K).fit(...).score` on the panel the
    folds were built from, at a fraction of the cost.
    """
    from scipy.linalg import solve

    scores = np.zeros(len(folds))
    for i, fold in enumerate(folds):
        # A is reused across penalties, so add the diagonal to a copy --
        # solve(overwrite_a=True) would destroy it. sklearn's _solve_cholesky
        # does the same in-place diagonal add on its own freshly built A.
        A = fold.A.copy()
        A.flat[:: A.shape[0] + 1] += alpha * fold.n_train
        coef = solve(A, fold.Xy, assume_a="pos", overwrite_a=True)
        intercept = fold.y_offset - fold.X_offset @ coef

        scores[i] = np.mean((fold.y_val - (fold.X_val @ coef + intercept)) ** 2)

    return np.mean(scores)


class ENBoost:
    """Elastic net fitted to the residual of a shrunken base model.

    Prediction is `nu * base.predict(X) + model.predict(X)`. The nonlinear and
    restricted-characteristic transfers are saved as this class; the linear
    ones fold the two coefficient vectors together and save a plain estimator.
    """

    def __init__(self, alpha, l1_ratio, nu, tol, base_model, feature_subset=None):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.nu = nu
        self.tol = tol
        self.base_model = base_model
        self.feature_subset = feature_subset

        self.model = None
        self.coef_ = None

    def fit(self, X, y, time=None):
        if self.l1_ratio > 0.0:
            self.model = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, tol=self.tol,
                                    random_state=0, max_iter=100000)
        else:
            self.model = Ridge(alpha=self.alpha * len(y))

        if time is None:
            res = y - self.nu * self.base_model.predict(X)
        else:
            res = y - self.nu * self.base_model.predict(X, time)

        if self.feature_subset is not None:
            X = X[self.feature_subset]

        self.model.fit(X, res)
        self.coef_ = self.model.coef_

    def predict(self, X, time=None):
        if time is None:
            preds = self.nu * self.base_model.predict(X)
        else:
            preds = self.nu * self.base_model.predict(X, time)

        if self.feature_subset is not None:
            X = X[self.feature_subset]

        return preds + self.model.predict(X)


class ENBoostPanelCV:
    """Blocked-by-date panel CV score for one (alpha, l1_ratio, nu) triple.

    The base model's predictions are supplied pre-computed, because they do
    not change from one optuna trial to the next.
    """

    def __init__(self, alpha, l1_ratio, nu, tol, base_preds, K=5):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.nu = nu
        self.tol = tol
        self.base_preds = base_preds
        self.K = K

        self.score = None

    def fit(self, X, y, time):
        dates = pd.unique(time)
        K = self.K

        res = y - self.nu * self.base_preds

        idx = int(np.ceil(len(dates) / K))
        scores = np.zeros(K)
        for i in range(K):
            sdf_dates = _fold_dates(dates, i, K, idx)

            # As a numpy mask, so X may be either a DataFrame or a plain
            # array. The panels are always positionally indexed 0..n-1, so
            # this selects the same rows either way.
            in_val = np.asarray(time.isin(sdf_dates))
            X_t, X_val = X[~in_val], X[in_val]
            res_t, res_val = res[~in_val], res[in_val]

            if self.l1_ratio > 0.0:
                model = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, tol=self.tol,
                                   random_state=0, max_iter=100000)
            else:
                model = Ridge(alpha=self.alpha * len(res_t))
            model.fit(X_t, res_t)

            scores[i] = np.mean((res_val - model.predict(X_val)) ** 2)

        self.score = np.mean(scores)


def demean_within(block, *keys, inplace=False):
    """`block` with each column's group mean subtracted, grouped by `keys`.

    With `inplace`, `block` is modified and returned; callers that rebuild it
    every trial use that to avoid a second copy of a multi-gigabyte expansion.
    """
    codes = pd.factorize(pd.MultiIndex.from_arrays(keys) if len(keys) > 1
                         else np.asarray(keys[0]))[0]

    # factorize numbers groups by first appearance, so contiguous groups come
    # out non-decreasing and the segment reduction needs no sort. The panels
    # are sorted by eom, but the pooled one is country-major, so check rather
    # than assume.
    order = None
    if np.any(np.diff(codes) < 0):
        order = np.argsort(codes, kind="stable")
        block = block[order]
        codes = codes[order]

    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    counts = np.diff(np.r_[starts, len(codes)])
    means = np.add.reduceat(block, starts, axis=0) / counts[:, None]

    # Subtract group by group rather than materialising np.repeat(means): on
    # the pooled RFF fit that array is another 8.3 GB, and memory is the
    # binding constraint there, not the loop over ~900 months.
    out = block if inplace else block.copy()
    for start, count, mean in zip(starts, counts, means):
        out[start:start + count] -= mean

    if order is not None:
        restored = np.empty_like(out)
        restored[order] = out
        return restored
    return out


def rff_features(X, w, eta, time, countries=None):
    """The random-Fourier-feature expansion, demeaned within each period.

    `X @ w` projects the p characteristics onto `w.shape[1]` random
    directions; scaling by `eta` and taking `[cos, sin]` gives `2 *
    w.shape[1]` features approximating a Gaussian kernel. The expansion is
    then demeaned within each date (or each date-country pair, for the pooled
    fit), which is what makes the model a cross-sectional one.
    """
    S = _float_matrix(X) @ w * eta
    block = np.hstack((np.cos(S), np.sin(S)))
    keys = (np.asarray(time),) if countries is None else (np.asarray(time),
                                                          np.asarray(countries))
    features = pd.DataFrame(demean_within(block, *keys))
    features.columns = features.columns.astype(str)
    return features


class RFFRidge:
    """Ridge on a random-Fourier-feature expansion of the characteristics.

    `w` is the random projection and **must be the same array for every country**,
    or the fitted models are not comparable;
    the fitters generate it once and pass it in, and it is stored on the
    instance so a saved model carries its own projection.
    """

    def __init__(self, w, alpha, eta, p=None, num_features=None, seed=None):
        self.num_features = num_features
        self.p = p
        self.alpha = alpha
        self.lambda_ = alpha
        self.eta = eta
        self.seed = seed

        if w is not None:
            self.w = w
        else:
            np.random.seed(self.seed)
            self.w = np.random.normal(loc=0, scale=1,
                                      size=len(self.num_features) * int(self.p / 2))

        self.model = None

    def fit(self, X, y, time, countries=None):
        features = rff_features(X, self.w, self.eta, time, countries)

        model = Ridge(alpha=self.alpha * len(y))
        model.fit(features, y)

        self.model = model

    def predict(self, X, time, countries=None):
        return self.model.predict(rff_features(X, self.w, self.eta, time, countries))


XGB_ROUNDS = 100  # xgboost's default; not tuned
XGB_SAMPLING_SEED = 0


def _xgb_matrix(X, label=None):
    import xgboost as xgb

    return xgb.DMatrix(_float_matrix(X), label=label, feature_names=list(X.columns))


def xgb_fit(X, y, params):
    """Gradient-boosted trees, with each tree's rows and columns drawn by numpy.

    xgboost's own sampling depends on the platform and the thread count, so it
    is not used. Rows left out of a tree get a zero gradient and Hessian, which
    is what `subsample` does to them, and columns left out a zero weight.
    """
    import xgboost as xgb

    y = _float_matrix(y)
    n_rows, n_cols = X.shape
    n_drawn = int(round(params["colsample_bytree"] * n_cols))

    dtrain = _xgb_matrix(X, label=y)
    booster = xgb.Booster({
        "tree_method": "hist",
        "objective": "reg:squarederror",
        "max_depth": params["max_depth"],
        "eta": params["eta"],
        "lambda": params["lambda"],
        "nthread": params["nthread"],
        # xgboost keeps exactly the n_drawn columns with positive weight. The
        # 0.5 is there because it rounds this fraction of n_cols down.
        "colsample_bytree": min((n_drawn + 0.5) / n_cols, 1.0),
        "base_score": float(np.float32(math.fsum(y) / n_rows)),
    }, [dtrain])

    rng = np.random.default_rng(XGB_SAMPLING_SEED)
    y = y.astype(np.float32)
    for i in range(XGB_ROUNDS):
        weights = np.zeros(n_cols, dtype=np.float32)
        weights[rng.permutation(n_cols)[:n_drawn]] = 1.0
        dtrain.set_info(feature_weights=weights)

        hess = (rng.random(n_rows) < params["subsample"]).astype(np.float32)
        grad = booster.predict(dtrain, training=True) - y
        grad[hess == 0] = 0.0
        booster.boost(dtrain, i, grad=grad, hess=hess)
    return booster


def xgb_predict(booster, X):
    return booster.predict(_xgb_matrix(X))


class XGBPanelCV:
    """Blocked-by-date panel CV score for one set of xgboost parameters.

    xgboost is imported inside `xgb_fit` rather than at module scope so that
    data_io and the exhibits, which unpickle `RFFRidge` and `ENBoost` from this
    module, do not pay for a heavy native import they never use.
    """

    def __init__(self, params, K=5):
        self.params = params
        self.K = K

        self.score = None

    def fit(self, X, y, time):
        dates = pd.unique(time)
        K = self.K
        y = _float_matrix(y)

        idx = int(np.ceil(len(dates) / K))
        scores = np.zeros(K)
        for i in range(K):
            sdf_dates = _fold_dates(dates, i, K, idx)

            in_val = np.asarray(time.isin(sdf_dates))
            booster = xgb_fit(X[~in_val], y[~in_val], self.params)
            errors = y[in_val] - xgb_predict(booster, X[in_val])

            # fsum rounds once, so the score cannot depend on the platform's
            # summation order.
            scores[i] = math.fsum(errors ** 2) / len(errors)

        self.score = math.fsum(scores) / K


class XGBPanelModel:
    """A fitted booster that pickles as its `save_model` document.

    xgboost's own pickling uses a checkpoint format that cannot be read on
    another platform.
    """

    def __init__(self, model, params=None, tuned_params=None):
        self.model = model
        self.params = params
        self.tuned_params = tuned_params

    def predict(self, X):
        return xgb_predict(self.model, X)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["model"] = {"raw": bytes(self.model.save_raw(raw_format="ubj"))}
        return state

    def __setstate__(self, state):
        import xgboost as xgb

        saved = state.pop("model")
        self.__dict__.update(state)
        self.model = xgb.Booster(model_file=bytearray(saved["raw"]))
