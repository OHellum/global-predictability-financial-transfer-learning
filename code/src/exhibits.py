"""One function per paper exhibit.

Every function writes its output(s) to Results/Figures or Results/Tables and
returns the list of written paths. Functions raise MissingInputError when a
required model artifact has not been produced yet; the runner reports these
as skipped exhibits.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from stargazer.stargazer import Stargazer

from . import config, data_io, portfolios, predictions
from .performance import alpha_regression, alpha_table, sharpe


# ---------------------------------------------------------------- helpers

def _save_figure(fig, name):
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = os.path.join(config.FIGURES_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def _save_table(latex, name):
    os.makedirs(config.TABLES_DIR, exist_ok=True)
    path = os.path.join(config.TABLES_DIR, f"{name}.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(latex)
    return [path]


def _ticks(labels):
    """Country tick labels, lowercase as in the paper's figures."""
    return [str(label).lower() for label in labels]


def _sorted_countries():
    """Countries sorted by training-sample size (the country axis of
    Figures 1, 6 and D.1)."""
    return list(data_io.country_train_lengths().keys())


def _tercile_sharpes(model):
    rets = portfolios.tercile_returns(model)
    return rets.mean() / rets.std() * np.sqrt(12)


def _nus():
    """Tuned transfer parameter per country for Soft and 2Stage.

    The Soft model for the US is the US local model itself (nu = 1)."""
    countries = data_io.list_countries()
    soft, two_stage = {}, {}
    for country in countries:
        two_stage[country] = data_io.load_country_model("2Stage", country).nu_
        if country == "USA":
            soft[country] = 1.0
        else:
            soft[country] = data_io.load_country_model("Soft", country).nu_
    return pd.Series(soft), pd.Series(two_stage)


def _market(universe):
    return data_io.market_returns(universe).set_index("eom")["mkt"]


def _factors(**named_series):
    return pd.DataFrame(named_series)


# ---------------------------------------------------------------- figures

def figure_1():
    """Performance of Local and Hard Transfer Models: R2_OOS per country.

    The "All" bar is the **pooled** aggregate.
    """
    r2 = predictions.r2_summary()
    total = predictions.pooled_r2()
    order = _sorted_countries()
    r2 = r2.reindex(order)

    width = 0.4
    fig = plt.figure(figsize=(14, 8))
    x = np.insert(np.arange(len(order)), 0, -2)
    plt.bar(x, [total["Local"]] + list(r2["Local"]), width, label="Local")
    plt.bar(x + width, [total["Hard"]] + list(r2["Hard"]), width, label="Hard Transfer")
    plt.xticks(x + width / 2, ["All"] + _ticks(order), fontsize=16, rotation=45)
    plt.ylabel(r"$R^2_{OOS}$", fontsize=16)
    plt.legend(fontsize=16)
    return _save_figure(fig, "figure_1")


def figure_2():
    """Sharpe ratio of tercile factors per country, Local vs Hard Transfer,
    sorted by the Sharpe ratio of the local factor."""
    local = _tercile_sharpes("Local")
    hard = _tercile_sharpes("Hard")
    order = local.sort_values().index

    width = 0.4
    fig = plt.figure(figsize=(14, 8))
    x = np.arange(len(order))
    plt.bar(x, local[order], width, label="Local")
    plt.bar(x + width, hard[order], width, label="Hard Transfer")
    plt.xticks(x + width / 2, _ticks(order), fontsize=16, rotation=45)
    plt.ylabel("Sharpe Ratio", fontsize=16)
    plt.legend(fontsize=16)
    return _save_figure(fig, "figure_2")


def figure_3():
    """20 most important global features, coefficients across six samples."""
    models = data_io.load_global_sample_models()
    labels = data_io.global_sample_labels()
    reference = models["global"]
    features = list(reference.feature_names_in_)
    directions = data_io.feature_directions(features).values

    importance = np.abs(reference.coef_)
    top = np.argsort(importance)[::-1][:20]

    fig = plt.figure(figsize=(16, 10))
    for key, model in models.items():
        coef = pd.Series(model.coef_, index=model.feature_names_in_).reindex(features).values
        plt.plot(np.arange(20), (coef * directions)[top], "-o", label=labels[key])
    plt.xticks(np.arange(20), [features[i] for i in top], rotation=90, fontsize=13)
    plt.ylabel(r"$\hat{\theta}_g$", fontsize=13)
    plt.legend(fontsize=12)
    return _save_figure(fig, "figure_3")


def figure_4():
    """The 20 features with the highest cross-country variation of the
    joint model's total coefficients (gamma + delta_c), +/- 2 std bars."""
    gamma, deltas = data_io.load_gamma_deltas()
    features = list(data_io.load_global_model().feature_names_in_)
    directions = data_io.feature_directions(features).values

    total_coefs = gamma[None, :] + np.asarray(list(deltas))  # countries x features
    means = total_coefs.mean(axis=0) * directions
    stds = total_coefs.std(axis=0)
    top = np.argsort(stds)[::-1][:20]

    fig = plt.figure(figsize=(16, 10))
    plt.errorbar(np.arange(20), means[top], yerr=stds[top] * 2, fmt="o", capsize=5, ecolor="red")
    plt.xticks(np.arange(20), [features[i] for i in top], rotation=90, fontsize=12)
    plt.ylabel(r"$\theta_g + \theta_{\ell,c}$", fontsize=12)
    return _save_figure(fig, "figure_4")


def figure_5():
    """20 most important features in Japan (2Stage model), against the
    global, US and World-Ex-US sample estimates."""
    jpn_model = data_io.load_country_model("2StageLate", "JPN")
    features = list(jpn_model.feature_names_in_)
    directions = data_io.feature_directions(features).values
    jpn_coef = jpn_model.coef_
    top = np.argsort(np.abs(jpn_coef))[::-1][:20]

    comparison_samples = ["global", "us_late", "world_ex_us_late"]
    models = data_io.load_global_sample_models()
    labels = data_io.global_sample_labels()

    japan_label = f"Japan ({labels['us_late'].split('(')[1].rstrip(')')})"
    fig = plt.figure(figsize=(16, 10))
    plt.plot(np.arange(20), (jpn_coef * directions)[top], "-o", label=japan_label)
    for key in comparison_samples:
        model = models[key]
        coef = pd.Series(model.coef_, index=model.feature_names_in_).reindex(features).values
        plt.plot(np.arange(20), (coef * directions)[top], "-o", label=labels[key], alpha=0.4)
    plt.xticks(np.arange(20), [features[i] for i in top], rotation=90, fontsize=12)
    plt.ylabel(r"$\hat{\theta}_{c}$", fontsize=12)
    plt.legend(fontsize=12)
    return _save_figure(fig, "figure_5")


def figure_6():
    """Relative global importance G_c per country, plus the overall G."""
    fracs = pd.Series(data_io.load_mean_fracs(), index=data_io.list_countries())
    order = _sorted_countries()
    fracs = fracs.reindex(order)

    fig = plt.figure(figsize=(14, 8))
    x = np.insert(np.arange(len(order)), 0, -2)
    plt.bar(x, [fracs.mean()] + list(fracs))
    plt.xticks(x, ["Total"] + _ticks(order), rotation=45, fontsize=16)
    plt.ylabel(r"$\mathcal{G}_c$", fontsize=16)
    return _save_figure(fig, "figure_6")


def figure_7():
    """Globalness on a trailing 5-year window of the test sample."""
    series = data_io.load_rolling_globalness()
    years = config.ROLLING_WINDOW_MONTHS // 12

    fig = plt.figure(figsize=(10, 6))
    plt.plot(series["eom"], series["globalness"], linewidth=1)
    plt.ylim(0.90, 1.00)
    plt.ylabel(f"{years}-Year Moving Globalness", fontsize=11)
    plt.margins(x=0.01)
    return _save_figure(fig, "figure_7")


def figure_d2():
    """5-year rolling number of observations over the test sample.

    Read alongside Figure 7: the appendix's point is that the globalness
    fluctuations there are not explained by the amount of data, since the
    observation count rises monotonically. The windows are therefore Figure 7's
    ---same month axis, same trailing `config.ROLLING_WINDOW_MONTHS`, each point
    plotted at its window's final month---and this is checked against
    `rolling_globalness.csv` when that artifact is present, so the two figures
    cannot silently drift apart.
    """
    counts = data_io.test_month_counts()
    window = config.ROLLING_WINDOW_MONTHS
    rolling = counts.rolling(window).sum().dropna()

    try:
        expected = data_io.load_rolling_globalness()["eom"]
        if not rolling.index.equals(pd.DatetimeIndex(expected)):
            raise ValueError(
                "Figure D.2's windows do not match Figure 7's: "
                f"{len(rolling)} vs {len(expected)} points. Both must come from "
                "the same test month axis.")
    except data_io.MissingInputError:
        pass  # Figure 7 not fitted yet; the window rule above still stands

    years = window // 12
    fig = plt.figure(figsize=(10, 6))
    plt.plot(rolling.index, rolling.values, linewidth=1)
    plt.ylabel(f"{years}-Year Rolling Number of Observations", fontsize=11)
    plt.gca().yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    plt.margins(x=0.01)
    return _save_figure(fig, "figure_d2")


def figure_d1():
    """Tuned transfer parameter nu per country, Soft vs 2Stage."""
    soft_nu, two_stage_nu = _nus()
    order = _sorted_countries()

    width = 0.45
    fig = plt.figure(figsize=(14, 8))
    x = np.arange(len(order))
    plt.bar(x, soft_nu[order], width, label="Soft Transfer")
    plt.bar(x + width, two_stage_nu[order], width, label="2Stage")
    plt.xticks(x + 0.5 * width, _ticks(order), fontsize=16, rotation=45)
    plt.ylim(top=1.15)
    plt.ylabel(r"$\nu$ (hyper)parameter", fontsize=16)
    plt.legend(loc="upper left")
    return _save_figure(fig, "figure_d1")


# ---------------------------------------------------------------- tables

def table_2():
    """Local and hard transfer factors for world-ex-US stocks: average
    returns and alphas against the market and each other."""
    local = portfolios.aggregate_tercile("Local", ex_us=True)
    hard = portfolios.aggregate_tercile("Hard", ex_us=True)
    mkt = _market("ex_us")

    regressions = [
        alpha_regression(local),
        alpha_regression(local, _factors(Mkt=mkt)),
        alpha_regression(local, _factors(**{"Hard (US)": hard, "Mkt": mkt})),
        alpha_regression(hard),
        alpha_regression(hard, _factors(Mkt=mkt)),
        alpha_regression(hard, _factors(**{"Local (Ex-US)": local, "Mkt": mkt})),
    ]
    latex = alpha_table(
        regressions,
        column_groups=[("Local (Ex-US)", 3), ("Hard (US)", 3)],
        covariate_order=[r"$\alpha$", "Mkt", "Hard (US)", "Local (Ex-US)"],
    )
    return _save_table(latex, "table_2")


def _backcast_factor(which, panel):
    """Long-short tercile factor from a backcast model on a given panel.

    Uses the same portfolio construction as everywhere else in the package
    (`portfolios._weighted_portfolio_returns`): capped-value-weighted terciles
    of predicted return, top minus bottom.
    """
    model = data_io.load_backcast_model(which)
    df_pf = panel[["eom", "ret_exc_lead1m", "weight"]].copy()
    df_pf["preds"] = model.predict(panel.drop(columns=config.NON_FEATURE_COLS))
    terciles = portfolios._weighted_portfolio_returns(df_pf, config.N_TERCILES)
    terciles = terciles.pivot(index="eom", columns="pf", values="pf_ret")
    return (terciles[config.N_TERCILES] - terciles[1]).astype("float64")


def table_3():
    """Local and hard transfer for US stocks, running the transfer backwards.

    Both models are estimated on the modern sample---one on US data, one on
    everything outside the US---and evaluated on the historical US panel,
    1926-1999. The benchmark is the US value-weighted market.
    """
    countries = data_io.list_countries()
    us_panel = data_io.backcast_panel("us", countries, "evaluate")

    local = _backcast_factor("us", us_panel)
    hard = _backcast_factor("world_ex_us", us_panel)
    mkt = _market("us").reindex(local.index).dropna()

    regressions = [
        alpha_regression(local),
        alpha_regression(local, _factors(Mkt=mkt)),
        alpha_regression(local, _factors(**{"Hard (World-Ex-US)": hard, "Mkt": mkt})),
        alpha_regression(hard),
        alpha_regression(hard, _factors(Mkt=mkt)),
        alpha_regression(hard, _factors(**{"Local (US)": local, "Mkt": mkt})),
    ]
    latex = alpha_table(
        regressions,
        column_groups=[("Local (US)", 3), ("Hard (World-Ex-US)", 3)],
        covariate_order=[r"$\alpha$", "Mkt", "Hard (World-Ex-US)", "Local (US)"],
    )
    return _save_table(latex, "table_3")


def _transfer_panel(ex_us, models=("Soft", "2Stage", "Joint"), family=None,
                    controls=("Mkt", "Global", "Local"), labels=None):
    """One panel of Table 4, 7, 8 or 10: transfer-model factor alphas, spanned
    against a cumulative sequence of control factors.

    Each model contributes `len(controls) + 1` columns: the alpha alone, then
    the alpha adding one control at a time in the order given. Tables 4 and 10
    control for the market, the global factor and the local factor; Tables 7
    and 8 stop at the global factor, which is the comparison their argument
    rests on.

    `family` selects the nonlinear variants ('RFF' or 'XGB'), in which case
    every factor in the panel---the transfer models being tested and the
    global and local factors they are spanned against---is that family's, as
    Table 10's caption requires ("constructed using the corresponding ML
    method"). The regression structure is identical either way, which is the
    reason all four tables share this function.

    `labels` renames the column groups where the model name is not what the
    paper prints ('Mispricing-Inv' -> 'Mispricing Inv').
    """
    universe = "ex_us" if ex_us else "world"
    sources = {
        "Mkt": lambda: _market(universe),
        "Global": lambda: portfolios.aggregate_tercile(
            config.model_name("Global", family), ex_us),
        "Local": lambda: portfolios.aggregate_tercile(
            config.model_name("Local", family), ex_us),
    }
    # Only what this panel actually controls for, so a table that never uses
    # the local factor does not require its portfolios to exist.
    factors = {name: sources[name]() for name in controls}

    regressions = []
    for model in models:
        rets = portfolios.aggregate_tercile(config.model_name(model, family), ex_us)
        regressions.append(alpha_regression(rets))
        for i in range(1, len(controls) + 1):
            regressions.append(alpha_regression(
                rets, _factors(**{name: factors[name] for name in controls[:i]})))
    return alpha_table(
        regressions,
        column_groups=[(label, len(controls) + 1) for label in (labels or models)],
        covariate_order=[r"$\alpha$"] + list(controls),
    )


def table_4():
    """Performance of transfer learning models (Soft, 2Stage, Joint):
    Panel A for world-ex-US stocks, Panel B for all stocks."""
    latex = (
        "% Panel A: World-Ex-US stocks\n"
        + _transfer_panel(ex_us=True)
        + "\n% Panel B: All stocks\n"
        + _transfer_panel(ex_us=False)
    )
    return _save_table(latex, "table_4")


def table_5():
    """Performance of decile portfolios (ex-US): average returns, CAPM
    alphas and Sharpe ratios per decile, 10-1 and tercile long-short."""
    mkt = _market("ex_us")
    decile_cols = [str(i) for i in range(1, config.N_DECILES + 1)]

    means, alphas, sharpes = [], [], []
    for model in config.MODELS:
        deciles = portfolios.aggregate_deciles(model, ex_us=True)
        long_short = deciles[config.N_DECILES] - deciles[1]
        tercile = portfolios.aggregate_tercile(model, ex_us=True)

        row = {str(pf): deciles[pf].mean() * 12 * 100 for pf in deciles.columns}
        row["10-1"] = long_short.mean() * 12 * 100
        row["10-1 t-stat"] = long_short.mean() / long_short.std() * np.sqrt(len(long_short))
        row["Tercile"] = tercile.mean() * 12 * 100
        row["Tercile t-stat"] = tercile.mean() / tercile.std() * np.sqrt(len(tercile))
        means.append(row)

        row = {}
        for pf in deciles.columns:
            row[str(pf)] = alpha_regression(deciles[pf], _factors(Mkt=mkt)).params[r"$\alpha$"]
        ls_regression = alpha_regression(long_short, _factors(Mkt=mkt))
        row["10-1"] = ls_regression.params[r"$\alpha$"]
        row["10-1 t-stat"] = ls_regression.tvalues[r"$\alpha$"]
        tercile_regression = alpha_regression(tercile, _factors(Mkt=mkt))
        row["Tercile"] = tercile_regression.params[r"$\alpha$"]
        row["Tercile t-stat"] = tercile_regression.tvalues[r"$\alpha$"]
        alphas.append(row)

        row = {str(pf): sharpe(deciles[pf]) for pf in deciles.columns}
        row["10-1"] = sharpe(long_short)
        row["Tercile"] = sharpe(tercile)
        sharpes.append(row)

    full_cols = decile_cols + ["10-1", "10-1 t-stat", "Tercile", "Tercile t-stat"]
    sharpe_cols = decile_cols + ["10-1", "Tercile"]
    panels = [
        ("Panel A: Average Return of Decile Portfolios", pd.DataFrame(means, index=config.MODELS)[full_cols]),
        ("Panel B: CAPM Alpha of Decile Portfolios", pd.DataFrame(alphas, index=config.MODELS)[full_cols]),
        ("Panel C: Sharpe Ratio of Decile Portfolios", pd.DataFrame(sharpes, index=config.MODELS)[sharpe_cols]),
    ]
    latex = "\n".join(f"% {title}\n" + df.to_latex(float_format="%.2f") for title, df in panels)
    return _save_table(latex, "table_5")


def _lower_triangle_latex(matrix, labels):
    """Lower-triangular similarity matrix formatted as in Table 6."""
    df = pd.DataFrame(np.tril(matrix), index=labels, columns=labels)
    mask = np.triu(np.ones_like(matrix, dtype=bool), 1)
    return df.map("{0:.2f}".format).mask(mask, "").to_latex()


def _prediction_correlations(models):
    """Panel C of Table 6: pairwise correlation between the predictions of
    each sample model over all stocks (Train + Test panels of every
    country), computed from accumulated cross-products."""
    features = list(next(iter(models.values())).feature_names_in_)
    coef_matrix = np.column_stack(
        [pd.Series(m.coef_, index=m.feature_names_in_).reindex(features).values for m in models.values()]
    )

    gram = np.zeros((len(features), len(features)))
    col_sums = np.zeros(len(features))
    n_rows = 0
    for country in data_io.list_countries():
        for directory in (config.TRAIN_DIR, config.TEST_DIR):
            panel = pd.read_parquet(os.path.join(directory, f"{country}.parquet"), columns=features)
            X = panel.to_numpy(dtype=np.float64)
            gram += X.T @ X
            col_sums += X.sum(axis=0)
            n_rows += len(X)

    second_moment = coef_matrix.T @ gram @ coef_matrix / n_rows
    mean = coef_matrix.T @ col_sums / n_rows
    cov = second_moment - np.outer(mean, mean)
    std = np.sqrt(np.diag(cov))
    return cov / np.outer(std, std)


def table_6():
    """Similarity of predictive coefficients across non-overlapping samples:
    correlations (Panel A), cosine similarity (Panel B) and correlation of
    predictions (Panel C)."""
    models = data_io.load_global_sample_models()
    labels = list(data_io.global_sample_labels().values())
    features = list(next(iter(models.values())).feature_names_in_)
    directions = data_io.feature_directions(features).values

    coefs = [
        pd.Series(m.coef_, index=m.feature_names_in_).reindex(features).values for m in models.values()
    ]
    corr = np.corrcoef([c * directions for c in coefs])
    norms = [np.linalg.norm(c) for c in coefs]
    cosine = np.array([[np.dot(a, b) for b in coefs] for a in coefs]) / np.outer(norms, norms)
    pred_corr = _prediction_correlations(models)

    latex = (
        "% Panel A: Correlation of Predictive Coefficients\n"
        + _lower_triangle_latex(corr, labels)
        + "\n% Panel B: Cosine Similarity of Predictive Coefficients\n"
        + _lower_triangle_latex(cosine, labels)
        + "\n% Panel C: Correlation of Predictions\n"
        + _lower_triangle_latex(pred_corr, labels)
    )
    return _save_table(latex, "table_6")


def table_d1():
    """Effect of the number of training observations on performance,
    globalness and transfer parameters (with a bottom-7 dummy)."""
    lengths = data_io.country_train_lengths()
    order = list(lengths.keys())
    ex_us_order = [c for c in order if c != "USA"]

    obs = np.array([lengths[c] for c in order], dtype=float)
    obs_std = pd.Series((obs - obs.mean()) / obs.std(), index=order, name=r"\# Obs (Std.)")
    bottom_7 = pd.Series(0.0, index=order, name="Bottom 7")
    bottom_7.iloc[-7:] = 1.0

    r2 = predictions.r2_summary()
    local_sharpes = _tercile_sharpes("Local")
    hard_sharpes = _tercile_sharpes("Hard")
    soft_nu, two_stage_nu = _nus()
    g_c = pd.Series(data_io.load_mean_fracs(), index=data_io.list_countries())

    outcomes = [
        (r"Local $R^2_{OOS}$", r2["Local"], order),
        (r"Hard - Local $R^2_{OOS}$", r2["Hard"] - r2["Local"], ex_us_order),
        ("Local Sharpe", local_sharpes, order),
        ("Hard - Local Sharpe", hard_sharpes - local_sharpes, ex_us_order),
        (r"$\mathcal{G}_c$", g_c, order),
        (r"$\nu$ Soft", soft_nu, ex_us_order),
        (r"$\nu$ 2Stage", two_stage_nu, ex_us_order),
    ]

    regressions = []
    for _, outcome, countries in outcomes:
        y = outcome.reindex(countries).astype(float)
        for covariates in ([obs_std], [obs_std, bottom_7]):
            X = pd.concat(
                [pd.Series(1.0, index=countries, name="const")]
                + [c.reindex(countries) for c in covariates],
                axis=1,
            )
            result = sm.OLS(y.values, X.reset_index(drop=True)).fit()
            result.bse = result.tvalues
            regressions.append(result)

    table = Stargazer(regressions)
    table.custom_columns([label for label, _, _ in outcomes], [2] * len(outcomes))
    table.covariate_order(["const", r"\# Obs (Std.)", "Bottom 7"])
    table.rename_covariates({"const": "Intercept"})
    table.significance_levels([0.1, 0.05, 0.01])
    table.significant_digits(2)
    table.show_model_numbers(False)
    table.dep_var_name = None
    table.show_adj_r2 = False
    table.show_residual_std_err = False
    table.show_f_statistic = False
    table.show_notes = False
    return _save_table(table.render_latex(), "table_d1")


# ------------------------------- mispricing vs risk characteristics (7 and 8)

# Both tables span each restricted model against the market and the global
# factor only. The fourth column Tables 4 and 10 carry -- adding the local
# factor -- would be circular here: every model in the panel *is* a local
# correction, differing only in which characteristics it may use.
_RESTRICTED_CONTROLS = ("Mkt", "Global")


def _restricted_panels(models, labels, name):
    """Both panels of Table 7 or Table 8, written to one file.

    Panel A is all stocks and Panel B world-ex-US.
    """
    latex = (
        "% Panel A: All stocks\n"
        + _transfer_panel(ex_us=False, models=models, controls=_RESTRICTED_CONTROLS,
                          labels=labels)
        + "\n% Panel B: World-Ex-US stocks\n"
        + _transfer_panel(ex_us=True, models=models, controls=_RESTRICTED_CONTROLS,
                          labels=labels)
    )
    return _save_table(latex, name)


def table_7():
    """Transferring with mispricing or risk characteristics.

    Three 2stage models, each with the local component restricted to one group
    of the Chen et al. (2022) classification---56 mispricing, 22 risk, 33
    agnostic---spanned against the market and the unrestricted global factor.
    """
    return _restricted_panels(config.THEORY_GROUPS, list(config.THEORY_GROUPS), "table_7")


def table_8():
    """Transferring with different mispricing characteristics.

    Table 7's construction with the mispricing subset split three ways along
    the Jensen et al. (2023) clusters: investment (18), fundamental (19) and
    miscellaneous (19).
    """
    labels = [model.replace("-", " ") for model in config.MISPRICING_SUBGROUP_MODELS]
    return _restricted_panels(config.MISPRICING_SUBGROUP_MODELS, labels, "table_8")


# ------------------------------------------------- nonlinear transfer models

def table_9():
    """Performance of nonlinear transfer learning: R2 and Sharpe ratio of the
    five transfer settings, estimated with random Fourier features and with
    gradient-boosted trees.

    - Panel A pools every stock-month in the world into one R2, so a country
      counts for as many observations as it has.
    - Panel B forms a long-short factor per country, aggregates them by market
      value, and reports that factor's Sharpe ratio **excluding the US** --
      the universe of every portfolio exhibit in the paper (Tables 2, 4, 5).
    """
    pooled = predictions.pooled_r2()
    panels = []
    for title, statistic in (
        (r"Panel A: $R^2_{OOS}$", lambda model: pooled[model]),
        ("Panel B: Sharpe Ratio",
         lambda model: sharpe(portfolios.aggregate_tercile(model, ex_us=True))),
    ):
        panels.append((title, pd.DataFrame(
            [[statistic(config.model_name(kind, family)) for kind in config.NONLINEAR_SETTINGS]
             for family in config.NONLINEAR_FAMILIES],
            index=list(config.NONLINEAR_FAMILIES),
            columns=config.NONLINEAR_SETTINGS,
        )))

    # Fixed three decimals. This was "%#.3g", three *significant* digits, which
    # makes the decimal count depend on each cell's magnitude rather than on a
    # shared scale: RFF Local printed 0.0332 (four decimals) beside Global's 0.219
    # (three), and Panel B put 0.795 beside 2.05. A fixed decimal count is what
    # keeps a column readable down its length -- the precision is the same in
    # every cell, so the digits line up and the eye can compare them.
    latex = "\n".join(f"% {title}\n" + df.to_latex(float_format="%.3f")
                      for title, df in panels)
    return _save_table(latex, "table_9")


def table_10():
    """Long-short portfolios of the nonlinear soft and 2stage models, spanned
    against the market and the same family's global and local factors.

    Same construction as Table 4's panels, restricted to the two transfer
    models---there is no nonlinear joint model---and run once per family on
    world-ex-US stocks.
    """
    latex = (
        "% Panel A: RFF\n"
        + _transfer_panel(ex_us=True, models=("Soft", "2Stage"), family="RFF")
        + "\n% Panel B: XGBoost\n"
        + _transfer_panel(ex_us=True, models=("Soft", "2Stage"), family="XGB")
    )
    return _save_table(latex, "table_10")


# Figure 8's three bars: the purely global model and the 2stage model built on
# it, for each estimation method.
GLOBALNESS_FAMILIES = {"Linear": None, "RFF": "RFF", "XGB": "XGB"}


def globalness_correlations():
    """Per-country correlation between the global model's predictions and the
    2stage model's, one column per estimation method.

    This is Figure 8's statistic. In the 2stage setup the local and global
    components are not separately identified anyway, since the boost is fitted
    to the residual of a *shrunken* global model, so this is a descriptive
    comparison across model families rather than a decomposition.
    """
    countries = data_io.list_countries()
    return pd.DataFrame({
        label: {
            country: np.corrcoef(
                predictions.load(config.model_name("Global", family), country),
                predictions.load(config.model_name("2Stage", family), country),
            )[0, 1]
            for country in countries
        }
        for label, family in GLOBALNESS_FAMILIES.items()
    })


def figure_8():
    """Global importance for the linear and nonlinear models: the
    cross-country average of `globalness_correlations`."""
    means = globalness_correlations().mean()

    fig = plt.figure(figsize=(14, 8))
    plt.bar(list(means.index), means.values)
    plt.ylabel("Correlation between Global and Total", fontsize=16)
    plt.xticks(fontsize=16)
    return _save_figure(fig, "figure_8")


EXHIBITS = {
    "figure_1": figure_1,
    "figure_2": figure_2,
    "figure_3": figure_3,
    "figure_4": figure_4,
    "figure_5": figure_5,
    "figure_6": figure_6,
    "figure_7": figure_7,
    "figure_8": figure_8,
    "figure_d1": figure_d1,
    "figure_d2": figure_d2,
    "table_2": table_2,
    "table_3": table_3,
    "table_4": table_4,
    "table_5": table_5,
    "table_6": table_6,
    "table_7": table_7,
    "table_8": table_8,
    "table_9": table_9,
    "table_10": table_10,
    "table_d1": table_d1,
}
