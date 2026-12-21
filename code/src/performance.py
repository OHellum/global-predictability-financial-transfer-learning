"""Performance statistics and regression-table helpers."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from stargazer.stargazer import Stargazer


def r2_oos(y_true, y_pred):
    """Out-of-sample R2 against a zero benchmark (returns are demeaned)."""
    return 1 - np.sum((y_true - y_pred) ** 2) / np.sum(y_true**2)


def sharpe(returns):
    """Annualized Sharpe ratio of a monthly return series."""
    return returns.mean() / returns.std() * np.sqrt(12)


def alpha_regression(returns, factors=None):
    """OLS of a monthly return series on a constant and optional factors.

    Follows the paper's display convention: the constant is reported as an
    annualized alpha in percent (x 12 x 100), and t-statistics are shown in
    place of standard errors (patched into .bse for Stargazer).

    returns: pd.Series indexed by eom.
    factors: optional DataFrame of factor returns indexed by eom; column
        names become covariate labels. Aligned with `returns` on the index,
        keeping only months present in both.
    """
    if factors is None:
        X = pd.DataFrame({r"$\alpha$": np.ones(len(returns))}, index=returns.index)
        y = returns
    else:
        joined = pd.concat([returns.rename("_y"), factors], axis=1, join="inner").dropna()
        y = joined["_y"]
        X = sm.add_constant(joined.drop(columns="_y")).rename(columns={"const": r"$\alpha$"})
    result = sm.OLS(
        np.asarray(y, dtype=np.float64), X.reset_index(drop=True).astype("float64")
    ).fit()
    # Materialize statsmodels' lazy caches (tvalues, pvalues, ...) before
    # scaling the alpha, so they keep the true values; then show t-stats in
    # place of standard errors, as in the paper.
    true_tvalues = result.tvalues.copy()
    _ = result.pvalues
    result.params[r"$\alpha$"] *= 12 * 100
    result.bse = true_tvalues
    return result


def information_ratio(result):
    """Annualized IR implied by an alpha_regression result."""
    return result.params[r"$\alpha$"] / (12 * 100) / result.resid.std() * np.sqrt(12)


def alpha_table(regressions, column_groups, covariate_order):
    """Stargazer LaTeX table in the paper's format.

    regressions: list of alpha_regression results.
    column_groups: list of (label, span) for the header row.
    covariate_order: covariate display order; must start with the alpha.
    """
    table = Stargazer(regressions)
    table.custom_columns([label for label, _ in column_groups], [span for _, span in column_groups])
    table.covariate_order(covariate_order)
    table.significance_levels([0.1, 0.05, 0.01])
    table.significant_digits(2)
    table.show_model_numbers(False)
    table.dep_var_name = None
    table.show_footer = False
    # Format to a fixed two decimals rather than rounding to a float: stargazer
    # renders whatever it is handed, so np.round(2.0, 2) would print "2.0" and
    # np.round(0.3, 2) "0.3", inconsistent with the two-decimal coefficients
    # above them in the same column.
    table.add_line("IR", [f"{information_ratio(r):.2f}" for r in regressions])
    return table.render_latex()
