"""Value-at-Risk methods (one day, reported as a positive loss in %) and their backtests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def historical(r: pd.Series, level: float, window: int = 500) -> pd.Series:
    return -r.rolling(window).quantile(1 - level).shift(1)


def normal(var: pd.Series, level: float, mean: float | pd.Series = 0.0) -> pd.Series:
    return -(mean + stats.norm.ppf(1 - level) * np.sqrt(var))


def student_t(var: pd.Series, mean: pd.Series, nu: pd.Series, level: float) -> pd.Series:
    """Quantile of a unit-variance Student-t with the fitted degrees of freedom."""
    q = stats.t.ppf(1 - level, nu) * np.sqrt((nu - 2) / nu)
    return -(mean + q * np.sqrt(var))


def filtered_hs(z_hist: pd.Series, var: pd.Series, mean: pd.Series, level: float,
                window: int = 1000) -> pd.Series:
    """Filtered historical simulation: empirical quantile of past standardised residuals,
    rescaled by today's volatility forecast (Barone-Adesi et al., 1999)."""
    q = z_hist.rolling(window, min_periods=250).quantile(1 - level).shift(1).reindex(var.index)
    return -(mean + q * np.sqrt(var))


def kupiec(hits: pd.Series, p: float) -> float:
    """Proportion-of-failures LR test: is the exception rate equal to p? Returns the p-value."""
    n, x = len(hits), int(hits.sum())
    if x in (0, n):
        return float("nan")
    pi = x / n
    lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - pi) - x * np.log(pi))
    return float(stats.chi2.sf(lr, 1))


def christoffersen(hits: pd.Series) -> float:
    """Independence LR test: does an exception make tomorrow's exception more likely?"""
    h = hits.astype(int).to_numpy()
    prev, cur = h[:-1], h[1:]
    n00 = int(((prev == 0) & (cur == 0)).sum()); n01 = int(((prev == 0) & (cur == 1)).sum())
    n10 = int(((prev == 1) & (cur == 0)).sum()); n11 = int(((prev == 1) & (cur == 1)).sum())
    if n01 + n11 == 0 or n00 + n10 == 0:
        return float("nan")
    p01 = n01 / (n00 + n01); p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(k, q):
        return k * np.log(q) if k else 0.0

    l0 = ll(n00 + n10, 1 - p) + ll(n01 + n11, p)
    l1 = ll(n00, 1 - p01) + ll(n01, p01) + ll(n10, 1 - p11) + ll(n11, p11)
    return float(stats.chi2.sf(-2 * (l0 - l1), 1))


def qlike(r: pd.Series, h: pd.Series) -> pd.Series:
    """QLIKE loss, robust to the noisy squared-return proxy (Patton, 2011). Lower is better."""
    return np.log(h) + r ** 2 / h


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int = 5) -> float:
    """DM statistic for mean(loss_a - loss_b) with Newey-West variance. > 2: model a is worse."""
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    dc = d - d.mean()
    lrv = dc @ dc / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (dc[k:] @ dc[:-k]) / n
    return float(d.mean() / np.sqrt(lrv / n))
