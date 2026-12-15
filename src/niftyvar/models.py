"""One-day-ahead variance forecasts, all strictly out of sample.

GARCH-type models are re-estimated every January on all data before that year
(expanding window); within the year the parameters are fixed and the filter is
updated daily. The forecast stored on day t uses returns up to day t-1 only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model


def ewma(r: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA variance; value at t is the forecast for day t."""
    x = r.to_numpy()
    h = np.empty(len(x))
    h[0] = x[:250].var()
    for t in range(1, len(x)):
        h[t] = lam * h[t - 1] + (1 - lam) * x[t - 1] ** 2
    return pd.Series(h, index=r.index)


def rolling(r: pd.Series, window: int = 22) -> pd.Series:
    return (r ** 2).rolling(window).mean().shift(1)


def garch_forecasts(r: pd.Series, first_year: int, asym: bool) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Returns (variance forecast, conditional mean, yearly parameter table).

    asym=False -> GARCH(1,1)-t, asym=True -> GJR-GARCH(1,1)-t (leverage effect).
    """
    model = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1 if asym else 0, q=1, dist="t")
    var_parts, mean_parts, params = [], [], []
    for year in range(first_year, r.index[-1].year + 1):
        test = r.index[r.index.year == year]
        if len(test) == 0:
            continue
        res = model.fit(last_obs=test[0], disp="off", options={"maxiter": 500})
        # forecast made at day t-1 for day t: take forecasts starting the day before the test year
        prev = r.index[r.index.get_loc(test[0]) - 1]
        f = res.forecast(start=prev, horizon=1, reindex=False).variance["h.1"]
        f = f.shift(1).reindex(test)          # row for day t-1 is the forecast for day t
        var_parts.append(f)
        mean_parts.append(pd.Series(res.params["mu"], index=test))
        params.append({"year": year, **{k: float(v) for k, v in res.params.items()}})
    return pd.concat(var_parts), pd.concat(mean_parts), pd.DataFrame(params).set_index("year")


def standardised_residuals(r: pd.Series, var: pd.Series, mean: pd.Series) -> pd.Series:
    return ((r - mean) / np.sqrt(var)).reindex(var.index)
