"""NIFTY 50 daily data from Yahoo Finance, cached locally, plus a GARCH simulator for tests."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

TICKER = "^NSEI"


def download(start: str = "2008-01-01", retries: int = 3) -> pd.Series:
    import yfinance as yf

    last = None
    for attempt in range(retries):
        try:
            raw = yf.download(TICKER, start=start, auto_adjust=True, progress=False)
            close = raw["Close"].squeeze().dropna()
            if close.empty:
                raise RuntimeError("Yahoo Finance returned no data")
            close.index = pd.to_datetime(close.index).tz_localize(None)
            return close.rename("NIFTY50").sort_index()
        except Exception as exc:
            last = exc
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Download failed: {last}")


def load_returns(path: Path, refresh: bool = False) -> pd.Series:
    """Daily log returns in percent."""
    if path.exists() and not refresh:
        close = pd.read_csv(path, index_col=0, parse_dates=True).squeeze("columns")
    else:
        close = download()
        path.parent.mkdir(parents=True, exist_ok=True)
        close.to_frame().to_csv(path)
    close = close[close > 0]
    r = 100 * np.log(close).diff().dropna()
    return r[r.abs() < 25].rename("ret")  # drop obvious bad ticks (none expected)


def simulate_gjr(n: int = 4000, omega: float = 0.02, alpha: float = 0.03, gamma: float = 0.10,
                 beta: float = 0.88, nu: float = 6.0, mu: float = 0.05, seed: int = 0) -> pd.Series:
    """Returns (in %) from a GJR-GARCH(1,1) with standardised Student-t shocks."""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)
    h = np.empty(n)
    e = np.empty(n)
    h[0] = omega / (1 - alpha - gamma / 2 - beta)
    for t in range(n):
        if t:
            h[t] = omega + (alpha + gamma * (e[t - 1] < 0)) * e[t - 1] ** 2 + beta * h[t - 1]
        e[t] = np.sqrt(h[t]) * z[t]
    return pd.Series(mu + e, index=pd.bdate_range("2008-01-01", periods=n), name="ret")
