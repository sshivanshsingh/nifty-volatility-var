"""Each method must recover what was planted in simulated data, and never look ahead."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from niftyvar import var as V  # noqa: E402
from niftyvar.data import simulate_gjr  # noqa: E402
from niftyvar.models import ewma, garch_forecasts  # noqa: E402


def test_gjr_recovers_planted_parameters():
    r = simulate_gjr(n=6000, seed=1)
    _, _, par = garch_forecasts(r, first_year=2030, asym=True)
    p = par.iloc[-1]
    assert abs(p["beta[1]"] - 0.88) < 0.05
    assert abs(p["gamma[1]"] - 0.10) < 0.05
    assert 4 < p["nu"] < 10


def test_garch_forecast_uses_no_future_data():
    r = simulate_gjr(n=3000, seed=2)
    full, _, _ = garch_forecasts(r, first_year=2016, asym=True)
    cut, _, _ = garch_forecasts(r.loc[:"2016-06-30"], first_year=2016, asym=True)
    common = cut.index
    assert np.allclose(full.loc[common], cut, rtol=1e-6)


def test_ewma_is_one_step_ahead():
    r = pd.Series([1.0, 2.0, 3.0] * 100)
    h = ewma(r)
    assert np.isclose(h.iloc[5], 0.94 * h.iloc[4] + 0.06 * r.iloc[4] ** 2)


def test_kupiec_accepts_correct_rate_and_rejects_wrong_one():
    rng = np.random.default_rng(0)
    good = pd.Series(rng.random(5000) < 0.01)
    bad = pd.Series(rng.random(5000) < 0.03)
    assert V.kupiec(good, 0.01) > 0.05
    assert V.kupiec(bad, 0.01) < 0.01


def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(0)
    indep = pd.Series(rng.random(5000) < 0.05)
    clustered = pd.Series(np.repeat(rng.random(1000) < 0.05, 5))
    assert V.christoffersen(indep) > 0.05
    assert V.christoffersen(clustered) < 0.01


def test_var_coverage_on_simulated_data():
    r = simulate_gjr(n=5000, seed=3)
    var, mean, par = garch_forecasts(r, first_year=2013, asym=True)
    nu = pd.Series(par["nu"].reindex(var.index.year).to_numpy(), index=var.index)
    v99 = V.student_t(var, mean, nu, 0.99)
    rate = (-r.reindex(v99.index) > v99).mean()
    assert 0.005 < rate < 0.02


def test_diebold_mariano_sign():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(1.0, 0.5, 2000))
    b = pd.Series(rng.normal(0.8, 0.5, 2000))
    assert V.diebold_mariano(a, b) > 2
