# NIFTY 50 Volatility Forecasting and Value-at-Risk Backtesting

Which volatility model forecasts Indian equity risk best, and which Value-at-Risk (VaR)
model survives formal backtesting? This project answers both questions on daily NIFTY 50
data from 2008, using only out-of-sample forecasts.

All numbers in [`results/`](results) are produced by `run.py`. None are typed by hand.
A GitHub Actions workflow downloads the data, runs the tests and the study, and commits
the results.

![Volatility forecasts](results/vol_forecasts.png)
![VaR exceptions](results/var_exceptions.png)

## Results

See [`results/summary.md`](results/summary.md) for the full tables:

- one-day volatility forecast accuracy (QLIKE and RMSE) with Diebold-Mariano tests
- 99% and 95% one-day VaR backtests: exceptions, Kupiec and Christoffersen p-values, and
  exceptions during the 2020 Covid crash
- GJR-GARCH parameters re-estimated each year

## Method

1. **Data.** Daily NIFTY 50 closes (`^NSEI`) from Yahoo Finance, converted to log returns
   in percent.
2. **Volatility models**, all forecasting one day ahead:
   - rolling 22-day variance
   - RiskMetrics EWMA (λ = 0.94)
   - GARCH(1,1) with Student-t shocks
   - GJR-GARCH(1,1) with Student-t shocks, which lets bad news raise volatility more than
     good news (the leverage effect)

   GARCH models are estimated by maximum likelihood every January on all earlier data.
   During the year the parameters stay fixed and the filter updates daily, so each forecast
   uses returns up to the previous day only.
3. **Forecast evaluation.** QLIKE loss (robust to the noisy squared-return proxy, Patton
   2011) and RMSE against squared returns, with Diebold-Mariano tests using a Newey-West
   variance.
4. **VaR models**, at 99% and 95%:
   - historical simulation over a 500-day window
   - normal distribution with EWMA volatility
   - Student-t with GJR-GARCH volatility
   - filtered historical simulation: past GJR-GARCH standardised residuals rescaled by
     today's volatility forecast
5. **Backtests.** The Kupiec test checks whether the number of exceptions is right. The
   Christoffersen test checks whether exceptions cluster together, as they do when a model
   reacts too slowly to a volatility spike.

## Run it

```bash
pip install -r requirements.txt
pytest -q tests            # checks each method on simulated data with known answers
python run.py              # real NIFTY 50 data (cached in data/ after the first run)
python run.py --refresh    # download the latest prices
python run.py --synthetic  # offline demo on a simulated GJR-GARCH series
```

## Code

| File | What it does |
|---|---|
| `src/niftyvar/data.py` | NIFTY 50 download and cache, log returns, GJR-GARCH-t simulator |
| `src/niftyvar/models.py` | Rolling, EWMA, GARCH-t and GJR-GARCH-t forecasts with yearly re-estimation |
| `src/niftyvar/var.py` | VaR methods, Kupiec and Christoffersen tests, QLIKE, Diebold-Mariano |
| `run.py` | The full study; writes `results/` |
| `tests/test_niftyvar.py` | Parameter recovery on simulated GARCH data, look-ahead check, test calibration |

## Limitations

- Squared daily returns are a noisy measure of true volatility. Intraday realised
  volatility would be a better benchmark.
- One index only. Results for single stocks or a portfolio may differ.
- Close-to-close returns ignore overnight gaps as a separate risk.

## How AI was used

This project was written with the help of an AI coding assistant. The tests check each
method against simulated data with known answers, and every reported number is generated
by `run.py`.

## References

- Barone-Adesi, G., Giannopoulos, K. & Vosper, L. (1999). VaR without Correlations for Portfolios of Derivative Securities. *Journal of Futures Markets*, 19(5).
- Christoffersen, P. (1998). Evaluating Interval Forecasts. *International Economic Review*, 39(4).
- Diebold, F. & Mariano, R. (1995). Comparing Predictive Accuracy. *Journal of Business & Economic Statistics*, 13(3).
- Glosten, L., Jagannathan, R. & Runkle, D. (1993). On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks. *Journal of Finance*, 48(5).
- Kupiec, P. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models. *Journal of Derivatives*, 3(2).
- Patton, A. (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies. *Journal of Econometrics*, 160(1).
