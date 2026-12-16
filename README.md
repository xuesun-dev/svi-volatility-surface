# SVI Volatility Surface Calibration

Calibrates the **raw SVI** (Stochastic Volatility Inspired) model to an option implied-volatility smile across multiple expiries, using **weighted least squares**, and checks the result for **static arbitrage**.

![SVI smile fits](figures/svi_smiles.png)

## What it does

- Fits the raw SVI total-variance smile to each expiry:

  `w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )`

  where `k = ln(K / F)` is log-moneyness and implied vol is `sqrt(w(k) / T)`.
- Uses **vega-style weights**, so liquid near-the-money quotes count more than noisy wing quotes.
- **Multi-start optimization** with parameter bounds tied to the quoted strike range, which avoids the degenerate fits that a single starting point often produces.
- **Arbitrage checks:**
  - Butterfly arbitrage: Durrleman's condition `g(k) >= 0` on each slice.
  - Calendar arbitrage: total variance non-decreasing in maturity at every strike.
- Builds a full surface by interpolating total variance linearly in time between calibrated expiries.

![Calibrated volatility surface](figures/svi_surface.png)

## Results (synthetic data)

| Expiry | rho | RMSE (vol bp) | Butterfly-free |
|---|---|---|---|
| 1M | -0.52 | 30 | Yes |
| 2M | -0.54 | 24 | Yes |
| 3M | -0.43 | 27 | Yes |
| 6M | -0.35 | 18 | Yes |
| 9M | -0.38 | 27 | Yes |
| 12M | -0.13 | 32 | Yes |

No calendar arbitrage was detected across the surface. The fitting error is in line with the noise added to the synthetic quotes, which is wider in the wings. Full parameters are saved to `figures/svi_params.csv`.

## Quick start

```bash
pip install -r requirements.txt
python run_calibration.py
```

The script prints the parameter table and writes the charts to `figures/`.

## Using it on your own data

```python
from svi import calibrate_svi, svi_implied_vol, durrleman_g

params = calibrate_svi(k, market_vol, t, weights=vega)   # one expiry
fitted_vol = svi_implied_vol(k, t, params)
no_butterfly_arb = (durrleman_g(k, params) >= 0).all()
```

`k` is log-moneyness, `market_vol` is implied volatility as a decimal, `t` is time to expiry in years, and `weights` is optional (vega or 1 / bid-ask spread both work well).

## Project structure

```
svi.py              SVI model, calibration, and arbitrage checks
run_calibration.py  End-to-end demo on synthetic data, generates the charts
figures/            Output charts and parameter table
```

## Notes

- The demo uses **synthetic data** generated from a known SVI curve plus noise, so the project runs anywhere without a data subscription.
- Raw SVI does not guarantee an arbitrage-free surface by itself; the checks above flag problems so they can be handled, for example by moving to SSVI or adding constraints.

## Reference

J. Gatheral and A. Jacquier, *Arbitrage-free SVI volatility surfaces*, Quantitative Finance, 2014.

## Author

Sun Xue, quantitative developer (options pricing, volatility modeling, backtesting).
