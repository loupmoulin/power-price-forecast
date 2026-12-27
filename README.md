# Day-ahead power price forecasting in France and Germany

Residual load, negative prices, and strict walk-forward validation.

**Live dashboard:** https://loupmoulin.github.io/power-price-forecast/

## Why this project

Day-ahead power desks forecast tomorrow's hourly prices from
fundamentals that are known before the auction: load forecasts,
wind and solar forecasts, weather forecasts, and the resulting
residual load, load minus wind minus solar. When renewable output
exceeds demand, residual load collapses and prices can go negative,
because electricity cannot be stored at scale and some generators
prefer paying to shutting down. When residual load is high, the
merit order climbs into expensive gas peakers and prices spike.
This repo builds that forecasting problem end to end for France
(FR) and Germany-Luxembourg (DE-LU), with an evaluation protocol
designed to avoid the classic time-series trap: leakage.

## Demo mode, read this first

The repo runs out of the box on **synthetic demo data**, generated
in `src/power_forecast/demo_data.py` from a stylised merit-order
mechanism. Demo numbers below prove the pipeline works. They are
**not market results** and must never be quoted as such. Every demo
figure is labelled DEMO in its title.

```bash
pip install -r requirements.txt
python scripts/run_demo.py
python -m unittest discover -s tests
```

Demo walk-forward results, synthetic data, 7,154 test hours per
zone, expanding window, refit every 28 days:

| Zone | Model | MAE | RMSE | MAE on negative hours | Negative recall |
|---|---|---:|---:|---:|---:|
| FR | gradient boosting | 6.50 | 11.74 | 7.97 | 0.89 |
| FR | ridge | 6.97 | 12.06 | 9.37 | 0.90 |
| FR | naive lag 24h | 17.49 | 25.41 | 30.22 | 0.48 |
| FR | naive lag 168h | 23.80 | 31.86 | 47.70 | 0.19 |
| DE-LU | gradient boosting | 9.97 | 15.06 | 12.51 | 0.89 |
| DE-LU | ridge | 13.27 | 18.49 | 16.90 | 0.89 |
| DE-LU | naive lag 24h | 44.72 | 60.62 | 42.22 | 0.58 |
| DE-LU | naive lag 168h | 69.90 | 88.55 | 73.15 | 0.39 |

Units EUR/MWh. Full table in `reports/demo_metrics.csv`, figures
in `reports/figures/`.

## Method

- Features are strictly ex-ante. To forecast day D prices, only
  information available before the D-1 auction is used: forecast
  load, wind, solar and weather, residual load forecast, renewable
  share, calendar effects, and price lags at 24h, 48h and 168h.
  Realised generation and realised weather are never features.
- Models: seasonal naive baselines (lag 24h, lag 168h), ridge
  regression as a transparent linear benchmark in the spirit of
  LEAR-style autoregressive models, and gradient boosting
  (scikit-learn HistGradientBoosting when installed, otherwise a
  binned pure-numpy fallback in `models.py`).
- Validation: expanding-window walk-forward. Each test block is
  forecast by models fitted only on data strictly before the block.
  No random k-fold, which would mix past and future.
- Metrics: MAE, RMSE, bias, MAE restricted to negative-price
  hours, and precision and recall of negative-price detection.

## Real data

- ENTSO-E Transparency Platform: day-ahead prices (document A44),
  day-ahead load forecast (A65, process A01), wind and solar
  forecast (A69, process A01). Free token required, read from the
  `ENTSOE_TOKEN` environment variable, never hard-coded.
- Open-Meteo historical-forecast API: archived weather forecasts,
  temperature, wind speed, shortwave radiation, no key for
  non-commercial use, CC BY 4.0 attribution. Archived forecasts,
  not reanalysis, because reanalysis is close to realised weather
  and would leak.

### Getting a free ENTSO-E token

Verified against the official Transparency Platform help page,
https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token

1. Register a free account at https://transparency.entsoe.eu/ and
   verify it via the email link.
2. Email transparency@entsoe.eu with "RESTful API access" in the
   subject line and your registered email address in the body.
3. Wait for the confirmation email, access is granted within
   3 working days according to the official help page.
4. Log in, open My Account, generate a security token.
5. In your shell: `export ENTSOE_TOKEN=your-token`, then
   `python scripts/fetch_real_data.py 2024-01-01 2025-06-30`.

Known simplification to fix before serious use: the A69 parser in
`entsoe.py` sums wind and solar series. Split by psrType (B16
solar, B18 and B19 wind) to fill `wind_forecast` and
`solar_forecast` separately, then point the pipeline at
`data/real_panel.csv` and relabel every figure.

## Limitations, honestly

- Demo results are synthetic. Real FR and DE-LU prices have
  interconnection flows, outages, fuel and carbon prices, and
  strategic bidding that this feature set ignores.
- One weather point per zone (Paris, Berlin) is a crude proxy for
  national wind and solar fleets.
- Point forecasts only. A desk would want quantiles, pinball loss
  and calibration, especially for negative-price hours.
- No trading claim. Beating a naive baseline on MAE is not a
  profitable strategy, and this repo does not pretend otherwise.

## Repository structure

```text
power-price-forecast
|
+-- README.md .................... this file
+-- requirements.txt ............. Python dependencies
+-- .gitignore
|
+-- src/
|   `-- power_forecast/ .......... core library
|       +-- demo_data.py ......... synthetic demo panel
|       +-- entsoe.py ............ ENTSO-E ingestion
|       +-- open_meteo.py ........ weather forecasts
|       +-- features.py .......... ex-ante features, residual load
|       +-- models.py ............ naive, ridge, gradient boosting
|       +-- evaluate.py .......... walk-forward, metrics
|       +-- plots.py ............. figures
|       `-- pipeline.py .......... end-to-end run
|
+-- scripts/ ..................... what you run
|   +-- run_demo.py .............. synthetic run, no token
|   +-- fetch_real_data.py ....... real data download
|   `-- build_dashboard_data.py .. regenerates dashboard JSON
|
+-- docs/ ........................ GitHub Pages dashboard
|   +-- index.html ............... dashboard page
|   +-- app.js ................... charts and selectors
|   +-- style.css
|   +-- data/
|   |   `-- dashboard.json ....... demo data for the dashboard
|   `-- defense-entretien.md ..... interview notes, French
|
+-- reports/ ..................... generated outputs
|   +-- demo_metrics.csv
|   `-- figures/ ................. PNG figures, DEMO labelled
|
+-- tests/
|   `-- test_pipeline.py ......... unit tests, no-leakage check
+-- data/README.md ............... no market data committed
`-- notebooks/README.md
```

## Dashboard and GitHub Pages

A static, showable dashboard lives in `docs/` (`index.html`, `app.js`,
`style.css`, data in `docs/data/dashboard.json`). No backend, no API key,
no heavy dependency: vanilla JavaScript and canvas charts. It shows a
clickable FR / DE-LU map with real simplified borders (Natural Earth
50m via world-atlas, public domain, simplified offline, no external
tiles), zone and model selectors, actual vs
forecast prices over a 14-day hourly window, residual load vs price,
negative-price hours by month, and metric cards. The DEMO badge is on
purpose: every number currently comes from the synthetic demo panel.

Regenerate the JSON after rerunning the demo pipeline:

```bash
python scripts/run_demo.py
python scripts/build_dashboard_data.py
python3 -m http.server --directory docs 8000
# then open http://localhost:8000
```

To publish on GitHub Pages from this repository:

1. Push `main` with the `docs/` folder committed.
2. On GitHub, open the repository, then Settings, then Pages.
3. Under Build and deployment, choose Deploy from a branch.
4. Select branch `main` and folder `/docs`, then Save.
5. Wait for the Pages URL shown in Settings, Pages, then open it and
   check the DEMO badge and charts load.

Honest caveat: this repository is private for now. GitHub Pages
availability for private repositories depends on the account plan, and
a published Pages site is generally reachable by anyone with the URL
even when the repository is private. Check what Settings, Pages offers
on your account before relying on it, and only publish when you are
happy for the demo dashboard, clearly labelled synthetic, to be visible.
