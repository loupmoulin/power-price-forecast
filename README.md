# Day-ahead power price forecasting in France and Germany

Residual load, negative prices, and strict walk-forward validation.

## Why this project

Day-ahead power desks forecast tomorrow's hourly prices from fundamentals that are known before the auction: load forecasts, wind and solar forecasts, weather forecasts, and the resulting residual load, load minus wind minus solar. When renewable output exceeds demand, residual load collapses and prices can go negative, because electricity cannot be stored at scale and some generators prefer paying to shutting down. When residual load is high, the merit order climbs into expensive gas peakers and prices spike. This repo builds that forecasting problem end to end for France (FR) and Germany-Luxembourg (DE-LU), with an evaluation protocol designed to avoid the classic time-series trap: leakage.

## Demo mode, read this first

The repo runs out of the box on synthetic demo data, generated in src/power_forecast/demo_data.py from a stylised merit-order mechanism. Demo numbers below prove the pipeline works. They are not market results and must never be quoted as such. Every demo figure is labelled DEMO in its title.

Demo walk-forward results, synthetic data, 7,154 test hours per zone, expanding window, refit every 28 days: FR gradient boosting MAE 6.50, RMSE 11.74, negative recall 0.89, ridge MAE 6.97, naive lag 24h MAE 17.49. DE-LU gradient boosting MAE 9.97, RMSE 15.06, negative recall 0.89, ridge MAE 13.27, naive lag 24h MAE 44.72. Units EUR/MWh.

## Method

Features are strictly ex-ante. To forecast day D prices, only information available before the D-1 auction is used: forecast load, wind, solar and weather, residual load forecast, renewable share, calendar effects, and price lags at 24h, 48h and 168h. Realised generation and realised weather are never features. Models: seasonal naive baselines, ridge regression, gradient boosting. Validation: expanding-window walk-forward, no random k-fold. Metrics: MAE, RMSE, bias, MAE on negative-price hours, precision and recall of negative-price detection.

## Real data

ENTSO-E Transparency Platform: day-ahead prices A44, load forecast A65 process A01, wind and solar forecast A69 process A01. Free token required, read from ENTSOE_TOKEN environment variable, never hard-coded. Open-Meteo historical-forecast API: archived weather forecasts, no key for non-commercial use. Archived forecasts, not reanalysis, because reanalysis would leak.

Getting a free ENTSO-E token: register at https://transparency.entsoe.eu/ and verify via email link, email transparency@entsoe.eu with RESTful API access in the subject and your registered email in the body, wait for confirmation within 3 working days, log in, My Account, generate a security token, export ENTSOE_TOKEN, then run scripts/fetch_real_data.py.

## Limitations, honestly

Demo results are synthetic. Real prices have interconnection flows, outages, fuel and carbon prices, and strategic bidding that this feature set ignores. One weather point per zone is a crude proxy. Point forecasts only, a desk would want quantiles. No trading claim.

## Repository structure

src/power_forecast/ ingestion, features, models, evaluation, plots, pipeline, demo data. scripts/run_demo.py synthetic end-to-end run. scripts/fetch_real_data.py real download. tests/ unit tests including no-leakage check. reports/figures/ demo-labelled figures. docs/defense-entretien.md interview defence notes in French.
