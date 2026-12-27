# Data

No market data is committed to this repo.

- Demo mode generates synthetic data in code, see
  `src/power_forecast/demo_data.py`. It is labelled demo everywhere
  and is not market data.
- Real data is downloaded locally with
  `scripts/fetch_real_data.py` once you have an ENTSO-E token, and
  lands in this folder as CSV, which `.gitignore` excludes.
- ENTSO-E data: free reuse with attribution under the Transparency
  Platform terms. Open-Meteo: CC BY 4.0, attribution required.
