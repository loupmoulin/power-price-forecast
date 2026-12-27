#!/usr/bin/env python3
"""Fetch real data once you have an ENTSO-E token.

Usage:
    export ENTSOE_TOKEN=your-token
    python scripts/fetch_real_data.py 2024-01-01 2025-06-30

Writes data/real_panel.csv. Then adapt the pipeline to read that
file instead of make_demo_data, and relabel every figure. Split the
A69 wind and solar series by psrType before serious use, see
src/power_forecast/entsoe.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from power_forecast.entsoe import fetch_day_ahead_prices, fetch_load_forecast
from power_forecast.open_meteo import fetch_weather_forecast


def main(start, end):
    frames = []
    for zone in ("FR", "DE-LU"):
        prices = fetch_day_ahead_prices(zone, start, end)
        load = fetch_load_forecast(zone, start, end)
        weather = fetch_weather_forecast(zone, start, end).set_index("timestamp")
        df = pd.concat([prices, load], axis=1).join(weather.drop(columns=["zone"]))
        df["zone"] = zone
        frames.append(df.reset_index(names="timestamp"))
    out = pd.concat(frames, ignore_index=True)
    path = Path(__file__).resolve().parents[1] / "data" / "real_panel.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {len(out)} rows to {path}. Wind and solar forecasts still to add, see docstring.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
