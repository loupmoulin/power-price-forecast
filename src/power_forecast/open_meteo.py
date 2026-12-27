"""Open-Meteo ingestion, no API key for non-commercial use.

Use the historical-forecast API for backtests: it returns archived
forecasts, which is what was knowable ex-ante. The archive API
returns reanalysis, close to realised weather, and using it as a
feature would leak information. Attribution CC BY 4.0 required.
"""
from __future__ import annotations

import pandas as pd
import requests

HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
COORDS = {"FR": (48.85, 2.35), "DE-LU": (52.52, 13.41)}  # Paris, Berlin proxies


def fetch_weather_forecast(zone: str, start: str, end: str) -> pd.DataFrame:
    lat, lon = COORDS[zone]
    resp = requests.get(HISTORICAL_FORECAST_URL, params={
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "hourly": "temperature_2m,wind_speed_10m,shortwave_radiation",
        "timezone": "UTC",
    }, timeout=60)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    return pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"], utc=True),
        "zone": zone,
        "temp_forecast": hourly["temperature_2m"],
        "wind_speed_forecast": hourly["wind_speed_10m"],
        "radiation_forecast": hourly["shortwave_radiation"],
    })
