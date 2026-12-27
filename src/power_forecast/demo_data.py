"""Reproducible synthetic demo data.

DEMO ONLY. These series are generated from a stylised merit-order
mechanism. They are not market data and must never be reported as
real results. Their only purpose is to let the full pipeline run
without an ENTSO-E token.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ZONES = {
    "FR": dict(load_base=52_000, wind_cap=22_000, solar_cap=20_000, nuclear=34_000),
    "DE-LU": dict(load_base=58_000, wind_cap=62_000, solar_cap=72_000, nuclear=0),
}


def _ar1(rng, n, phi, sigma):
    x = np.zeros(n)
    eps = rng.normal(0, sigma, n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def make_demo_data(start="2024-01-01", end="2025-06-30", seed=42) -> pd.DataFrame:
    """Hourly synthetic panel for FR and DE-LU with ex-ante forecasts."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    n = len(idx)
    hour = idx.hour.to_numpy()
    doy = idx.dayofyear.to_numpy()
    dow = idx.dayofweek.to_numpy()
    frames = []
    for zone, cfg in ZONES.items():
        seasonal = 1 + 0.16 * np.cos(2 * np.pi * (doy - 15) / 365.25)
        daily = 1 + 0.20 * np.exp(-((hour - 19) ** 2) / 18) + 0.10 * np.exp(-((hour - 9) ** 2) / 8) - 0.18 * np.exp(-((hour - 4) ** 2) / 10)
        weekly = np.where(dow >= 5, 0.88, 1.0)
        temp = 11 + 9 * np.sin(2 * np.pi * (doy - 105) / 365.25) + 3 * np.sin(2 * np.pi * (hour - 9) / 24) + _ar1(rng, n, 0.97, 1.2)
        heating = np.clip(15 - temp, 0, None) * 260
        load = cfg["load_base"] * seasonal * daily * weekly + heating + _ar1(rng, n, 0.9, 700)
        wind_cf = 1 / (1 + np.exp(-(_ar1(rng, n, 0.985, 0.45) - 0.2)))
        wind = cfg["wind_cap"] * np.clip(wind_cf, 0.02, 0.92)
        solar_shape = np.clip(np.sin(np.pi * (hour - 6) / 13), 0, None) ** 1.6
        solar_season = 0.35 + 0.65 * np.clip(np.sin(2 * np.pi * (doy - 80) / 365.25), 0, None)
        cloud = np.clip(0.75 + _ar1(rng, n, 0.9, 0.18), 0.1, 1.0)
        solar = cfg["solar_cap"] * solar_shape * solar_season * cloud
        residual = load - wind - solar - cfg["nuclear"] * 0.82
        gas = 34 + _ar1(rng, n, 0.999, 0.25)
        # Stylised convex merit order: cheap when residual load is low,
        # negative in renewable surplus, steep in scarcity.
        x = residual / 1000.0
        price = 18 + 1.15 * x + 0.028 * np.clip(x, 0, None) ** 2 + 0.55 * (gas - 34)
        price = price - 55 / (1 + np.exp((x + 4) / 2.5))
        spikes = (rng.random(n) < 0.004) * rng.gamma(2.0, 55, n)
        price = price + spikes + rng.normal(0, 4.5, n)
        # Ex-ante forecasts: fundamentals plus forecast error, known
        # before the day-ahead gate closure by construction.
        load_f = load * (1 + rng.normal(0, 0.012, n))
        wind_f = np.clip(wind * (1 + rng.normal(0, 0.14, n)), 0, None)
        solar_f = np.clip(solar * (1 + rng.normal(0, 0.16, n)), 0, None)
        frames.append(pd.DataFrame({
            "timestamp": idx, "zone": zone, "price": price,
            "load_forecast": load_f, "wind_forecast": wind_f,
            "solar_forecast": solar_f,
            "temp_forecast": temp + rng.normal(0, 0.8, n),
            "wind_speed_forecast": np.clip(3 + 9 * wind_cf + rng.normal(0, 0.7, n), 0, None),
            "radiation_forecast": np.clip(820 * solar_shape * solar_season * cloud + rng.normal(0, 25, n), 0, None),
            "is_demo": True,
        }))
    return pd.concat(frames, ignore_index=True).sort_values(["zone", "timestamp"])
