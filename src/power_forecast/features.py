"""Ex-ante feature engineering.

Gate closure logic: to forecast day D day-ahead prices, only
information available before the D-1 auction may be used. Price lags
therefore start at 24h (day D-1 prices are known), fundamentals are
forecasts, never realised generation or realised weather.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "residual_load_forecast", "load_forecast", "wind_forecast",
    "solar_forecast", "renewable_share_forecast", "temp_forecast",
    "wind_speed_forecast", "radiation_forecast",
    "price_lag_24", "price_lag_48", "price_lag_168",
    "price_roll_mean_168_lag24", "hour_sin", "hour_cos",
    "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for zone, g in df.sort_values("timestamp").groupby("zone"):
        g = g.copy()
        g["residual_load_forecast"] = (
            g["load_forecast"] - g["wind_forecast"] - g["solar_forecast"]
        )
        g["renewable_share_forecast"] = (
            (g["wind_forecast"] + g["solar_forecast"]) / g["load_forecast"]
        )
        for lag in (24, 48, 168):
            g[f"price_lag_{lag}"] = g["price"].shift(lag)
        g["price_roll_mean_168_lag24"] = (
            g["price"].shift(24).rolling(168).mean()
        )
        ts = pd.DatetimeIndex(g["timestamp"])
        g["hour_sin"] = np.sin(2 * np.pi * ts.hour / 24)
        g["hour_cos"] = np.cos(2 * np.pi * ts.hour / 24)
        g["dow_sin"] = np.sin(2 * np.pi * ts.dayofweek / 7)
        g["dow_cos"] = np.cos(2 * np.pi * ts.dayofweek / 7)
        g["month_sin"] = np.sin(2 * np.pi * ts.month / 12)
        g["month_cos"] = np.cos(2 * np.pi * ts.month / 12)
        g["is_weekend"] = (ts.dayofweek >= 5).astype(float)
        out.append(g)
    return pd.concat(out, ignore_index=True).dropna(subset=FEATURES + ["price"])
