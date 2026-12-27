#!/usr/bin/env python3
"""Build docs/data/dashboard.json from the demo walk-forward predictions.

The dashboard is fully static (GitHub Pages friendly): this script reads
reports/demo_predictions.csv.gz and reports/demo_metrics.csv, extracts a
readable 14-day hourly window plus full-period aggregates, and writes one
JSON file consumed by docs/app.js. No API key, no backend.

IMPORTANT: the input predictions come from synthetic demo data. The JSON
carries an explicit demo flag and disclaimer, and the dashboard shows a
DEMO badge. Never present these numbers as market results. When real
ENTSO-E data replaces the demo panel, regenerate predictions first, then
rerun this script and update the disclaimer in the dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "reports" / "demo_predictions.csv.gz"
METRICS = ROOT / "reports" / "demo_metrics.csv"
OUTPUT = ROOT / "docs" / "data" / "dashboard.json"

# Readable window: 14 days in May 2025, a period with negative-price hours
# in both zones in the demo panel, so the phenomenon is visible on screen.
WINDOW_START = "2025-05-05T00:00:00Z"
WINDOW_END = "2025-05-19T00:00:00Z"  # exclusive

MODEL_LABELS = {
    "gradient_boosting": "Gradient boosting",
    "ridge": "Ridge (linear)",
    "naive_lag24": "Naive lag 24h",
    "naive_lag168": "Naive lag 168h",
}
ZONE_LABELS = {"FR": "France (FR)", "DE-LU": "Germany-Luxembourg (DE-LU)"}


def rounded(series: pd.Series, digits: int = 2) -> list[float]:
    return [round(float(v), digits) for v in series]


def main() -> None:
    pred = pd.read_csv(PREDICTIONS, parse_dates=["timestamp"])
    metrics = pd.read_csv(METRICS)

    zones: dict[str, dict] = {}
    for zone in sorted(pred["zone"].unique()):
        zone_pred = pred[pred["zone"] == zone]
        # One row per hour for actuals and residual load (model independent).
        base = (
            zone_pred[zone_pred["model"] == "gradient_boosting"]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        window = base[
            (base["timestamp"] >= WINDOW_START) & (base["timestamp"] < WINDOW_END)
        ].reset_index(drop=True)
        if window.empty:
            raise ValueError(f"No demo rows for {zone} in the dashboard window")

        predictions: dict[str, list[float]] = {}
        for model in MODEL_LABELS:
            model_rows = zone_pred[zone_pred["model"] == model].sort_values("timestamp")
            merged = window[["timestamp"]].merge(
                model_rows[["timestamp", "y_pred"]], on="timestamp", how="left"
            )
            if merged["y_pred"].isna().any():
                raise ValueError(f"Missing {model} predictions for {zone} in window")
            predictions[model] = rounded(merged["y_pred"])

        # Scatter sample over the full test period, one point every 6 hours,
        # residual load forecast (GW) against actual demo price (EUR/MWh).
        scatter = base.iloc[::6]
        # Monthly negative-price hours over the full test period.
        monthly = (
            base.assign(month=base["timestamp"].dt.strftime("%Y-%m"),
                        negative=base["y_true"] < 0)
            .groupby("month")["negative"]
            .agg(["sum", "count"])
            .reset_index()
        )

        zone_metrics = {}
        for _, row in metrics[metrics["zone"] == zone].iterrows():
            zone_metrics[row["model"]] = {
                "n_hours": int(row["n_hours"]),
                "mae": round(float(row["mae"]), 2),
                "rmse": round(float(row["rmse"]), 2),
                "bias": round(float(row["bias"]), 2),
                "mae_negative_hours": round(float(row["mae_negative_hours"]), 2),
                "negative_share_true": round(float(row["negative_share_true"]), 4),
                "negative_precision": round(float(row["negative_precision"]), 3),
                "negative_recall": round(float(row["negative_recall"]), 3),
            }

        zones[zone] = {
            "label": ZONE_LABELS.get(zone, zone),
            "window": {
                "timestamps_utc": [
                    ts.strftime("%Y-%m-%dT%H:%M:%SZ") for ts in window["timestamp"]
                ],
                "actual_price_eur_mwh": rounded(window["y_true"]),
                "residual_load_forecast_gw": rounded(
                    window["residual_load_forecast"] / 1000.0
                ),
                "predictions_eur_mwh": predictions,
            },
            "scatter_residual_vs_price": {
                "residual_load_forecast_gw": rounded(
                    scatter["residual_load_forecast"] / 1000.0
                ),
                "actual_price_eur_mwh": rounded(scatter["y_true"]),
            },
            "monthly_negative_hours": [
                {
                    "month": row["month"],
                    "negative_hours": int(row["sum"]),
                    "total_hours": int(row["count"]),
                    "share": round(float(row["sum"] / row["count"]), 4),
                }
                for _, row in monthly.iterrows()
            ],
            "metrics": zone_metrics,
        }

    payload = {
        "meta": {
            "title": "Day-ahead power price forecasting, FR and DE-LU",
            "demo": True,
            "disclaimer": (
                "DEMO synthetic data. Every number on this page comes from a "
                "stylised synthetic panel generated by the repo demo code. "
                "These are not market prices and not market results."
            ),
            "source_files": [
                "reports/demo_predictions.csv.gz",
                "reports/demo_metrics.csv",
            ],
            "generated_by": "scripts/build_dashboard_data.py",
            "window_start_utc": WINDOW_START,
            "window_end_utc_exclusive": WINDOW_END,
            "test_period_utc": [
                pred["timestamp"].min().strftime("%Y-%m-%dT%H:%M:%SZ"),
                pred["timestamp"].max().strftime("%Y-%m-%dT%H:%M:%SZ"),
            ],
            "units": {
                "price": "EUR/MWh",
                "residual_load": "GW, load forecast minus wind and solar forecasts",
            },
            "models": MODEL_LABELS,
            "method": (
                "Strictly ex-ante features known before the day-ahead auction, "
                "expanding-window walk-forward validation, no random k-fold."
            ),
        },
        "zones": zones,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    size_kb = OUTPUT.stat().st_size / 1024
    print(f"Wrote {OUTPUT.relative_to(ROOT)} ({size_kb:.0f} KB)")
    for zone, data in zones.items():
        print(
            f"  {zone}: {len(data['window']['timestamps_utc'])} window hours, "
            f"{len(data['scatter_residual_vs_price']['actual_price_eur_mwh'])} scatter points, "
            f"{len(data['monthly_negative_hours'])} months"
        )


if __name__ == "__main__":
    main()
