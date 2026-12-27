"""Figures. Every demo figure is labelled DEMO in its title."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_actual_vs_pred(pred, outdir, label="DEMO synthetic data"):
    g = pred[(pred.zone == "FR") & (pred.model == "gradient_boosting")].tail(24 * 14)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(g.timestamp, g.y_true, label="actual", lw=1.4)
    ax.plot(g.timestamp, g.y_pred, label="forecast", lw=1.2)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("EUR/MWh"); ax.legend()
    ax.set_title(f"FR day-ahead price, last 14 test days, gradient boosting ({label})")
    _save(fig, Path(outdir) / "actual_vs_pred_fr.png")


def plot_residuals(pred, outdir, label="DEMO synthetic data"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, zone in zip(axes, ["FR", "DE-LU"]):
        g = pred[(pred.zone == zone) & (pred.model == "gradient_boosting")]
        ax.hist(g.y_pred - g.y_true, bins=60)
        ax.set_title(f"{zone} residuals ({label})")
        ax.set_xlabel("forecast minus actual, EUR/MWh")
    _save(fig, Path(outdir) / "residuals.png")


def plot_negative_prices(pred, outdir, label="DEMO synthetic data"):
    g = pred[pred.model == "gradient_boosting"].copy()
    ts = pd.DatetimeIndex(g.timestamp).tz_localize(None)
    g["month"] = ts.to_period("M").to_timestamp()
    g["is_negative"] = (g.y_true < 0).astype(float)
    share = g.groupby(["zone", "month"], as_index=False)["is_negative"].mean()
    share = share.rename(columns={"is_negative": "share"})
    fig, ax = plt.subplots(figsize=(11, 4))
    for zone, d in share.groupby("zone"):
        ax.plot(d.month, 100 * d.share, marker="o", label=zone)
    ax.set_ylabel("share of negative-price hours, %"); ax.legend()
    ax.set_title(f"Negative day-ahead prices by month ({label})")
    _save(fig, Path(outdir) / "negative_prices_by_month.png")


def plot_residual_load_vs_price(pred, outdir, label="DEMO synthetic data"):
    g = pred[pred.model == "gradient_boosting"].sample(
        min(6000, len(pred[pred.model == "gradient_boosting"])), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 5))
    for zone, d in g.groupby("zone"):
        ax.scatter(d.residual_load_forecast / 1000, d.y_true, s=4, alpha=0.35, label=zone)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("forecast residual load, GW"); ax.set_ylabel("price, EUR/MWh")
    ax.legend(); ax.set_title(f"Residual load against price, merit-order shape ({label})")
    _save(fig, Path(outdir) / "residual_load_vs_price.png")


def plot_feature_importance(importance: pd.Series, outdir, label="DEMO synthetic data"):
    top = importance.sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top.values)
    ax.set_xlabel("permutation importance, MAE increase EUR/MWh")
    ax.set_title(f"Feature importance, FR gradient boosting ({label})")
    _save(fig, Path(outdir) / "feature_importance_fr.png")
