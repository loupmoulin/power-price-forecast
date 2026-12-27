"""End-to-end demo pipeline. Synthetic data only, clearly labelled."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .demo_data import make_demo_data
from .evaluate import metrics, walk_forward
from .features import FEATURES, build_features
from .models import GradientBoostingModel
from . import plots

ROOT = Path(__file__).resolve().parents[2]


def permutation_importance(df: pd.DataFrame, zone="FR") -> pd.Series:
    g = df[df.zone == zone]
    split = g["timestamp"].quantile(0.8)
    train, test = g[g.timestamp < split], g[g.timestamp >= split]
    model = GradientBoostingModel().fit(train[FEATURES].to_numpy(), train["price"].to_numpy())
    base = np.abs(model.predict(test[FEATURES].to_numpy()) - test["price"].to_numpy()).mean()
    rng = np.random.default_rng(42)
    scores = {}
    for col in FEATURES:
        shuffled = test[FEATURES].copy()
        shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        mae = np.abs(model.predict(shuffled.to_numpy()) - test["price"].to_numpy()).mean()
        scores[col] = float(mae - base)
    return pd.Series(scores)


def run_demo(root: Path = ROOT) -> pd.DataFrame:
    print("DEMO MODE: synthetic data, not market results.")
    raw = make_demo_data()
    feats = build_features(raw)
    pred = walk_forward(feats, initial_train_days=240, block_days=28)
    m = metrics(pred)
    figdir = root / "reports" / "figures"
    plots.plot_actual_vs_pred(pred, figdir)
    plots.plot_residuals(pred, figdir)
    plots.plot_negative_prices(pred, figdir)
    plots.plot_residual_load_vs_price(pred, figdir)
    plots.plot_feature_importance(permutation_importance(feats), figdir)
    (root / "reports").mkdir(parents=True, exist_ok=True)
    m.to_csv(root / "reports" / "demo_metrics.csv", index=False)
    pred.to_csv(root / "reports" / "demo_predictions.csv.gz", index=False)
    print(m.to_string(index=False))
    print(f"Figures written to {figdir}")
    return m


if __name__ == "__main__":
    run_demo()
