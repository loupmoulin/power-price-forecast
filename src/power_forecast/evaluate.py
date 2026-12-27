"""Walk-forward evaluation, expanding window, weekly refit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES
from .models import GradientBoostingModel, RidgeModel


def walk_forward(df: pd.DataFrame, initial_train_days=180, block_days=14) -> pd.DataFrame:
    """Strictly ex-ante: each test block is forecast by models fitted
    only on data strictly before the block starts."""
    results = []
    for zone, g in df.sort_values("timestamp").groupby("zone"):
        g = g.reset_index(drop=True)
        start = g["timestamp"].min() + pd.Timedelta(days=initial_train_days)
        blocks = pd.date_range(start, g["timestamp"].max(), freq=f"{block_days}D", tz="UTC")
        for block_start in blocks:
            block_end = block_start + pd.Timedelta(days=block_days)
            train = g[g["timestamp"] < block_start]
            test = g[(g["timestamp"] >= block_start) & (g["timestamp"] < block_end)]
            if len(train) < 24 * 60 or test.empty:
                continue
            Xtr, ytr = train[FEATURES].to_numpy(), train["price"].to_numpy()
            Xte = test[FEATURES].to_numpy()
            preds = {
                "naive_lag168": test["price_lag_168"].to_numpy(),
                "naive_lag24": test["price_lag_24"].to_numpy(),
                "ridge": RidgeModel().fit(Xtr, ytr).predict(Xte),
                "gradient_boosting": GradientBoostingModel().fit(Xtr, ytr).predict(Xte),
            }
            for name, pred in preds.items():
                results.append(pd.DataFrame({
                    "timestamp": test["timestamp"].to_numpy(), "zone": zone,
                    "model": name, "y_true": test["price"].to_numpy(),
                    "y_pred": pred,
                    "residual_load_forecast": test["residual_load_forecast"].to_numpy(),
                }))
    return pd.concat(results, ignore_index=True)


def metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (zone, model), g in pred.groupby(["zone", "model"]):
        err = g["y_pred"] - g["y_true"]
        neg = g["y_true"] < 0
        pred_neg = g["y_pred"] < 0
        tp = int((neg & pred_neg).sum()); fp = int((~neg & pred_neg).sum())
        fn = int((neg & ~pred_neg).sum())
        rows.append({
            "zone": zone, "model": model, "n_hours": len(g),
            "mae": float(err.abs().mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "bias": float(err.mean()),
            "mae_negative_hours": float(err[neg].abs().mean()) if neg.any() else np.nan,
            "negative_share_true": float(neg.mean()),
            "negative_precision": tp / (tp + fp) if tp + fp else np.nan,
            "negative_recall": tp / (tp + fn) if tp + fn else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["zone", "mae"])
