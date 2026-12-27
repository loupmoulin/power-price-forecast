"""Models: seasonal naive, ridge, gradient boosting.

scikit-learn is used when available. A binned pure-numpy gradient
boosting fallback keeps the demo runnable with only pandas, numpy
and matplotlib installed.
"""
from __future__ import annotations

import numpy as np


class RidgeModel:
    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mu_) / self.sd_
        self.y_mean_ = y.mean()
        A = Xs.T @ Xs + self.alpha * np.eye(Xs.shape[1])
        self.coef_ = np.linalg.solve(A, Xs.T @ (y - self.y_mean_))
        return self

    def predict(self, X):
        Xs = (np.asarray(X, float) - self.mu_) / self.sd_
        return self.y_mean_ + Xs @ self.coef_


class _BinnedTree:
    """Depth-limited regression tree on quantile-binned features."""

    def __init__(self, max_depth=3, min_leaf=40, n_bins=32):
        self.max_depth, self.min_leaf, self.n_bins = max_depth, min_leaf, n_bins

    def fit(self, Xb, y):
        self.root_ = self._build(Xb, y, np.arange(len(y)), 0)
        return self

    def _build(self, Xb, y, idx, depth):
        node = {"value": float(y[idx].mean())}
        if depth >= self.max_depth or len(idx) < 2 * self.min_leaf:
            return node
        y_idx = y[idx]
        total, total_sq, n = y_idx.sum(), (y_idx ** 2).sum(), len(idx)
        best = None
        for j in range(Xb.shape[1]):
            bins = Xb[idx, j]
            counts = np.bincount(bins, minlength=self.n_bins).astype(float)
            sums = np.bincount(bins, weights=y_idx, minlength=self.n_bins)
            cum_n, cum_s = np.cumsum(counts)[:-1], np.cumsum(sums)[:-1]
            valid = (cum_n >= self.min_leaf) & (n - cum_n >= self.min_leaf)
            if not valid.any():
                continue
            sse = total_sq - cum_s ** 2 / np.maximum(cum_n, 1) \
                - (total - cum_s) ** 2 / np.maximum(n - cum_n, 1)
            sse = np.where(valid, sse, np.inf)
            b = int(np.argmin(sse))
            if best is None or sse[b] < best[0]:
                best = (float(sse[b]), j, b)
        if best is None:
            return node
        _, j, b = best
        left = idx[Xb[idx, j] <= b]
        right = idx[Xb[idx, j] > b]
        node.update(feature=j, bin=b,
                    left=self._build(Xb, y, left, depth + 1),
                    right=self._build(Xb, y, right, depth + 1))
        return node

    def predict(self, Xb):
        out = np.empty(len(Xb))
        self._apply(self.root_, Xb, np.arange(len(Xb)), out)
        return out

    def _apply(self, node, Xb, idx, out):
        if "feature" not in node:
            out[idx] = node["value"]; return
        mask = Xb[idx, node["feature"]] <= node["bin"]
        self._apply(node["left"], Xb, idx[mask], out)
        self._apply(node["right"], Xb, idx[~mask], out)


class GradientBoostingModel:
    """sklearn HistGradientBoosting if present, else numpy fallback."""

    def __init__(self, n_estimators=140, learning_rate=0.07, max_depth=3, n_bins=32):
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.max_depth, self.n_bins = max_depth, n_bins
        self.backend = "numpy-fallback"

    def _bin(self, X):
        return np.column_stack([
            np.searchsorted(self.edges_[j], X[:, j]) for j in range(X.shape[1])
        ]).astype(np.int64)

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
            self.model_ = HistGradientBoostingRegressor(
                max_iter=self.n_estimators, learning_rate=self.learning_rate,
                max_depth=self.max_depth, random_state=42)
            self.model_.fit(X, y)
            self.backend = "sklearn-hist-gradient-boosting"
            return self
        except ImportError:
            pass
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        Xb = self._bin(X)
        self.init_ = float(y.mean())
        pred = np.full(len(y), self.init_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            tree = _BinnedTree(self.max_depth, n_bins=self.n_bins).fit(Xb, y - pred)
            pred += self.learning_rate * tree.predict(Xb)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if self.backend.startswith("sklearn"):
            return self.model_.predict(X)
        Xb = self._bin(X)
        pred = np.full(len(X), self.init_)
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict(Xb)
        return pred
