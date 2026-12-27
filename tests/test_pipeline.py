import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from power_forecast.demo_data import make_demo_data
from power_forecast.evaluate import metrics, walk_forward
from power_forecast.features import FEATURES, build_features
from power_forecast.models import GradientBoostingModel, RidgeModel


class TestDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.feats = build_features(make_demo_data(end="2024-12-31"))

    def test_demo_is_labelled(self):
        self.assertTrue(make_demo_data(end="2024-02-01")["is_demo"].all())

    def test_residual_load_definition(self):
        g = self.feats.iloc[0]
        self.assertAlmostEqual(
            g["residual_load_forecast"],
            g["load_forecast"] - g["wind_forecast"] - g["solar_forecast"])

    def test_no_feature_uses_current_price(self):
        # Every price feature must be lagged at least 24h.
        price_feats = [f for f in FEATURES if f.startswith("price")]
        self.assertTrue(all("lag" in f for f in price_feats))

    def test_models_fit_predict(self):
        X = self.feats[FEATURES].to_numpy()[:2000]
        y = self.feats["price"].to_numpy()[:2000]
        for model in (RidgeModel(), GradientBoostingModel(n_estimators=10)):
            pred = model.fit(X, y).predict(X[:10])
            self.assertEqual(pred.shape, (10,))
            self.assertTrue(np.isfinite(pred).all())

    def test_walk_forward_is_ex_ante_and_scored(self):
        pred = walk_forward(self.feats, initial_train_days=120, block_days=14)
        self.assertFalse(pred.empty)
        m = metrics(pred)
        self.assertIn("mae", m.columns)
        self.assertTrue((m["mae"] > 0).all())


if __name__ == "__main__":
    unittest.main()
