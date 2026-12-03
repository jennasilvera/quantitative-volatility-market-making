import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from volmm.forecast import DailyReturn, evaluate_forecasts


class ForecastTests(unittest.TestCase):
    @staticmethod
    def dataset():
        rng = np.random.default_rng(99)
        start = datetime(2020, 1, 1, 21, tzinfo=timezone.utc)
        volatility = np.linspace(.006, .02, 240)
        return [DailyReturn(start + timedelta(days=i), start + timedelta(days=i, minutes=5), value)
                for i, value in enumerate(volatility * rng.normal(size=240))]

    def test_forecast_has_matched_positive_targets_and_variances(self):
        rows = self.dataset()
        result = evaluate_forecasts(rows, train_count=150, horizon=5, include_har_proxy=True)
        self.assertEqual(result["held_out_forecasts"], 85)
        prediction = result["predictions"][0]
        self.assertAlmostEqual(prediction["target"], np.mean([r.log_return**2 for r in rows[151:156]]))
        self.assertTrue(all(value > 0 for value in prediction["forecasts"].values()))
        self.assertIn("har_close_proxy", result["metrics"])
        self.assertLess(result["garch"]["alpha"] + result["garch"]["beta"], 1)

    def test_held_out_future_cannot_alter_fitted_parameters_or_current_forecast(self):
        rows = self.dataset()
        altered = rows[:151] + [replace(row, log_return=-row.log_return * 1.80) for row in rows[151:]]
        a = evaluate_forecasts(rows, train_count=150, horizon=5, include_har_proxy=True)
        b = evaluate_forecasts(altered, train_count=150, horizon=5, include_har_proxy=True)
        self.assertEqual(a["garch"], b["garch"])
        self.assertEqual(a["predictions"][0]["forecasts"], b["predictions"][0]["forecasts"])
        self.assertNotEqual(a["predictions"][0]["target"], b["predictions"][0]["target"])

    def test_reject_duplicate_and_drop_late_origin(self):
        rows = self.dataset()
        with self.assertRaisesRegex(ValueError, "distinct"):
            evaluate_forecasts([rows[0], *rows], train_count=150, horizon=5)
        row = rows[160]
        updated = replace(row, available_at=rows[161].observation_at)
        rows[160] = updated
        result = evaluate_forecasts(rows, train_count=150, horizon=5)
        self.assertEqual(result["delayed_origins_excluded"], 1)
        self.assertEqual(result["held_out_forecasts"], 84)
