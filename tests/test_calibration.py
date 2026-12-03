import csv
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from volmm.calibration_study import compare_models, controlled_quotes, evaluate_snapshot, joined_chain
from volmm.forecast import forecast_inference
from volmm.quotes import sha256_file, write_synthetic
from volmm.surface import synthetic_chain


class CalibrationTests(unittest.TestCase):
    def test_sparse_snapshot_retains_heston_independent_ssvi_and_holdout(self):
        training, withheld = controlled_quotes()
        quotes = [q for q in (*training, *withheld) if q.years < .9]
        report = evaluate_snapshot(quotes)
        self.assertIsNotNone(report["ssvi"]["surface"])
        self.assertIsNone(report["heston"]["parameters"])
        self.assertEqual(report["scores"]["withheld"]["ssvi"]["count"], 4)
        diagnostics = report["snapshot_diagnostics"]
        self.assertIsNotNone(diagnostics["holdout_refit_max_abs_theta_shift"])
        self.assertLess(diagnostics["grid"]["max_call_slope_drop"], 1e-9)
        self.assertLess(diagnostics["grid"]["max_call_decrease_across_maturity"], 1e-9)

    def test_controlled_recovery_and_adaptive_agreement(self):
        training, withheld = controlled_quotes()
        result = compare_models(training, withheld)
        self.assertEqual(len(result["heston"]["attempts"]), 3)
        self.assertEqual(len(result["heston"]["relative_singular_values"]), 5)
        self.assertLess(result["max_numerical_gap_points"], .00002)
        self.assertLess(result["scores"]["withheld"]["heston"]["rmse_points"],
                        result["scores"]["withheld"]["flat"]["rmse_points"])

    def test_future_reference_ineligible_even_with_resolved_maturity(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            quote_file, manifest, ref_file = (root / x for x in ("q.csv", "q.json", "r.csv"))
            original = synthetic_chain(4)
            one = original[0]
            decision = one.available_at + timedelta(seconds=1)
            write_synthetic(quote_file, manifest, [one], 4)
            with ref_file.open("w", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(("underlying", "expires_at", "event_at", "available_at", "forward", "discount"))
                for ahead, price in [(-1, 100), (1, 200)]:
                    dt = decision + timedelta(seconds=ahead)
                    writer.writerow((one.underlying, one.expires_at.isoformat(), dt.isoformat(),
                                     dt.isoformat(), price, .99))
            inputs = dict(reference_sha256=sha256_file(ref_file), reference_rights="synthetic",
                          decision_at=decision, age_seconds=20)
            rows, diagnostics = joined_chain(quote_file, manifest, ref_file, **inputs)
            self.assertEqual(rows[0].forward, 100)
            self.assertEqual(diagnostics["accepted"], 1)
            with ref_file.open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                joined_chain(quote_file, manifest, ref_file, **inputs)

    def test_hac_and_multiple_testing(self):
        report = {"horizon_observations": 8, "predictions": [
            {"target": 1 + (i % 11) / 4,
             "forecasts": {"ewma_094": 1., "constant": 1., "alternate": 2., "far": 4.}}
            for i in range(150)
        ]}
        result = forecast_inference(report)
        self.assertEqual(result["bandwidth"], 7)
        by_name = {row["model"]: row for row in result["comparisons"]}
        self.assertIsNone(by_name["constant"]["p_value"])
        for name in ("alternate", "far"):
            self.assertGreaterEqual(by_name[name]["holm_p_value"], by_name[name]["p_value"])
        self.assertIsNone(forecast_inference({**report, "predictions": report["predictions"][:20]})
                          ["comparisons"][1]["interval_95"])
