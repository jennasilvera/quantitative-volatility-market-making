import json
import unittest
from dataclasses import replace
from datetime import timedelta
from math import exp, log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from volmm.pricing import EuropeanOption, Right, forward_price
from volmm.quotes import Evidence, as_of, load_quotes, sha256_file, write_synthetic
from volmm.surface import CalibrationQuote, Surface, fit_ssvi, synthetic_chain


class DataTests(unittest.TestCase):
    def test_fixture_and_hash_are_deterministic(self):
        with TemporaryDirectory() as directory:
            location = Path(directory)
            quotes = synthetic_chain(42)
            a, b = location / "a.csv", location / "b.csv"
            manifest, second_manifest = location / "a.json", location / "b.json"
            write_synthetic(a, manifest, quotes, 42)
            write_synthetic(b, second_manifest, synthetic_chain(42), 42)
            rows, provenance = load_quotes(a, manifest)
            self.assertEqual(len(rows), len(quotes))
            self.assertEqual(provenance.evidence, Evidence.SYNTHETIC)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(provenance.file_sha256, sha256_file(b))
            a.write_bytes(a.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_quotes(a, manifest)

    def test_decision_cutoff_rejects_stale_and_early_use(self):
        q = synthetic_chain(42)[0]
        t = q.event_at
        prior = replace(q, event_at=t - timedelta(seconds=2), available_at=t - timedelta(seconds=1))
        quotes = [q, prior]
        self.assertEqual(as_of(quotes, t, timedelta(seconds=5)), [prior])
        self.assertEqual(as_of(quotes, t + timedelta(seconds=1), timedelta(seconds=5)), [q])
        self.assertEqual(as_of(quotes, t + timedelta(seconds=1), timedelta(0)), [])
        self.assertEqual(as_of(quotes, q.last_trade_at, timedelta(days=20)), [])

    def test_reject_duplicate_and_conflicting_contract(self):
        q = synthetic_chain(42)[0]
        for second, message in ((q, "duplicate"), (replace(q, strike=q.strike + 1), "conflicting")):
            with TemporaryDirectory() as directory:
                a, b = Path(directory) / "q.csv", Path(directory) / "manifest.json"
                write_synthetic(a, b, [q, second], 42)
                with self.assertRaisesRegex(ValueError, message):
                    load_quotes(a, b)

    def test_reject_unlabelled_synthetic_data(self):
        with TemporaryDirectory() as directory:
            a, b = Path(directory) / "q.csv", Path(directory) / "manifest.json"
            write_synthetic(a, b, synthetic_chain(42), 42)
            data = json.loads(b.read_text())
            b.write_text(json.dumps({**data, "evidence": "observed", "seed": None}))
            with self.assertRaisesRegex(ValueError, "inconsistent with provenance"):
                load_quotes(a, b)

    def test_reject_invalid_manifest_time(self):
        with TemporaryDirectory() as directory:
            a, b = Path(directory) / "q.csv", Path(directory) / "manifest.json"
            write_synthetic(a, b, synthetic_chain(42), 42)
            data = json.loads(b.read_text())
            b.write_text(json.dumps({**data, "acquired_at_utc": "2026-12-02T18:00:00-05:00"}))
            with self.assertRaisesRegex(ValueError, "UTC offset"):
                load_quotes(a, b)

    def test_reject_crossed_and_negative_sizes(self):
        quote = synthetic_chain(42)[0]
        with self.assertRaisesRegex(ValueError, "crossed"):
            replace(quote, bid=quote.ask + 1)
        with self.assertRaises(ValueError):
            replace(quote, ask_size=-1)


class SurfaceTests(unittest.TestCase):
    def test_reject_butterfly_and_calendar_constraint_failures(self):
        with self.assertRaisesRegex(ValueError, "butterfly"):
            Surface((.2, .3), (.04, .10), .6, 10)
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            Surface((.2, .3), (.04, .03), .5, 3)

    def test_convexity_monotonicity_and_calendar_by_sampling(self):
        surface = Surface((.2, .4), (.015, .026), -.55, 3.5)
        strikes = np.linspace(60, 150, 301)
        for t in (.2, .3, .4):
            prices = []
            for strike in strikes:
                vol = surface.implied_vol(t, log(strike / 100))
                prices.append(forward_price(EuropeanOption(strike, t, Right.CALL), 100, 1, vol))
            self.assertLess(np.diff(prices).max(), 0)
            self.assertGreater(np.diff(prices, n=2).min(), 0)
        for k in np.linspace(-2, 2, 121):
            self.assertLess(surface.total_variance(.2, k), surface.total_variance(.4, k))
        with self.assertRaisesRegex(ValueError, "outside"):
            surface.implied_vol(.5, 0)

    def test_calibration_and_sparse_rejection(self):
        quotes = []
        for q in synthetic_chain(27):
            t = (q.expires_at - q.event_at).total_seconds() / (365 * 24 * 3600)
            quotes.append(CalibrationQuote(t, q.strike, 100, exp(-.02 * t), q.right, q.bid, q.ask))
        fit = fit_ssvi(quotes)
        flat = fit_ssvi(quotes, flat=True)
        self.assertIsNotNone(fit.surface, fit.message)
        self.assertLess(fit.objective, flat.objective)
        with self.assertRaisesRegex(ValueError, "three distinct"):
            fit_ssvi(quotes[:2])

    def test_reject_quote_outside_arbitrage_bounds(self):
        for bid, ask in ((-.1, 10), (30, 34), (100, 110)):
            with self.subTest(bid=bid), self.assertRaises(ValueError):
                CalibrationQuote(.1, 50, 100, 1, Right.CALL, bid, ask)
