"""Regression tests for the conservative historical-data adapter."""

from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from volmm.cli import main
from volmm.quotes import Evidence
from volmm.replay import MarketEvent, Rules, read_tape, replay

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/replay-fixture.csv"
META = DATA.with_suffix(".json")


class ReplayTests(TestCase):
    def setUp(self):
        self.tape, self.rows = read_tape(DATA, META)

    def test_fixture_reconciles_actual_receipt_sequence(self):
        run = replay(self.tape, self.rows, Rules())
        self.assertEqual(run["classification"], "D")
        self.assertEqual([t["sequence"] for t in run["trace"] if t["action"] == "fill"], [4, 7])
        self.assertEqual((run["open_position"], run["realized_gross_cents"], run["fees_cents"]), (0, 2000, 50))
        self.assertEqual(run["cash_cents"], 1950)
        self.assertEqual(run["closing_marked_equity_usd"], 19.5)

    def test_exact_activation_tie_never_earns_a_fill(self):
        event = self.rows[1]
        run = replay(self.tape, self.rows[:2], Rules())
        self.assertEqual(run["fills"], 0)
        self.assertEqual(event.event_at - self.rows[0].available_at, timedelta(microseconds=500))

    def test_book_depletion_alone_never_earns_a_fill(self):
        start = self.tape.session_start
        rows = [
            self.rows[0],
            MarketEvent(2, start + timedelta(microseconds=700), start + timedelta(microseconds=800),
                        "quote", (200, 1, 220, 1)),
            MarketEvent(3, start + timedelta(microseconds=900), start + timedelta(microseconds=950),
                        "trade", (200, 2), "sell"),
        ]
        self.assertEqual(replay(self.tape, rows, Rules())["fills"], 0)

    def test_stale_quotes_stop_fills_and_stale_close_stays_unmarked(self):
        report = replay(self.tape, self.rows[:4], replace(Rules(), max_book_age_us=950))
        self.assertEqual(report["open_position"], 1)
        self.assertIsNone(report["closing_marked_equity_usd"])
        report = replay(self.tape, self.rows[:4], replace(Rules(), max_book_age_us=650))
        self.assertEqual(report["fills"], 0)

    def test_cancel_ack_exact_tie_precedes_fill(self):
        rows = self.rows[:5] + [
            replace(self.rows[0], sequence=6, fields=(200, 3, 220, 2),
                    event_at=self.tape.session_start + timedelta(microseconds=1900),
                    available_at=self.tape.session_start + timedelta(microseconds=1950)),
            replace(self.rows[1], sequence=7, event_at=self.tape.session_start + timedelta(microseconds=2200),
                    available_at=self.tape.session_start + timedelta(microseconds=2250)),
        ]
        run = replay(self.tape, rows, Rules())
        self.assertEqual([t["sequence"] for t in run["trace"] if t["action"] == "fill"], [4])

    def test_ingest_rejects_wrong_hash_aggregate_and_nonmonotonicity(self):
        with TemporaryDirectory() as directory:
            paths = Path(directory)
            manifest = paths / "meta.json"
            metadata = json.loads(META.read_text())
            manifest.write_text(json.dumps({**metadata, "file_sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_tape(DATA, manifest)
            manifest.write_text(json.dumps({**metadata, "quote_scope": "nbbo_interval"}))
            with self.assertRaisesRegex(ValueError, "scope"):
                read_tape(DATA, manifest)
        with self.assertRaisesRegex(ValueError, "nonmonotonic"):
            replay(self.tape, [self.rows[2], self.rows[1]], Rules())

    def test_cli_fixture_and_observed_class_boundary(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / "run.json"
            self.assertEqual(main(["replay", "--tape", str(DATA), "--manifest", str(META), "--out", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text())["classification"], "D")
        self.assertEqual(replay(replace(self.tape, evidence=Evidence.OBSERVED), self.rows, Rules())["classification"], "B")
