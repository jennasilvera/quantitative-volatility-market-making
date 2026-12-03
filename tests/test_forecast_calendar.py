"""Verify close eligibility, aligned units and conditional forecast timing."""

import csv
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from volmm.cli import main
from volmm.forecast import DailyReturn
from volmm.forecast_calendar import ImpliedClose, compare_calendar
from volmm.quotes import sha256_file, utc_time


class CalendarForecastTests(TestCase):
    def setUp(self):
        start = datetime(2022, 1, 3, 21, tzinfo=timezone.utc)
        dates = [start + timedelta(days=i) for i in range(333)]
        self.dates = [day for day in dates if day.weekday() < 5 and day.day != 16]
        rng = np.random.default_rng(99)
        scale = np.linspace(.006, .019, len(self.dates))
        self.rows = [DailyReturn(day, day + timedelta(minutes=2), scale[i] * shock)
                     for i, (day, shock) in enumerate(zip(self.dates, rng.normal(size=len(self.dates))))]
        self.marks = [ImpliedClose(day, day + timedelta(minutes=3), 20.) for day in self.dates]
        self.train_count = 145

    def compare(self, rows=None, marks=None):
        return compare_calendar(self.rows if rows is None else rows, self.marks if marks is None else marks,
                                self.dates, train_count=self.train_count, calendar_known_at=self.dates[0])

    def test_exact_actual_365_annualization_and_variable_session_count(self):
        report = self.compare()
        first = report["predictions"][0]
        start = self.dates[self.train_count]
        end = start + timedelta(days=30)
        forward = [row for row in self.rows if start < row.observation_at <= end]
        self.assertEqual(utc_time(first["horizon_end_at"]), end)
        self.assertEqual(utc_time(first["origin_at"]), start + timedelta(minutes=3))
        self.assertEqual(utc_time(first["label_end_at"]), forward[-1].observation_at)
        self.assertEqual(first["scheduled_returns"], len(forward))
        self.assertAlmostEqual(first["target"], sum(row.log_return**2 for row in forward) * 365 / 30)
        self.assertAlmostEqual(first["forecasts"]["implied_30d"], .04)
        self.assertGreater(len({p["scheduled_returns"] for p in report["predictions"]}), 1)

    def test_future_data_leave_initial_forecast_and_fit_unchanged(self):
        forecast = self.compare()
        first_future = self.train_count + 1
        changes = [replace(row, log_return=row.log_return * 1.8) for row in self.rows[first_future:]]
        revised = self.compare(rows=self.rows[:first_future] + changes)
        self.assertEqual(forecast["garch"], revised["garch"])
        self.assertEqual(forecast["predictions"][0]["forecasts"], revised["predictions"][0]["forecasts"])
        self.assertNotEqual(forecast["predictions"][0]["target"], revised["predictions"][0]["target"])

    def test_late_and_missing_marks_excluded_as_pairs(self):
        step = self.train_count
        marks = self.marks.copy()
        marks[step] = replace(marks[step], available_at=self.dates[step] + timedelta(seconds=901))
        del marks[step + 1]
        result = self.compare(marks=marks)
        self.assertEqual(result["excluded"], {"missing_mark": 1, "late_receipt": 1})
        self.assertEqual(result["predictions"][0]["anchor_at"], self.dates[step + 2].isoformat())

    def test_incomplete_calendars_and_misaligned_implied_marks_rejected(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            self.compare(rows=self.rows[:12] + self.rows[13:])
        wrong = replace(self.marks[0], observation_at=self.dates[0] - timedelta(minutes=5))
        with self.assertRaisesRegex(ValueError, "matching"):
            self.compare(marks=[wrong, *self.marks[1:]])
        with self.assertRaisesRegex(ValueError, "schedule was unavailable"):
            compare_calendar(self.rows, self.marks, self.dates, train_count=self.train_count,
                             calendar_known_at=self.dates[self.train_count + 1])

    def test_cli_manifest_checksums_and_repeat(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            returns, implied, calendar = [root / f"{name}.csv" for name in ("returns", "implied", "calendar")]
            for path, header, rows in [
                (returns, ["observation_at", "available_at", "log_return"],
                 [(r.observation_at.isoformat(), r.available_at.isoformat(), r.log_return) for r in self.rows]),
                (implied, ["observation_at", "available_at", "vol_percent"],
                 [(r.observation_at.isoformat(), r.available_at.isoformat(), r.vol_percent) for r in self.marks]),
                (calendar, ["session_close_at"], [(day.isoformat(),) for day in self.dates]),
            ]:
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(rows)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "underlying": "synthetic index", "provider": "test", "dataset_id": "calendar-test",
                "rights_reference": "synthetic fixture", "evidence": "synthetic",
                "calendar_known_at": self.dates[0].isoformat(),
                "returns_sha256": sha256_file(returns),
                "implied_sha256": sha256_file(implied), "calendar_sha256": sha256_file(calendar),
            }))
            args = ["forecast-calendar", "--returns", str(returns), "--implied", str(implied),
                    "--calendar", str(calendar), "--manifest", str(manifest), "--train-rows", str(self.train_count)]
            one, two = root / "one.json", root / "two.json"
            self.assertEqual(main([*args, "--out", str(one)]), 0)
            self.assertEqual(main([*args, "--out", str(two)]), 0)
            self.assertEqual(one.read_bytes(), two.read_bytes())
            self.assertEqual(json.loads(one.read_text())["classification"], "D")
            with implied.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            self.assertEqual(main([*args, "--out", str(root / "bad.json")]), 1)
