"""Rebuild aggregate retrospective forecasts from a locally obtained research archive."""

import argparse
import csv
from collections import Counter
from datetime import datetime
from hashlib import sha256
import io
import json
from math import log1p
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from volmm.forecast import DailyReturn, evaluate_forecasts, forecast_inference, score_forecasts

SOURCE = "https://mba.tuck.dartmouth.edu/pages/faculty/Ken.french/ftp_202412/F-F_Research_Data_Factors_daily_CSV.zip"
PERIODS = ((2017, 2019), (2020, 2021), (2022, 2024))


def read_factor_returns(archive: Path) -> dict:
    data = {}
    with ZipFile(archive) as source:
        member, = source.namelist()
        with source.open(member) as stream:
            reader = csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig"))
            for row in reader:
                if not row or not row[0].strip().isdigit() or len(row[0].strip()) != 8:
                    continue
                day = datetime.strptime(row[0].strip(), "%Y%m%d").date()
                if not 2000 <= day.year <= 2024:
                    continue
                if day in data or len(row) != 5:
                    raise ValueError(f"invalid factor row for {day}")
                market, rf = float(row[1]), float(row[4])
                if not -99 < market < 100 or not -1 < rf < 1:
                    raise ValueError(f"invalid percent return at {day}")
                data[day] = log1p((market + rf) / 100)
    return data


def subperiod_summary(predictions: list[dict]) -> dict:
    out = {}
    for start, end in PERIODS:
        rows = [row for row in predictions if start <= int(row["origin_at"][:4]) <= end]
        realized = np.asarray([row["target"] for row in rows])
        metrics = {}
        for name in rows[0]["forecasts"]:
            values = np.asarray([row["forecasts"][name] for row in rows])
            metrics[name] = float(np.mean(np.log(values) + realized / values))
        out[f"{start}–{end}"] = {"origins": len(rows), "qlike": metrics}
    return out


def nonoverlapping_summary(result: dict) -> None:
    selected = []
    last_label_end = None
    for row in result["predictions"]:
        origin = datetime.fromisoformat(row["origin_at"])
        if last_label_end is None or origin >= last_label_end:
            selected.append(row)
            last_label_end = datetime.fromisoformat(row["label_end_at"])
    if len(selected) < 2:
        raise ValueError("fewer than two nonoverlapping targets")
    result["predictions"] = selected
    result["held_out_forecasts"] = len(selected)
    result["nonoverlapping_labels"] = True
    result["metrics"] = score_forecasts(selected)
    result["inference"] = "Nonoverlapping future return sets. Bartlett HAC still allows serial dependence."
    target = np.sqrt(252 * np.array([row["target"] for row in selected]))
    result["annualized_volatility_mean_absolute_error_percentage_points"] = {
        model: float(100 * np.mean(np.abs(np.sqrt(252 * np.array(
            [row["forecasts"][model] for row in selected])) - target)))
        for model in selected[0]["forecasts"]
    }


def main() -> None:
    import exchange_calendars as xcals

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor-zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nonoverlapping", action="store_true", help="report a disjoint-target sensitivity")
    args = parser.parse_args()
    source_sha = sha256(args.factor_zip.read_bytes()).hexdigest()
    data = read_factor_returns(args.factor_zip)
    calendar = xcals.get_calendar("XNYS", start="2000-01-01", end="2024-12-31")
    closes = {day.date(): calendar.session_close(day).to_pydatetime()
              for day in calendar.sessions}
    if closes.keys() != data.keys():
        raise ValueError(f"calendar mismatch. Missing dates: {sorted(closes.keys() - data.keys())}. "
                         f"Unexpected dates: {sorted(data.keys() - closes.keys())}")
    records = [DailyReturn(close, close, data[day]) for day, close in closes.items()]
    train_count = sum(row.observation_at.year <= 2016 for row in records)
    studies = {}
    for horizon in (1, 5, 22):
        result = evaluate_forecasts(records, train_count=train_count, horizon=horizon, include_har_proxy=True)
        if args.nonoverlapping:
            nonoverlapping_summary(result)
        result["paired_qlike"] = forecast_inference(result)
        predictions = result.pop("predictions")
        result["origin_from"] = predictions[0]["origin_at"]
        result["origin_through"] = predictions[-1]["origin_at"]
        result["last_label_through"] = predictions[-1]["label_end_at"]
        result["subperiods"] = subperiod_summary(predictions)
        studies[str(horizon)] = result
    output = {
        "classification": "A",
        "scope": "Retrospective chronological return forecasts under a common reconstructed data vintage",
        "factor_source": SOURCE,
        "factor_vintage": "December 2024 FIZ legacy archive",
        "factor_source_sha256": source_sha,
        "calendar": "XNYS",
        "calendar_version": xcals.__version__,
        "assumed_availability": "Analytical XNYS close anchor; historical publication receipt unavailable",
        "coverage": {str(year): count for year, count in sorted(Counter(day.year for day in closes).items())},
        "primary": "22-session GARCH(1,1) minus EWMA QLIKE",
        "studies": studies,
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
