"""Compare implied and close-return forecasts on a shared 30-calendar-day horizon."""

from bisect import bisect_left, bisect_right
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from math import isfinite
from pathlib import Path
from typing import Sequence

import numpy as np

from .forecast import (DailyReturn, VARIANCE_FLOOR, _fit_garch, _garch_filter,
                       forecast_inference, read_returns, score_forecasts, validated_squares)
from .quotes import Evidence, sha256_file, utc_time

HORIZON = timedelta(days=30)
ANNUALIZATION = 365 / HORIZON.days


@dataclass(frozen=True, slots=True)
class ImpliedClose:
    observation_at: datetime
    available_at: datetime
    vol_percent: float

    def __post_init__(self) -> None:
        if (self.observation_at.utcoffset() != timedelta(0) or self.available_at.utcoffset() != timedelta(0)
                or self.available_at < self.observation_at or not isfinite(self.vol_percent)
                or not 0 < self.vol_percent <= 10000):
            raise ValueError("invalid implied close timestamps or annualized percent volatility")


def read_marks(path: Path) -> list[ImpliedClose]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["observation_at", "available_at", "vol_percent"]:
            raise ValueError("unexpected implied volatility columns")
        return [ImpliedClose(utc_time(observed), utc_time(received), float(value))
                for observed, received, value in reader]


def read_calendar(path: Path) -> list[datetime]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        if next(reader, None) != ["session_close_at"]:
            raise ValueError("expected session_close_at calendar header")
        return [utc_time(value) for value, in reader]


def compare_calendar(
    returns: Sequence[DailyReturn], marks: Sequence[ImpliedClose], calendar: Sequence[datetime], *,
    train_count: int, calendar_known_at: datetime, max_delay_seconds: int = 900,
) -> dict:
    if type(train_count) is not int or not 120 <= train_count < len(returns) - 2:
        raise ValueError("require at least 120 training observations and a held-out calendar horizon")
    if type(max_delay_seconds) is not int or not 0 <= max_delay_seconds < 86400:
        raise ValueError("receipt delay limit must be an integer between zero and 86399 seconds")
    if (not calendar or calendar_known_at.utcoffset() != timedelta(0)
            or any(close.utcoffset() != timedelta(0) for close in calendar)
            or any(a.date() >= b.date() for a, b in zip(calendar, calendar[1:]))):
        raise ValueError("calendar must contain increasing, distinct UTC session dates")
    end_train = returns[train_count - 1].available_at
    if calendar_known_at > returns[train_count].observation_at or end_train >= returns[train_count].observation_at:
        raise ValueError("training or session schedule was unavailable before holdout")
    squares = validated_squares(returns)
    dates = [r.observation_at for r in returns]
    start = bisect_left(calendar, dates[0])
    if dates != list(calendar[start:start + len(dates)]):
        raise ValueError("return observations must cover consecutive calendar closes")
    sessions = set(calendar)
    mark_by_time = {mark.observation_at: mark for mark in marks}
    if len(mark_by_time) != len(marks) or any(instant not in sessions for instant in mark_by_time):
        raise ValueError("implied marks require unique timestamps matching scheduled closes")

    params, objective, iterations = _fit_garch(squares[:train_count])
    garch = _garch_filter(params, squares)[1:]
    decay = params[1] + params[2]
    unconditional = params[0] / (1 - decay)
    historical = float(squares[:train_count].mean())
    ewma = squares[0]
    predictions = []
    skipped = {"missing_mark": 0, "late_receipt": 0}
    for i, observed_at in enumerate(dates):
        if i:
            ewma = .94 * ewma + .06 * squares[i]
        horizon_end = observed_at + HORIZON
        if i < train_count or horizon_end > dates[-1]:
            continue
        end = bisect_right(dates, horizon_end)
        horizon = end - i - 1
        if horizon < 1:
            raise ValueError("no scheduled closes inside the forward horizon")
        mark = mark_by_time.get(observed_at)
        if mark is None:
            skipped["missing_mark"] += 1
            continue
        issued = max(returns[i].available_at, mark.available_at)
        if issued >= dates[i + 1] or (issued - observed_at).total_seconds() > max_delay_seconds:
            skipped["late_receipt"] += 1
            continue

        simple = {
            "historical_mean": historical * horizon,
            "rolling_22": float(squares[i-21:i+1].mean()) * horizon,
            "ewma_094": float(ewma) * horizon,
            "persistence_1": float(squares[i]) * horizon,
            "garch_11": float(unconditional * horizon + (garch[i] - unconditional) * np.sum(decay ** np.arange(horizon))),
        }
        forecasts = {key: max(VARIANCE_FLOOR, ANNUALIZATION * value) for key, value in simple.items()}
        forecasts["implied_30d"] = max(VARIANCE_FLOOR, (mark.vol_percent / 100) ** 2)
        predictions.append({
            "anchor_at": observed_at.isoformat(),
            "origin_at": issued.isoformat(),
            "horizon_end_at": horizon_end.isoformat(),
            "label_end_at": dates[end - 1].isoformat(),
            "scheduled_returns": horizon,
            "target": float(squares[i+1:end].sum()) * ANNUALIZATION,
            "forecasts": forecasts,
        })
    if len(predictions) < 2:
        raise ValueError("insufficient matched 30-day forecasts after eligibility checks")
    implied_gap = np.mean([row["forecasts"]["implied_30d"] - row["target"] for row in predictions])
    max_horizon = max(row["scheduled_returns"] for row in predictions)
    paired = forecast_inference({"predictions": predictions, "horizon_observations": max_horizon})
    return {
        "horizon_calendar_days": HORIZON.days,
        "max_scheduled_returns": max_horizon,
        "target_units": "annualized decimal variance, actual/365",
        "train_rows": train_count,
        "held_out_forecasts": len(predictions),
        "excluded": skipped,
        "max_receipt_delay_seconds": max_delay_seconds,
        "calendar_known_at": calendar_known_at.isoformat(),
        "garch": {"omega": float(params[0]), "alpha": float(params[1]), "beta": float(params[2]),
                  "objective": objective, "iterations": iterations},
        "metrics": score_forecasts(predictions),
        "mean_implied_minus_subsequent_close_variance": float(implied_gap),
        "paired_qlike": paired,
        "predictions": predictions,
    }


def run_calendar(returns: Path, implied: Path, calendar: Path, manifest: Path, *,
                 train_count: int, max_delay_seconds: int) -> dict:
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    evidence = Evidence(meta["evidence"])
    for field in ("underlying", "provider", "dataset_id", "rights_reference"):
        if not isinstance(meta[field], str) or not meta[field].strip():
            raise ValueError(f"missing forecast provenance: {field}")
    files = {"returns_sha256": returns, "implied_sha256": implied, "calendar_sha256": calendar}
    if any(sha256_file(path) != meta[key] for key, path in files.items()):
        raise ValueError("calendar forecast input checksum mismatch")
    data, marks, schedule = read_returns(returns), read_marks(implied), read_calendar(calendar)
    if any(sha256_file(path) != meta[key] for key, path in files.items()):
        raise ValueError("calendar forecast inputs changed during import")
    result = compare_calendar(data, marks, schedule, train_count=train_count,
                              calendar_known_at=utc_time(meta["calendar_known_at"]), max_delay_seconds=max_delay_seconds)
    return {"classification": "A" if evidence is Evidence.OBSERVED else "D", "provenance": meta, **result}
