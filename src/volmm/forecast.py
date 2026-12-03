"""Chronological variance forecast comparison using normalized daily return files."""

import csv
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .quotes import utc_time

VARIANCE_FLOOR = 1e-12


@dataclass(frozen=True, slots=True)
class DailyReturn:
    observation_at: datetime
    available_at: datetime
    log_return: float

    def __post_init__(self) -> None:
        for field in (self.observation_at, self.available_at):
            if field.utcoffset() is None or field.utcoffset().total_seconds():
                raise ValueError("daily return timestamps must be UTC")
        if self.available_at < self.observation_at or not isfinite(self.log_return):
            raise ValueError("invalid return or availability before observation")


def read_returns(path: Path) -> list[DailyReturn]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = csv.DictReader(file)
        if rows.fieldnames != ["observation_at", "available_at", "log_return"]:
            raise ValueError("expected observation_at,available_at,log_return header")
        records = []
        for row in rows:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("invalid field count")
                records.append(DailyReturn(utc_time(row["observation_at"]),
                                           utc_time(row["available_at"]), float(row["log_return"])))
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path.name}:{rows.line_num}: {error}") from error
    return records


def _garch_filter(params: np.ndarray, returns_squared: np.ndarray) -> np.ndarray:
    omega, alpha, beta = params
    variance = np.empty(len(returns_squared) + 1)
    variance[0] = omega / (1 - alpha - beta)
    for i, squared in enumerate(returns_squared):
        variance[i + 1] = omega + alpha * squared + beta * variance[i]
    return variance


def _fit_garch(returns_squared: np.ndarray) -> tuple[np.ndarray, float, int]:
    scale = float(np.mean(returns_squared))
    if scale < VARIANCE_FLOOR:
        raise ValueError("insufficient training variance to identify GARCH")
    scaled = returns_squared / scale

    def objective(parameters: np.ndarray) -> float:
        if parameters[1] + parameters[2] >= 1:
            return 1e9
        variance = _garch_filter(parameters, scaled)[:-1]
        return float(np.mean(np.log(variance) + scaled / variance))

    fit = minimize(objective, (0.04, .08, .88), method="SLSQP",
                   bounds=((1e-6, 2), (0, .995), (0, .995)),
                   constraints={"type": "ineq", "fun": lambda x: .999 - x[1] - x[2]},
                   options={"maxiter": 400, "ftol": 1e-10})
    if not fit.success or not isfinite(fit.fun) or not fit.x[1] + fit.x[2] < 1:
        raise ArithmeticError(f"GARCH fit failed: {fit.message}")
    parameters = fit.x.copy()
    parameters[0] *= scale
    return parameters, float(fit.fun), int(fit.nit)


def _means(squares: np.ndarray, end: int) -> tuple[float, float, float]:
    return float(squares[end]), float(squares[end-4:end+1].mean()), float(squares[end-21:end+1].mean())


def validated_squares(observations: Sequence[DailyReturn]) -> np.ndarray:
    previous = None
    for record in observations:
        if previous is not None and (
            record.observation_at <= previous.observation_at
            or record.available_at < previous.available_at
            or record.observation_at.date() == previous.observation_at.date()
        ):
            raise ValueError("daily observations must have distinct increasing UTC dates and ordered availability")
        previous = record
    squares = np.square(np.asarray([record.log_return for record in observations]))
    if not np.isfinite(squares).all():
        raise ValueError("returns exceed numerical variance range")
    return squares


def score_forecasts(predictions: Sequence[dict]) -> dict:
    metrics = {}
    realized = np.asarray([row["target"] for row in predictions])
    for name in predictions[0]["forecasts"]:
        estimated = np.asarray([row["forecasts"][name] for row in predictions])
        error = estimated - realized
        metrics[name] = {"qlike": float(np.mean(np.log(estimated) + realized / estimated)),
                         "mse": float(np.mean(error**2)), "mae": float(np.mean(abs(error))),
                         "bias": float(np.mean(error))}
    return metrics


def evaluate_forecasts(
    observations: Sequence[DailyReturn], *, train_count: int, horizon: int, include_har_proxy: bool = False,
) -> dict:
    """Fixed-training forecasts in mean variance per trading observation.

    A prediction is issued at the availability of return t. Targets average squared
    returns t+1 through t+h. HAR uses an explicitly named daily-close proxy.
    """
    if type(train_count) is not int or type(horizon) is not int or not 1 <= horizon <= 63:
        raise ValueError("train_count and horizon must be integers, with horizon in [1, 63]")
    if not 120 + horizon <= train_count < len(observations) - horizon:
        raise ValueError("require at least 120 training rows after horizon purge and two evaluable origins")
    squares = validated_squares(observations)
    last_train = train_count - 1
    train_boundary = observations[train_count].observation_at
    if observations[last_train].available_at >= train_boundary:
        raise ValueError("training records are unavailable before first held-out observation")
    targets = {
        i: float(squares[i + 1:i + horizon + 1].mean())
        for i in range(21, len(observations) - horizon)
    }
    params, objective, iterations = _fit_garch(squares[:train_count])
    garch_next = _garch_filter(params, squares)[1:]
    decay = params[1] + params[2]
    unconditional = params[0] / (1 - decay)
    decay_average = float(np.mean(decay ** np.arange(horizon)))
    ewma = float(squares[0])
    historical_variance = float(np.mean(squares[:train_count]))
    har = None
    if include_har_proxy:
        eligible = range(21, train_count - horizon)
        design = np.asarray([[1, *_means(squares, i)] for i in eligible])
        labels = np.asarray([targets[i] for i in eligible])
        har, _, rank, _ = np.linalg.lstsq(design, labels, rcond=None)
        if rank < design.shape[1]:
            raise ArithmeticError("HAR close proxy design is rank deficient")

    predictions = []
    skipped_delayed_target = 0
    for i, record in enumerate(observations):
        if i > 0:
            ewma = .94 * ewma + .06 * squares[i]
        if not train_count <= i < len(observations) - horizon:
            continue
        if record.available_at >= observations[i + 1].observation_at:
            skipped_delayed_target += 1
            continue
        forecast = {
            "historical_mean": historical_variance,
            "rolling_22": _means(squares, i)[2],
            "ewma_094": ewma,
            "persistence_1": float(squares[i]),
            "garch_11": float(unconditional + decay_average * (garch_next[i] - unconditional)),
        }
        if har is not None:
            forecast["har_close_proxy"] = float(np.dot(har, [1, *_means(squares, i)]))
        predictions.append({"origin_at": record.available_at.isoformat(),
                            "label_end_at": observations[i + horizon].observation_at.isoformat(),
                            "target": targets[i],
                            "forecasts": {label: max(VARIANCE_FLOOR, value) for label, value in forecast.items()}})
    if len(predictions) < 2:
        raise ValueError("insufficient forecast origins after availability checks")
    return {"horizon_observations": horizon, "units": "mean decimal squared return per observation",
            "train_rows": train_count, "held_out_forecasts": len(predictions),
            "delayed_origins_excluded": skipped_delayed_target, "training_through": observations[last_train].available_at.isoformat(),
            "garch": {"omega": float(params[0]), "alpha": float(params[1]), "beta": float(params[2]),
                      "objective": objective, "iterations": iterations},
            "metrics": score_forecasts(predictions), "predictions": predictions,
            "inference": "descriptive only; overlapping labels require dependence-aware inference"}


def forecast_inference(report: dict, *, baseline: str = "ewma_094") -> dict:
    """Descriptive paired QLIKE differences with Bartlett HAC and Holm adjustment."""
    from math import sqrt
    from scipy.stats import norm

    predictions = report["predictions"]
    count = len(predictions)
    realized = np.asarray([row["target"] for row in predictions])
    models = predictions[0]["forecasts"]
    if baseline not in models:
        raise ValueError("unknown forecasting baseline")
    benchmark = np.asarray([row["forecasts"][baseline] for row in predictions])
    reference = np.log(benchmark) + realized / benchmark
    overlap_lags = 0 if report.get("nonoverlapping_labels") else report["horizon_observations"] - 1
    bandwidth = max(overlap_lags, int(count**(1 / 3)))
    differences = []
    for model in models:
        if model == baseline:
            continue
        values = np.asarray([row["forecasts"][model] for row in predictions])
        d = np.log(values) + realized / values - reference
        mean = float(d.mean())
        row = {"model": model, "mean_qlike_difference": mean, "paired_count": count,
               "interval_95": None, "p_value": None, "holm_p_value": None}
        if count >= max(40, 4 * (bandwidth + 1)):
            centered = d - mean
            variance = float(centered @ centered) / count
            for lag in range(1, bandwidth + 1):
                variance += 2 * (1 - lag / (bandwidth + 1)) * float(centered[lag:] @ centered[:-lag]) / count
            if isfinite(variance) and variance > 1e-15:
                standard = sqrt(variance / count)
                row["interval_95"] = [mean - 1.959964 * standard, mean + 1.959964 * standard]
                row["p_value"] = float(2 * norm.sf(abs(mean) / standard))
        differences.append(row)
    ranked = sorted((row for row in differences if row["p_value"] is not None), key=lambda row: row["p_value"])
    maximum = 0.0
    for index, row in enumerate(ranked):
        maximum = min(1.0, max(maximum, (len(ranked) - index) * row["p_value"]))
        row["holm_p_value"] = maximum
    return {"method": "Bartlett HAC, normal approximation and Holm adjustment",
            "baseline": baseline, "bandwidth": bandwidth, "comparisons": differences}
