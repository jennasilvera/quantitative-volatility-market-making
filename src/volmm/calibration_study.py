"""Synthetic calibration validation and licensed, availability-bounded chain ingestion."""

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from math import exp, isfinite
from pathlib import Path
from typing import Sequence

import numpy as np

from .calibration import HestonFit, HestonGrid, fit_heston, has_heston_coverage, scalar_quote_price
from .heston import HestonParameters
from .pricing import EuropeanOption, Right, forward_price
from .quotes import as_of, load_quotes, sha256_file, utc_time
from .surface import CalibrationQuote, Surface, fit_ssvi, model_premium

TRUTH = HestonParameters(.037, 1.7, .052, .53, -.64)


@dataclass(frozen=True, slots=True)
class Reference:
    underlying: str
    expires_at: datetime
    event_at: datetime
    available_at: datetime
    forward: float
    discount: float

    def __post_init__(self) -> None:
        if (not self.underlying or any(dt.utcoffset() != timedelta(0) for dt in (
                self.event_at, self.available_at, self.expires_at))
                or not self.event_at <= self.available_at < self.expires_at
                or not all(isfinite(x) and x > 0 for x in (self.forward, self.discount))):
            raise ValueError("invalid maturity-specific forward reference")


def read_references(path: Path) -> list[Reference]:
    records = []
    seen = set()
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(Reference.__dataclass_fields__):
            raise ValueError("reference CSV requires underlying,expires_at,event_at,available_at,forward,discount")
        for row in reader:
            try:
                record = Reference(row["underlying"], *(utc_time(row[key]) for key in
                    ("expires_at", "event_at", "available_at")), float(row["forward"]), float(row["discount"]))
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path.name}:{reader.line_num}: {error}") from error
            key = record.underlying, record.expires_at, record.event_at
            if key in seen:
                raise ValueError(f"{path.name}:{reader.line_num}: duplicate reference timestamp")
            seen.add(key)
            records.append(record)
    if not records:
        raise ValueError("empty reference file")
    return records


def joined_chain(quote_file: Path, quote_manifest: Path, reference_file: Path, *,
                 reference_sha256: str, reference_rights: str,
                 decision_at: datetime, age_seconds: float) -> tuple[list[CalibrationQuote], dict]:
    if not isfinite(age_seconds) or age_seconds < 0 or not reference_rights.strip():
        raise ValueError("nonnegative age and reference rights are required")
    if sha256_file(reference_file) != reference_sha256:
        raise ValueError("reference checksum mismatch")
    quotes, provenance = load_quotes(quote_file, quote_manifest)
    if sha256_file(quote_file) != provenance.file_sha256:
        raise ValueError("quote file changed during import")
    if len({(row.underlying, row.convention) for row in quotes}) != 1:
        raise ValueError("snapshot calibration requires a single underlying and settlement convention")
    eligible_records = as_of(quotes, decision_at, timedelta(seconds=age_seconds))
    selected_events = {(row.instrument_id, row.event_at) for row in eligible_records}
    snapshot_exclusions = dict(unavailable=0, expired=0, stale=0, superseded=0)
    for row in quotes:
        if row.available_at > decision_at:
            snapshot_exclusions["unavailable"] += 1
        elif decision_at >= row.last_trade_at:
            snapshot_exclusions["expired"] += 1
        elif (decision_at - row.event_at).total_seconds() > age_seconds:
            snapshot_exclusions["stale"] += 1
        elif (row.instrument_id, row.event_at) not in selected_events:
            snapshot_exclusions["superseded"] += 1
    references = read_references(reference_file)
    if sha256_file(reference_file) != reference_sha256:
        raise ValueError("reference file changed during import")
    latest = {}
    for row in references:
        if row.available_at > decision_at or (decision_at - row.event_at).total_seconds() > age_seconds:
            continue
        key = (row.underlying, row.expires_at)
        if key not in latest or row.event_at > latest[key].event_at:
            latest[key] = row
    selected = []
    rejected = {"missing_reference": 0, "invalid_premium_band": 0}
    for row in eligible_records:
        matching = latest.get((row.underlying, row.expires_at))
        if matching is None:
            rejected["missing_reference"] += 1
            continue
        years = (row.expires_at - decision_at).total_seconds() / (365 * 86400)
        try:
            selected.append(CalibrationQuote(years, row.strike, matching.forward, matching.discount,
                                             row.right, row.bid, row.ask))
        except ValueError:
            rejected["invalid_premium_band"] += 1
    return selected, {"decision_at": decision_at.isoformat(), "observed_rows": len(quotes),
                      "available_contracts": len(eligible_records), "accepted": len(selected),
                      "snapshot_exclusions": snapshot_exclusions,
                      "underlying": quotes[0].underlying, "settlement_convention": quotes[0].convention,
                      "rejected": rejected, "quote_provenance": asdict(provenance),
                      "reference_sha256": reference_sha256, "reference_rights": reference_rights}


def controlled_quotes() -> tuple[list[CalibrationQuote], list[CalibrationQuote]]:
    training, withheld = [], []
    for years in (.09, .32, .9):
        forward, discount = 100 * exp(.012 * years), exp(-.025 * years)
        for i, factor in enumerate((.80, .86, .91, .96, 1., 1.04, 1.09, 1.15, 1.22)):
            right = Right.PUT if factor < 1 else Right.CALL
            draft = CalibrationQuote(years, forward * factor, forward, discount, right, 0, 1)
            premium = scalar_quote_price(draft, TRUTH)
            q = CalibrationQuote(years, draft.strike, forward, discount, right,
                                 max(0, premium - .035), premium + .035)
            (withheld if i in (1, 4, 7) else training).append(q)
    return training, withheld


def compare_models(training: Sequence[CalibrationQuote], withheld: Sequence[CalibrationQuote] = (), *,
                   optional_heston: bool = False) -> dict:
    if optional_heston and not has_heston_coverage(training):
        heston = HestonFit(None, None, None, (), ({"unavailable": "insufficient strike and maturity coverage"},))
    else:
        heston = fit_heston(training)
    surface = fit_ssvi(training)
    flat = fit_ssvi(training, flat=True)
    rows = []
    verification_gaps = []
    for subset, quotes in (("training", training), ("withheld", withheld)):
        if not quotes:
            continue
        if heston.parameters:
            adaptive = [scalar_quote_price(q, heston.parameters) for q in quotes]
            estimated = HestonGrid(quotes).price(heston.parameters)
            verification_gaps.extend(abs(p - a) for p, a in zip(estimated, adaptive, strict=True))
        else:
            adaptive = [None] * len(quotes)
        for q, premium in zip(quotes, adaptive, strict=True):
            rows.append({**asdict(q), "subset": subset, "heston": premium,
                         "ssvi": model_premium(surface.surface, q) if surface.surface else None,
                         "flat": model_premium(flat.surface, q) if flat.surface else None})
    scores = {}
    for subset in {row["subset"] for row in rows}:
        scores[subset] = {}
        for model in ("heston", "ssvi", "flat"):
            model_rows = [r for r in rows if r["subset"] == subset and r[model] is not None]
            if model_rows:
                scores[subset][model] = {
                    "rmse_points": float(np.sqrt(np.mean([(r[model] - (r["bid"] + r["ask"]) / 2)**2
                                                           for r in model_rows]))),
                    "inside_band": sum(r["bid"] <= r[model] <= r["ask"] for r in model_rows),
                    "count": len(model_rows),
                }
    return {"scores": scores, "heston": asdict(heston), "ssvi": asdict(surface), "flat": asdict(flat),
            "max_numerical_gap_points": float(max(verification_gaps)) if verification_gaps else None,
            "prices": rows}


def evaluate_snapshot(quotes: Sequence[CalibrationQuote]) -> dict:
    """Fit one cut, withholding whole strike buckets without deleting sparse maturities."""
    strikes_by_maturity: dict[float, set[float]] = {}
    for quote in quotes:
        strikes_by_maturity.setdefault(quote.years, set()).add(quote.strike)
    holdout = {
        (years, strike)
        for years, strikes in strikes_by_maturity.items() if len(strikes) >= 5
        for strike in sorted(strikes)[2:-1:5]
    }
    sparse_maturities = {years for years, strikes in strikes_by_maturity.items() if len(strikes) < 3}
    supported = [quote for quote in quotes if quote.years not in sparse_maturities]
    training, withheld = [], []
    for quote in supported:
        partition = withheld if (quote.years, quote.strike) in holdout else training
        partition.append(quote)
    result = compare_models(training, withheld, optional_heston=True)
    result["snapshot_diagnostics"] = {
        "holdout_rule": "Hold out strikes 3, 8, 13, ... except the highest at maturities with at least five strikes. Calls and puts at a strike stay together.",
        "maturities": [
            {"years": years, "strikes": len(strikes),
             "withheld_strikes": sum((years, strike) in holdout for strike in strikes),
             "excluded_from_fit": years in sparse_maturities}
            for years, strikes in sorted(strikes_by_maturity.items())
        ],
        "quote_band_coverage": {
            subset: {model: score["inside_band"] / score["count"] for model, score in models.items()}
            for subset, models in result["scores"].items()
        },
    }
    fitted = result["ssvi"]["surface"]
    if fitted is not None:
        surface = Surface(**fitted)
        maturities = np.linspace(surface.maturities[0], surface.maturities[-1], 41)
        normalized_strikes = np.exp(np.linspace(-0.4, 0.4, 81))
        calls = np.array([
            [forward_price(EuropeanOption(float(strike), float(years), Right.CALL), 1, 1,
                           surface.implied_vol(float(years), float(np.log(strike))))
             for strike in normalized_strikes]
            for years in maturities
        ])
        slopes = np.diff(calls, axis=1) / np.diff(normalized_strikes)
        refit = fit_ssvi(supported) if withheld else None
        result["snapshot_diagnostics"].update({
            "grid": {"maturities": 41, "strikes": 81, "log_forward_moneyness": [-0.4, 0.4],
                     "units": "premium divided by discounted forward",
                     "max_call_increase_across_strike": float(max(0., np.diff(calls, axis=1).max())),
                     "max_call_slope_drop": float(max(0., -np.diff(slopes, axis=1).min())),
                     "max_call_decrease_across_maturity": float(max(0., -np.diff(calls, axis=0).min()))},
            "all_strikes_ssvi_refit": asdict(refit) if refit else None,
            "holdout_refit_max_abs_theta_shift": (max(abs(a - b) for a, b in
                zip(surface.theta, refit.surface.theta, strict=True))
                if refit and refit.surface else None),
        })
    return result
