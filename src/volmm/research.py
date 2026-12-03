"""Versioned research workflows and auditable result generation."""

import csv
import json
import logging
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from math import exp, isfinite, log
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any, Callable, Sequence

import numpy as np

from .heston import HestonParameters, heston_price
from .pricing import EuropeanOption, Market, Right, bsm, crr, monte_carlo, quadrature
from .quotes import as_of, load_quotes, sha256_file, write_synthetic
from .simulation import REGIMES, ExecutionModel, Policy, generate_paths, simulate
from .surface import CalibrationQuote, fit_ssvi, model_premium, synthetic_chain

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReferenceConfig:
    schema_version: int
    seed: int
    paths: int
    steps: int
    bootstrap_repetitions: int
    inventory_skew_points: float
    half_spread_points: float
    max_inventory: int
    hedge_every_steps: int
    option_fee_usd: float
    hedge_fee_usd: float
    exec_models: dict[str, ExecutionModel]
    regimes: tuple[str, ...]

    def __post_init__(self) -> None:
        ints = (self.schema_version, self.seed, self.paths, self.steps, self.bootstrap_repetitions,
                self.max_inventory, self.hedge_every_steps)
        if any(type(value) is not int for value in ints) or (
            self.schema_version != 1 or self.seed < 0 or self.paths < 20 or self.steps < 20
            or self.bootstrap_repetitions < 200 or not 1 <= self.hedge_every_steps < self.steps
        ):
            raise ValueError("unsupported configuration version, seeds, horizons or sample counts")
        if set(self.exec_models) != {"conservative", "higher_access"} or (
            set(self.regimes) != set(REGIMES) or len(self.regimes) != len(REGIMES)
        ):
            raise ValueError("configuration must specify the two reference fill models and all regimes")
        if any(not isfinite(fee) or fee < 0 or abs(round(fee * 100) - fee * 100) > 1e-9
               for fee in (self.option_fee_usd, self.hedge_fee_usd)):
            raise ValueError("fees must be nonnegative USD amounts in whole cents")
        if not isfinite(self.inventory_skew_points) or self.inventory_skew_points <= 0:
            raise ValueError("inventory-aware policy must specify positive skew")
        self.policy(self.inventory_skew_points, self.hedge_every_steps)

    def policy(self, skew: float, frequency: int) -> Policy:
        return Policy(skew, self.half_spread_points, self.max_inventory, frequency,
                      round(self.option_fee_usd * 100), round(self.hedge_fee_usd * 100))

    @classmethod
    def from_json(cls, payload: bytes) -> "ReferenceConfig":
        config = json.loads(payload)
        config["exec_models"] = {name: ExecutionModel(**parameters)
                                 for name, parameters in config["exec_models"].items()}
        config["regimes"] = tuple(config["regimes"])
        return cls(**config)


def _json(path: Path, values: Any) -> None:
    path.write_text(json.dumps(values, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pricing_study(output: Path, seed: int) -> dict:
    rows = []
    grid = product((75, 90, 100, 110, 125), (0.05, 0.25, 1.0),
                   (0.0, 0.02), (-0.01, 0.04), (0.12, 0.40), Right)
    for strike, maturity, dividend, rate, volatility, right in grid:
        option = EuropeanOption(strike, maturity, right)
        market = Market(100.0, rate, dividend)
        analytical = bsm(option, market, volatility)
        numerical = quadrature(option, market, volatility)
        lattice = crr(option, market, volatility, 1024)
        rows.append({"strike": strike, "years": maturity, "dividend": dividend, "rate": rate,
                     "volatility": volatility, "right": right, "bsm": analytical,
                     "quadrature": numerical, "crr_1024": lattice,
                     "quadrature_abs_error": abs(numerical - analytical),
                     "crr_abs_error": abs(lattice - analytical)})
    _csv(output / "pricing.csv", rows)

    option = EuropeanOption(100, 0.25, Right.CALL)
    market = Market(100, 0.04, 0.02)
    expected = bsm(option, market, 0.20)
    seeds = np.random.SeedSequence([seed, 10]).generate_state(48)
    estimates = [{"seed": int(s), **asdict(monte_carlo(option, market, 0.20, 8192, int(s)))} for s in seeds]
    _csv(output / "monte_carlo.csv", estimates)
    covered = sum(estimate["lower_95"] <= expected <= estimate["upper_95"] for estimate in estimates)

    comparisons = []
    heston = HestonParameters(0.04, 1.6, 0.04, 0.35, -0.65)
    for strike, maturity in product((85, 90, 95, 100, 105, 110, 115), (0.10, 0.25, 1.0)):
        contract = EuropeanOption(strike, maturity, Right.CALL)
        price = heston_price(contract, market, heston)
        comparisons.append({"strike": strike, "years": maturity, "heston_premium": price,
                            "bsm_premium": bsm(contract, market, 0.20)})
    _csv(output / "heston_comparison.csv", comparisons)
    quadrature_error = max(row["quadrature_abs_error"] for row in rows)
    crr_error = max(row["crr_abs_error"] for row in rows)
    summary = {"classification": "E", "contracts": len(rows), "max_quadrature_error": quadrature_error,
               "max_crr_error": crr_error, "mc_coverage_count": covered, "mc_sample_size": len(estimates),
               "passed": bool(quadrature_error < 2e-8 and crr_error < 0.05 and covered >= 40)}
    _json(output / "pricing_summary.json", summary)
    return summary


def surface_study(output: Path, seed: int) -> dict:
    path, provenance_file = output / "synthetic_quotes.csv", output / "source_manifest.json"
    write_synthetic(path, provenance_file, synthetic_chain(seed), seed)
    rows, _ = load_quotes(path, provenance_file)
    snapshot_at = max(q.available_at for q in rows)
    rows = as_of(rows, snapshot_at, timedelta(seconds=5))
    quotes = []
    for row in rows:
        years = (row.expires_at - row.event_at).total_seconds() / (365 * 24 * 3600)
        quotes.append(CalibrationQuote(years, row.strike, 100.0, exp(-0.02 * years),
                                       row.right, row.bid, row.ask))

    fits, residuals = {}, []
    for label, fit_quotes in (
        ("all", quotes),
        ("central", [q for q in quotes if 92 <= q.strike <= 108]),
        ("narrow", [q for q in quotes if q.strike in (98, 100, 102)]),
    ):
        for method in ("ssvi", "flat"):
            fitted = fit_ssvi(fit_quotes, flat=method == "flat")
            fits[f"{label}_{method}"] = asdict(fitted)
            if fitted.surface is None:
                continue
            for quote in quotes:
                premium = model_premium(fitted.surface, quote)
                distance = max(quote.bid - premium, premium - quote.ask, 0.0)
                scaled = distance / max((quote.ask - quote.bid) / 2, 0.01)
                residuals.append({"fit_sample": label, "model": method, "years": quote.years,
                                  "strike": quote.strike, "right": quote.right,
                                  "log_forward_moneyness": log(quote.strike / quote.forward),
                                  "bid": quote.bid, "ask": quote.ask, "fitted": premium,
                                  "sampled": quote in fit_quotes, "in_band": distance <= 1e-10,
                                  "scaled_outside_squared": scaled**2})
    _json(output / "surface_fits.json", fits)
    if residuals:
        _csv(output / "surface_residuals.csv", residuals)
    groups = []
    for sample, model, evaluated_in_fit in product(("all", "central", "narrow"), ("ssvi", "flat"), (True, False)):
        selected = [r for r in residuals if r["fit_sample"] == sample and r["model"] == model
                    and r["sampled"] == evaluated_in_fit]
        if selected:
            groups.append({"fit_sample": sample, "model": model, "evaluated_in_fit": evaluated_in_fit,
                           "quotes": len(selected),
                           "band_coverage": sum(r["in_band"] for r in selected) / len(selected),
                           "band_loss": sum(r["scaled_outside_squared"] for r in selected) / len(selected)})
    summary = {"classification": "D", "groups": groups,
               "failed_fits": [name for name, fit in fits.items() if fit["surface"] is None]}
    _json(output / "surface_summary.json", summary)
    return summary


def _paired_difference(left: np.ndarray, right: np.ndarray, repeats: int, rng: np.random.Generator) -> dict:
    change = right - left
    resampled = np.empty(repeats)
    for start in range(0, repeats, 128):
        stop = min(start + 128, repeats)
        indices = rng.integers(0, len(change), size=(stop - start, len(change)))
        resampled[start:stop] = np.mean(change[indices], axis=1)
    lower, upper = np.quantile(resampled, [0.025, 0.975])
    return {"mean": float(np.mean(change)), "lower_95": float(lower), "upper_95": float(upper)}


def execution_study(output: Path, config: ReferenceConfig) -> dict:
    all_rows, cells, differences = [], [], []
    metrics = ("mean_abs_inventory", "net_pnl", "max_drawdown")
    inference = np.random.default_rng(np.random.SeedSequence([config.seed, 50]))
    for regime in config.regimes:
        LOGGER.info("Simulating regime %s", regime)
        # Reuse market and liquidity innovations across regimes, then apply regime-specific shocks.
        paths = generate_paths(config.seed, config.paths, config.steps, regime)
        for name, execution in config.exec_models.items():
            for hedge_label, frequency in (("none", 0), ("periodic", config.hedge_every_steps)):
                samples = {}
                for label, skew in (("symmetric", 0.0), ("inventory_aware", config.inventory_skew_points)):
                    policy = config.policy(skew, frequency)
                    rows = []
                    for index, path in enumerate(paths):
                        trace = [] if (index == 0 and regime == "baseline" and
                                       name == "conservative" and hedge_label == "periodic") else None
                        result = simulate(path, policy, execution, regime, trace=trace)
                        row = {"regime": regime, "execution": name, "hedge": hedge_label,
                               "policy": label, "path": index, **asdict(result)}
                        rows.append(row)
                        if trace is not None:
                            with (output / f"trace_{label}.jsonl").open("w", encoding="utf-8") as file:
                                file.writelines(json.dumps(event, sort_keys=True, allow_nan=False) + "\n"
                                                for event in trace)
                    all_rows.extend(rows)
                    samples[label] = {key: np.asarray([r[key] for r in rows]) for key in metrics}
                    pnls = samples[label]["net_pnl"]
                    tail_count = (len(pnls) + 19) // 20
                    total_volume = sum(r["option_volume"] for r in rows)
                    active_sides = sum(r["active_quote_sides"] for r in rows)
                    cells.append({"regime": regime, "execution": name, "hedge": hedge_label, "policy": label,
                                  "paths": len(rows), "mean_net_pnl": float(pnls.mean()),
                                  "pnl_std": float(pnls.std(ddof=1)),
                                  "expected_shortfall_95_loss": float(-np.sort(pnls)[:tail_count].mean()),
                                  "tail_sample_count": tail_count,
                                  "mean_abs_inventory": float(samples[label]["mean_abs_inventory"].mean()),
                                  "mean_max_drawdown": float(samples[label]["max_drawdown"].mean()),
                                  "peak_inventory": max(r["peak_abs_inventory"] for r in rows),
                                  "mean_hedge_turnover": sum(r["hedge_turnover"] for r in rows) / len(rows),
                                  "mean_option_volume": total_volume / len(rows),
                                  "fill_events_per_active_side_interval": (
                                      sum(r["fill_events"] for r in rows) / active_sides if active_sides else None),
                                  "mean_markout_per_option_contract": (
                                      sum(r["markout_dollars"] for r in rows) / total_volume if total_volume else None),
                                  "mean_fees": sum(r["fees"] for r in rows) / len(rows)})
                for metric in metrics:
                    estimates = _paired_difference(samples["symmetric"][metric], samples["inventory_aware"][metric],
                                                   config.bootstrap_repetitions, inference)
                    differences.append({"regime": regime, "execution": name, "hedge": hedge_label,
                                        "metric": metric, **estimates})
    _csv(output / "execution_paths.csv", all_rows)
    primary = next(d for d in differences if d["regime"] == "baseline" and d["execution"] == "conservative"
                   and d["hedge"] == "none" and d["metric"] == "mean_abs_inventory")
    sensitivity = next(d for d in differences if d["regime"] == "baseline" and d["execution"] == "higher_access"
                       and d["hedge"] == "none" and d["metric"] == "mean_abs_inventory")
    summary = {"classification": "D", "paths_per_cell": config.paths, "primary": primary,
               "target_met": primary["mean"] <= -0.10 and primary["upper_95"] < 0,
               "point_effect_same_direction": bool(primary["mean"] * sensitivity["mean"] > 0),
               "cells": cells, "paired_differences": differences}
    _json(output / "execution_summary.json", summary)
    return summary


def benchmark() -> dict:
    from resource import RUSAGE_SELF, getrusage

    contract = EuropeanOption(100, 0.25, Right.CALL)
    market = Market(100, 0.04, 0.02)
    path = generate_paths(41, 1, 90, "baseline")[0]
    policy = Policy(0.12, 0.25, 5, 12, 65, 25)
    model = ExecutionModel(2, 2, 0.55)
    results = {}
    workloads: dict[str, tuple[Callable, int]] = {
        "scalar_bsm": (lambda: bsm(contract, market, 0.20), 2000),
        "crr_1024": (lambda: crr(contract, market, 0.20, 1024), 100),
        "synthetic_session_90_steps": (lambda: simulate(path, policy, model, "baseline"), 30),
    }
    for name, (method, size) in workloads.items():
        for _ in range(size):
            method()
        elapsed = []
        for _ in range(9):
            start = perf_counter_ns()
            for _ in range(size):
                method()
            elapsed.append((perf_counter_ns() - start) / size)
        results[name] = {"calls_per_batch": size, "measurement_batches": len(elapsed),
                         "median_nanoseconds_per_call": median(elapsed),
                         "p95_batch_mean_nanoseconds": float(np.quantile(elapsed, 0.95)),
                         "calls_per_second_at_median": 1e9 / median(elapsed)}
    rss = getrusage(RUSAGE_SELF).ru_maxrss
    return {"classification": "E", "platform": platform.platform(), "python": sys.version,
            "cpu": _cpu_name(), "logical_cpus": os.cpu_count(),
            "process_peak_rss_bytes": rss * (1024 if sys.platform.startswith("linux") else 1)
            if sys.platform.startswith(("linux", "darwin")) else None,
            "workloads": results}


def _cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    try:
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _source_state() -> dict:
    def git(*arguments: str) -> str:
        return subprocess.check_output(("git", *arguments), cwd=Path(__file__).resolve().parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "working_tree_clean": not git(
            "status", "--porcelain", "--untracked-files=normal")}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "working_tree_clean": None}


def run_reference(config_file: Path, output: Path, command: list[str]) -> tuple[dict, int]:
    config_bytes = config_file.read_bytes()
    config = ReferenceConfig.from_json(config_bytes)
    source = _source_state()
    output.mkdir(parents=True, exist_ok=False)
    start = datetime.now(timezone.utc)
    config_hash = sha256(config_bytes).hexdigest()
    run_id = sha256(f"{source['commit']}:{config_hash}:{start.isoformat()}".encode()).hexdigest()[:20]
    manifest = {"run_id": run_id, "started_at_utc": start.isoformat(), "status": "running",
                "seed": config.seed, "config_sha256": config_hash, "source": source,
                "python": sys.version, "platform": platform.platform(), "cpu": _cpu_name(),
                "versions": {name: version(name) for name in ("numpy", "scipy", "volmm-research")},
                "execution_command": command}
    (output / "config.json").write_bytes(config_bytes)
    _json(output / "manifest.json", manifest)
    code = 1
    try:
        LOGGER.info("Validating analytical and numerical prices")
        pricing = pricing_study(output, config.seed)
        LOGGER.info("Calibrating synthetic quote surface")
        surface = surface_study(output, config.seed)
        execution = execution_study(output, config)
        LOGGER.info("Measuring computation time")
        _json(output / "benchmarks.json", benchmark())
        manifest.update(status="completed" if pricing["passed"] and not surface["failed_fits"] else "gate_failed",
                        classification={"pricing": "E", "surface": "D", "execution": "D", "benchmark": "E"},
                        summary={"pricing_passed": pricing["passed"], "surface_failed_fits": surface["failed_fits"],
                                 "inventory_target_met": execution["target_met"]})
        code = int(manifest["status"] != "completed")
    except BaseException as error:
        manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        failure=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["artifacts"] = {p.name: sha256_file(p) for p in sorted(output.iterdir())
                                 if p.is_file() and p.name != "manifest.json"}
        manifest["dataset_sha256"] = manifest["artifacts"].get("synthetic_quotes.csv")
        temporary = output / "manifest.json.tmp"
        _json(temporary, manifest)
        temporary.replace(output / "manifest.json")
    return manifest, code
