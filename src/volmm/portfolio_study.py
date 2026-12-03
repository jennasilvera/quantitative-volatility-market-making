"""Versioned synthetic portfolio study and reproducible paired analysis."""

import json
import logging
import platform
import sys
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from math import ceil, isfinite
from pathlib import Path

import numpy as np

from .portfolio_paths import PortfolioPath, generate_portfolio_paths, reference_contracts
from .portfolio_simulation import PortfolioRules, simulate_portfolio
from .quote_policies import POLICIES
from .quotes import sha256_file
from .research import _csv, _json, _paired_difference, _source_state
from .simulation import ExecutionModel, REGIMES

MODELS = {"conservative": ExecutionModel(2, 2, .55), "higher_access": ExecutionModel(1, 1, 1.)}
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StudyConfig:
    seed: int
    paths: int
    steps: int
    bootstrap_repetitions: int
    risk_horizon_steps: int
    vol_shock_per_sqrt_step: float
    rules: PortfolioRules

    def __post_init__(self) -> None:
        if (any(type(value) is not int for value in (
                self.seed, self.paths, self.steps, self.bootstrap_repetitions, self.risk_horizon_steps))
                or self.seed < 0 or self.paths < 20 or not 24 <= self.steps <= 500
                or self.bootstrap_repetitions < 200 or not 1 <= self.risk_horizon_steps <= self.steps
                or self.rules.hedge_frequency >= self.steps
                or not isfinite(self.vol_shock_per_sqrt_step) or self.vol_shock_per_sqrt_step <= 0):
            raise ValueError("invalid portfolio study parameters")

    @classmethod
    def read(cls, config_bytes: bytes) -> "StudyConfig":
        values = json.loads(config_bytes)
        if values.pop("schema_version") != 1:
            raise ValueError("unsupported portfolio configuration schema")
        rules = PortfolioRules(**{f.name: values.pop(f.name) for f in fields(PortfolioRules)})
        return cls(**values, rules=rules)


def empirical_tail(pnl: np.ndarray) -> tuple[float, float]:
    descending_loss = np.sort(-pnl)[::-1]
    total = len(pnl)
    # At 95% confidence each observation contributes 1/n probability mass.
    whole, remainder = divmod(total, 20)
    var = descending_loss[total - ceil(0.95 * total)]
    es = (descending_loss[:whole].sum() + remainder / 20 * descending_loss[whole]) / (total / 20)
    return float(var), float(es)


def _summarize(rows: list[dict]) -> dict:
    pnl = np.array([row["net_pnl"] for row in rows])
    var, es = empirical_tail(pnl)
    total_volume = sum(row["option_volume"] for row in rows)
    active = sum(row["active_quote_sides"] for row in rows)
    metrics = ("gross_pnl", "net_pnl", "max_drawdown", "mean_abs_inventory", "option_volume",
               "hedge_turnover", "settlement_contracts", "fees", "hedge_slippage", "liquidation_slippage",
               "expiry_revaluation", "settlement_cash_usd", "spread_capture")
    return {
        "paths": len(rows), **{f"mean_{key}": float(np.mean([r[key] for r in rows])) for key in metrics},
        "pnl_std": float(pnl.std(ddof=1)), "var_95_loss": var, "es_95_loss": es,
        "peak_filled_inventory": max(row["peak_abs_inventory"] for row in rows),
        "peak_reserved_inventory": max(row["peak_reserved_inventory"] for row in rows),
        "fill_events_per_active_side_interval": sum(row["fill_events"] for row in rows) / active if active else None,
        "markout_per_option_contract_usd": sum(row["markout_dollars"] for row in rows) / total_volume
        if total_volume else None,
    }


def _path_hash(paths: list[PortfolioPath]) -> str:
    digest = sha256()
    for path in paths:
        for field in fields(path):
            value = getattr(path, field.name)
            if field.name == "fixes":
                digest.update(json.dumps([asdict(fix) for fix in value], sort_keys=True).encode())
            else:
                digest.update(json.dumps(value.shape).encode())
                digest.update(np.asarray(value, dtype="<f8", order="C").tobytes())
    return digest.hexdigest()


def _study(output: Path, config: StudyConfig) -> dict:
    cells, records, comparisons = [], [], []
    data_hashes = {}
    inference = np.random.default_rng(np.random.SeedSequence([config.seed, 371]))
    for regime in REGIMES:
        LOGGER.info("Portfolio study regime: %s", regime)
        paths = generate_portfolio_paths(config.seed, config.paths, config.steps, regime,
                                         risk_steps=config.risk_horizon_steps,
                                         vol_shock=config.vol_shock_per_sqrt_step)
        data_hashes[regime] = _path_hash(paths)
        for execution, model in MODELS.items():
            groups: dict[tuple[str, str], list[dict]] = {}
            designs = [(policy, "periodic") for policy in POLICIES]
            if regime == "baseline" and execution == "conservative":
                designs.extend(("cara_markout", hedge) for hedge in ("none", "threshold"))
            for policy, hedge in designs:
                rows = []
                for index, path in enumerate(paths):
                    trace = [] if (index == 0 and regime == "baseline"
                                   and execution == "conservative" and hedge == "periodic") else None
                    result = simulate_portfolio(path, config.rules, model, regime, policy, hedge, trace=trace)
                    rows.append({"regime": regime, "execution": execution, "policy": policy,
                                 "hedge": hedge, "path": index, **asdict(result)})
                    if trace is not None:
                        with (output / f"portfolio_trace_{policy}.jsonl").open("w", encoding="utf-8") as file:
                            file.writelines(json.dumps(event, sort_keys=True, allow_nan=False) + "\n"
                                            for event in trace)
                records.extend(rows)
                groups[policy, hedge] = rows
                cells.append({"regime": regime, "execution": execution, "policy": policy, "hedge": hedge,
                              **_summarize(rows)})
            pairs = [(("inventory", "periodic"), ("cara", "periodic")),
                     (("symmetric", "periodic"), ("markout", "periodic")),
                     (("cara", "periodic"), ("greek", "periodic")),
                     (("cara", "periodic"), ("cara_markout", "periodic")),
                     (("markout", "periodic"), ("cara_markout", "periodic"))]
            if regime == "baseline" and execution == "conservative":
                pairs.extend((("cara_markout", "periodic"), ("cara_markout", hedge))
                             for hedge in ("none", "threshold"))
            for (left, h1), (right, h2) in pairs:
                for metric in ("net_pnl", "max_drawdown", "mean_abs_inventory"):
                    a, b = (np.asarray([row[metric] for row in groups[key]])
                            for key in ((left, h1), (right, h2)))
                    comparisons.append({"regime": regime, "execution": execution, "left": left,
                                        "right": right, "hedge_left": h1, "hedge_right": h2,
                                        "metric": metric, **_paired_difference(a, b, config.bootstrap_repetitions,
                                                                               inference)})
    _json(output / "portfolio_inputs.json", {"generator": "seeded_synthetic_portfolio_v1",
                                               "hash_by_regime": data_hashes})
    _csv(output / "portfolio_paths.csv", records)
    primary = next(row for row in comparisons if row["regime"] == "baseline"
                   and row["execution"] == "conservative" and row["left"] == "inventory"
                   and row["right"] == "cara" and row["metric"] == "max_drawdown")
    summary = {
        "classification": "D", "protocol": "docs/PORTFOLIO_PROTOCOL.md", "paths_per_cell": config.paths,
        "total_sessions": len(records), "primary": primary,
        "target_met": primary["mean"] <= -10 and primary["upper_95"] < 0,
        "cells": cells, "paired_differences": comparisons,
    }
    _json(output / "portfolio_summary.json", summary)
    return summary


def run_portfolio(config_file: Path, output: Path, command: list[str]) -> dict:
    payload = config_file.read_bytes()
    config = StudyConfig.read(payload)
    source = _source_state()
    output.mkdir(parents=True, exist_ok=False)
    start = datetime.now(timezone.utc)
    config_hash = sha256(payload).hexdigest()
    run_id = sha256(f"portfolio:{source['commit']}:{config_hash}:{start.isoformat()}".encode()).hexdigest()[:20]
    manifest = {
        "run_id": run_id, "study": "synthetic_portfolio_v1", "status": "running", "classification": "D",
        "source": source, "config_sha256": config_hash, "seed": config.seed,
        "started_at_utc": start.isoformat(), "platform": platform.platform(), "python": sys.version,
        "versions": {name: version(name) for name in ("numpy", "scipy", "volmm-research")},
        "execution_command": command,
    }
    (output / "config.json").write_bytes(payload)
    _json(output / "manifest.json", manifest)
    try:
        _json(output / "contracts.json", [asdict(contract) for contract in reference_contracts(config.steps)])
        summary = _study(output, config)
        manifest.update(status="completed", summary={"target_met": summary["target_met"],
                                                      "total_sessions": summary["total_sessions"]})
    except BaseException as error:
        manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        failure=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["artifacts"] = {path.name: sha256_file(path) for path in sorted(output.iterdir())
                                 if path.is_file() and path.name != "manifest.json"}
        temporary = output / "manifest.json.tmp"
        _json(temporary, manifest)
        temporary.replace(output / "manifest.json")
    return manifest
