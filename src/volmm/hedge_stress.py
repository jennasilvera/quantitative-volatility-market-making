"""Paired discrete hedges for a fixed short-volatility option portfolio."""

from dataclasses import asdict, dataclass
import json
from math import ceil, floor, isclose, isfinite
from pathlib import Path

import numpy as np

from .expiry import Contract, PortfolioLedger, TICKS_PER_POINT
from .jump_marks import jump_price_delta
from .portfolio_paths import _option_marks
from .portfolio_study import empirical_tail
from .pricing import Right
from .quotes import sha256_file

REGIMES = ("constant", "stochastic_vol", "jump", "joint_stress")
HEDGES = ("every_step", "periodic", "fixed_band", "cost_band")
MODELS = ("diffusion", "jump_aware")
NORMAL_HALF_SPREAD = .025
STEP_YEARS = 1 / (252 * 8)
OPTION_QUANTITIES = (-2, -2, 1, 1)
OPTION_FEE = 65
HEDGE_FEE = 25


@dataclass(frozen=True, slots=True)
class HedgeStressConfig:
    seed: int
    paths: int
    steps: int
    periodic_steps: int
    delta_band_usd_per_point: float
    bootstrap_draws: int

    def __post_init__(self) -> None:
        integers = self.seed, self.paths, self.steps, self.periodic_steps, self.bootstrap_draws
        if (any(type(value) is not int or value < 0 for value in integers) or self.paths < 2
                or not 1 < self.periodic_steps <= self.steps < 12 * 8 or self.bootstrap_draws < 100
                or not isfinite(self.delta_band_usd_per_point) or self.delta_band_usd_per_point <= 0):
            raise ValueError("invalid hedge stress sample, horizon or policy band")


def option_book() -> tuple[Contract, ...]:
    return (
        Contract("front_call", 100, Right.CALL, 10000, 96, 96),
        Contract("front_put", 100, Right.PUT, 10000, 96, 96),
        Contract("back_put", 100, Right.PUT, 9500, 192, 192),
        Contract("back_call", 100, Right.CALL, 10500, 192, 192),
        Contract("linear_hedge", 5),
    )


def path_markets(config: HedgeStressConfig, regime: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if regime not in REGIMES:
        raise ValueError("unknown hedge stress scenario")
    rng = np.random.default_rng(config.seed)
    shock, volatility = rng.normal(size=(2, config.paths, config.steps))
    vol = np.full((config.paths, config.steps + 1), .22)
    jump_at = config.steps // 2
    log_spot = np.zeros_like(vol)
    for step in range(1, config.steps + 1):
        prior = vol[:, step - 1]
        log_spot[:, step] = log_spot[:, step - 1] + prior * np.sqrt(STEP_YEARS) * shock[:, step - 1] - .5 * prior**2 * STEP_YEARS
        if regime != "constant":
            vol[:, step] = np.clip(prior + .07 * (.22 - prior) + .007 * volatility[:, step - 1], .08, .75)
        if step == jump_at and regime in {"jump", "joint_stress"}:
            log_spot[:, step] -= .10
            vol[:, step] = np.clip(vol[:, step] + .18, .08, .75)
    spread = np.full(config.steps + 1, NORMAL_HALF_SPREAD)
    if regime == "joint_stress":
        spread[jump_at:] = .20
    return 100 * np.exp(log_spot), vol, spread


def model_marks(spot: np.ndarray, vol: np.ndarray, regime: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    steps = np.arange(spot.shape[-1])
    marks, diffusion, jump = [], [], []
    intensity = 0. if regime == "constant" else 2.4
    for contract in option_book()[:-1]:
        years = (contract.expiry_step - steps) * STEP_YEARS
        price, delta = jump_price_delta(spot, vol, years, contract.strike, contract.right, intensity, -.09, .12)
        plain = _option_marks(spot, vol, years, contract.strike, 1 if contract.right is Right.CALL else -1)
        marks.append(price)
        diffusion.append(plain[1])
        jump.append(delta)
    return np.stack(marks, axis=-1), {
        "diffusion": np.stack(diffusion, axis=-1),
        "jump_aware": np.stack(jump, axis=-1),
    }


def portfolio_hedge(config: HedgeStressConfig, spot: np.ndarray, marks: np.ndarray,
                    deltas: np.ndarray, spread: np.ndarray, hedge: str, *, trace: bool = False) -> dict:
    if hedge not in {"unhedged", *HEDGES}:
        raise ValueError("unknown hedge rule")
    contracts = option_book()
    options, linear = contracts[:-1], contracts[-1]
    size = len(options)
    length = config.steps + 1
    if (spot.shape != (length,) or spread.shape != (length,) or marks.shape != (length, size)
            or deltas.shape != marks.shape or not np.all(np.isfinite(spot) & (spot > 0))
            or not np.all(np.isfinite(spread) & (spread >= 0)) or not np.all(np.isfinite(marks) & (marks >= 0))
            or not np.all(np.isfinite(deltas) & (abs(deltas) <= 1 + 1e-12))):
        raise ValueError("hedge path shapes, levels or deltas are invalid")

    book = PortfolioLedger(contracts)
    unit_options = np.asarray([q * c.multiplier for q, c in zip(OPTION_QUANTITIES, options, strict=True)])
    limit = ceil(sum(abs(unit_options)) / linear.multiplier)
    hedge_cross = option_cross = hedge_carry = option_carry = option_fees = hedge_fees = 0.
    turnover = 0
    peak = max_drawdown = shock_mark_change = 0.
    snapshots = []

    def execute(step: int, contract: Contract, quantity: int, mid: float, half_spread: float, fee: int, kind: str):
        if not quantity:
            return 0.
        price = ceil(TICKS_PER_POINT * (mid + half_spread)) if quantity > 0 else max(
            0, floor(TICKS_PER_POINT * (mid - half_spread))
        )
        posting = book.trade(f"stress-{len(book.postings) + 1}", step, contract.symbol, quantity, price,
                             abs(quantity) * fee, limit, kind=kind)
        return quantity * (posting.unit_cents / 100 - mid * contract.multiplier)

    for step in range(length):
        midpoint, half_cost = float(spot[step]), float(spread[step])
        held = book.positions[linear.symbol]
        if step:
            move = float(spot[step] - spot[step - 1])
            option_move = float(unit_options @ (marks[step] - marks[step - 1]))
            hedge_move = held * linear.multiplier * move
            option_carry += option_move
            hedge_carry += hedge_move
            if step == config.steps // 2:
                shock_mark_change = option_move + hedge_move

        if step in (0, config.steps):
            side = 1 if step == 0 else -1
            for contract, qty, mark in zip(options, OPTION_QUANTITIES, marks[step], strict=True):
                option_cross += execute(step, contract, side * qty, float(mark), .10, OPTION_FEE,
                                        "trade" if step == 0 else "liquidation")
                option_fees += abs(qty) * OPTION_FEE / 100

        model_delta = float(unit_options @ deltas[step])
        residual = model_delta + held * linear.multiplier
        band = config.delta_band_usd_per_point
        if hedge == "cost_band":
            band *= max(1, half_cost / NORMAL_HALF_SPREAD)
        target = held
        if step == config.steps:
            target = 0
        elif (step == 0 and hedge != "unhedged" or hedge == "every_step"
              or hedge == "periodic" and step % config.periodic_steps == 0
              or hedge in {"fixed_band", "cost_band"} and abs(residual) > band):
            target = round(-model_delta / linear.multiplier)
        change = target - held
        hedge_cross += execute(step, linear, change, midpoint, half_cost, HEDGE_FEE,
                               "liquidation" if step == config.steps else "hedge")
        turnover += abs(change)
        hedge_fees += abs(change) * HEDGE_FEE / 100

        equity = book.cash_cents / 100 + target * midpoint * linear.multiplier
        if step < config.steps:
            equity += float(unit_options @ marks[step])
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
        if trace:
            snapshots.append({
                "step": step, "spot": midpoint, "hedge_before": held, "hedge_after": target,
                "hedge_spread_points": half_cost, "model_delta_usd_per_point": model_delta,
                "pre_trade_residual_usd_per_point": residual, "band_usd_per_point": band,
                "marked_equity_usd": equity,
            })

    book.audit_totals()
    net = book.cash_cents / 100
    if (any(book.positions.values()) or not isclose(net, option_carry + hedge_carry - option_cross - hedge_cross
                                                   - option_fees - hedge_fees, abs_tol=1e-8)):
        raise ArithmeticError("hedge stress ledger and independent cash attribution disagree")
    result = {
        "net_pnl_usd": net, "option_mark_carry_usd": option_carry, "linear_hedge_carry_usd": hedge_carry,
        "option_crossing_usd": option_cross, "linear_crossing_usd": hedge_cross,
        "option_fees_usd": option_fees, "linear_fees_usd": hedge_fees, "hedge_turnover_contracts": turnover,
        "max_drawdown_usd": max_drawdown, "midpoint_prehedge_mark_change_usd": shock_mark_change,
    }
    if trace:
        result["ledger"] = [asdict(posting) for posting in book.postings]
        result["snapshots"] = snapshots
    return result


def summary(rows: list[dict]) -> dict:
    pnl = np.asarray([row["net_pnl_usd"] for row in rows])
    var, es = empirical_tail(pnl)
    numbers = {field: float(np.mean([row[field] for row in rows]))
               for field in rows[0] if field not in {"ledger", "snapshots"}}
    return {"paths": len(pnl), "value_at_risk_95_usd": var, "expected_shortfall_95_usd": es,
            "pnl_std_usd": float(pnl.std(ddof=1)), **{f"mean_{key}": v for key, v in numbers.items()}}


def pair(left: list[dict], right: list[dict], config: HedgeStressConfig) -> dict:
    a = np.asarray([r["net_pnl_usd"] for r in left])
    b = np.asarray([r["net_pnl_usd"] for r in right])
    indices = np.random.default_rng(config.seed + 61).integers(0, len(a), (config.bootstrap_draws, len(a)))
    mean_difference = (a[indices] - b[indices]).mean(axis=1)
    whole, fractional = divmod(len(a), 20)

    def bootstrap_shortfall(values: np.ndarray) -> np.ndarray:
        pnl = np.sort(values[indices], axis=1)
        return -(pnl[:, :whole].sum(axis=1) + fractional / 20 * pnl[:, whole]) / (len(a) / 20)

    tail_difference = bootstrap_shortfall(a) - bootstrap_shortfall(b)
    return {
        "mean_net_pnl_difference_usd": float((a - b).mean()),
        "mean_net_pnl_ci95_usd": np.quantile(mean_difference, [.025, .975]).tolist(),
        "expected_shortfall_difference_usd": empirical_tail(a)[1] - empirical_tail(b)[1],
        "expected_shortfall_ci95_usd": np.quantile(tail_difference, [.025, .975]).tolist(),
    }


def experiment(config: HedgeStressConfig) -> dict:
    cells, comparisons, examples = {}, {}, {}
    for regime in REGIMES:
        spot, vol, spread = path_markets(config, regime)
        marks, delta = model_marks(spot, vol, regime)
        keys = [("diffusion", "unhedged")] + [(model, rule) for model in MODELS for rule in HEDGES]
        buckets = {f"{model}/{rule}": [] for model, rule in keys}
        for i, trajectory in enumerate(spot):
            for model, rule in keys:
                name = f"{model}/{rule}"
                retain = i == 0 and name in {"diffusion/unhedged", "jump_aware/every_step", "jump_aware/cost_band"}
                result = portfolio_hedge(config, trajectory, marks[i], delta[model][i], spread, rule, trace=retain)
                buckets[name].append(result)
                if retain:
                    examples[f"{regime}/{name}"] = result
        cells[regime] = {name: summary(rows) for name, rows in buckets.items()}
        comparisons[regime] = {
            "cost_band_minus_every_step": pair(buckets["jump_aware/cost_band"], buckets["jump_aware/every_step"], config),
            "jump_delta_minus_diffusion_delta": pair(buckets["jump_aware/every_step"], buckets["diffusion/every_step"], config),
        }
    return {
        "classification": "D",
        "scope": "Paired synthetic discrete hedge study on a fixed short-volatility option book",
        "config": asdict(config),
        "contracts": [asdict(contract) for contract in option_book()],
        "opening_option_quantities": list(OPTION_QUANTITIES),
        "years_per_step": STEP_YEARS,
        "cells": cells,
        "paired_comparisons": comparisons,
        "reference_paths": examples,
    }


def run_hedge_stress(config_file: Path) -> dict:
    digest = sha256_file(config_file)
    config = HedgeStressConfig(**json.loads(config_file.read_text(encoding="utf-8")))
    if sha256_file(config_file) != digest:
        raise ValueError("hedge stress configuration changed during import")
    return {"config_sha256": digest, **experiment(config)}
