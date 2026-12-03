"""Synthetic shared market paths and contemporaneous nonlinear risk scenarios."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.special import ndtr

from .expiry import Contract, SettlementFix
from .pricing import Right
from .simulation import generate_paths

_NODES = np.array([-sqrt(3), 0.0, sqrt(3)])
_WEIGHTS = np.array([1 / 6, 2 / 3, 1 / 6])
_SCENARIO_EARLY = np.repeat(_NODES, 9)
_SCENARIO_LATE = np.tile(np.repeat(_NODES, 3), 3)
_SCENARIO_VOL = np.tile(_NODES, 9)
RISK_WEIGHTS = np.einsum("i,j,k->ijk", _WEIGHTS, _WEIGHTS, _WEIGHTS).ravel()
RISK_WEIGHTS.flags.writeable = False


def reference_contracts(steps: int) -> tuple[Contract, ...]:
    expiry = 4 * steps // 5
    return (
        Contract("front_call", 100, Right.CALL, 10000, expiry - 2, expiry),
        Contract("front_put", 100, Right.PUT, 10000, expiry - 2, expiry),
        Contract("long_call", 100, Right.CALL, 10100, steps * 30, steps * 30),
        Contract("long_put", 100, Right.PUT, 9900, steps * 30, steps * 30),
        Contract("hedge", 5),
    )


@dataclass(frozen=True, slots=True)
class PortfolioPath:
    spot: np.ndarray
    vol: np.ndarray
    marks: np.ndarray
    deltas: np.ndarray
    gammas: np.ndarray
    vegas: np.ndarray
    thetas: np.ndarray
    fill_draws: np.ndarray
    size_draws: np.ndarray
    flow_sign: np.ndarray
    full_changes: np.ndarray
    greek_covariance: np.ndarray
    fixes: tuple[SettlementFix, ...]


def _option_marks(
    spot: np.ndarray, vol: np.ndarray, years: np.ndarray, strike: float, sign: int,
) -> tuple[np.ndarray, ...]:
    root = np.sqrt(np.maximum(years, 0.0))
    width = vol * root
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(spot / strike) / width + width / 2
        d2 = d1 - width
        density = np.exp(-d1**2 / 2) / sqrt(2 * np.pi)
        delta = sign * ndtr(sign * d1)
        price = np.maximum(sign * (spot * ndtr(sign * d1) - strike * ndtr(sign * d2)), 0.0)
        gamma = density / (spot * width)
        vega = spot * density * root
        theta = -spot * density * vol / (2 * root)
    return (np.where(years > 0, price, np.maximum(sign * (spot - strike), 0.0)), *(
        np.where(years > 0, value, 0.0) for value in (delta, gamma, vega, theta)
    ))


def generate_portfolio_paths(
    seed: int, count: int, steps: int, regime: str, *, risk_steps: int, vol_shock: float,
) -> list[PortfolioPath]:
    contracts = reference_contracts(steps)
    options = contracts[:-1]
    base = generate_paths(seed, count, steps, regime)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 921]))
    fill, size = rng.random((2, count, steps, len(options), 2))
    fixing_noise = rng.normal(0, 0.02, size=count)
    dt = 1 / (252 * steps)
    timeline = np.arange(steps + 1)
    front_expiry = options[0].expiry_step
    early_horizon = np.clip(front_expiry - timeline, 0, risk_steps)
    early_change = np.sqrt(early_horizon[:, None] * dt) * _SCENARIO_EARLY
    full_change = early_change + np.sqrt((risk_steps - early_horizon[:, None]) * dt) * _SCENARIO_LATE
    output = []
    for path_id, path in enumerate(base):
        mark, delta, gamma, vega, theta = (
            np.empty((steps + 1, len(options))) for _ in range(5)
        )
        full = np.zeros((steps + 1, len(RISK_WEIGHTS), len(contracts)))
        greek_changes = np.zeros_like(full)
        for idx, instrument in enumerate(options):
            expiry = instrument.expiry_step
            sign = 1 if instrument.right is Right.CALL else -1
            years = (expiry - timeline) * dt
            values = _option_marks(path.spot, path.vol, years, instrument.strike, sign)
            for target, results in zip((mark, delta, gamma, vega, theta), values, strict=True):
                target[:, idx] = results
            if expiry <= steps:
                # Hold the last pre-expiry mid until an official synthetic value arrives.
                mark[expiry:, idx] = mark[expiry - 1, idx]
            horizon = early_horizon if expiry == front_expiry else np.full(steps + 1, risk_steps)
            brownian_move = early_change if expiry == front_expiry else full_change
            proposed_spot = path.spot[:, None] * np.exp(path.vol[:, None] * brownian_move)
            proposed_vol = np.clip(path.vol[:, None] + vol_shock * np.sqrt(horizon[:, None])
                                   * _SCENARIO_VOL, 0.02, 1.0)
            difference = proposed_spot - path.spot[:, None]
            # Time to horizon is expressed in steps before conversion to year fractions.
            repriced = _option_marks(proposed_spot, proposed_vol, ((expiry - timeline - horizon) * dt)[:, None],
                                     instrument.strike, sign)[0]
            changes = instrument.multiplier * (repriced - mark[:, idx, None])
            full[:, :, idx] = np.where(years[:, None] > 0, changes, 0)
            greek_changes[:, :, idx] = instrument.multiplier * (
                delta[:, idx, None] * difference + .5 * gamma[:, idx, None] * difference**2
                + vega[:, idx, None] * (proposed_vol - path.vol[:, None])
            )
        hedge_change = contracts[-1].multiplier * path.spot[:, None] * np.expm1(
            path.vol[:, None] * full_change
        )
        full[:, :, -1] = hedge_change
        greek_changes[:, :, -1] = hedge_change
        full -= np.einsum("s,tsi->ti", RISK_WEIGHTS, full)[:, None, :]
        greek_changes -= np.einsum("s,tsi->ti", RISK_WEIGHTS, greek_changes)[:, None, :]
        covariance = np.einsum("s,tsi,tsj->tij", RISK_WEIGHTS, greek_changes, greek_changes)
        fix = SettlementFix(front_expiry, front_expiry + 1,
                            round(100 * (path.spot[front_expiry] + fixing_noise[path_id])),
                            "seeded_synthetic_index_fix_v1")
        mark[fix.visible_step:, :2] = [option.intrinsic_hundredths(fix.index_hundredths) / 100
                                     for option in options[:2]]
        output.append(PortfolioPath(path.spot, path.vol, mark, delta, gamma, vega, theta,
                                    fill[path_id], size[path_id], path.flow_sign, full, covariance, (fix,)))
    return output
