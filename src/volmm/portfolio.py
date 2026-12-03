"""Multiplier-aware exposures and common-spot scenario revaluation."""

from dataclasses import dataclass, fields
from math import isfinite
from typing import Sequence

from .pricing import EuropeanOption, Greeks, Market, bsm, greeks


@dataclass(frozen=True, slots=True)
class Holding:
    option: EuropeanOption
    contracts: int
    multiplier_usd_per_point: float
    vol: float

    def __post_init__(self) -> None:
        if type(self.contracts) is not int:
            raise ValueError("contracts must be a signed integer")
        if not isfinite(self.multiplier_usd_per_point) or self.multiplier_usd_per_point <= 0:
            raise ValueError("multiplier must be positive and finite")
        if not isfinite(self.vol) or self.vol < 0:
            raise ValueError("volatility must be finite and nonnegative")


def mark(holdings: Sequence[Holding], market: Market) -> float:
    return sum(
        position.contracts * position.multiplier_usd_per_point
        * bsm(position.option, market, position.vol)
        for position in holdings
    )


def exposure(holdings: Sequence[Holding], market: Market) -> Greeks:
    totals = {greek.name: 0.0 for greek in fields(Greeks)}
    for position in holdings:
        if position.contracts == 0:
            continue
        single = greeks(position.option, market, position.vol)
        units = position.contracts * position.multiplier_usd_per_point
        for name in totals:
            totals[name] += units * getattr(single, name)
    return Greeks(**totals)


def scenario_pnl(
    holdings: Sequence[Holding], market: Market, *, spot_move: float = 0,
    vol_move: float = 0, skew: float = 0, curvature: float = 0,
    term_tilt: float = 0, rate_move: float = 0,
) -> float:
    from math import log

    stressed = Market(market.spot + spot_move, market.rate + rate_move, market.dividend_yield)
    shocked = []
    for position in holdings:
        option = position.option
        k = log(option.strike / market.forward(option.years))
        shock = vol_move + skew * k + curvature * k**2 + term_tilt * option.years
        shocked.append(Holding(option, position.contracts, position.multiplier_usd_per_point,
                               position.vol + shock))
    return mark(shocked, stressed) - mark(holdings, market)
