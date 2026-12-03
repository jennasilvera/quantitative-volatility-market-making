"""European option valuation in premium points and decimal annualized units."""

from dataclasses import dataclass
from enum import StrEnum
from math import erf, exp, expm1, isfinite, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr
from scipy.stats import binom


class Right(StrEnum):
    CALL = "call"
    PUT = "put"


@dataclass(frozen=True, slots=True)
class EuropeanOption:
    strike: float
    years: float
    right: Right

    def __post_init__(self) -> None:
        if not isfinite(self.strike) or self.strike <= 0:
            raise ValueError("strike must be positive and finite")
        if not isfinite(self.years) or self.years < 0:
            raise ValueError("years must be finite and nonnegative")
        if not isinstance(self.right, Right):
            raise ValueError("right must be a Right")

    def intrinsic(self, spot: float) -> float:
        sign = 1 if self.right is Right.CALL else -1
        return max(sign * (spot - self.strike), 0.0)


@dataclass(frozen=True, slots=True)
class Market:
    spot: float
    rate: float
    dividend_yield: float

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.spot, self.rate, self.dividend_yield)):
            raise ValueError("spot, rate and dividend yield must be finite")
        if self.spot <= 0:
            raise ValueError("spot must be strictly positive")

    def discount(self, years: float) -> float:
        return exp(-self.rate * years)

    def forward(self, years: float) -> float:
        return self.spot * exp((self.rate - self.dividend_yield) * years)


def _validate_forward(forward: float, discount: float) -> None:
    if not all(isfinite(value) and value > 0 for value in (forward, discount)):
        raise ValueError("forward and discount must be positive and finite")


def _validate_vol(vol: float) -> None:
    if not isfinite(vol) or vol < 0:
        raise ValueError("volatility must be finite and nonnegative")


def forward_price(option: EuropeanOption, forward: float, discount: float, vol: float) -> float:
    """Price with spot-forward parity and stable out-of-the-money tail evaluation."""
    _validate_forward(forward, discount)
    _validate_vol(vol)
    if option.years == 0.0:
        if discount != 1.0:
            raise ValueError("discount at expiration must be one")
        return option.intrinsic(forward)
    intrinsic = discount * option.intrinsic(forward)
    width = vol * sqrt(option.years)
    if not isfinite(width):
        raise ValueError("total volatility exceeds the numerical domain")
    if width == 0.0:
        return intrinsic
    strike = option.strike
    if forward == strike:
        return discount * forward * erf(width / sqrt(8.0))
    moneyness = (log(forward) - log(strike)) / width
    d1, d2 = moneyness + 0.5 * width, moneyness - 0.5 * width
    if forward < strike:
        lead = log(forward) + log_ndtr(d1)
        trail = log(strike) + log_ndtr(d2)
    else:
        lead = log(strike) + log_ndtr(-d2)
        trail = log(forward) + log_ndtr(-d1)
    time_value = 0.0 if lead == -np.inf else exp(lead) * -expm1(min(0.0, trail - lead))
    return float(intrinsic + discount * time_value)


def bsm(option: EuropeanOption, market: Market, vol: float) -> float:
    return forward_price(option, market.forward(option.years), market.discount(option.years), vol)


def implied_vol(option: EuropeanOption, forward: float, discount: float, price: float) -> float:
    """Invert a premium. The upper bound and expiration have no identifiable finite IV."""
    _validate_forward(forward, discount)
    if not isfinite(price) or option.years == 0:
        raise ValueError("implied volatility requires a finite price and positive maturity")
    lower = discount * option.intrinsic(forward)
    upper = discount * (forward if option.right is Right.CALL else option.strike)
    if price < lower or price >= upper:
        raise ValueError(f"premium outside the invertible price bounds [{lower}, {upper})")
    if price == lower:
        return 0.0
    max_vol = 32.0 / sqrt(option.years)
    return float(brentq(
        lambda vol: forward_price(option, forward, discount, vol) - price,
        0.0, max_vol, xtol=1e-14, rtol=1e-14,
    ))


@dataclass(frozen=True, slots=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    vanna: float
    volga: float


def greeks(option: EuropeanOption, market: Market, vol: float) -> Greeks:
    """Vega and rho are per unit decimal and theta is per year of elapsed time."""
    _validate_vol(vol)
    t = option.years
    if t == 0 or vol == 0:
        raise ValueError("analytical Greeks require positive maturity and volatility")
    spot, strike, rate, yield_ = market.spot, option.strike, market.rate, market.dividend_yield
    width = vol * sqrt(t)
    d1 = (log(spot) - log(strike) + (rate - yield_) * t) / width + width / 2
    d2 = d1 - width
    phi = exp(-0.5 * d1 * d1) / sqrt(2 * pi)
    df, dq = market.discount(t), exp(-yield_ * t)
    sign = 1 if option.right is Right.CALL else -1
    delta = sign * dq * ndtr(sign * d1)
    vega = spot * dq * phi * sqrt(t)
    theta = -spot * dq * phi * vol / (2 * sqrt(t))
    theta += sign * (yield_ * spot * dq * ndtr(sign * d1) - rate * strike * df * ndtr(sign * d2))
    return Greeks(
        float(delta), dq * phi / (spot * width), vega, float(theta),
        float(sign * strike * t * df * ndtr(sign * d2)),
        -dq * phi * d2 / vol, vega * d1 * d2 / vol,
    )


def quadrature(option: EuropeanOption, market: Market, vol: float) -> float:
    """Independently integrate the normal-density-weighted terminal payoff."""
    _validate_vol(vol)
    t = option.years
    if t == 0 or vol == 0:
        return market.discount(t) * option.intrinsic(market.forward(t))
    width = vol * sqrt(t)
    if width > 8:
        raise ValueError("quadrature reference supports total volatility no greater than 8")
    log_location = log(market.spot) + (market.rate - market.dividend_yield) * t - width**2 / 2
    zero_payoff = (log(option.strike) - log_location) / width
    sign = 1 if option.right is Right.CALL else -1
    lower, upper = (max(-40.0, zero_payoff), 40.0) if sign == 1 else (-40.0, min(40.0, zero_payoff))
    if lower >= upper:
        return 0.0

    def integrand(z: float) -> float:
        discounted_strike = option.strike * exp(-0.5 * z * z - market.rate * t)
        relative_move = log_location + width * z - log(option.strike)
        return sign * discounted_strike * expm1(relative_move) / sqrt(2 * pi)

    breakpoints = [point for point in (-12.0, 0.0, width, 12.0) if lower < point < upper]
    value, error = quad(integrand, lower, upper, epsabs=1e-11, epsrel=1e-11,
                        points=sorted(set(breakpoints)))
    if error > max(1e-9, abs(value) * 1e-9):
        raise ArithmeticError("terminal payoff quadrature did not meet its tolerance")
    return float(value)


def crr(option: EuropeanOption, market: Market, vol: float, steps: int) -> float:
    """CRR terminal lattice expectation for a European payoff."""
    _validate_vol(vol)
    if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= 100_000:
        raise ValueError("CRR steps must be an integer between 1 and 100000")
    t = option.years
    if t == 0 or vol == 0:
        return market.discount(t) * option.intrinsic(market.forward(t))
    dt = t / steps
    jump = vol * sqrt(dt)
    if jump > 300 or not -jump < (market.rate - market.dividend_yield) * dt < jump:
        raise ValueError("invalid CRR risk-neutral probability or jump size, increase step count")
    probability = expm1((market.rate - market.dividend_yield) * dt + jump) / expm1(2 * jump)
    terminal_nodes = np.arange(steps + 1)
    logs = log(market.spot) + (2 * terminal_nodes - steps) * jump
    log_weights = binom.logpmf(terminal_nodes, steps, probability) - market.rate * t
    strike_values = np.exp(log(option.strike) + log_weights)
    spot_values = np.exp(logs + log_weights)
    payoff = spot_values - strike_values
    value = np.maximum(payoff if option.right is Right.CALL else -payoff, 0).sum()
    if not np.isfinite(value):
        raise ArithmeticError("CRR price exceeds the numerical domain")
    return float(value)


@dataclass(frozen=True, slots=True)
class MonteCarloEstimate:
    price: float
    standard_error: float
    lower_95: float
    upper_95: float
    independent_pairs: int


def monte_carlo(
    option: EuropeanOption, market: Market, vol: float, pairs: int, seed: int,
) -> MonteCarloEstimate:
    """Treat each antithetic pair, rather than each draw, as one sampling unit."""
    _validate_vol(vol)
    if not isinstance(pairs, int) or isinstance(pairs, bool) or pairs < 2:
        raise ValueError("Monte Carlo requires at least two independent pairs")
    z = np.random.default_rng(seed).normal(size=pairs)
    t = option.years
    width = vol * sqrt(t)
    shifted_spot = market.spot * exp((market.rate - market.dividend_yield) * t - width**2 / 2)
    sign = 1 if option.right is Right.CALL else -1
    endpoints = shifted_spot * np.exp(width * z)
    antithetic_endpoints = shifted_spot * np.exp(-width * z)
    payoffs = 0.5 * market.discount(t) * (
        np.maximum(sign * (endpoints - option.strike), 0)
        + np.maximum(sign * (antithetic_endpoints - option.strike), 0)
    )
    price = float(payoffs.mean())
    error = float(payoffs.std(ddof=1) / sqrt(pairs))
    if not isfinite(price) or not isfinite(error):
        raise ArithmeticError("Monte Carlo price exceeds the numerical domain")
    return MonteCarloEstimate(price, error, price - 1.95996398454 * error,
                              price + 1.95996398454 * error, pairs)
