"""Heston European valuation via damped inversion and a BSM control variate."""

from cmath import exp as cexp, log as clog, sqrt as csqrt
from dataclasses import dataclass
from math import expm1, isfinite, log, pi, sqrt

from scipy.integrate import quad

from .pricing import EuropeanOption, Market, forward_price


@dataclass(frozen=True, slots=True)
class HestonParameters:
    initial_variance: float
    mean_reversion: float
    long_run_variance: float
    vol_of_variance: float
    correlation: float

    def __post_init__(self) -> None:
        values = (self.initial_variance, self.mean_reversion, self.long_run_variance,
                  self.vol_of_variance, self.correlation)
        if not all(isfinite(value) for value in values) or (
            self.initial_variance <= 0 or self.mean_reversion <= 0 or self.long_run_variance <= 0
            or self.vol_of_variance < 0 or abs(self.correlation) >= 1
        ):
            raise ValueError("invalid Heston variance, mean reversion, vol of variance or correlation")

    @property
    def satisfies_feller(self) -> bool:
        return 2 * self.mean_reversion * self.long_run_variance >= self.vol_of_variance**2

    def mean_integrated_variance(self, years: float) -> float:
        integrated_decay = -expm1(-self.mean_reversion * years) / self.mean_reversion
        return self.long_run_variance * (years - integrated_decay) + self.initial_variance * integrated_decay


def _characteristic(u: complex, years: float, p: HestonParameters) -> complex:
    """Characteristic function of log(S_T/F) on the u−i/2 contour."""
    square = p.vol_of_variance**2
    iu = 1j * u
    l = u * u + iu
    beta = p.mean_reversion - p.correlation * p.vol_of_variance * iu
    d = csqrt(beta**2 + square * l)
    a = -l / (beta + d)
    g = square * a / (beta + d)
    decay = cexp(-d * years)
    ratio = (1 - g * decay) / (1 - g)
    linear = a * (1 - decay) / (1 - g * decay)
    constant = p.mean_reversion * p.long_run_variance * (a * years - 2 / square * clog(ratio))
    return cexp(constant + linear * p.initial_variance)


def heston_price(option: EuropeanOption, market: Market, p: HestonParameters) -> float:
    """Return a European premium in the documented Heston numerical domain."""
    years = option.years
    forward, discount = market.forward(years), market.discount(years)
    if years == 0:
        return option.intrinsic(market.spot)
    variance = p.mean_integrated_variance(years)
    reference = forward_price(option, forward, discount, sqrt(variance / years))
    if p.vol_of_variance == 0:
        return reference
    if p.vol_of_variance < 1e-4 or years < 0.01 or years > 20:
        raise ValueError("positive vol of variance must be >= 1e-4 and maturity in [0.01, 20] years")

    multiplier = discount * sqrt(forward) * sqrt(option.strike) / pi
    moneyness = log(forward) - log(option.strike)

    def integrand(x: float) -> float:
        u = complex(x, -0.5)
        bs_cf = cexp(-0.5 * variance * (u * u + 1j * u))
        difference = bs_cf - _characteristic(u, years, p)
        return (cexp(1j * x * moneyness) * difference).real / (x * x + 0.25)

    # Compare two tail truncations and reject a result without numerical agreement.
    cutoff = max(96.0, 16.0 / sqrt(variance))
    for _ in range(5):
        low, low_error = quad(integrand, 0, cutoff, epsabs=1e-10, epsrel=1e-9, limit=350)
        tail, tail_error = quad(integrand, cutoff, cutoff * 2, epsabs=1e-10, epsrel=1e-9, limit=350)
        price = reference + multiplier * (low + tail)
        tolerance = 1e-8 * max(forward, option.strike) * discount
        if all(isfinite(x) for x in (price, low_error, tail_error)) and (
            multiplier * (abs(tail) + low_error + tail_error) <= tolerance / 4
        ):
            intrinsic = discount * option.intrinsic(forward)
            upper = discount * (forward if option.right.value == "call" else option.strike)
            if price < intrinsic - tolerance or price > upper + tolerance:
                raise ArithmeticError("Heston integration failed the European price bounds")
            return min(max(price, intrinsic), upper)
        cutoff *= 2
    raise ArithmeticError("Heston integration failed the truncation/error check")
