"""Bounded constant-phi SSVI, fit against observable premium intervals."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import exp, isfinite, log, sqrt
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from .pricing import EuropeanOption, Right, forward_price
from .quotes import Quote


@dataclass(frozen=True, slots=True)
class Surface:
    maturities: tuple[float, ...]
    theta: tuple[float, ...]
    rho: float
    phi: float

    def __post_init__(self) -> None:
        if len(self.maturities) != len(self.theta) or not self.theta:
            raise ValueError("maturity and theta nodes must be nonempty and match")
        if not all(isfinite(value) and value > 0 for value in (*self.maturities, *self.theta)):
            raise ValueError("nodes must be positive and finite")
        if (any(b <= a for a, b in zip(self.maturities, self.maturities[1:]))
                or any(b < a for a, b in zip(self.theta, self.theta[1:]))):
            raise ValueError("maturities must increase and theta must be nondecreasing")
        if not isfinite(self.rho) or not abs(self.rho) < 1 or not isfinite(self.phi) or self.phi <= 0:
            raise ValueError("SSVI requires |rho| < 1 and positive phi")
        wing = self.theta[-1] * self.phi * (1 + abs(self.rho))
        if wing >= 4 or wing * self.phi > 4:
            raise ValueError("SSVI sufficient butterfly conditions failed")

    def total_variance(self, years: float, log_forward_moneyness: float) -> float:
        if not self.maturities[0] <= years <= self.maturities[-1]:
            raise ValueError("maturity outside fitted domain")
        if not isfinite(log_forward_moneyness):
            raise ValueError("log-forward moneyness must be finite")
        theta = float(np.interp(years, self.maturities, self.theta))
        x = self.phi * log_forward_moneyness
        return theta / 2 * (1 + self.rho * x + sqrt((x + self.rho)**2 + 1 - self.rho**2))

    def implied_vol(self, years: float, log_forward_moneyness: float) -> float:
        return sqrt(self.total_variance(years, log_forward_moneyness) / years)


@dataclass(frozen=True, slots=True)
class CalibrationQuote:
    years: float
    strike: float
    forward: float
    discount: float
    right: Right
    bid: float
    ask: float

    def __post_init__(self) -> None:
        positive = self.years, self.strike, self.forward, self.discount
        if not all(isfinite(value) and value > 0 for value in positive):
            raise ValueError("calibration maturity, strike, forward and discount must be positive")
        if not isfinite(self.bid) or not isfinite(self.ask) or not 0 <= self.bid < self.ask:
            raise ValueError("calibration requires finite, non-crossed, non-locked quotes")
        if not isinstance(self.right, Right):
            raise ValueError("calibration requires a supported option right")
        sign = 1 if self.right is Right.CALL else -1
        lower = self.discount * max(sign * (self.forward - self.strike), 0.0)
        upper = self.discount * (self.forward if sign == 1 else self.strike)
        if self.ask <= lower or self.bid >= upper:
            raise ValueError("quote band does not intersect identifiable no-arbitrage prices")


@dataclass(frozen=True, slots=True)
class Fit:
    surface: Surface | None
    objective: float
    solver_status: int
    iterations: int
    message: str


def fit_ssvi(quotes: Sequence[CalibrationQuote], *, flat: bool = False) -> Fit:
    """Fit normalized price-band residuals with a small midpoint tie-break term."""
    nodes = tuple(sorted({quote.years for quote in quotes}))
    if len(nodes) < 2 or any(
        len({q.strike for q in quotes if q.years == t}) < 3 for t in nodes
    ):
        raise ValueError("fit requires at least two maturities and three distinct strikes per maturity")
    index = np.searchsorted(nodes, [q.years for q in quotes])
    strike, forward, discount = (
        np.asarray([getattr(q, name) for q in quotes]) for name in ("strike", "forward", "discount")
    )
    log_moneyness = np.log(strike / forward)
    sign = np.asarray([1.0 if q.right is Right.CALL else -1.0 for q in quotes])
    bid, ask = (np.asarray([getattr(q, name) for q in quotes]) for name in ("bid", "ask"))
    scale = np.maximum((ask - bid) / 2, 0.01)
    theta_scale = 0.04

    def unpack(parameters: np.ndarray) -> tuple[np.ndarray, float, float]:
        if flat:
            return theta_scale * parameters, 0.0, 1e-12
        return theta_scale * parameters[:-2], float(parameters[-2]), float(parameters[-1])

    def objective(parameters: np.ndarray) -> float:
        theta, rho, phi = unpack(parameters)
        x = phi * log_moneyness
        width = np.sqrt(theta[index] / 2 * (1 + rho * x + np.sqrt((x + rho)**2 + 1 - rho**2)))
        d1 = -log_moneyness / width + width / 2
        d2 = d1 - width
        price = sign * discount * (forward * ndtr(sign * d1) - strike * ndtr(sign * d2))
        distance = np.maximum(np.maximum(bid - price, price - ask), 0.0) / scale
        center = (price - (bid + ask) / 2) / scale
        return float(np.mean(distance**2 + 0.025 * center**2))

    def constraints(parameters: np.ndarray) -> np.ndarray:
        theta, rho, phi = unpack(parameters)
        wing = theta[-1] * phi * (1 + abs(rho))
        return np.r_[np.diff(theta), 3.9999 - wing, 3.9999 - wing * phi]

    start = list(nodes)
    bounds = [(1e-7, 25.0)] * len(nodes)
    if not flat:
        start.extend([-0.20, 1.0])
        bounds.extend([(-0.98, 0.98), (0.03, 12.0)])
    result = minimize(objective, start, method="SLSQP", bounds=bounds,
                      constraints={"type": "ineq", "fun": constraints},
                      options={"maxiter": 600, "ftol": 1e-10})
    surface = None
    message = str(result.message)
    if result.success and isfinite(result.fun) and min(constraints(result.x)) >= -1e-10:
        theta, rho, phi = unpack(result.x)
        try:
            surface = Surface(nodes, tuple(np.maximum.accumulate(theta)), rho, phi)
        except ValueError as error:
            message = f"solver feasibility rejected: {error}"
    return Fit(surface, float(result.fun), int(result.status), int(result.nit), message)


def model_premium(surface: Surface, quote: CalibrationQuote) -> float:
    vol = surface.implied_vol(quote.years, log(quote.strike / quote.forward))
    option = EuropeanOption(quote.strike, quote.years, quote.right)
    return forward_price(option, quote.forward, quote.discount, vol)


def synthetic_chain(seed: int) -> list[Quote]:
    rng = np.random.default_rng(seed)
    event = datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc)
    days = (14, 35, 60)
    day_count = 365.0
    surface = Surface(tuple(day / day_count for day in days), (0.0019, 0.0045, 0.0070), -0.55, 3.5)
    quotes = []
    for days_left, years in zip(days, surface.maturities, strict=True):
        forward = 100.0
        discount = exp(-0.02 * years)
        expiry = event + timedelta(days=days_left)
        for strike in (83, 86, 89, 92, 94, 96, 98, 100, 102, 104, 106, 108, 111, 114, 117):
            right = Right.PUT if strike < forward else Right.CALL
            option = EuropeanOption(strike, years, right)
            vol = surface.implied_vol(years, log(strike / forward))
            price = forward_price(option, forward, discount, vol)
            half_spread = 0.035 + 0.08 * abs(log(strike / forward))
            midpoint = max(0.0, price + rng.uniform(-0.65, 0.65) * half_spread)
            quotes.append(Quote(f"EURSIM-{days_left}-{strike}-{right}", "EURSIM", "EURSIM-PM",
                                right, strike, expiry, expiry, event, event + timedelta(seconds=1),
                                round(max(0.0, midpoint - half_spread), 8),
                                round(midpoint + half_spread, 8), 5, 5, 100.0))
    return quotes
