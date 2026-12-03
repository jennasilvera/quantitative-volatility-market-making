"""Bounded Heston calibration with independent adaptive integration verification."""

from dataclasses import dataclass
from functools import lru_cache
from math import log
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, roots_legendre

from .heston import HestonParameters, heston_price
from .pricing import EuropeanOption, Market, Right
from .surface import CalibrationQuote

LOWER = (.006, .18, .006, .09, -.94)
UPPER = (.45, 8.0, .45, 1.45, .9)
STARTS = ((.04, 1.5, .04, .45, -.60), (.07, .75, .06, .65, -.30),
          (.025, 3.5, .07, .25, -.75))


@lru_cache(maxsize=4)
def legendre(nodes: int) -> tuple[np.ndarray, np.ndarray]:
    return roots_legendre(nodes)


class HestonGrid:
    """Cached Fourier transform geometry for a fixed set of European quote rows."""

    def __init__(self, quotes: Sequence[CalibrationQuote], *, nodes: int = 256) -> None:
        if not quotes or type(nodes) is not int or not 32 <= nodes <= 1024:
            raise ValueError("require price rows and 32–1024 Fourier nodes")
        years = np.asarray([q.years for q in quotes])
        fwd = np.asarray([q.forward for q in quotes])
        strike = np.asarray([q.strike for q in quotes])
        self.discount = np.asarray([q.discount for q in quotes])
        if np.any((years < .01) | (years > 5)) or np.any(np.abs(np.log(fwd / strike)) > .6):
            raise ValueError("calibration supports 0.01–5 years and absolute log moneyness at most 0.6")
        self.years = years
        self.fwd = fwd
        self.strike = strike
        self.sign = np.asarray([1 if q.right is Right.CALL else -1 for q in quotes])
        self.log_money = np.log(fwd / strike)
        unique, self.group = np.unique(years, return_inverse=True)
        self.terms = unique[:, None]
        # Constant integration geometry avoids optimization noise from adaptive cutoffs.
        upper = np.maximum(200.0, 25 / np.sqrt(unique * LOWER[0]))
        node, weight = legendre(nodes)
        x = upper[:, None] * (1 + node) / 2
        self.u = x - .5j
        self.iu = 1j * self.u
        self.l = self.u**2 + self.iu
        self.transform = (np.exp(1j * x[self.group] * self.log_money[:, None])
                          * (upper[:, None] * weight / 2 / (x**2 + .25))[self.group])
        self.multiplier = self.discount * np.sqrt(fwd * strike) / np.pi

    def price(self, p: HestonParameters) -> np.ndarray:
        decay_integral = -np.expm1(-p.mean_reversion * self.terms) / p.mean_reversion
        total_var = p.long_run_variance * (self.terms - decay_integral) + p.initial_variance * decay_integral
        width = np.sqrt(total_var[self.group, 0])
        d1 = self.log_money / width + width / 2
        d2 = d1 - width
        black = self.sign * self.discount * (
            self.fwd * ndtr(self.sign * d1) - self.strike * ndtr(self.sign * d2))
        if p.vol_of_variance == 0:
            return black
        sigma2 = p.vol_of_variance**2
        beta = p.mean_reversion - p.correlation * p.vol_of_variance * self.iu
        d = np.sqrt(beta**2 + sigma2 * self.l)
        a = -self.l / (beta + d)
        g = sigma2 * a / (beta + d)
        decay = np.exp(-d * self.terms)
        linear = a * (1 - decay) / (1 - g * decay)
        constant = p.mean_reversion * p.long_run_variance * (
            a * self.terms - 2 / sigma2 * np.log((1 - g * decay) / (1 - g))
        )
        residual = np.exp(-.5 * total_var * self.l) - np.exp(constant + linear * p.initial_variance)
        return black + self.multiplier * np.sum((self.transform * residual[self.group]).real, axis=1)


def scalar_quote_price(q: CalibrationQuote, params: HestonParameters) -> float:
    carry = -log(q.discount) / q.years
    return heston_price(EuropeanOption(q.strike, q.years, q.right), Market(q.forward, carry, carry), params)


@dataclass(frozen=True, slots=True)
class HestonFit:
    parameters: HestonParameters | None
    objective: float | None
    numerical_gap: float | None
    relative_singular_values: tuple[float, ...]
    attempts: tuple[dict, ...]


def has_heston_coverage(quotes: Sequence[CalibrationQuote]) -> bool:
    buckets: dict[float, set[float]] = {}
    for quote in quotes:
        buckets.setdefault(quote.years, set()).add(quote.strike)
    return len(quotes) >= 15 and len(buckets) >= 3 and all(len(strikes) >= 4 for strikes in buckets.values())


def fit_heston(quotes: Sequence[CalibrationQuote]) -> HestonFit:
    if not has_heston_coverage(quotes):
        raise ValueError("Heston fit requires at least 15 prices, three maturities and four strikes per maturity")
    grid = HestonGrid(quotes)
    bids = np.asarray([q.bid for q in quotes])
    asks = np.asarray([q.ask for q in quotes])
    mid = (bids + asks) / 2
    scale = np.maximum((asks - bids) / 2, .01)

    def objective(x: np.ndarray) -> np.ndarray:
        prices = grid.price(HestonParameters(*x))
        band_error = np.minimum(prices - bids, 0) + np.maximum(prices - asks, 0)
        return np.concatenate((band_error / scale, .2 * (prices - mid) / scale))

    attempts = []
    candidates = []
    for start in STARTS:
        fit = least_squares(objective, start, bounds=(LOWER, UPPER), x_scale="jac",
                            max_nfev=250, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        params = HestonParameters(*map(float, fit.x))
        norm = float(np.mean(fit.fun**2))
        attempts.append({"status": int(fit.status), "evaluations": int(fit.nfev),
                         "objective": norm, "parameters": list(map(float, fit.x)),
                         "converged": bool(fit.success)})
        if fit.success and np.isfinite(norm):
            candidates.append((norm, params, fit.jac))
    for norm, params, jacobian in sorted(candidates, key=lambda row: row[0]):
        scaled = jacobian * (np.asarray(UPPER) - np.asarray(LOWER))
        singular = np.linalg.svd(scaled, compute_uv=False)
        shape = tuple(float(value / singular[0]) for value in singular) if singular[0] else ()
        accelerated = grid.price(params)
        try:
            reference = np.array([scalar_quote_price(q, params) for q in quotes])
            gap = float(np.max(np.abs(accelerated - reference)))
        except ArithmeticError as error:
            attempts.append({"verification_error": str(error), "candidate_objective": norm})
            continue
        if gap > 2e-7 * max(q.forward for q in quotes):
            attempts.append({"verification_error": "Fourier quadrature disagrees with adaptive reference",
                             "candidate_objective": norm, "max_abs_gap": gap})
            continue
        return HestonFit(params, norm, gap, shape, tuple(attempts))
    return HestonFit(None, None, None, (), tuple(attempts))
