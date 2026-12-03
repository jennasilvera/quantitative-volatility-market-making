"""Zero-carry lognormal jump option marks and their frozen-state spot deltas."""

from math import isfinite

import numpy as np
from scipy.special import gammaln, ndtr, xlogy
from scipy.stats import poisson

from .pricing import Right


def jump_price_delta(spot, vol, years, strike: float, right: Right, intensity: float,
                     jump_log_mean: float, jump_log_std: float) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the Merton conditional mixture with a bounded Poisson tail."""
    spot, vol, years = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (spot, vol, years)))
    if (not isinstance(right, Right) or not all(map(isfinite, (strike, intensity, jump_log_mean, jump_log_std)))
            or spot.size == 0 or strike <= 0 or min(intensity, jump_log_std) < 0
            or not all(np.all(np.isfinite(a) & (a > 0)) for a in (spot, vol, years))):
        raise ValueError("jump marks require finite positive spot, volatility and maturity")
    with np.errstate(over="ignore", invalid="ignore"):
        jump_variance = np.square(jump_log_std)
        log_mean = jump_log_mean + .5 * jump_variance
        mean_multiplier = np.exp(log_mean)
        cash_mean = intensity * years
        asset_mean = cash_mean * mean_multiplier
    max_mean = float(np.maximum(np.max(cash_mean), np.max(asset_mean)))
    if not isfinite(max_mean) or max_mean > 500:
        raise ValueError("Poisson mean exceeds the bounded mixture range")
    terms = np.arange(int(poisson.isf(1e-14, max_mean)) + 1)
    cash_weights = np.exp(xlogy(terms, cash_mean[..., None]) - cash_mean[..., None] - gammaln(terms + 1))
    asset_weights = np.exp(xlogy(terms, asset_mean[..., None]) - asset_mean[..., None] - gammaln(terms + 1))
    with np.errstate(over="ignore", invalid="ignore"):
        variance = vol[..., None] ** 2 * years[..., None] + terms * jump_variance
        moneyness = np.log(spot[..., None]) - np.log(strike) - (asset_mean - cash_mean)[..., None] + terms * log_mean
    if not np.all(np.isfinite(variance) & (variance > 0)) or not np.isfinite(moneyness).all():
        raise ValueError("variance or moneyness exceeds the bounded mixture range")
    width = np.sqrt(variance)
    d1 = moneyness / width + width / 2
    d2 = d1 - width
    sign = 1 if right is Right.CALL else -1
    asset = np.sum(asset_weights * ndtr(sign * d1), axis=-1)
    cash = np.sum(cash_weights * ndtr(sign * d2), axis=-1)
    return np.maximum(sign * (spot * asset - strike * cash), 0.0), sign * asset
