"""Portfolio reservation quotes with current state and causally observed markouts."""

from dataclasses import dataclass

import numpy as np

from .portfolio_paths import RISK_WEIGHTS

POLICIES = ("symmetric", "inventory", "cara", "greek", "markout", "cara_markout")


def certainty_equivalent(values: np.ndarray, risk_aversion: float) -> np.ndarray:
    """CARA certainty equivalent along the scenario axis, in dollars."""
    scaled = -risk_aversion * values
    pivot = np.max(scaled, axis=-1, keepdims=True)
    return -(pivot[..., 0] + np.log(np.exp(scaled - pivot) @ RISK_WEIGHTS)) / risk_aversion


@dataclass(slots=True)
class MarkoutEstimator:
    decay: float
    prior_count: float
    cap_points: float
    sums: np.ndarray
    counts: np.ndarray

    @classmethod
    def create(cls, instruments: int, decay: float, prior_count: float, cap_points: float) -> "MarkoutEstimator":
        return cls(decay, prior_count, cap_points, np.zeros((instruments, 2)), np.zeros((instruments, 2)))

    def update(self, observed: list[tuple[int, int, int, float]], current_marks: np.ndarray) -> None:
        self.sums *= self.decay
        self.counts *= self.decay
        for idx, side, size, fill_mark in observed:
            slot = 0 if side > 0 else 1
            self.sums[idx, slot] -= size * side * (current_marks[idx] - fill_mark)
            self.counts[idx, slot] += size

    def adverse_width(self) -> np.ndarray:
        return np.clip(self.sums / (self.counts + self.prior_count), 0.0, self.cap_points)


def reservation_prices(
    name: str, marks: np.ndarray, positions: np.ndarray, multipliers: np.ndarray,
    full_changes: np.ndarray, greek_covariance: np.ndarray, adverse_width: np.ndarray | None,
    *, risk_aversion: float, inventory_skew: float, half_spread: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return bid/ask premium points before outward tick rounding."""
    if name not in POLICIES:
        raise ValueError("unknown portfolio quoting policy")
    count = len(marks)
    bid = marks - half_spread
    ask = marks + half_spread
    if name == "inventory":
        shift = inventory_skew * positions[:count]
        bid -= shift
        ask -= shift
    elif name in ("cara", "cara_markout"):
        wealth = full_changes @ positions
        option_changes = full_changes[:, :count].T
        stacked = np.vstack((wealth, wealth + option_changes, wealth - option_changes))
        values = certainty_equivalent(stacked, risk_aversion)
        bid += (values[1:count + 1] - values[0]) / multipliers
        ask += (values[0] - values[count + 1:]) / multipliers
    elif name == "greek":
        covariance = (greek_covariance @ positions)[:count]
        half_variance = np.diag(greek_covariance)[:count] / 2
        bid -= risk_aversion * (covariance + half_variance) / multipliers
        ask -= risk_aversion * (covariance - half_variance) / multipliers
    if name in ("markout", "cara_markout"):
        if adverse_width is None:
            raise ValueError("markout policy requires side-specific widths")
        bid -= adverse_width[:, 0]
        ask += adverse_width[:, 1]
    return bid, ask
