"""A small signed, cash-funded simulation ledger with exact cent accounting."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite


class Instrument(StrEnum):
    OPTION = "option"
    HEDGE = "hedge"

    @property
    def multiplier(self) -> int:
        return 100 if self is Instrument.OPTION else 5


@dataclass(frozen=True, slots=True)
class Trade:
    trade_id: str
    step: int
    instrument: Instrument
    quantity: int
    ticks: int
    fee_cents: int
    reason: str

    def __post_init__(self) -> None:
        values = (self.step, self.quantity, self.ticks, self.fee_cents)
        if any(type(value) is not int for value in values) or (
            not self.trade_id or not isinstance(self.instrument, Instrument) or self.step < 0
            or self.quantity == 0 or self.ticks < 0 or self.fee_cents < 0
        ):
            raise ValueError("invalid trade identity, time, quantity, price ticks or fee")

    @property
    def premium_points(self) -> float:
        return self.ticks / 20

    @property
    def gross_cash_cents(self) -> int:
        return -self.quantity * self.ticks * 5 * self.instrument.multiplier


@dataclass(slots=True)
class Ledger:
    cash_cents: int = field(default=0, init=False)
    trades: list[Trade] = field(default_factory=list, init=False)
    positions: dict[Instrument, int] = field(default_factory=lambda: dict.fromkeys(Instrument, 0), init=False)
    _identifiers: set[str] = field(default_factory=set, init=False)

    def apply(self, trade: Trade, *, position_limit: int) -> None:
        new_position = self.positions[trade.instrument] + trade.quantity
        if trade.trade_id in self._identifiers:
            raise ValueError("duplicate execution identifier")
        if self.trades and trade.step < self.trades[-1].step:
            raise ValueError("execution is out of time order")
        if type(position_limit) is not int or position_limit < 0 or abs(new_position) > position_limit:
            raise ValueError("execution would breach the position limit")
        self.positions[trade.instrument] = new_position
        self.cash_cents += trade.gross_cash_cents - trade.fee_cents
        self.trades.append(trade)
        self._identifiers.add(trade.trade_id)

    def equity(self, option_mark: float, hedge_mark: float) -> float:
        if not all(isfinite(value) and value >= 0 for value in (option_mark, hedge_mark)):
            raise ValueError("ledger marks must be finite and nonnegative")
        return (self.cash_cents / 100
                + self.positions[Instrument.OPTION] * option_mark * Instrument.OPTION.multiplier
                + self.positions[Instrument.HEDGE] * hedge_mark * Instrument.HEDGE.multiplier)

    def verify(self) -> None:
        """Reconstruct cash and positions from signed recorded flows."""
        from decimal import Decimal

        cash = sum(
            -Decimal(trade.quantity) * Decimal(trade.ticks) / Decimal(20)
            * trade.instrument.multiplier - Decimal(trade.fee_cents) / Decimal(100)
            for trade in self.trades
        )
        positions = {
            instrument: sum(t.quantity for t in self.trades if t.instrument is instrument)
            for instrument in Instrument
        }
        if cash * 100 != self.cash_cents or positions != self.positions:
            raise ArithmeticError("ledger does not reconcile against recorded executions")
