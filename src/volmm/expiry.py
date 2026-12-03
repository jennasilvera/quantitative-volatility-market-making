"""Timed cash settlement and exact FIFO accounting for synthetic portfolios."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

from .pricing import Right

TICKS_PER_POINT = 20


@dataclass(frozen=True, slots=True)
class Contract:
    symbol: str
    multiplier: int
    right: Right | None = None
    strike_hundredths: int = 0
    trade_halt_step: int | None = None
    expiry_step: int | None = None

    def __post_init__(self) -> None:
        if not self.symbol or type(self.multiplier) is not int or self.multiplier < 1:
            raise ValueError("contract symbol and positive integral multiplier are required")
        if self.right is None:
            if self.strike_hundredths != 0 or self.trade_halt_step is not None or self.expiry_step is not None:
                raise ValueError("synthetic linear hedge cannot carry option terms")
        elif (not isinstance(self.right, Right)
              or any(type(value) is not int for value in (
                  self.strike_hundredths, self.trade_halt_step, self.expiry_step
              )) or self.strike_hundredths <= 0
              or not 0 < self.trade_halt_step <= self.expiry_step):
            raise ValueError("invalid option strike, trading halt or expiry")

    @property
    def strike(self) -> float:
        return self.strike_hundredths / 100

    def premium_cents(self, ticks: int) -> int:
        return ticks * (100 // TICKS_PER_POINT) * self.multiplier

    def intrinsic_hundredths(self, index_hundredths: int) -> int:
        if self.right is None:
            raise ValueError("linear hedge has no exercise payoff")
        signed_difference = index_hundredths - self.strike_hundredths
        if self.right is Right.PUT:
            signed_difference = -signed_difference
        return max(signed_difference, 0)


@dataclass(frozen=True, slots=True)
class SettlementFix:
    expiry_step: int
    visible_step: int
    index_hundredths: int
    source: str

    def __post_init__(self) -> None:
        timestamps = self.expiry_step, self.visible_step, self.index_hundredths
        if (any(type(value) is not int for value in timestamps)
                or not 0 < self.expiry_step <= self.visible_step
                or self.index_hundredths <= 0 or not self.source.strip()):
            raise ValueError("invalid settlement fix, visibility or provenance")


@dataclass(frozen=True, slots=True)
class Posting:
    event_id: str
    step: int
    symbol: str
    kind: str
    quantity: int
    unit_cents: int
    fee_cents: int
    cash_change_cents: int
    realized_change_cents: int
    cash_cents: int
    position: int


class PortfolioLedger:
    """Cash and FIFO lots are booked per ticker, with duplicate and timing guards."""

    def __init__(self, contracts: Sequence[Contract]) -> None:
        self.contracts = {contract.symbol: contract for contract in contracts}
        if not contracts or len(self.contracts) != len(contracts):
            raise ValueError("unique contracts are required")
        self.positions = dict.fromkeys(self.contracts, 0)
        self.cash_cents = 0
        self.fees_cents = 0
        self.realized_gross_cents = 0
        self.postings: list[Posting] = []
        self._lots: dict[str, deque[tuple[int, int]]] = {symbol: deque() for symbol in self.contracts}
        self._identifiers: set[str] = set()
        self._settled: set[str] = set()

    def trade(
        self, event_id: str, step: int, symbol: str, quantity: int, ticks: int,
        fee_cents: int, limit: int, *, kind: str = "trade",
    ) -> Posting:
        if type(ticks) is not int:
            raise ValueError("trade requires integer research ticks")
        return self.trade_hundredths(event_id, step, symbol, quantity, ticks * (100 // TICKS_PER_POINT),
                                     fee_cents, limit, kind=kind)

    def trade_hundredths(
        self, event_id: str, step: int, symbol: str, quantity: int, price_hundredths: int,
        fee_cents: int, limit: int, *, kind: str = "trade",
    ) -> Posting:
        """Book a venue premium in integer hundredths of an index point."""
        contract = self.contracts[symbol]
        if (type(quantity) is not int or not quantity
                or type(price_hundredths) is not int or price_hundredths < 0
                or type(limit) is not int or limit < 0 or abs(self.positions[symbol] + quantity) > limit):
            raise ValueError("trade has invalid quantity, price or limit")
        if kind not in {"trade", "hedge", "liquidation"}:
            raise ValueError("unknown trade kind")
        if contract.trade_halt_step is not None and step >= contract.trade_halt_step:
            raise ValueError("contract is halted for expiry")
        return self._post(event_id, step, symbol, kind, quantity, contract.multiplier * price_hundredths, fee_cents)

    def settle(
        self, event_id: str, step: int, symbol: str, fix: SettlementFix, fee_per_contract_cents: int,
    ) -> Posting:
        contract = self.contracts[symbol]
        if contract.expiry_step != fix.expiry_step or step < fix.visible_step:
            raise ValueError("settlement fix does not match expiry or is not yet visible")
        if symbol in self._settled:
            raise ValueError("contract already settled")
        if type(fee_per_contract_cents) is not int or fee_per_contract_cents < 0:
            raise ValueError("settlement fee must be a nonnegative cent amount")
        size = -self.positions[symbol]
        payout_cents = contract.multiplier * contract.intrinsic_hundredths(fix.index_hundredths)
        posting = self._post(event_id, step, symbol, "settlement", size, payout_cents,
                             abs(size) * fee_per_contract_cents)
        self._settled.add(symbol)
        return posting

    def _post(
        self, event_id: str, step: int, symbol: str, kind: str,
        quantity: int, unit_cents: int, fee_cents: int,
    ) -> Posting:
        if (not isinstance(event_id, str) or not event_id or event_id in self._identifiers
                or type(step) is not int or step < 0
                or self.postings and step < self.postings[-1].step):
            raise ValueError("invalid, duplicate or out-of-order posting")
        if type(fee_cents) is not int or fee_cents < 0:
            raise ValueError("fees must be nonnegative integer cents")
        lots = self._lots[symbol]
        left = quantity
        realized = 0
        while left and lots and (lots[0][0] > 0) != (left > 0):
            lot_size, cost = lots.popleft()
            closed = min(abs(left), abs(lot_size))
            signed_closed = closed if lot_size > 0 else -closed
            realized += signed_closed * (unit_cents - cost)
            left += signed_closed
            if lot_size != signed_closed:
                lots.appendleft((lot_size - signed_closed, cost))
        if left:
            lots.append((left, unit_cents))
        cash_change = -quantity * unit_cents - fee_cents
        self.cash_cents += cash_change
        self.realized_gross_cents += realized
        self.fees_cents += fee_cents
        self.positions[symbol] += quantity
        result = Posting(event_id, step, symbol, kind, quantity, unit_cents, fee_cents, cash_change,
                         realized, self.cash_cents, self.positions[symbol])
        self.postings.append(result)
        self._identifiers.add(event_id)
        return result

    def equity_usd(self, marks_points: Mapping[str, float]) -> float:
        if marks_points.keys() != self.contracts.keys() or any(
            not isfinite(mark) or mark < 0 for mark in marks_points.values()
        ):
            raise ValueError("finite, nonnegative marks are required for all contracts")
        return self.cash_cents / 100 + sum(
            size * marks_points[symbol] * self.contracts[symbol].multiplier
            for symbol, size in self.positions.items()
        )

    def audit_totals(self) -> None:
        positions = dict.fromkeys(self.contracts, 0)
        cash = fees = realized = 0
        for row in self.postings:
            cash += -row.quantity * row.unit_cents - row.fee_cents
            positions[row.symbol] += row.quantity
            fees += row.fee_cents
            realized += row.realized_change_cents
        costs = {symbol: sum(q * price for q, price in lots) for symbol, lots in self._lots.items()}
        lot_positions = {symbol: sum(q for q, _ in lots) for symbol, lots in self._lots.items()}
        if (positions != self.positions or lot_positions != positions or cash != self.cash_cents
                or fees != self.fees_cents or realized != self.realized_gross_cents
                or cash != realized - fees - sum(costs.values())):
            raise ArithmeticError("cash, FIFO cost basis, fees or positions failed reconciliation")
