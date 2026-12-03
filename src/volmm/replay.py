"""Conservative one-venue option tape replay with independent venue and receive clocks."""

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence

from .expiry import Contract, PortfolioLedger
from .quotes import Evidence, sha256_file, utc_time

COLUMNS = ("sequence", "event_at", "available_at", "kind", "bid", "bid_size",
           "ask", "ask_size", "price", "size", "aggressor")


@dataclass(frozen=True, slots=True)
class Tape:
    venue: str
    instrument: str
    provider: str
    rights_reference: str
    dataset_id: str
    session_start: datetime
    trade_cutoff: datetime
    evidence: Evidence
    premium_increment_hundredths: int
    multiplier: int
    hash: str


@dataclass(frozen=True, slots=True)
class MarketEvent:
    sequence: int
    event_at: datetime
    available_at: datetime
    kind: str
    fields: tuple[int, ...]
    aggressor: str = ""


@dataclass(frozen=True, slots=True)
class Rules:
    order_quantity: int = 2
    position_limit: int = 4
    entry_us: int = 500
    cancel_us: int = 700
    max_book_age_us: int = 15000
    fee_cents: int = 25

    def __post_init__(self) -> None:
        values = tuple(asdict(self).values())
        if (any(type(v) is not int for v in values) or not 0 < self.order_quantity <= self.position_limit
                or min(self.entry_us, self.cancel_us, self.max_book_age_us) <= 0 or self.fee_cents < 0):
            raise ValueError("replay rules need positive sizes and latencies with nonnegative fees")


@dataclass(slots=True)
class Order:
    side: int
    price: int
    remainder: int
    activates_at: datetime
    queue: int | None = None
    cancelled_at: datetime | None = None


def read_tape(path: Path, manifest: Path) -> tuple[Tape, list[MarketEvent]]:
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    def required(name: str) -> str:
        value = meta[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing tape provenance: {name}")
        return value

    if meta.get("quote_scope") != "venue_top_updates":
        raise ValueError("quote scope must be one venue's top updates; aggregated or interval quotes are ineligible")
    venue = required("venue")
    digest = sha256_file(path)
    if digest != required("file_sha256"):
        raise ValueError("historical tape checksum mismatch")
    if type(meta.get("premium_increment_hundredths")) is not int or meta["premium_increment_hundredths"] <= 0:
        raise ValueError("positive integer venue premium increment is required")
    if type(meta.get("multiplier")) is not int or meta["multiplier"] <= 0:
        raise ValueError("positive integer option multiplier is required")
    evidence = Evidence(meta["evidence"])
    tape = Tape(venue, required("instrument"), required("provider"), required("rights_reference"),
                required("dataset_id"), utc_time(required("session_start")), utc_time(required("trade_cutoff")),
                evidence, meta["premium_increment_hundredths"], meta["multiplier"], digest)
    events = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("tape CSV header does not match the canonical replay schema")
        for row in reader:
            try:
                if None in row or any(item is None for item in row.values()):
                    raise ValueError("incorrect tape row width")
                seq = int(row["sequence"])
                event_at, available_at = utc_time(row["event_at"]), utc_time(row["available_at"])
                kind = row["kind"]
                if kind == "quote":
                    if any(row[key] for key in ("price", "size", "aggressor")):
                        raise ValueError("a quote cannot contain a transaction")
                    fields = tuple(int(row[k]) for k in ("bid", "bid_size", "ask", "ask_size"))
                elif kind == "trade":
                    if any(row[key] for key in ("bid", "bid_size", "ask", "ask_size")):
                        raise ValueError("a transaction cannot contain a quote")
                    fields = int(row["price"]), int(row["size"])
                else:
                    raise ValueError("unknown tape event")
                events.append(MarketEvent(seq, event_at, available_at, kind, fields, row["aggressor"]))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path.name}:{reader.line_num}: {error}") from error
    if sha256_file(path) != digest:
        raise ValueError("tape changed during the read")
    _validate_events(tape, events)
    return tape, events


def _validate_events(tape: Tape, events: Sequence[MarketEvent]) -> None:
    if not events:
        raise ValueError("empty tape")
    if (tape.session_start.utcoffset() != timedelta(0)
            or tape.trade_cutoff.utcoffset() != timedelta(0) or tape.trade_cutoff <= tape.session_start
            or type(tape.multiplier) is not int or tape.multiplier <= 0
            or type(tape.premium_increment_hundredths) is not int or tape.premium_increment_hundredths <= 0
            or not isinstance(tape.evidence, Evidence)):
        raise ValueError("invalid tape contract, evidence or session")
    prior = None
    increment = tape.premium_increment_hundredths
    for event in events:
        if any(type(value) is not int for value in event.fields):
            raise ValueError("tape premiums and sizes must be integers")
        if event.kind == "quote" and len(event.fields) == 4 and not event.aggressor:
            bid, bid_size, ask, ask_size = event.fields
            if not 0 <= bid < ask or min(bid_size, ask_size) < 0 or bid % increment or ask % increment:
                raise ValueError("invalid, crossed or off-grid displayed book")
        elif event.kind == "trade" and len(event.fields) == 2 and event.aggressor in {"buy", "sell", "unknown"}:
            if min(event.fields) <= 0:
                raise ValueError("invalid transaction premium or size")
        else:
            raise ValueError("invalid event type, fields or aggressor")
        if (event.event_at.utcoffset() != timedelta(0) or event.available_at.utcoffset() != timedelta(0)
                or type(event.sequence) is not int or not tape.session_start <= event.event_at < tape.trade_cutoff or event.available_at < event.event_at
                or event.sequence <= 0 or prior is not None and (
                    event.sequence <= prior.sequence or event.event_at < prior.event_at
                    or event.available_at < prior.available_at
                )):
            raise ValueError("nonmonotonic tape sequence, clocks or session boundaries")
        prior = event


def replay(tape: Tape, events: Sequence[MarketEvent], rules: Rules) -> dict:
    """Replay passive executions with displayed size ahead and bounded quote freshness."""
    _validate_events(tape, events)
    ledger = PortfolioLedger([Contract(tape.instrument, tape.multiplier)])
    orders: dict[int, Order] = {}
    book: MarketEvent | None = None
    trace: list[dict] = []
    fills = 0
    stale_age = timedelta(microseconds=rules.max_book_age_us)

    def quote_for(side: int) -> tuple[int, int]:
        if book is None:
            return 0, 0
        position = 0 if side == 1 else 2
        return book.fields[position], book.fields[position + 1]

    def record(action: str, event: MarketEvent, order: Order, **extra: object) -> None:
        trace.append({"action": action, "sequence": event.sequence, "venue_at": event.event_at.isoformat(),
                      "received_at": event.available_at.isoformat(),
                      "side": order.side, "price_hundredths": order.price, **extra})

    for event in events:
        for side, order in list(orders.items()):
            if order.cancelled_at is not None and order.cancelled_at <= event.event_at:
                record("cancel", event, order, effective_at=order.cancelled_at.isoformat())
                del orders[side]
            elif order.queue is None and order.activates_at < event.event_at:
                price, depth = quote_for(side)
                if (book is None or book.event_at >= order.activates_at
                        or order.activates_at - book.event_at > stale_age or price != order.price or not depth):
                    record("reject", event, order, reason="top or depth unavailable at entry")
                    del orders[side]
                else:
                    order.queue = depth
                    record("enter", event, order, queue_ahead=depth, effective_at=order.activates_at.isoformat())

        if event.kind == "quote":
            book = event
            if event.available_at >= tape.trade_cutoff:
                continue
            for side in (1, -1):
                price, depth = quote_for(side)
                current = orders.get(side)
                if current is not None:
                    if (price != current.price or not depth or event.available_at - event.event_at > stale_age):
                        if current.cancelled_at is None:
                            current.cancelled_at = event.available_at + timedelta(microseconds=rules.cancel_us)
                            record("request_cancel", event, current,
                                   effective_at=current.cancelled_at.isoformat())
                    elif current.queue is not None:
                        # Replenishments can add depth ahead. Display-size decreases do not earn a fill.
                        current.queue = max(current.queue, depth)
                    continue
                allowance = rules.position_limit - side * ledger.positions[tape.instrument]
                activates = event.available_at + timedelta(microseconds=rules.entry_us)
                if (price > 0 and depth > 0 and allowance > 0 and activates < tape.trade_cutoff
                        and event.available_at - event.event_at <= stale_age):
                    order = Order(side, price, min(allowance, rules.order_quantity), activates)
                    orders[side] = order
                    record("submit", event, order, quantity=order.remainder, effective_at=activates.isoformat())
            continue

        if event.aggressor == "unknown":
            continue
        side = 1 if event.aggressor == "sell" else -1
        order = orders.get(side)
        if order is None or order.queue is None or book is None or event.event_at - book.event_at > stale_age:
            continue
        price, quantity = event.fields
        top_price, _ = quote_for(side)
        if price != order.price or top_price != price:
            continue
        ahead = min(order.queue, quantity)
        order.queue -= ahead
        allocation = min(order.remainder, quantity - ahead,
                         rules.position_limit - side * ledger.positions[tape.instrument])
        if allocation:
            entry = ledger.trade_hundredths(f"print-{event.sequence}", event.sequence, tape.instrument,
                                             side * allocation, price, allocation * rules.fee_cents,
                                             rules.position_limit)
            order.remainder -= allocation
            fills += 1
            record("fill", event, order, quantity=allocation, cash_cents=entry.cash_cents,
                   position=entry.position, rested_since=order.activates_at.isoformat())
            if order.remainder == 0:
                del orders[side]

    ledger.audit_totals()
    position = ledger.positions[tape.instrument]
    midpoint = None
    if (book is not None and tape.trade_cutoff - book.event_at <= stale_age
            and book.available_at < tape.trade_cutoff):
        midpoint = (book.fields[0] + book.fields[2]) / 200
    equity = (ledger.equity_usd({tape.instrument: midpoint}) if midpoint is not None
              else ledger.cash_cents / 100 if not position else None)
    metadata = asdict(tape)
    metadata["session_start"], metadata["trade_cutoff"] = tape.session_start.isoformat(), tape.trade_cutoff.isoformat()
    return {"classification": "B" if tape.evidence is Evidence.OBSERVED else "D", "provenance": metadata,
            "rules": asdict(rules), "events": len(events), "fills": fills, "open_position": position,
            "orders_remaining_at_capture_end": len(orders), "cash_cents": ledger.cash_cents,
            "realized_gross_cents": ledger.realized_gross_cents, "fees_cents": ledger.fees_cents,
            "closing_indicative_mid_points": midpoint, "closing_marked_equity_usd": equity, "trace": trace}
