"""Canonical CSV snapshot contract for synthetic and authorized datasets."""

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import Iterable

from .pricing import Right


class Evidence(StrEnum):
    SYNTHETIC = "synthetic"
    OBSERVED = "observed"


def utc_time(value: str) -> datetime:
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() != timedelta(0):
        raise ValueError(f"timestamp must include UTC offset: {value}")
    return instant


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@dataclass(frozen=True, slots=True)
class Provenance:
    provider: str
    dataset_id: str
    source: str
    acquired_at_utc: str
    rights_reference: str
    revision: str
    transformation: str
    file_sha256: str
    evidence: Evidence
    seed: int | None

    def __post_init__(self) -> None:
        utc_time(self.acquired_at_utc)
        metadata = (
            self.provider, self.dataset_id, self.source, self.rights_reference,
            self.revision, self.transformation,
        )
        if any(not isinstance(value, str) or not value.strip() for value in metadata):
            raise ValueError("provenance metadata fields cannot be empty")
        if len(self.file_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.file_sha256):
            raise ValueError("file_sha256 must be a lower-case SHA-256 digest")
        if self.evidence is Evidence.SYNTHETIC:
            if type(self.seed) is not int or self.seed < 0:
                raise ValueError("synthetic data requires a nonnegative integer seed")
        elif self.evidence is not Evidence.OBSERVED or self.seed is not None:
            raise ValueError("observed data requires observed provenance and seed=null")


@dataclass(frozen=True, slots=True)
class Quote:
    instrument_id: str
    underlying: str
    convention: str
    right: Right
    strike: float
    last_trade_at: datetime
    expires_at: datetime
    event_at: datetime
    available_at: datetime
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    multiplier_usd_per_point: float

    def __post_init__(self) -> None:
        times = self.last_trade_at, self.expires_at, self.event_at, self.available_at
        if any(instant.utcoffset() != timedelta(0) for instant in times):
            raise ValueError("quote timestamps must be timezone-aware UTC")
        if not (self.event_at <= self.available_at and
                self.event_at < self.last_trade_at <= self.expires_at):
            raise ValueError("invalid event, availability, or contract time ordering")
        if not self.instrument_id.strip() or not self.underlying.strip():
            raise ValueError("quote requires instrument and underlying identifiers")
        if self.convention not in {"EURSIM-PM", "SPXW-PM"} or not isinstance(self.right, Right):
            raise ValueError("unsupported European option convention or right")
        if self.convention == "SPXW-PM" and (
            self.underlying != "SPX" or self.multiplier_usd_per_point != 100
        ):
            raise ValueError("SPXW-PM requires SPX identity and a $100 multiplier")
        if not all(isfinite(value) for value in (
            self.strike, self.bid, self.ask, self.multiplier_usd_per_point
        )):
            raise ValueError("quote contains nonfinite price, strike or multiplier")
        if not 0 <= self.bid <= self.ask or self.ask == 0:
            raise ValueError("crossed, negative or zero-width-at-zero quote")
        if self.strike <= 0 or self.multiplier_usd_per_point <= 0:
            raise ValueError("quote strike and multiplier must be positive")
        if any(type(size) is not int or size < 0 for size in (self.bid_size, self.ask_size)):
            raise ValueError("quote sizes must be nonnegative integers")

    @property
    def contract_key(self) -> tuple:
        return (self.underlying, self.convention, self.right, self.strike, self.last_trade_at,
                self.expires_at, self.multiplier_usd_per_point)


QUOTE_FIELDS = [field.name for field in fields(Quote)]


def load_quotes(path: Path, manifest: Path) -> tuple[list[Quote], Provenance]:
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    metadata["evidence"] = Evidence(metadata["evidence"])
    provenance = Provenance(**metadata)
    if sha256_file(path) != provenance.file_sha256:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    quotes = []
    identifiers: dict[str, tuple] = {}
    events: set[tuple[str, datetime]] = set()
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != QUOTE_FIELDS:
            raise ValueError("snapshot CSV header does not match the canonical schema")
        for raw in reader:
            try:
                if None in raw or any(value is None for value in raw.values()):
                    raise ValueError("row does not have the required field count")
                row = {**raw, "right": Right(raw["right"])}
                for name in ("last_trade_at", "expires_at", "event_at", "available_at"):
                    row[name] = utc_time(raw[name])
                for name in ("strike", "bid", "ask", "multiplier_usd_per_point"):
                    row[name] = float(raw[name])
                for name in ("bid_size", "ask_size"):
                    row[name] = int(raw[name])
                quote = Quote(**row)
                if (quote.convention == "EURSIM-PM") != (provenance.evidence is Evidence.SYNTHETIC):
                    raise ValueError("quote convention is inconsistent with provenance")
                if quote.contract_key != identifiers.setdefault(quote.instrument_id, quote.contract_key):
                    raise ValueError("conflicting metadata for the same instrument")
                event_key = quote.instrument_id, quote.event_at
                if event_key in events:
                    raise ValueError("duplicate snapshot event timestamp for instrument")
                events.add(event_key)
                quotes.append(quote)
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(f"{path.name}:{reader.line_num}: {error}") from error
    if not quotes:
        raise ValueError(f"{path.name} contains no quote rows")
    return sorted(quotes, key=lambda q: (q.available_at, q.event_at, q.instrument_id)), provenance


def as_of(quotes: Iterable[Quote], decision_at: datetime, max_age: timedelta) -> list[Quote]:
    if decision_at.utcoffset() != timedelta(0) or max_age < timedelta(0):
        raise ValueError("decision must be in UTC and maximum age must be nonnegative")
    latest: dict[str, Quote] = {}
    for quote in quotes:
        if (quote.available_at > decision_at or decision_at >= quote.last_trade_at
                or decision_at - quote.event_at > max_age):
            continue
        prior = latest.get(quote.instrument_id)
        if prior is None or quote.event_at > prior.event_at:
            latest[quote.instrument_id] = quote
    return sorted(latest.values(), key=lambda q: q.instrument_id)


def write_synthetic(path: Path, manifest: Path, quotes: Iterable[Quote], seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("synthetic data requires a nonnegative integer seed")
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=QUOTE_FIELDS, lineterminator="\n")
        writer.writeheader()
        for quote in quotes:
            row = asdict(quote)
            for name in ("last_trade_at", "expires_at", "event_at", "available_at"):
                row[name] = row[name].isoformat()
            writer.writerow(row)
    payload = Provenance(
        "volmm synthetic generator", "reference-chain-v1", "volmm.surface.synthetic_chain",
        datetime.now(timezone.utc).isoformat(), "original synthetic scenario; release pending",
        "1", "generator → canonical UTC snapshot CSV", sha256_file(path), Evidence.SYNTHETIC, seed,
    )
    with manifest.open("x", encoding="utf-8") as file:
        json.dump(asdict(payload), file, sort_keys=True, indent=2)
        file.write("\n")
