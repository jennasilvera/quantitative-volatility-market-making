"""Reconcile raw portfolio sessions and replay traces without volmm imports."""

import argparse
import csv
import json
from collections import defaultdict, deque
from decimal import Decimal
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean

TOLERANCE = 2e-8


def check(condition: bool, description: str) -> None:
    if not condition:
        raise ArithmeticError(description)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(root: Path) -> dict:
    manifest = load(root / "manifest.json")
    check(manifest["status"] == "completed" and manifest["study"] == "synthetic_portfolio_v1",
          "run with the expected portfolio study and completion status required")
    for name, checksum in manifest["artifacts"].items():
        check(Path(name).name == name, "invalid artifact path")
        check(sha256((root / name).read_bytes()).hexdigest() == checksum, f"hash mismatch {name}")
    return manifest


def replay(path: Path, registry: dict, config: dict) -> dict:
    cash = fees = realized = 0
    quantity = dict.fromkeys(registry, 0)
    lots: dict[str, deque[tuple[int, int]]] = {symbol: deque() for symbol in registry}
    orders = {}
    published = {}
    settlement = set()
    pending_fill = None
    execution_ids = set()
    last_step = -1
    peak_equity = drawdown = 0.0
    postings = fill_count = settled_volume = 0
    close_equity = None
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        step, kind = row["step"], row["event"]
        check(step >= last_step, "trace event out of order")
        last_step = step
        if kind == "order_submitted":
            contract = registry[row["symbol"]]
            key = row["order_id"]
            check(key not in orders and row["activation_step"] > step
                  and row["activation_step"] < contract["trade_halt_step"], "invalid submission")
            orders[key] = {**row, "remaining": row["quantity"], "state": "pending"}
        elif kind == "order_acknowledged":
            order = orders[row["order_id"]]
            check(order["state"] == "pending" and step == order["activation_step"]
                  and row["symbol"] == order["symbol"], "noncausal acknowledgement")
            for other in orders.values():
                if other["symbol"] == order["symbol"] and other["state"] == "active":
                    check(order["side"] * (order["ticks"] - other["ticks"]) < 0 or
                          order["side"] == other["side"], "acknowledged self-cross")
            order["state"] = "active"
        elif kind == "cancel_requested":
            order = orders[row["order_id"]]
            check(order["state"] == "active" and "cancel_at" not in order
                  and row["effective_step"] > step, "invalid cancellation request")
            order["cancel_at"] = row["effective_step"]
        elif kind in ("order_expired", "order_rejected", "cancel_effective"):
            order = orders.pop(row["order_id"])
            check(order["symbol"] == row["symbol"], "contract mismatch ending order")
            if kind == "cancel_effective":
                check(order["cancel_at"] == step and order["state"] == "active", "invalid effective cancel")
            elif kind == "order_expired":
                check(step >= registry[order["symbol"]]["trade_halt_step"] or step == config["steps"],
                      "premature order expiry")
        elif kind in ("partial_fill", "complete_fill"):
            order = orders[row["order_id"]]
            size = abs(row["quantity"])
            check(order["state"] == "active" and step >= order["activation_step"]
                  and step < registry[row["symbol"]]["trade_halt_step"] and pending_fill is None
                  and step < order.get("cancel_at", step + 1), "fill before acknowledgement or after halt")
            check(row["quantity"] == order["side"] * size and order["ticks"] == row["ticks"]
                  and row["symbol"] == order["symbol"] and 0 < size <= order["remaining"]
                  and row["cancel_pending"] == ("cancel_at" in order), "invalid fill size or economics")
            order["remaining"] -= size
            check((order["remaining"] == 0) == (kind == "complete_fill"), "inconsistent filled state")
            if order["remaining"] == 0:
                del orders[row["order_id"]]
            pending_fill = row["symbol"], row["quantity"], row["ticks"]
            fill_count += 1
        elif kind == "fixing_published":
            key = row["expiry_step"]
            check(key <= step == row["visible_step"] and key not in published, "noncausal fixing")
            published[key] = row["index_hundredths"]
        elif kind == "market":
            marks = {**row["marks"], "hedge": row["spot"]}
        elif kind == "posting":
            symbol, trade_quantity = row["symbol"], row["quantity"]
            contract = registry[symbol]
            check(row["event_id"] not in execution_ids, "duplicate ledger event")
            execution_ids.add(row["event_id"])
            if row["kind"] == "settlement":
                check(symbol not in settlement and trade_quantity == -quantity[symbol], "invalid settle size")
                settle_level = published[contract["expiry_step"]]
                sign = 1 if contract["right"] == "call" else -1
                unit = contract["multiplier"] * max(0, sign * (settle_level - contract["strike_hundredths"]))
                settlement.add(symbol)
                settled_volume += abs(trade_quantity)
                fee = config["settlement_fee_cents"]
            else:
                unit = row["price_ticks"] * contract["multiplier"] * 5
                fee = config["hedge_fee_cents"] if symbol == "hedge" else config["option_fee_cents"]
                check(contract["trade_halt_step"] is None or step < contract["trade_halt_step"],
                      "trade posted after halt")
                if row["kind"] == "trade":
                    check(pending_fill == (symbol, trade_quantity, row["price_ticks"]), "posting lacks fill")
                    pending_fill = None
            charge = fee * abs(trade_quantity)
            sign = 1 if trade_quantity > 0 else -1
            matched = 0
            for _ in range(abs(trade_quantity)):
                if lots[symbol] and lots[symbol][0][0] == -sign:
                    lot_sign, cost = lots[symbol].popleft()
                    matched += lot_sign * (unit - cost)
                else:
                    lots[symbol].append((sign, unit))
            change = -trade_quantity * unit - charge
            cash += change
            fees += charge
            realized += matched
            quantity[symbol] += trade_quantity
            check((unit, charge, change, cash, quantity[symbol], matched) ==
                  tuple(row[k] for k in ("unit_cents", "fee_cents", "cash_change_cents", "cash_cents",
                                         "position", "realized_change_cents")), "posting does not reconcile")
            postings += 1
        elif kind == "snapshot":
            active_quantities = defaultdict(int)
            for order in orders.values():
                active_quantities[order["symbol"], order["side"]] += order["remaining"]
            gross = sum(abs(q) for symbol, q in quantity.items() if symbol != "hedge")
            reserved = 0
            for symbol, qty in quantity.items():
                if symbol == "hedge":
                    continue
                local = max(abs(qty + active_quantities[symbol, 1]), abs(qty - active_quantities[symbol, -1]))
                check(local <= config["position_limit"], "outstanding order breaches per-contract limit")
                reserved += local
            check(reserved == row["reserved_inventory"] <= config["gross_limit"]
                  and gross == row["gross_inventory"] and pending_fill is None, "invalid reservation snapshot")
            equity = cash / 100 + sum(quantity[symbol] * marks[symbol] * c["multiplier"]
                                     for symbol, c in registry.items())
            check(isclose(equity, row["equity_usd"], abs_tol=TOLERANCE, rel_tol=0)
                  and row["realized_gross_cents"] == realized and row["fee_cents"] == fees
                  and isclose(row["unrealized_gross_usd"], equity - (realized - fees) / 100,
                              rel_tol=0, abs_tol=TOLERANCE), "marked equity mismatch")
            peak_equity = max(peak_equity, equity)
            drawdown = max(drawdown, peak_equity - equity)
            close_equity = equity
        else:
            raise ValueError(f"unknown trace event {kind}")
    expiring = {symbol for symbol, c in registry.items() if c["expiry_step"] in published}
    check(last_step == config["steps"] and not any(quantity.values()) and not orders
          and not any(lots.values()) and close_equity == cash / 100
          and settlement == expiring and cash == realized - fees,
          "ledger fails terminal reconciliation")
    return {"net_pnl": cash / 100, "gross_pnl": realized / 100, "max_drawdown": drawdown,
            "fees": fees / 100, "postings": postings, "fill_events": fill_count,
            "settlement_contracts": settled_volume}


def audit(root: Path, repeat: Path | None) -> dict:
    manifest = verify_manifest(root)
    config = load(root / "config.json")
    registry = {row["symbol"]: row for row in load(root / "contracts.json")}
    summary = load(root / "portfolio_summary.json")
    groups = defaultdict(dict)
    with (root / "portfolio_paths.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = tuple(row[k] for k in ("regime", "execution", "policy", "hedge"))
            check(row["path"] not in groups[key], "duplicate policy-path cell")
            groups[key][row["path"]] = row
            gains = sum(Decimal(row[k]) for k in (
                "spread_capture", "spot_carry", "gamma_carry", "vol_carry",
                "theta_carry", "residual_carry", "hedge_carry", "expiry_revaluation",
            ))
            costs = sum(Decimal(row[k]) for k in ("hedge_slippage", "liquidation_slippage", "fees"))
            check(abs(gains - costs - Decimal(row["net_pnl"])) < Decimal("2e-8")
                  and Decimal(row["gross_pnl"]) - Decimal(row["fees"]) == Decimal(row["net_pnl"])
                  and int(row["peak_abs_inventory"]) <= int(row["peak_reserved_inventory"]) <= config["gross_limit"],
                  "path cash, attribution or risk cap mismatch")
    total_sessions = sum(map(len, groups.values()))
    check(total_sessions == summary["total_sessions"] and len(summary["cells"]) == len(groups), "cell counts differ")
    for cell in summary["cells"]:
        key = tuple(cell[k] for k in ("regime", "execution", "policy", "hedge"))
        rows = groups[key]
        check(len(rows) == cell["paths"] == config["paths"], "run paths per cell mismatch")
        for name in ("net_pnl", "max_drawdown", "fees"):
            actual_mean = mean(float(row[name]) for row in rows.values())
            check(isclose(actual_mean, cell[f"mean_{name}"], abs_tol=TOLERANCE, rel_tol=0), "summary mean differs")
        descending = sorted((Decimal(-Decimal(row["net_pnl"])) for row in rows.values()), reverse=True)
        amount = Decimal(len(descending)) / 20
        left = amount
        losses = Decimal(0)
        for loss in descending:
            weight = min(left, Decimal(1))
            losses += weight * loss
            left -= weight
            if left == 0:
                break
        check(isclose(float(losses / amount), cell["es_95_loss"], abs_tol=TOLERANCE, rel_tol=0),
              "tail estimate differs")
    a = groups["baseline", "conservative", "inventory", "periodic"]
    b = groups["baseline", "conservative", "cara", "periodic"]
    check(a.keys() == b.keys(), "primary path pair ids differ")
    primary = mean(float(b[i]["max_drawdown"]) - float(x["max_drawdown"]) for i, x in a.items())
    check(isclose(primary, summary["primary"]["mean"], abs_tol=TOLERANCE, rel_tol=0), "paired estimate differs")
    trace_postings = {}
    for path in root.glob("portfolio_trace_*.jsonl"):
        name = path.stem.removeprefix("portfolio_trace_")
        result = replay(path, registry, config)
        raw = groups["baseline", "conservative", name, "periodic"]["0"]
        for key in ("net_pnl", "gross_pnl", "max_drawdown", "fees", "fill_events", "settlement_contracts"):
            check(isclose(result[key], float(raw[key]), abs_tol=TOLERANCE, rel_tol=0), "trace aggregate differs")
        trace_postings[name] = result["postings"]
    check(len(trace_postings) == 6, "expected all six strategy traces")
    identical = 0
    if repeat is not None:
        repeat_manifest = verify_manifest(repeat)
        check(manifest["source"] == repeat_manifest["source"]
              and manifest["artifacts"] == repeat_manifest["artifacts"],
              "same-source rerun differs in artifacts")
        identical = len(manifest["artifacts"])
    return {"run_id": manifest["run_id"], "sessions_reconciled": total_sessions,
            "primary_mean_recomputed": primary, "traces_replayed": len(trace_postings),
            "trace_postings": trace_postings, "reproduced_artifacts": identical}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.repeat), sort_keys=True, indent=2))
