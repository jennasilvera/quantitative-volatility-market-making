"""Independently replay delivered ledgers and derive summary claims from raw rows."""

import csv
import json
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from math import ceil, erf, isclose, sqrt
from pathlib import Path
from statistics import mean
import argparse


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def audit_run(run: Path, reproduction: Path | None = None) -> dict:
    manifest = read_json(run / "manifest.json")
    limits = read_json(run / "config.json")
    check(manifest["status"] == "completed", "run manifest is not complete")
    for name, checksum in manifest["artifacts"].items():
        check(Path(name).name == name, "noncanonical artifact filename")
        check(sha256((run / name).read_bytes()).hexdigest() == checksum, f"checksum mismatch: {name}")
    with (run / "pricing.csv").open(newline="", encoding="utf-8") as file:
        pricing = list(csv.DictReader(file))
    summary = read_json(run / "pricing_summary.json")
    check(len(pricing) == summary["contracts"] == 240, "pricing count mismatch")
    for method, field in (("quadrature", "max_quadrature_error"), ("crr_1024", "max_crr_error")):
        error = max(abs(float(row["bsm"]) - float(row[method])) for row in pricing)
        check(isclose(error, summary[field], abs_tol=1e-15), f"pricing error for {method}")
    with (run / "monte_carlo.csv").open(newline="", encoding="utf-8") as file:
        trials = list(csv.DictReader(file))
    underlying = 100 * Decimal("-.005").exp()
    discounted_strike = 100 * Decimal("-.01").exp()
    benchmark = float(underlying) * .5 * (1 + erf(.1 / sqrt(2))) - float(discounted_strike) * .5
    covered = sum(float(t["lower_95"]) <= benchmark <= float(t["upper_95"]) for t in trials)
    check(covered == summary["mc_coverage_count"] and len(trials) == summary["mc_sample_size"],
          "Monte Carlo coverage mismatch")

    with (run / "surface_residuals.csv").open(newline="", encoding="utf-8") as file:
        residuals = list(csv.DictReader(file))
    for group in read_json(run / "surface_summary.json")["groups"]:
        selected = [row for row in residuals if row["model"] == group["model"]
                    and row["fit_sample"] == group["fit_sample"]
                    and (row["sampled"] == "True") == group["evaluated_in_fit"]]
        covered = sum(float(row["bid"]) - 1e-10 <= float(row["fitted"]) <= float(row["ask"]) + 1e-10
                      for row in selected)
        check(len(selected) == group["quotes"] and isclose(covered / len(selected), group["band_coverage"]),
              "surface band coverage mismatch")

    grouped = defaultdict(dict)
    with (run / "execution_paths.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            group = tuple(row[key] for key in ("regime", "execution", "hedge", "policy"))
            check(row["path"] not in grouped[group], "unexpected duplicate execution path")
            grouped[group][row["path"]] = row
    execution = read_json(run / "execution_summary.json")
    for cell in execution["cells"]:
        group = tuple(cell[key] for key in ("regime", "execution", "hedge", "policy"))
        paths = grouped[group]
        check(len(paths) == execution["paths_per_cell"], "path count mismatch")
        pnls = sorted(Decimal(row["net_pnl"]) for row in paths.values())
        tail = ceil(len(pnls) / 20)
        check(isclose(float(mean(pnls)), cell["mean_net_pnl"], abs_tol=1e-10), "cell P&L mismatch")
        check(isclose(-float(mean(pnls[:tail])), cell["expected_shortfall_95_loss"], abs_tol=1e-10),
              "cell expected shortfall mismatch")
        for row in paths.values():
            gains = sum(Decimal(row[key]) for key in (
                "option_spread", "spot_carry", "gamma_carry", "vol_carry", "theta_carry",
                "residual_carry", "hedge_carry",
            ))
            costs = sum(Decimal(row[key]) for key in ("hedge_slippage", "liquidation_slippage", "fees"))
            check(abs(gains - costs - Decimal(row["net_pnl"])) < Decimal("2e-8"), "path attribution mismatch")
            check(int(row["peak_abs_inventory"]) <= limits["max_inventory"], "option position-limit violation")

    primary_group = "baseline", "conservative", "none"
    base = grouped[(*primary_group, "symmetric")]
    skew = grouped[(*primary_group, "inventory_aware")]
    check(set(base) == set(skew), "paired paths lack common identifiers")
    difference = mean(float(skew[index]["mean_abs_inventory"]) - float(row["mean_abs_inventory"])
                      for index, row in base.items())
    check(isclose(difference, execution["primary"]["mean"], abs_tol=1e-13), "primary estimand mismatch")

    for strategy in ("symmetric", "inventory_aware"):
        with (run / f"trace_{strategy}.jsonl").open(encoding="utf-8") as file:
            trades = [event for line in file
                      if (event := json.loads(line))["event"] == "portfolio_update"]
        cash = Decimal(0)
        inventory = defaultdict(int)
        identifiers = set()
        for trade in trades:
            key = trade["instrument"]
            multiplier = {"option": 100, "hedge": 5}[key]
            cash -= Decimal(trade["quantity"] * trade["ticks"] * multiplier) / 20
            cash -= Decimal(trade["fee_cents"]) / 100
            check(trade["trade_id"] not in identifiers, "duplicate trace execution identifier")
            identifiers.add(trade["trade_id"])
            inventory[key] += trade["quantity"]
            check(inventory["hedge"] == trade["hedge_position"] and inventory["option"] == trade["option_position"],
                  "trace position mismatch")
            check(cash * 100 == trade["cash_cents"], "trace cash mismatch")
        check(not any(inventory.values()), "trace ends with an open position")
        row = grouped["baseline", "conservative", "periodic", strategy]["0"]
        check(cash == Decimal(row["net_pnl"]), "trace final cash differs from reported session P&L")

    exact = []
    if reproduction:
        second = read_json(reproduction / "manifest.json")
        check(second["source"] == manifest["source"], "repeat source commit differs")
        for name, checksum in manifest["artifacts"].items():
            if name in {"benchmarks.json", "source_manifest.json"}:
                continue
            actual = sha256((reproduction / name).read_bytes()).hexdigest()
            check(checksum == actual == second["artifacts"][name], f"determinism mismatch: {name}")
            exact.append(name)

    return {"run_id": manifest["run_id"], "pricing_cases": len(pricing), "surface_residuals": len(residuals),
            "reconciled_simulations": sum(map(len, grouped.values())), "replayed_ledgers": 2,
            "independently_recomputed_primary": difference, "byte_identical_repeat_artifacts": len(exact),
            "reproduction_run_id": second["run_id"] if reproduction else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--reproduction", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_run(args.run, args.reproduction), sort_keys=True, indent=2))
