"""Render a portable browser report from a verified synthetic portfolio run."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path


def build(run: Path, output: Path) -> None:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["study"] != "synthetic_portfolio_v1":
        raise ValueError("completed synthetic portfolio study required")
    for name, checksum in manifest["artifacts"].items():
        if Path(name).name != name or sha256((run / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"artifact hash mismatch: {name}")
    cells = {}
    key_fields = ("regime", "execution", "policy", "hedge")
    with (run / "portfolio_paths.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = "|".join(row[name] for name in key_fields)
            cells.setdefault(key, []).append(float(row["net_pnl"]))
    traces = {}
    for file in sorted(run.glob("portfolio_trace_*.jsonl")):
        name = file.stem.removeprefix("portfolio_trace_")
        selected = {"snapshot", "posting", "fixing_published", "order_expired"}
        traces[name] = [event for line in file.read_text(encoding="utf-8").splitlines()
                        if (event := json.loads(line))["event"] in selected]
    data = {
        "run_id": manifest["run_id"],
        "summary": json.loads((run / "portfolio_summary.json").read_text(encoding="utf-8")),
        "config": json.loads((run / "config.json").read_text(encoding="utf-8")),
        "contract_specifications": json.loads((run / "contracts.json").read_text(encoding="utf-8")),
        "cells": cells,
        "traces": traces,
    }
    template = Path(__file__).with_name("portfolio_dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    output.write_text(template.replace("__PORTFOLIO_DATA__", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build(args.run, args.out)
