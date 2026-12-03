"""Path-matched factorial contrasts for CARA and adverse-selection adjustments."""

import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from .portfolio_study import MODELS, StudyConfig
from .research import _paired_difference
from .simulation import REGIMES

POLICIES = ("symmetric", "cara", "markout", "cara_markout")
METRICS = ("net_pnl", "max_drawdown", "mean_abs_inventory")
BOOTSTRAP_SEED = 202612042
REQUIRED = {"regime", "execution", "hedge", "policy", "path", *METRICS}


def read_verified(run: Path, manifest: dict, filename: str) -> bytes:
    content = (run / filename).read_bytes()
    if sha256(content).hexdigest() != manifest["artifacts"][filename]:
        raise ValueError(f"ablation input hash mismatch: {filename}")
    return content


def portfolio_ablation(run: Path) -> dict:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["status"], manifest["study"], manifest["classification"]) != (
        "completed", "synthetic_portfolio_v1", "D"
    ):
        raise ValueError("ablation requires a completed synthetic portfolio run")
    config = StudyConfig.read(read_verified(run, manifest, "config.json"))
    generators = json.loads(read_verified(run, manifest, "portfolio_inputs.json"))
    hashes = generators["hash_by_regime"]
    if hashes.keys() != set(REGIMES) or config.seed != manifest["seed"]:
        raise ValueError("ablation source paths or seed do not match the run")
    path_data = read_verified(run, manifest, "portfolio_paths.csv")
    reader = csv.DictReader(StringIO(path_data.decode("utf-8"), newline=""))
    if (reader.fieldnames is None or not REQUIRED <= set(reader.fieldnames)
            or len(set(reader.fieldnames)) != len(reader.fieldnames)):
        raise ValueError("invalid portfolio path schema for ablation")

    matched: dict[tuple[str, str, str], dict[int, list[float]]] = {
        (regime, execution, policy): {} for regime in REGIMES for execution in MODELS for policy in POLICIES
    }
    for row in reader:
        if None in row or any(item is None for item in row.values()):
            raise ValueError("invalid ablation row width")
        if row["hedge"] != "periodic" or row["policy"] not in POLICIES:
            continue
        key = row["regime"], row["execution"], row["policy"]
        path = int(row["path"])
        values = [float(row[metric]) for metric in METRICS]
        if key not in matched or not 0 <= path < config.paths or path in matched[key] or not np.isfinite(values).all():
            raise ValueError("duplicate, nonfinite or unknown portfolio path for factorial comparison")
        matched[key][path] = values

    expected_ids = set(range(config.paths))
    if any(paths.keys() != expected_ids for paths in matched.values()):
        raise ValueError("factorial cells must contain identical complete path sets")

    entries = []
    for regime in REGIMES:
        for execution in MODELS:
            values = {
                policy: np.asarray([matched[regime, execution, policy][i] for i in range(config.paths)])
                for policy in POLICIES
            }
            symmetric, cara, markout, both = (values[policy] for policy in POLICIES)
            effects = {
                "cara_alone": cara - symmetric,
                "cara_given_markout": both - markout,
                "markout_alone": markout - symmetric,
                "markout_given_cara": both - cara,
                "combined_minus_symmetric": both - symmetric,
                "interaction": both - cara - markout + symmetric,
            }
            contrasts = {}
            for name, matrix in effects.items():
                contrasts[name] = {
                    metric: _paired_difference(np.zeros(config.paths), matrix[:, i], config.bootstrap_repetitions,
                                               np.random.default_rng(BOOTSTRAP_SEED))
                    for i, metric in enumerate(METRICS)
                }
            entries.append({
                "regime": regime, "execution": execution, "paths": config.paths,
                "means": {
                    policy: dict(zip(METRICS, array.mean(axis=0).tolist(), strict=True))
                    for policy, array in values.items()
                },
                "contrasts": contrasts,
            })
    primary = next(row for row in entries if row["regime"] == "baseline" and row["execution"] == "conservative")
    return {
        "classification": "D",
        "seed": config.seed,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": config.bootstrap_repetitions,
        "path_hashes": hashes,
        "input_portfolio_paths_sha256": manifest["artifacts"]["portfolio_paths.csv"],
        "primary": {"regime": "baseline", "execution": "conservative", "metric": "net_pnl",
                    **primary["contrasts"]["interaction"]["net_pnl"]},
        "cells": entries,
    }
