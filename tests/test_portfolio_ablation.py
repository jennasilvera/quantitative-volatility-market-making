"""Verify path pairing, orthogonal policy contrasts and artifact integrity."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from volmm.portfolio_ablation import POLICIES, portfolio_ablation
from volmm.portfolio_study import MODELS
from volmm.simulation import REGIMES

CONFIG = Path(__file__).resolve().parents[1] / "configs/portfolio.json"


class PortfolioAblationTests(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.run = Path(self.directory.name)
        self.cfg = {**json.loads(CONFIG.read_text()), "paths": 20, "bootstrap_repetitions": 200}
        (self.run / "config.json").write_text(json.dumps(self.cfg))
        (self.run / "portfolio_inputs.json").write_text(json.dumps({
            "hash_by_regime": {regime: "0" * 64 for regime in REGIMES}
        }))
        self.rows = [
            [regime, execution, policy, "periodic", path, path + shift, 1, 2]
            for regime in REGIMES for execution in MODELS
            for policy, shift in zip(POLICIES, (0, 2, 4, 9), strict=True)
            for path in range(20)
        ]
        self.names = ("regime", "execution", "policy", "hedge", "path", "net_pnl", "max_drawdown", "mean_abs_inventory")
        self.write()

    def write(self):
        p = self.run / "portfolio_paths.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.names)
            writer.writerows(self.rows)
        artifacts = {name: sha256((self.run / name).read_bytes()).hexdigest()
                     for name in ("config.json", "portfolio_inputs.json", "portfolio_paths.csv")}
        (self.run / "manifest.json").write_text(json.dumps({
            "status": "completed", "study": "synthetic_portfolio_v1", "classification": "D",
            "seed": self.cfg["seed"], "artifacts": artifacts,
        }))

    def test_known_path_interaction_stays_exact_under_resampling(self):
        result = portfolio_ablation(self.run)
        self.assertEqual(len(result["cells"]), 6)
        self.assertEqual(result["primary"]["mean"], 3)
        self.assertEqual(result["primary"]["lower_95"], 3)
        self.assertEqual(result["primary"]["upper_95"], 3)
        self.assertEqual(result["cells"][0]["contrasts"]["cara_given_markout"]["net_pnl"]["mean"], 5)

    def test_row_order_does_not_change_pairing(self):
        prior = portfolio_ablation(self.run)["cells"]
        self.rows.reverse()
        self.write()
        self.assertEqual(prior, portfolio_ablation(self.run)["cells"])

    def test_unmatched_and_duplicate_paths_are_rejected(self):
        record = self.rows.pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "complete path sets"):
            portfolio_ablation(self.run)
        self.rows.extend([record, record])
        self.write()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            portfolio_ablation(self.run)

    def test_byte_tampering_rejected(self):
        with (self.run / "portfolio_paths.csv").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            portfolio_ablation(self.run)
