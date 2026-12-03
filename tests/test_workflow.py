import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from volmm.cli import main


class WorkflowTests(unittest.TestCase):
    def test_reference_workflow_and_tamper_detection(self):
        config_path = Path(__file__).resolve().parents[1] / "configs" / "reference.json"
        settings = json.loads(config_path.read_text())
        settings.update(paths=20, steps=22, bootstrap_repetitions=200)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            case = root / "config.json"
            run = root / "run"
            case.write_text(json.dumps(settings))
            self.assertEqual(main(["reference", "--config", str(case), "--out", str(run)]), 0)
            self.assertEqual(main(["verify", str(run)]), 0)
            with (run / "pricing.csv").open("a") as file:
                file.write("corrupt\n")
            self.assertEqual(main(["verify", str(run)]), 1)
            self.assertEqual(main(["reference", "--config", str(case), "--out", str(run)]), 1)

    def test_failed_run_retains_status_and_configuration(self):
        config = Path(__file__).resolve().parents[1] / "configs" / "reference.json"
        with TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            with patch("volmm.research.pricing_study", side_effect=ArithmeticError("injected failure")):
                self.assertEqual(main(["reference", "--config", str(config), "--out", str(run)]), 1)
            record = json.loads((run / "manifest.json").read_text())
            self.assertEqual(record["status"], "failed")
            self.assertIn("injected failure", record["failure"])
            self.assertTrue((run / "config.json").exists())
