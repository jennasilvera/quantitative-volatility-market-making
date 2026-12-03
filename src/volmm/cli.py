"""Command-line entry point for local research."""

import argparse
import json
import logging
import sys
from pathlib import Path

from .forecast import evaluate_forecasts, forecast_inference, read_returns
from .forecast_calendar import run_calendar
from .hedge_stress import run_hedge_stress
from .calibration_study import compare_models, controlled_quotes, evaluate_snapshot, joined_chain
from .portfolio_ablation import portfolio_ablation
from .portfolio_study import run_portfolio
from .quotes import load_quotes, sha256_file, utc_time
from .research import benchmark, run_reference
from .replay import Rules, read_tape, replay


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="volmm")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("reference", help="run the frozen controlled reference experiments")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    portfolio = commands.add_parser("portfolio", help="run the frozen multi-option synthetic study")
    portfolio.add_argument("--config", type=Path, required=True)
    portfolio.add_argument("--out", type=Path, required=True)
    ablation = commands.add_parser("portfolio-ablation", help="decompose CARA and markout on matched portfolio paths")
    ablation.add_argument("--run", type=Path, required=True)
    ablation.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("validate-data", help="validate canonical snapshot CSV and provenance")
    check.add_argument("--quotes", type=Path, required=True)
    check.add_argument("--manifest", type=Path, required=True)
    verify = commands.add_parser("verify", help="validate checksums of a completed reference run")
    verify.add_argument("run", type=Path)
    forecast = commands.add_parser("forecast", help="compare variance forecasts using a local daily return file")
    forecast.add_argument("--returns", type=Path, required=True)
    forecast.add_argument("--train-rows", type=int, required=True)
    forecast.add_argument("--horizon", type=int, default=5)
    forecast.add_argument("--har-close-proxy", action="store_true")
    forecast.add_argument("--out", type=Path, required=True)
    calendar = commands.add_parser("forecast-calendar", help="compare matched 30-day calendar variance forecasts")
    for name in ("returns", "implied", "calendar", "manifest", "out"):
        calendar.add_argument("--" + name, type=Path, required=True)
    calendar.add_argument("--train-rows", type=int, required=True)
    calendar.add_argument("--max-delay-seconds", type=int, default=900)
    calibration = commands.add_parser("calibrate", help="run synthetic recovery or fit a private timestamped chain")
    calibration.add_argument("--out", type=Path, required=True)
    calibration.add_argument("--quotes", type=Path)
    calibration.add_argument("--manifest", type=Path)
    calibration.add_argument("--references", type=Path)
    calibration.add_argument("--reference-sha256")
    calibration.add_argument("--reference-rights")
    calibration.add_argument("--as-of")
    calibration.add_argument("--max-age-seconds", type=float, default=90)
    replay_parser = commands.add_parser("replay", help="replay passive responses to a verified one-venue tape")
    for name in ("tape", "manifest", "out"):
        replay_parser.add_argument("--" + name, type=Path, required=True)
    replay_parser.add_argument("--rules", type=Path, help="JSON override of predeclared replay rules")
    stress = commands.add_parser("hedge-stress", help="compare discrete hedges under synthetic jump and liquidity stress")
    stress.add_argument("--config", type=Path, required=True)
    stress.add_argument("--out", type=Path, required=True)
    commands.add_parser("benchmark", help="measure reference workload throughput")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        if args.command == "reference":
            manifest, status = run_reference(args.config, args.out, ["volmm", *(sys.argv[1:] if argv is None else argv)])
            print(json.dumps({"run_id": manifest["run_id"], "status": manifest["status"]}, sort_keys=True))
            return status
        if args.command == "portfolio":
            manifest = run_portfolio(args.config, args.out, ["volmm", *(sys.argv[1:] if argv is None else argv)])
            print(json.dumps({"run_id": manifest["run_id"], "status": manifest["status"]}, sort_keys=True))
        elif args.command == "portfolio-ablation":
            result = portfolio_ablation(args.run)
            with args.out.open("x", encoding="utf-8") as file:
                json.dump(result, file, sort_keys=True, indent=2, allow_nan=False)
                file.write("\n")
        elif args.command == "validate-data":
            quotes, provenance = load_quotes(args.quotes, args.manifest)
            print(json.dumps({"dataset_id": provenance.dataset_id, "rows": len(quotes),
                              "evidence": provenance.evidence, "file_sha256": provenance.file_sha256}))
        elif args.command == "verify":
            manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
            artifacts = manifest["artifacts"]
            if manifest["status"] != "completed" or not artifacts:
                raise ValueError(f"run status is {manifest['status']}")
            for name, expected in artifacts.items():
                if Path(name).name != name or sha256_file(args.run / name) != expected:
                    raise ValueError(f"artifact hash mismatch: {name}")
            print(json.dumps({"run_id": manifest["run_id"], "verified_files": len(artifacts)}))
        elif args.command == "replay":
            rules = Rules(**json.loads(args.rules.read_text(encoding="utf-8"))) if args.rules else Rules()
            tape, events = read_tape(args.tape, args.manifest)
            result = replay(tape, events, rules)
            with args.out.open("x", encoding="utf-8") as file:
                json.dump(result, file, sort_keys=True, indent=2, allow_nan=False)
                file.write("\n")
        elif args.command == "hedge-stress":
            results = run_hedge_stress(args.config)
            with args.out.open("x", encoding="utf-8") as file:
                json.dump(results, file, sort_keys=True, indent=2, allow_nan=False)
                file.write("\n")
        elif args.command == "forecast-calendar":
            results = run_calendar(args.returns, args.implied, args.calendar, args.manifest,
                                   train_count=args.train_rows, max_delay_seconds=args.max_delay_seconds)
            with args.out.open("x", encoding="utf-8") as file:
                json.dump(results, file, sort_keys=True, indent=2, allow_nan=False)
                file.write("\n")
        elif args.command == "forecast":
            dataset_hash = sha256_file(args.returns)
            data = read_returns(args.returns)
            if sha256_file(args.returns) != dataset_hash:
                raise ValueError("return file changed during import")
            results = evaluate_forecasts(data, train_count=args.train_rows, horizon=args.horizon,
                                         include_har_proxy=args.har_close_proxy)
            results["input_sha256"] = dataset_hash
            results["paired_qlike"] = forecast_inference(results)
            with args.out.open("x", encoding="utf-8") as file:
                json.dump(results, file, sort_keys=True, indent=2, allow_nan=False)
                file.write("\n")
        elif args.command == "calibrate":
            required = (args.quotes, args.manifest, args.references, args.reference_sha256,
                        args.reference_rights, args.as_of)
            if any(required):
                if not all(required):
                    raise ValueError("private calibration requires quotes, manifest, references, checksum, rights and as-of time")
                training, provenance = joined_chain(
                    args.quotes, args.manifest, args.references, reference_sha256=args.reference_sha256,
                    reference_rights=args.reference_rights, decision_at=utc_time(args.as_of),
                    age_seconds=args.max_age_seconds,
                )
                results = evaluate_snapshot(training)
                results["classification"] = "A" if provenance["quote_provenance"]["evidence"] == "observed" else "D"
                results["data_provenance"] = provenance
                passed = results["ssvi"]["surface"] is not None
            else:
                training, withheld = controlled_quotes()
                results = compare_models(training, withheld)
                results["classification"] = "D"
                scores = results["scores"].get("withheld", {})
                directions = results["heston"]["relative_singular_values"]
                gap = results["max_numerical_gap_points"]
                results["passed"] = bool(
                    "heston" in scores and "flat" in scores and len(directions) == 5
                    and min(directions) > 1e-6 and gap is not None and gap < .00002
                    and scores["heston"]["rmse_points"] < scores["flat"]["rmse_points"]
                )
                passed = results["passed"]
            with args.out.open("x", encoding="utf-8") as file:
                json.dump(results, file, sort_keys=True, indent=2, allow_nan=False)
                file.write("\n")
            if not passed:
                return 1
        else:
            print(json.dumps(benchmark(), sort_keys=True, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as error:
        logging.error("%s", error)
        return 1
    except KeyboardInterrupt:
        logging.error("Experiment interrupted")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
