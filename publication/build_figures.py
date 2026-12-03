"""Build manuscript tables and figures from a verified reference run."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42})
import matplotlib.pyplot as plt
import numpy as np

from volmm.quotes import sha256_file
from volmm.surface import Surface


BLUE, ORANGE, GRAY = "#164875", "#9F4E25", "#54606C"
LABELS = {"conservative": "Conservative", "higher_access": "Higher access"}
REGIMES = {"baseline": "Baseline", "adverse_flow": "Informative flow", "liquidity_shock": "Liquidity stress"}


def read_json(run: Path, filename: str) -> dict:
    return json.loads((run / filename).read_text(encoding="utf-8"))


def macro(file, name: str, value: str) -> None:
    file.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")


def emit_rows(file, name: str, rows: list[list[str]]) -> None:
    file.write(f"\\newcommand{{\\{name}}}{{%\n")
    for row in rows:
        file.write(" & ".join(row) + r" \\" + "\n")
    file.write("}\n")


def save_figures(fig, path: Path, name: str) -> None:
    for extension in ("pdf", "png"):
        kwargs = {"dpi": 220} if extension == "png" else {}
        fig.savefig(path / f"{name}.{extension}", **kwargs)
    plt.close(fig)


def plot_surface(run: Path, output: Path) -> None:
    with (run / "surface_residuals.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["fit_sample"] == "narrow" and row["model"] == "ssvi"]
    fits = read_json(run, "surface_fits.json")
    ssvi = Surface(**fits["narrow_ssvi"]["surface"])
    flat = Surface(**fits["narrow_flat"]["surface"])
    fig, axes = plt.subplots(1, 3, figsize=(7.7, 2.65), layout="constrained", sharey=True)
    for i, t in enumerate(ssvi.maturities):
        ax = axes[i]
        k = np.linspace(-0.18, 0.18, 160)
        ax.plot(k, [100 * ssvi.implied_vol(t, x) for x in k], color=BLUE, lw=2, label="SSVI")
        ax.plot(k, [100 * flat.implied_vol(t, x) for x in k], color=ORANGE, linestyle="--",
                lw=1.25, label="Flat comparator")
        used = [float(r["log_forward_moneyness"]) for r in rows
                if float(r["years"]) == t and r["sampled"] == "True"]
        ax.axvspan(min(used), max(used), color=BLUE, alpha=.10, label="Fitted strike region")
        ax.set_title(f"{round(t * 365)} days", loc="left", color=BLUE, fontweight="semibold", fontsize=10)
        ax.set_xlabel("Log-forward moneyness")
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Annualized implied volatility (%)")
    axes[-1].legend(frameon=False, fontsize=7.5, loc="upper right")
    save_figures(fig, output, "surface_synthetic")


def plot_execution(execution: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 3.1), layout="constrained", sharey=True)
    combos = [(regime, model) for regime in REGIMES for model in LABELS]
    ypos = range(len(combos) - 1, -1, -1)
    for ax, metric, title, unit in zip(
        axes, ("mean_abs_inventory", "net_pnl"), ("Average absolute inventory", "Terminal net P&L"),
        ("Policy difference (contracts)", "Policy difference (USD)"), strict=True,
    ):
        ax.axvline(0, color=GRAY, lw=.8, ls="--")
        for i, (regime, model) in enumerate(combos):
            group = next(d for d in execution["paired_differences"] if
                         (d["regime"], d["execution"], d["hedge"], d["metric"]) == (regime, model, "none", metric))
            value = group["mean"]
            ax.errorbar(value, ypos[i], xerr=[[value - group["lower_95"]], [group["upper_95"] - value]],
                        marker="o" if model == "conservative" else "s", ls="none",
                        color=BLUE if model == "conservative" else ORANGE, capsize=3, markersize=4)
        ax.set_title(title, loc="left", color=BLUE, fontweight="semibold", fontsize=10)
        ax.set_xlabel(unit)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.22)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(list(ypos), [f"{REGIMES[r]} · {LABELS[m]}" for r, m in combos])
    save_figures(fig, output, "execution_differences")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "generated")
    args = parser.parse_args()
    manifest = read_json(args.run, "manifest.json")
    for name, checksum in manifest["artifacts"].items():
        if Path(name).name != name or sha256_file(args.run / name) != checksum:
            raise RuntimeError(f"artifact checksum mismatch for {name}")
    if manifest["status"] != "completed":
        raise RuntimeError("publication requires completed run")
    args.out.mkdir(parents=True, exist_ok=True)
    pricing = read_json(args.run, "pricing_summary.json")
    surface = read_json(args.run, "surface_summary.json")
    execution = read_json(args.run, "execution_summary.json")
    benchmark = read_json(args.run, "benchmarks.json")

    with (args.out / "results.tex").open("w", encoding="utf-8") as file:
        macros = {
            "RunID": manifest["run_id"], "SourceCommit": (manifest["source"]["commit"] or "unavailable")[:12],
            "SampleSeed": str(manifest["seed"]), "RunDate": datetime.fromisoformat(manifest["completed_at_utc"]).strftime("%d %B %Y"),
            "Elapsed": f'{(datetime.fromisoformat(manifest["completed_at_utc"]) - datetime.fromisoformat(manifest["started_at_utc"])).total_seconds():.2f}',
            "PricingCases": str(pricing["contracts"]),
            "MCCovered": str(pricing["mc_coverage_count"]), "MCTrials": str(pricing["mc_sample_size"]),
            "MaxCRRError": f'{pricing["max_crr_error"]:.6f}',
            "MaxQuadError": r"$" + f'{pricing["max_quadrature_error"] / 1e-13:.2f}' + r"\times10^{-13}$",
            "PathsPerCell": str(execution["paths_per_cell"]),
            "TotalRuns": f'{sum(cell["paths"] for cell in execution["cells"]):,}',
            "PrimaryMean": f'{execution["primary"]["mean"]:.3f}',
            "PrimaryLow": f'{execution["primary"]["lower_95"]:.3f}',
            "PrimaryHigh": f'{execution["primary"]["upper_95"]:.3f}',
            "RSS": f'{benchmark["process_peak_rss_bytes"] / 2**20:.1f}',
        }
        for name, value in macros.items():
            macro(file, name, value)
        groups = {(group["fit_sample"], group["model"], group["evaluated_in_fit"]): group
                  for group in surface["groups"]}
        emit_rows(file, "SurfaceRows", [
            [label, str(groups[sample, "ssvi", in_fit]["quotes"]),
             f'{groups[sample, "ssvi", in_fit]["band_coverage"]:.1%}'.replace("%", r"\%"),
             f'{groups[sample, "flat", in_fit]["band_coverage"]:.1%}'.replace("%", r"\%"),
             f'{groups[sample, "ssvi", in_fit]["band_loss"]:.4f}', f'{groups[sample, "flat", in_fit]["band_loss"]:.4f}']
            for label, sample, in_fit in (
                ("Full chain", "all", True), ("Central fit, withheld strikes", "central", False),
                ("Narrow fit, withheld strikes", "narrow", False),
            )
        ])
        emit_rows(file, "ExecutionRows", [
            [REGIMES[c["regime"]], LABELS[c["execution"]],
             "Symmetric" if c["policy"] == "symmetric" else "Inventory-aware",
             f'{c["mean_abs_inventory"]:.3f}', f'{c["mean_net_pnl"]:.2f}',
             f'{c["pnl_std"]:.2f}', f'{c["expected_shortfall_95_loss"]:.2f}']
            for c in execution["cells"] if c["hedge"] == "none"
        ])
        emit_rows(file, "BenchmarkRows", [
            [label, f'{benchmark["workloads"][key]["median_nanoseconds_per_call"] / 1e3:.2f}',
             f'{benchmark["workloads"][key]["p95_batch_mean_nanoseconds"] / 1e3:.2f}',
             f'{benchmark["workloads"][key]["calls_per_second_at_median"]:,.0f}']
            for key, label in (("scalar_bsm", "Scalar BSM"),
                               ("crr_1024", "CRR, 1,024-step expectation"),
                               ("synthetic_session_90_steps", "One 90-step session"))
        ])
    plot_surface(args.run, args.out)
    plot_execution(execution, args.out)


if __name__ == "__main__":
    main()
