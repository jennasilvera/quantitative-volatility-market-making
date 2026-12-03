"""Generate portfolio research tables and figures directly from audited artifacts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                           "axes.spines.top": False, "axes.spines.right": False,
                           "axes.labelcolor": "#304457", "xtick.color": "#304457", "ytick.color": "#304457"})
import matplotlib.pyplot as plt

from volmm.quotes import sha256_file

POLICIES = {"symmetric": "Symmetric", "inventory": "Inventory heuristic", "cara": "CARA",
            "greek": "Greek-aware", "markout": "Markout-aware", "cara_markout": "CARA + markout"}
REGIMES = {"baseline": "Baseline", "adverse_flow": "Informative flow", "liquidity_shock": "Liquidity shock"}
COLORS = ("#174B73", "#AA4E35", "#177368", "#6352A5", "#777666", "#1F2E3C")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def extract(run: Path) -> dict:
    manifest = read_json(run / "manifest.json")
    if manifest["status"] != "completed" or any(
        Path(name).name != name or sha256_file(run / name) != expected
        for name, expected in manifest["artifacts"].items()
    ):
        raise ValueError("completed, verified portfolio results are required")
    return manifest


def write_tables(output: Path, manifest: dict, result: dict, audit: dict) -> None:
    primary = result["primary"]
    if audit["run_id"] != manifest["run_id"] or audit["sessions_reconciled"] != result["total_sessions"]:
        raise ValueError("audit and portfolio run do not match")
    cells = {tuple(row[k] for k in ("regime", "execution", "policy", "hedge")): row for row in result["cells"]}
    with (output / "portfolio_results.tex").open("w", encoding="utf-8") as file:
        for name, value in {
            "RunID": manifest["run_id"], "SourceCommit": manifest["source"]["commit"][:12],
            "PathCount": result["paths_per_cell"], "Sessions": f'{result["total_sessions"]:,}',
            "PrimaryMean": f'{primary["mean"]:.2f}', "PrimaryLower": f'{primary["lower_95"]:.2f}',
            "PrimaryUpper": f'{primary["upper_95"]:.2f}',
            "Replicated": audit["reproduced_artifacts"], "TraceCount": audit["traces_replayed"],
            "VerifiedPostings": sum(audit["trace_postings"].values()),
        }.items():
            file.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")
        def table(name, rows):
            file.write(f"\\newcommand{{\\{name}}}{{%\n")
            for row in rows:
                file.write(" & ".join(row) + r" \\" + "\n")
            file.write("}\n")
        metrics = ("mean_net_pnl", "mean_max_drawdown", "es_95_loss", "mean_mean_abs_inventory")
        baseline = (
            [label, *(f'{cells["baseline", "conservative", key, "periodic"][metric]:.2f}' for metric in metrics)]
            for key, label in POLICIES.items()
        )
        table("BaselineRows", baseline)
        table("HedgeRows", (
            [hedge.capitalize(), *(f'{cells["baseline", "conservative", "cara_markout", hedge][metric]:.2f}'
                                   for metric in (*metrics[:3], "mean_hedge_turnover", "mean_fees"))]
            for hedge in ("none", "periodic", "threshold")
        ))
        table("StressRows", (
            [REGIMES[regime], "Conservative" if execution == "conservative" else "Higher access",
             *(f'{cells[regime, execution, "cara_markout", "periodic"][metric]:.2f}' for metric in metrics[:3])]
            for regime in REGIMES for execution in ("conservative", "higher_access")
        ))


def forest(result: dict, output: Path) -> None:
    pairs = (("inventory", "cara", "periodic", "CARA vs inventory"),
             ("cara", "greek", "periodic", "Greek-aware vs CARA"),
             ("cara", "cara_markout", "periodic", "Add markout to CARA"),
             ("cara_markout", "cara_markout", "none", "Remove periodic hedge"),
             ("cara_markout", "cara_markout", "threshold", "Threshold vs periodic hedge"))
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 2.95), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("max_drawdown", "net_pnl"),
                                 ("Maximum drawdown difference", "Net P&L difference"), strict=True):
        ax.axvline(0, color="#647083", ls="--", lw=.9)
        for i, (left, right, hedge, _) in enumerate(pairs):
            row = next(row for row in result["paired_differences"] if (
                row["regime"], row["execution"], row["left"], row["right"], row["hedge_right"],
                row["metric"]) == ("baseline", "conservative", left, right, hedge, metric))
            m = row["mean"]
            ax.errorbar(m, i, xerr=[[m - row["lower_95"]], [row["upper_95"] - m]], fmt="o",
                        color=COLORS[0] if i == 0 and metric == "max_drawdown" else COLORS[2],
                        ms=5, capsize=3)
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.set_xlabel("USD per synthetic session")
        ax.grid(axis="x", alpha=.2)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(pairs)), [p[3] for p in pairs], fontsize=8)
    axes[0].invert_yaxis()
    fig.savefig(output / "portfolio_comparisons.pdf")
    plt.close(fig)


def trace_chart(run: Path, output: Path) -> None:
    rows = [json.loads(line) for line in (run / "portfolio_trace_cara_markout.jsonl").read_text().splitlines()]
    snapshots = [r for r in rows if r["event"] == "snapshot"]
    fix = next(r for r in rows if r["event"] == "fixing_published")
    contracts = read_json(run / "contracts.json")
    halted = contracts[0]["trade_halt_step"]
    fig, axes = plt.subplots(3, 1, figsize=(7.7, 4.10), sharex=True, layout="constrained")
    times = [r["step"] for r in snapshots]
    axes[0].plot(times, [r["equity_usd"] for r in snapshots], color=COLORS[0], lw=1.7)
    axes[0].set_ylabel("Equity (USD)")
    axes[1].plot(times, [r["cash_cents"] / 100 for r in snapshots], color=COLORS[1], lw=1.3)
    axes[1].set_ylabel("Cash (USD)")
    axes[2].step(times, [r["gross_inventory"] for r in snapshots], where="post",
                 label="Filled", color=COLORS[0], lw=1.5)
    axes[2].step(times, [r["reserved_inventory"] for r in snapshots], where="post",
                 label="With open-order exposure", color=COLORS[2], lw=1.3)
    axes[2].legend(loc="lower left", frameon=False, ncol=2, fontsize=8)
    axes[2].set_ylabel("Gross contracts")
    axes[2].set_xlabel("Session step")
    for ax in axes:
        ax.axvspan(halted, fix["visible_step"], color=COLORS[4], alpha=.15)
        ax.grid(axis="y", alpha=.24)
    fig.savefig(output / "portfolio_trace.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "generated_portfolio")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = extract(args.run)
    result = read_json(args.run / "portfolio_summary.json")
    write_tables(args.out, manifest, result, read_json(args.audit))
    forest(result, args.out)
    trace_chart(args.run, args.out)
