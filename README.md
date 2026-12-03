# Quantitative volatility market making

Reproducible research software for European options. The repository implements a numerical verification suite and a controlled study of volatility surface recovery, inventory control, hedging frequency, and execution uncertainty. The observed-market acquisition target is SPXW. All supplied market observations are explicitly synthetic.

## Install and reproduce

Supported environment for this checkpoint is Python 3.12 on Linux. The core depends on pinned NumPy and SciPy. A compatible TeX Live installation is required to rebuild the compiled paper.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
volmm reference --config configs/reference.json --out .runs/reference
volmm verify .runs/reference
python tools/audit_reference.py .runs/reference
```

The frozen reference run took about eight seconds on the recorded Linux CPU with a process peak RSS near 95 MiB. Timings vary by machine. The command reserves a new output directory. A partial run remains available for diagnosis, and a repeat uses a new output directory.

```bash
volmm validate-data --quotes .runs/reference/synthetic_quotes.csv --manifest .runs/reference/source_manifest.json
volmm benchmark
python -m pip install -e '.[report]'
python publication/build_figures.py .runs/reference
cd publication
pdflatex -interaction=nonstopmode -halt-on-error Options_Research_Checkpoint.tex
pdflatex -interaction=nonstopmode -halt-on-error Options_Research_Checkpoint.tex
```

A frozen source archive contains `reference/run/`, the review output and a Git bundle for history. A bundle can be cloned with `git clone quantitative-volatility-market-making.bundle options-research`. The fresh clone has source history. The supplied reference and report artifacts are outside that Git history and are embedded in the ZIP. The version for a historical rerun is in the reference manifest. Current source adds forecasting and review tooling after the recorded numerical run commit.

## Multi-option execution and settlement

Version 0.2.0 adds a synthetic portfolio study with six quote policies, periodic and threshold hedges, gross inventory reservation for outstanding quotes, and timed cash settlement. It supplies exact-cent FIFO postings and separates realized gross P&L, unrealized revaluation, fees and exercise cash. The study has its own frozen configuration.

```bash
volmm portfolio --config configs/portfolio.json --out .runs/portfolio
volmm verify .runs/portfolio
python tools/audit_portfolio.py .runs/portfolio > .runs/portfolio-audit.json
python publication/build_portfolio_report.py .runs/portfolio .runs/portfolio-audit.json
python publication/build_portfolio_dashboard.py .runs/portfolio --out .runs/portfolio-explorer.html
```

The PDF source is `publication/Portfolio_Execution_Research.tex` and the offline explorer opens in a browser. Compile the new PDF from the publication folder with the TeX commands above and the new source filename. The archive includes all six ledger traces, paired cell outputs, manifests and the report. Evidence and remaining issues appear in the [portfolio validation record](docs/PORTFOLIO_VALIDATION.md). The original reference commands still run the single-option study.

## Close-to-close variance comparison

Supply privately held daily log returns and an explicit timestamp for when each observation became usable. The CSV header is `observation_at,available_at,log_return`, with both times in ISO-8601 UTC. Validate exchange calendars and vendor lineage upstream. The workflow freezes GARCH and historical-mean estimates at the chronological split. It uses currently available returns for rolling and EWMA estimates, and excludes origins that fall at or after the next target observation. Optional HAR uses 1-, 5- and 22-observation averages of squared close-to-close returns as proxy features. The workflow adds paired dependence-aware QLIKE diagnostics when enough held-out observations are available. See the [forecast methodology](docs/FORECAST_METHOD.md).

```bash
volmm forecast --returns data/private/returns.csv --train-rows 500 --horizon 5 --out .runs/forecast.json
```

## Research material

| Purpose | Reference |
| --- | --- |
| Data feasibility and licenses | [Acquisition strategy](docs/RESEARCH_FEASIBILITY.md), [import contract and provenance](docs/DATA_PROVENANCE.md) |
| Governance | [Charter](docs/RESEARCH_CHARTER.md), [experiment protocol](docs/EXPERIMENT_PROTOCOL.md), [decision record](docs/DECISIONS.md) |
| Models | [Mathematics and model risk](docs/MATHEMATICAL_FOUNDATIONS.md), [execution and accounting](docs/EXECUTION_ASSUMPTIONS.md) |
| Verification | [Model validation and gates](docs/VALIDATION_AND_RELEASE.md), [audit utility](tools/audit_reference.py) |
| Publication | [Manuscript source](publication/Options_Research_Checkpoint.tex), [reference bibliography](docs/references.bib) |

## Programmatic entry points

`volmm.pricing` supplies European pricing, inverse volatility, analytical Greeks and independent numerical methods. `volmm.heston` provides the stochastic-volatility pricing alternative. `volmm.quotes` validates point-in-time quote data. `volmm.surface` fits and evaluates SSVI. `volmm.portfolio` aggregates and shocks common-underlying holdings. `volmm.simulation` controls synthetic flow, orders and positions. `volmm.ledger` maintains signed cash and contract accounting. `volmm.forecast` compares daily-return variance forecasts. `volmm.research` records environment-specific manifests and evidence artifacts.

The GitHub workflow runs the controlled checks. The local experiment has no venue or brokerage connection. See the [software license](LICENSE) and [research release scope](docs/RELEASE_SCOPE.md).

## Calibration and private inputs

Run the frozen synthetic recovery check with `volmm calibrate --out .runs/calibration.json`. To fit a private snapshot, supply a canonical quote CSV and provenance manifest, a forward-reference CSV via `--references`, its `--reference-sha256`, a `--reference-rights` record, and an explicit UTC `--as-of` timestamp. The reference CSV columns are underlying, expires_at, event_at, available_at, forward, discount. Both files must describe the same underlying and exact maturity, with an observation-age limit supplied by `--max-age-seconds`. Fitted data and prices are private by default.

The forecast command also reports paired QLIKE differences, Bartlett HAC confidence intervals and Holm-adjusted p-values. Refer to the [calibration and forecasting protocol](docs/CALIBRATION_PROTOCOL.md) for controls and limitations.

## Replay a one-venue option tape

~~~bash
mkdir -p .runs
volmm replay --tape data/replay-fixture.csv --manifest data/replay-fixture.json --out .runs/replay.json
~~~

The supplied tape is a synthetic integration fixture. Feed adapters can use the same ingestion path for one SPXW instrument and session with authorized data, exchange and receipt timestamps, venue sequence, displayed size and identified aggressor. The [replay specification](docs/TAPE_REPLAY.md) defines the schema, fill eligibility, timing and conditions for observed-data claims.

## Match implied and historical variance on 30 calendar days

The [calendar forecast protocol](docs/CALENDAR_VARIANCE.md) defines the timestamped same-underlying inputs, annualization and receipt rules for `volmm forecast-calendar`. The [empirical forecast protocol](docs/EMPIRICAL_FORECAST_PROTOCOL.md) specifies the separate fixed-vintage broad U.S. equity return comparison. The latter uses locally acquired research data and emits aggregate metrics. Its observation anchors are reconstructed and do not establish historical receipt times.

## Hedge a fixed multi-option book under joint stress

~~~bash
mkdir -p .runs
volmm hedge-stress --config configs/hedge_stress.json --out .runs/hedge-stress.json
~~~

The [hedge stress protocol](docs/HEDGE_STRESS_PROTOCOL.md) compares discrete schedules and cost-aware bands using common synthetic paths, a fixed option book and an exact-cent ledger. It contrasts diffusion-only delta with a lognormal-jump delta while keeping the valuation marks fixed across hedge policies. The receipt separates return carry, crossed quotes, fees and pre-rebalance shock-window P&L.

## Attribute CARA and adverse-selection policy effects

~~~bash
volmm portfolio --config configs/portfolio_replication.json --out .runs/portfolio-replication
volmm portfolio-ablation --run .runs/portfolio-replication --out .runs/portfolio-ablation.json
~~~

The [factorial protocol](docs/PORTFOLIO_ABLATION_PROTOCOL.md) uses four policy arms with identical path identities and a separately frozen replication seed. It measures each individual adjustment, conditional adjustments, and their interaction.

## Research papers and evidence

See the [research series](publication/RESEARCH_SERIES.md) for the papers and archive paths, and the [resume evidence register](RESUME_EVIDENCE.md) for exact claims and reproduction commands.
