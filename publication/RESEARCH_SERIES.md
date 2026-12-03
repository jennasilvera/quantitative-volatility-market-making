# Options and volatility research series

The [v0.7.1 research release](https://github.com/jennasilvera/quantitative-volatility-market-making/releases/tag/v0.7.1) contains the compiled papers and their experiment receipts. The source is pinned at [d9093502](https://github.com/jennasilvera/quantitative-volatility-market-making/commit/d9093502b8998516a3c27e1116205098f2c0b8f9). Open the research ZIP and start with these related papers.

| Paper and research question | Evidence sources within the ZIP | Scope |
| --- | --- | --- |
| `publication/Options_Research_Checkpoint.pdf` tests price accuracy, bounded volatility calibration and inventory skew in a single-option market. | `reference/run/pricing_summary.json`, `surface_summary.json` and `execution_summary.json`. | Numerical benchmark and controlled simulation. |
| `publication/Portfolio_Execution_Research.pdf` tests whether more complex quote decisions improve drawdown with equivalent hedge schedules. | `reference/portfolio/portfolio_summary.json`, `validation/options-ablation-replication.json`, and the solver, ledger and trace outputs. | Controlled simulation. Primary CARA drawdown and follow-on interaction were inconclusive. |
| `studies/Option_Hedge_Stress_Study.pdf` tests whether the hedging objective remains robust to joint jump and spread shocks. | `validation/options-hedge.json`. | Controlled stress. The comparison holds the starting options book and spawns matched shock paths. |

The [separate realized-volatility protocol](../docs/EMPIRICAL_FORECAST_PROTOCOL.md) uses daily broad U.S. research portfolio returns for retrospective forecast research. Its results do not establish an empirical options surface or implied-volatility advantage. The [snapshot protocol](../docs/CALIBRATION_PROTOCOL.md) describes the training, interpolation holdout and diagnostics available for an independently authorized options dataset.

The offline portfolio explorer is `publication/generated_portfolio/Portfolio_Execution_Explorer.html` in the release archive. The [resume evidence register](../RESUME_EVIDENCE.md) links each claim to the source and reproduction command.
