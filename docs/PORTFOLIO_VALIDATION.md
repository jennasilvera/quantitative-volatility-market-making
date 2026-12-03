# Portfolio validation and release boundaries

Version 0.2.0 extends the options project's controlled evidence. The prespecified comparison and constants are documented in [the protocol](PORTFOLIO_PROTOCOL.md). Full historical inference and public release remain pending.

| Gate | Scope of verified evidence |
| --- | --- |
| Contract timing | Orders end at the trading halt. Completed cash exercise requires the matching expiry and an explicit, visible official value. Moving a future fixing cannot change preceding trace events. |
| Accounting | Integer-cent transactions and FIFO partial closes or flips. Cash, signed positions, fees, cost basis, gross realized P&L and marked equity reconcile. All 9,728 simulated sessions were audited for attribution and six exported traces were separately replayed with unit-level FIFO. |
| Risk | Same-instrument pending and active orders reserve the maximum absolute fill exposure. The sum remains within the gross cap, including simultaneous fills after a cancellation request and before cancellation effectiveness. Greeks and CARA share shocks across the four options and hedge. |
| Causality | Strategies receive current marks, pending positions and observed fills. Holdout prefix tests alter future marks and future settlement values without changing earlier events. Markout samples update after the next observed step. |
| Statistics | The primary paired drawdown effect missed the prespecified threshold and its interval crossed zero. The markout, hedge and stress outputs are descriptive ablations. The archive preserves path results from all policies and cells. |
| Reproducibility | The same-source portfolio study reproduced 11 deterministic artifacts. The 0.1.0 single-option regression reproduced all 13 deterministic result artifacts, excluding timestamp and timing files. |
| Historical validation | Licensed quote and trade data, point-in-time settlement documents, calendar rules, real execution and hedge basis remain outstanding. |
| Publication | This report and offline explorer are private research artifacts. Exchange licenses, software-license selection, validated empirical results and final release require further work. |

## Risk model and limitations

The CARA bid and ask adjustments are changes of certainty equivalent after adding or subtracting one contract's centered horizon P&L. The underlying shocks use a 27-node product quadrature of early spot, incremental spot and volatility nodes. Nested Brownian shocks couple short and long horizons when a front contract expires inside the horizon. Options are fully repriced to intrinsic value at expiry. After expiry and before publication, the engine carries the stale observable front-option mark and removes sensitivity to new market shocks. Explicit residual uncertainty in the official fixing remains open. The terminal comparison remains sensitive to risk aversion, fill probabilities, hedge cost and the common half-spread.

The Greek competitor uses weighted covariance of delta, gamma, vega and hedge changes. The CARA and Greek inputs use a scenario distribution stipulated by the study. The method is a one-step approximation. Dynamic optimization, endogenous market impact, capital and margin are outside its scope. Fee schedules, price increments, holding period, risk and fixing clocks are synthetic. The period between order entry and cancellation effectiveness retains the order and its reserved inventory.

The options project retains priority. Further independent work includes permitting and auditing a historical feed, validating real-world timing and funding, and developing the complete research workbench across surfaces, forecasts, validation, execution and portfolio exposures.
