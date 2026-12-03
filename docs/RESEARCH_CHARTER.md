# Research charter — European options market making under model and execution uncertainty

## Questions, methods and competing explanations

| ID | Question | Comparator and alternative | Null or rejection condition |
| --- | --- | --- | --- |
| E01 | Can a European pricing and risk engine recover benchmark values? | BSM/forward Black against direct payoff quadrature, a CRR tree, finite differences and independent antithetic sampling. | Reject model implementation if fixed tolerances in the protocol fail. |
| D02 | Can bounded SSVI recover a noisy synthetic surface inside spread intervals with stable interpolation? | Flat per-term volatility compared with constant-phi constrained SSVI. Stress sparse quotes and diagnostic coverage. | No claimed improvement if band loss does not fall. A feasible calibration alone establishes no empirical adequacy. |
| A03 | Does implied variance or a statistical model improve forecasts? | Persistence, rolling and EWMA variance vs GARCH/HAR where supported, implied variance and combinations. Use chronological splits and matched horizons. | Mean out-of-sample paired QLIKE difference is zero. Inference requires dependence-aware standard errors and multiplicity control. This direction awaits suitable data. |
| D04–09 | Does inventory skew improve risk conditional on fill behavior, and do hedging frequency and adverse flow alter this trade-off? | Same simulated paths and order draws, symmetric vs linear inventory skew, with local utility and portfolio risk extensions as separate models. Hedge independently across schedules. | No advantage if the paired risk difference is compatible with zero, the economic threshold is missed or the result reverses across declared fill assumptions. Track forgone fills and P&L as distinct estimands. |
| E10 | Where are accuracy, latency and memory bottlenecks? | Record reproducible baseline workloads before optimizing. | No performance claim without wall-clock measurements, environment and accuracy checks. |

The main economic distinction is between quoted spread, execution selection and exposures carried after a fill. An inventory strategy can reduce measured risk by trading less and still have worse economic outcomes. Market-path simulation uses physical scenario assumptions. Option marks use a risk-neutral pricing identity under a stylized observed-volatility input. Synthetic marks or surface parameters cannot establish physical returns, the volatility risk premium or market behavior.

## Literature informing design

Black and Scholes motivate replication and the constant-volatility price benchmark. Cox, Ross and Rubinstein provide a discrete independent pricing algorithm. Heston motivates a stochastic-volatility challenger for price and hedge-model stress. Gatheral and Jacquier give sufficient SSVI no-static-arbitrage constraints. Avellaneda and Stoikov motivate inventory-sensitive reservation prices under a specified arrival process. Their stock-market model is a conceptual comparator, so a local option-risk extension must account for the option payoff and volatility exposure. Corsi motivates a multi-horizon realized-variance benchmark when the measurement frequency supports it. Patton shows why forecast comparison requires care when the target is a noisy volatility proxy. Bibliographic records follow in [references.bib](references.bib).

## Evidence and approval criteria

Protocol and seeds are committed before reference runs. Numerical verification, controlled simulation and exploratory stress results are explicitly tagged. Independent paths are the sampling unit for simulation inference, and policy comparisons use paired differences. For empirical use, align targets and timestamps, purge incomplete labels across splits, and segregate tuning from test data. Archive failed calibrations and unfavorable results. Numerical, accounting, timestamp and execution invariants gate interpretation. Licensing, holdings and empirical admissibility are governed by [Phase 0](RESEARCH_FEASIBILITY.md). Empirical proof, external execution realism, full publication and release require separate validation. This is the charter for the options project and gives no authority to distribute market data.

The first reference targets apply to pricing and synthetic market research. Full validation demands unseen data and regime coverage, out-of-sample fill calibration, real hedge-basis and cost evidence, settlement reconciliation, and a separate adversarial review.
