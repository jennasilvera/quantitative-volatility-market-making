# Resume evidence · Options and Volatility Research

Use the evidence classification in every public description. The exact source baseline is [d9093502](https://github.com/jennasilvera/quantitative-volatility-market-making/commit/d9093502b8998516a3c27e1116205098f2c0b8f9). Download `quantitative-volatility-market-making-v0.7.1-research.zip` from [the release](https://github.com/jennasilvera/quantitative-volatility-market-making/releases/tag/v0.7.1) for every `reference/` or `validation/` path below.

## Numerical options pricing

| Field | Evidence |
| --- | --- |
| Claim | Validated European options prices across 240 numerical cases. The 1,024-step CRR tree and normal-expectation quadrature agreed with BSM within 0.003890 and 1.60e−13 premium points, respectively. |
| Research classification | Numerical verification. |
| Dataset | Controlled option grid over calls and puts, strikes, expiries, annualized volatility, dividends and negative and positive rates. |
| Experiment and sample size | Reference `9b4655895a8b6ee96db7`, seed 20261202, `configs/reference.json`. 240 cross-method cases; independent Monte Carlo on 48 cases. |
| Result and units | Maximum absolute errors 0.0038897976311123017 for CRR and 1.5987211554602254e−13 for quadrature in premium points. Nominal simulation intervals covered 46 of 48 reference prices. |
| Baseline and uncertainty | Analytical BSM with matched inputs. Maximum errors apply to this grid. The Monte Carlo count describes the selected 48 cases. |
| Economic interpretation and limitations | Checks price scaling and convergence before quoting. It gives no evidence of observed-market model accuracy. |
| Source and public evidence | `src/volmm/pricing.py`, `src/volmm/research.py`, archive `reference/run/pricing.csv` and `pricing_summary.json` at the pinned baseline and release above. |
| Reproduction | `volmm reference --config configs/reference.json --out .runs/resume-reference`, then `volmm verify .runs/resume-reference`. |

## Inventory-aware quoting

| Field | Evidence |
| --- | --- |
| Claim | Reduced time-averaged absolute inventory by 45.6% in the prespecified conservative simulated options cell, a paired reduction of 0.827 contracts with a 95% interval from 0.744 to 0.919. |
| Research classification | Controlled simulation. |
| Dataset | Generated single-option spot, volatility and event paths. Common random paths match the two quote policies. |
| Experiment and sample size | Reference `9b4655895a8b6ee96db7`, baseline conservative no-hedge cell, seed 20261202. 384 matched pairs within 9,216 policy sessions. |
| Result and units | 1.81449653 to 0.98750000 contracts in time-averaged absolute inventory; policy-minus-baseline mean −0.82699653 contracts. |
| Baseline and uncertainty | Symmetric quoting. Paired 95% path bootstrap interval [−0.91858507, −0.74397859] contracts. |
| Economic interpretation and limitations | Inventory skew reduced carried exposure under this fill model. P&L and hedge costs depend on queue access and liquidation assumptions. Historical fill rates and profitability remain unmeasured. |
| Source and public evidence | `src/volmm/simulation.py`, `docs/EXPERIMENT_PROTOCOL.md`, archive `reference/run/execution_paths.csv` and `execution_summary.json` at the pinned baseline and release above. |
| Reproduction | `volmm reference --config configs/reference.json --out .runs/resume-reference`, then `python tools/audit_reference.py .runs/resume-reference`. |

## Portfolio policy validation and negative findings

| Field | Evidence |
| --- | --- |
| Claim | Compared CARA and inventory-aware quoting in 9,728 controlled portfolio-policy sessions. The primary CARA drawdown difference was −$1.12 per session, with a 95% interval of −$13.06 to +$10.56, so the prespecified drawdown target remained unmet. |
| Research classification | Controlled simulation. |
| Dataset | Seeded multi-option portfolios with cash-settled expiries, quote and hedge events and an exact-cent FIFO ledger. |
| Experiment and sample size | `e2c0263e0c0ca5e00549`, seed 202612031, `configs/portfolio.json`. 256 matched paths in the primary conservative periodic-hedge cell; 9,728 policy sessions across all cells. |
| Result and units | CARA minus inventory drawdown mean −1.1219169591611213 USD. Independent ablation replication, seed 202612041, estimated CARA–markout interaction on net P&L at +4.2052734375 USD per session. |
| Baseline and uncertainty | Simple inventory skew at the same hedge schedule. CARA drawdown paired interval [−13.06191722, 10.55743004] USD. Ablation interval [−13.74625488, 21.68779785] USD includes zero. |
| Economic interpretation and limitations | Nonlinear risk preferences did not establish improved drawdown under this design. Selection stayed tied to the original endpoint. Results depend on simulated execution, risk aversion and hedging. |
| Source and public evidence | `src/volmm/portfolio_simulation.py`, `src/volmm/portfolio_ablation.py`, archive `reference/portfolio/portfolio_summary.json` and `validation/options-ablation-replication.json` at the pinned baseline and release above. |
| Reproduction | `volmm portfolio --config configs/portfolio.json --out .runs/resume-portfolio`. For ablation, run `volmm portfolio --config configs/portfolio_replication.json --out .runs/resume-replication`, then `volmm portfolio-ablation --run .runs/resume-replication --out .runs/resume-ablation.json`. |
