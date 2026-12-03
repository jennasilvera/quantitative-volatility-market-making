# Validation gates and single-option checkpoint disposition

This document records the historical 0.1.0 checkpoint. For the current release, see [release scope](RELEASE_SCOPE.md). See the [0.2.0 portfolio validation record](PORTFOLIO_VALIDATION.md) for later execution and settlement work.

| Gate | Evidence or outstanding condition |
| --- | --- |
| Mathematics | BSM and forward pricing passed parity, bounds, inverse volatility, limit behavior, finite-difference Greeks, and the fixed quadrature, CRR and Monte Carlo checks. Heston matched an independent cached QuantLib case, but calibration and broader parameter stress remain pending. |
| Data integrity | Synthetic quote checksums, explicit provenance, timestamps, duplicate rejection and eligibility tests pass. Licensed source access, calendar mapping and historical point-in-time coverage remain open. |
| Accounting | Each of 9,216 simulated sessions closed flat and reconciled ledger cash with marked P&L attribution. Two exported representative traces were replayed independently of simulation code. A full settlement accounting engine for historical contract expiry remains open. |
| Execution | Deterministic synthetic order states, delays, partial fills, cancellation races, position limits, refusal of self-crosses and nonanticipation tests cover the implemented simulator. Historical calibration and order-book replay remain open. |
| Statistical | The prespecified synthetic inventory outcome passed. P&L did not have a robust directional effect across both baseline execution scenarios. Daily forecasting is implemented for private normalized inputs, but empirical tests and dependence-aware inference remain open. |
| Risk | Common-underlying portfolio Greeks and full shocks plus single-option session risk are covered. Actual capital, funding, hedge margin, basis and multi-option liquidity remain open. |
| Engineering | Local installation, automated tests, CLI, checksum validation and reference workflow executed. GitHub CI is configured and has no run history for this private checkpoint. |
| Reproducibility | Same-commit rerun reproduced 13 deterministic artifacts byte for byte. Source-manifest acquisition time, profiling metrics and run metadata vary as expected. |
| Documentation | Research charter, source inventory, methods, data contract, benchmark data and working instructions describe the current scope. |
| Publication | A compiled research checkpoint report and reproducible figures are supplied. Full research paper, empirical evidence, release workbench and peer review remain outside the verified scope. |
| Legal and release | No proprietary files are included, and no software license has been selected. Signed vendor terms, licenses and public-release authorization are pending. |

The numerical study covered 240 analytical and numerical comparisons, with a largest quadrature difference under 2e-13 points and a largest 1,024-step CRR difference under 0.004 points. The independent cached Heston fixture follows QuantLib's `testAnalyticVsCached`, evaluated with Actual/Actual ISDA. Numerical checks are scoped to the supported cases in the protocol. The adversarial review was a separate pass within the same authoring system. See the [QuantLib reference suite](https://github.com/lballabio/QuantLib/blob/master/test-suite/hestonmodel.cpp).

## Selected failure policies

- Invalid inputs, contradictory metadata, incorrect bytes, duplicates, and unidentifiable IV intervals raise explicit errors.
- As-of joins omit future-visible, closed-contract and stale quotes.
- Calibration retains solver and admissibility failures and prevents their use as fitted surfaces.
- A failed execution avoids updating cash or positions when ledger prechecks fail.
- A run records interruption or failure with artifacts produced up to that point. A repeat writes into a new directory.

## Engineering and research backlog

The next licensed step is a small SPXW surface pilot. It requires permitted inputs, a provider field mapping and an audit of publication timestamps. The next modeling stages include Heston calibration and derivatives, calendar-aware empirical forecasting with VIX or option-implied variance, utility/portfolio/adverse-selection-aware methods, exercise-settlement workflows, and a complete research workbench. The oil repository proceeds when the options work satisfies its priority gate. This checkpoint carries version 0.1.0. It is held for private review before any public release.
