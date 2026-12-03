# Protocol v1

Freeze configuration, estimands and tolerances in Git before running the reference workflow. Dataset generation and choice of stress parameters are theoretical. Split purposes by run, rather than treating synthetic paths as historical holdouts. Use a seed reserved for the reference run, and other seeds for implementation tests.

## Class E: pricing and risk

Compare BSM for calls and puts across spot 100, strikes 75, 90, 100, 110, 125, maturities 0.05, 0.25, 1.0 years, dividend yields 0% and 2%, rates −1% and 4%, and volatilities 12% and 40%. Pass with max absolute quadrature error below 2e-8 price points and max CRR error below 0.05 points (1,024 steps). Include parity, finite-difference Greeks, expiry and near-boundary inverse tests. Monte Carlo confidence interval coverage is assessed over 48 seeds at a regular at-the-money contract. Flag fewer than 40 intervals containing the benchmark under a nominal 95% interval. This small screen is a diagnostic with wide power limits. For timing, perform a warm-up and repeated same-input measurements with machine metadata.

## Class D: surface and execution

Use seeded synthetic quotes about a known SSVI surface with bid-ask bands. Compare flat-maturity and constrained fit using spread-normalized squared error outside the bands, band coverage, and residuals on a sparse central-strike fit extrapolated to withheld strikes within each maturity. A reduced band loss establishes model recovery only for this generator. Preserve fit status and parameter constraints along with strike and maturity identifiers. Do not extrapolate maturity beyond the calibrated range.

Test symmetric and inventory-aware quotes on paired synthetic paths across two-dimensional latency/fill assumptions, baseline and adverse-flow regimes, and two hedge schedules. Fix scenarios and policy settings in `configs/reference.json` before simulation. Primary estimand is the paired change in time-averaged absolute option inventory (contracts), comparing skew against symmetric in the baseline flow, conservative execution and no hedge. The pre-specified target is a reduction of at least 0.10 contracts with a two-sided 95% paired percentile bootstrap interval excluding zero. Sign reversal in another declared unhedged baseline execution setting defeats a claim of robust directional effect across that class.

Use independent simulated sessions as the resampling block, with common random numbers across strategies. The sensitivity cells are descriptive. Compare P&L, hedge turnover, drawdown, markout, fees, terminal liquidation and 95% empirical expected shortfall, with particular care for the limited precision of the tail at the reference sample size. Stress variants use synthetic volatility shocks, adverse flow or reduced fill intensity, and define no economic profit target. Preserve per-path observations. No test or figure supports real-market profitability or fill probabilities.

## Future empirical block

Declare dates before opening held-out results, and purge all training and tuning labels whose final timestamp overlaps the next period. Define fit windows and data quality gates before selecting models. For 30-calendar-day implied variance, compare against a matched forward-variance target with known availability, predeclare a loss differential and report block-bootstrap or HAC inference for overlapping windows. An unadjusted VIX level is neither monthly realized variance nor a fitted physical-measure forecast. Preserve benchmark failures. Exact chronological splits and calendar are pending usable source files.
