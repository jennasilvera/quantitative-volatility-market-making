# Matched 30-calendar-day variance comparison

For same-underlying, same-close snapshots, compare annualized implied variance with subsequent close-to-close variance and with fixed-training return-model forecasts. The observation anchor t is an explicit UTC session close. The horizon ends exactly 30 × 24 hours after t and includes subsequent scheduled closes at or before that endpoint. The realized measure is the sum of squared log returns across those closes times 365/30. This daily proxy leaves the partial interval from the final close to the horizon endpoint unmeasured. Annualized implied variance is (implied percent volatility / 100)². The annualization and 30-day maturity follow the published VIX convention when the underlying inputs support that interpretation. See the [Cboe VIX methodology](https://cdn.cboe.com/api/global/us_indices/governance/VIX_Methodology.pdf).

The calendar must cover consecutive return closes without gaps. Its issuance or availability time must be on or before the first held-out anchor. Supply the actual schedule known at the forecast origin and evaluate separately across calendar revisions. The runner uses the count of scheduled closes in each 30-day window. Fixed historical mean, persistence, rolling 22 and EWMA use that count to integrate their daily variance estimates. GARCH sums the forecast sequence as it converges toward the fitted unconditional daily variance. Parameters are frozen after training. Every model uses the same accepted origins.

The implied mark must have the exact return anchor timestamp. Daily close files with unequal or unknown timestamps need a documented normalization or fresh simultaneous snapshots. A forecast becomes usable only after both inputs are received within the allowed delay and before the next close. The default receipt tolerance is 900 seconds. A delayed forecast retains the observation anchor, so the next close-to-close return can include a short interval before receipt. The output reports measurement times and receipt timing separately. Observed data rights and timestamp lineage are supplied by the importer and must be checked against the source entitlement.

## Input

| File | CSV columns |
| --- | --- |
| Returns | observation_at, available_at, log_return |
| Implied mark | observation_at, available_at, vol_percent |
| Calendar | session_close_at |

The manifest records `underlying`, `provider`, `dataset_id`, `rights_reference`, `evidence` (synthetic or observed), `calendar_known_at` (UTC), `returns_sha256`, `implied_sha256` and `calendar_sha256`.

~~~bash
volmm forecast-calendar --returns returns.csv --implied implied.csv \
  --calendar calendar.csv --manifest manifest.json --train-rows 500 --out calendar-study.json
~~~

The comparison reports QLIKE, MSE, MAE, bias and paired Bartlett HAC intervals. The maximum number of subsequent sessions sets a lower bound for the dependence bandwidth. Large schedule gaps or irregular excluded origins constrain interpretation of index-based HAC. The implied-minus-subsequent-variance mean is an ex post gap containing risk compensation, forecast errors and the measurement residual of daily closes. It supplies neither the expected economic variance risk premium nor a tradable return. The included calendar exercise uses synthetic data. Historical implied variance evaluation requires approved, synchronized input series.
