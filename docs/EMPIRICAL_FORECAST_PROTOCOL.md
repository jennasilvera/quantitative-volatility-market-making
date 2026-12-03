# Historical U.S. market-return variance comparison

The fixed sample uses the December 2024 legacy daily Fama/French three-factor publication from Kenneth R. French's Data Library. Reconstruct the broad value-weighted U.S. market portfolio simple return as published Mkt−RF plus RF, convert percent to decimal, then apply log1p. The underlying is a CRSP-derived research portfolio covering eligible U.S. listings. It differs from the S&P 500 price index. The file's data vintage and XNYS session dates are checked before evaluation. Raw and row-level derived research observations stay outside the repository and deliverables.

Train on calendar 2000–2016 and compare fixed-estimation forecasts at eligible origins in 2017–2024. The 1-, 5- and 22-session targets are means of squared future log returns. The final target close must stay in the holdout range. Compare persistence, fixed historical mean, rolling 22, EWMA with 0.94 decay, GARCH(1,1) and the daily-close HAR proxy. The primary contrast is GARCH minus EWMA at 22 sessions using mean QLIKE loss and the existing Bartlett HAC interval. Retain the other horizons, metrics and paired comparisons, including descriptive periods 2017–2019, 2020–2021 and 2022–2024. Period buckets use forecast origins. All model parameters stay frozen after training. The descriptive periods use the same forecasts and can include target windows ending in the next period.

This is a historical fixed-vintage reconstruction with chronological exclusion of future feature values. The daily close timestamp is assigned from XNYS as an analytical observation anchor. Its availability in the historical exercise is assumed at the close solely for the retrospective experiment. The public factor file was produced after its underlying research session dates. This experiment supplies neither a point-in-time factor feed nor a live-trading or SPX option-market test. The archive contains aggregate metrics and source fingerprints. Subsequent authorized inputs require their actual availability metadata.

## Disjoint-label sensitivity

The original retrospective comparison uses a daily origin grid with dependence-adjusted inference for the overlapping multi-session labels. Keep its frozen result. The exploratory disjoint-label check selects the first eligible origin and then each next origin at or after the end of the prior selected target. It repeats the original frozen model training. Bartlett HAC still applies to serial dependence in the disjoint-origin sequence. No alternate schedules or favorable phase offsets are selected. The output also gives mean absolute error in percentage points after transforming forecasts and realized mean squared returns by 100 times the square root of 252 times daily variance. This is a volatility forecast error measure and carries no return claim.

```bash
python tools/benchmark_public_factors.py --factor-zip data/private/fama-french-daily.zip \
  --nonoverlapping --out .runs/equity-nonoverlapping.json
```

Interpret the effect using both QLIKE and the volatility-scale error. The comparison remains retrospective with reconstructed daily closing availability. A matched implied-variance comparison requires an authorized observed index or strip.
