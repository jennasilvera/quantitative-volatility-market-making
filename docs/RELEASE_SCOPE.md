# Research release scope

The source is released under [Apache-2.0](../LICENSE). The synthetic fixtures include a reproducible European option market, signed quote and hedge ledgers, a one-venue replay input and isolated volatility recovery, calendar variance and hedge stress experiments. The release includes the original study protocols and code for reproducing benchmark results.

Historical SPXW quote and print replay, empirical queue calibration and SPX implied variance observations require feeds with appropriate entitlements. Use a sequence-complete tape and capture metadata documented in [Tape replay](TAPE_REPLAY.md). A product allowing review or trial downloads may impose separate conditions on publication or derived output. Confirm the actual contract before packaging any market input.

The historical equity report uses aggregate statistics from a broad U.S. research portfolio. The source factor archive is available from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html); obtain it independently for authorized reproduction. The code and synthetic fixtures need no exchange credentials.

The reference results are scoped to research methods and models. The portfolio drawdown target and the CARA/markout interaction hypotheses were inconclusive under the frozen design. These experiments establish no latency or expected live profitability claim. The repository provides no order routing or brokerage connection.

## Historical-data pilot

For an observed surface pilot, confirm internal-use and derived-publication rights for a small sample, then obtain SPXW PM-settled option definitions, synchronized quote and availability timestamps, prices and sizes, and independent reference inputs. [Cboe Option Quote Intervals](https://datashop.cboe.com/option-quote-intervals) and [Databento OPRA](https://databento.com/docs/datasets/opra-pillar) are candidates for snapshots and quotes. Preserve the venue and session. Consolidated top-of-book data do not identify resting orders in a venue queue. The direct [Cboe C1 options depth](https://datashop.cboe.com/cboe-us-options-multicast-pitch) archive is a separate replay candidate. Its product documentation restricts data redistribution.

The public archive includes original controlled replication and calibrated example outputs. Privately acquired inputs and results with unresolved distribution rights remain separate.
