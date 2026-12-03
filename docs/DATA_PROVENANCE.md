# Provenance, contract dictionary and import

[Feasibility inventory](RESEARCH_FEASIBILITY.md) records sources and rights issues. The delivered reference dataset has 45 generated snapshot rows. Each maturity is nominally 14, 35 or 60 calendar days, with 15 strikes and calls above or at the forward and puts below it. Dispersion and skew are from the specified SSVI function. The generator adds uniform midpoint noise bounded by 65% of each half-spread, uses a 2% flat rate for the chain and fixed forward 100. Displayed sizes are fixture assumptions. Execution scenarios use independent normal and uniform streams from a fixed seed, with scenario transforms specified in the package.

## Canonical CSV v1

| Field | Type and semantics |
| --- | --- |
| `instrument_id` | Stable provider-mapped contract identity. Same identity must keep contract metadata. |
| `underlying`, `convention` | Underlying ID and `EURSIM-PM` for synthetic or `SPXW-PM` for the supported empirical import. |
| `right`, `strike` | `call` or `put`. Positive strike in index points. |
| `last_trade_at`, `expires_at` | UTC ISO-8601 labels provided by series metadata. Trading cutoff must precede or equal expiry. |
| `event_at`, `available_at` | UTC observation timestamp and earliest modeled visibility. Retain clock semantics, source publication time and vendor arrival time upstream. A delayed event retains its original observation time. |
| `bid`, `ask` | Finite nonnegative premium points. Crossed rows reject. Locked positive quotes may pass schema checks and are excluded from the calibration fit. |
| `bid_size`, `ask_size` | Nonnegative integer displayed size in contracts. |
| `multiplier_usd_per_point` | Positive USD per point, 100 for SPXW. |

The JSON manifest requires provider, dataset ID, source, UTC acquisition timestamp, rights reference, revision, transformation, canonical file SHA-256, evidence string and seed (nonnegative integer for synthetic, null for observed). The snapshot loader verifies the canonical hash, schema and metadata. Decision snapshots select the latest event available at decision time and reject stale and post-trading quotes. The importer does not infer whether a data vendor's timestamps represent exchange, publication or receipt times. A researcher must map each vendor clock before import, preserve raw file hashes and rights separately, audit for missing sessions and revisions, and validate exchange days and series metadata against authoritative records; these checks are not automated for vendor files in this checkpoint. A locally valid snapshot passes data-contract checks only. The model requires a separately aligned forward/discount source for each calibration slice.

## Data and software release

The package contains original implementation and original synthetic inputs only. Website and underlying index terms, vendor contracts and derived-data rights remain source-specific. The data schema provides a local import path for licensed files outside the repository. The synthetic fixtures do not imply market-provider permission. The software license and public release await owner approval.
