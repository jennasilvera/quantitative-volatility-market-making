# Package architecture

```mermaid
flowchart TD
    Quote["Timed snapshots and provenance"] --> Clean["Validated quote batch"]
    Clean --> Fit["SSVI surface calibration"]
    Spec["Option and market inputs"] --> Price["Pricing and Greeks"]
    Price --> Risk["Portfolio revaluation"]
    State["Seeded market state and liquidity"] --> Engine["Order lifecycle"]
    Engine --> Book["Positions and cash ledger"]
    Fit --> Output["Research artifacts"]
    Risk --> Output
    Book --> Output
    Output --> Audit["Independent recalculation"]
    Output --> Paper["Figures and manuscript"]
```

The quote contract contains canonical UTC visibility and unit fields. Pricers consume typed option specifications and return premium points. Portfolio and ledger layers convert to USD using explicit contract multipliers. The time-loop simulator uses only current marks, exogenous flow, historical exposures and its internal state. The forecasting API consumes a separate chronological daily return stream, since a quote snapshot and return observation have different semantics.

The reference workflow serializes configuration and inputs, creates a unique run directory, and records phase outputs as CSV, JSON and JSON Lines. Artifact SHA-256 values and status are published through the final manifest. A new run creates a new directory. Figures and the manuscript read the saved reference results. None of these flows needs a database, external service or brokerage connection.
