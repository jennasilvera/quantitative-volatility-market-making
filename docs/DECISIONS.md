# Research decisions

| Date | Decision | Rationale |
| --- | --- | --- |
| 2026-12-02 | Begin with the options project in a new local Git repository. | The mandate orders implementation by priority and requires separate authorization for remote publication or modification of existing external repositories. |
| 2026-12-02 | Target SPXW for licensed observational research, but use a clearly designated synthetic EURSIM family for reference. | The listed universe simplifies exercise mechanics. The synthetic family keeps ticks, execution assumptions and the hedge proxy independent of any claim to exchange fidelity. |
| 2026-12-02 | Use forward Black, BSM, direct integration, CRR and antithetic Monte Carlo. | Distinct algorithms expose defects that tests against a formula transcription could miss. |
| 2026-12-02 | Use constant-phi SSVI over bounded maturities. | May enforce sufficient no-butterfly conditions over all strikes with a compact candidate and a tractable calendar proof. |
| 2026-12-02 | Restrict the first execution study to a single option and stylized linear hedge, paired across paths. | Establish event causality, risk limits and conservative accounting before nonlinear cross-instrument quote control. |
| 2026-12-02 | Keep licensing approval open. | MIT would be a concise permissive software license with notice preservation and a warranty disclaimer if approved. Data rights require separate authorization. The text contains no express patent grant. [MIT license text](https://opensource.org/license/mit) |

## Conditional expansion to oil

The options repository's reproducible private scope now includes calibrated stochastic volatility, quote availability and term-reference checks, and dependence-aware forecast evaluation. Its empirical release gate remains unresolved owing to historical feed and redistribution rights. The oil repository can proceed after this engineering milestone under the user's instruction to finish the program, while both publication gates remain reserved.

## Private completion review

The portfolio interaction remains a synthetic question. The replication seed was frozen before execution and keeps the original policy parameters fixed. The current program dossier recommends Apache-2.0 for original source code because it includes an express contributor patent grant and defined notice obligations. This recommendation supersedes the earlier license preference for planning. License adoption and public distribution still require the owner's approval.
