# Project 235: audited MATLAB-native revision evidence

Simulation only. No physical landing/contact or real-flight claim.

Development-selected mode: 4 (historical lock retained). Development sensitivity mode under conservative landing correction: 4. This does not reselect a holdout winner.

| Expert | Episodes | Actual decisions | Selected episode | Warm-start parity error |
|---|---:|---:|---:|---:|
| 1 | 1000 | 166568 | 500 | 1.8242142e-06 |
| 2 | 1000 | 134221 | 250 | 1.1209449e-05 |
| 3 | 1000 | 149102 | 750 | 1.8242142e-06 |

| Mode | Cases | Valid | Tracking | Rated power | Qualified tracking | Corrected landing |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 42 | 42 | 10 | 42 | 10 | 0 |
| 2 | 42 | 42 | 11 | 42 | 11 | 0 |
| 3 | 42 | 42 | 5 | 42 | 5 | 0 |
| 4 | 42 | 42 | 17 | 42 | 17 | 0 |
| 6 | 42 | 42 | 2 | 42 | 2 | 0 |
| 7 | 42 | 42 | 17 | 42 | 17 | 0 |
| 8 | 42 | 42 | 1 | 42 | 1 | 0 |
| 9 | 42 | 42 | 0 | 42 | 0 | 0 |

Legacy qualified landing count: 1. Conservative corrected count: 0. Strict descent-proxy positives among 64 complete-loss runs: 0. All full-loss runs and legacy positives were audited. Non-full-loss legacy negatives were not promoted. The audit excludes cases already near ground at fault onset and requires a post-fault crossing and terminal dwell. It does not measure ground contact.

Historical V13 and V14/V15 results are not paired across software environments; R2026a replay is not established. V16 search is exploratory and excluded from the deployed policy. Source code, agent files, and original traces are kept separately. Legacy metadata is archival, not the corrected result.
