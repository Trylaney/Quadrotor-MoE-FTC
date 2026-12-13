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

## New MATLAB surrogate holdout (historical training run)

| Mode | Strict tracking / 144 |
|---|---:|
| 1 | 92 |
| 2 | 62 |
| 3 | 51 |
| 4 | 83 |
| 6 | 68 |
| 7 | 76 |
| 8 | 84 |
| 9 | 87 |

The compensated fixed baseline has the highest strict tracking count in this surrogate. Mode 4 was selected on the separate Simscape development bank, not on either holdout. In Simscape, Mode 4 has 17/42 versus Mode 1's 10/42 (16.67 percentage points difference, descriptive only; no statistical significance claim). Mode 7 ties Mode 4 at 17/42 on the Simscape holdout; it was not selected after seeing those outcomes. The aggregate counts are not proof of general superiority, and include healthy and faulty scenarios.

## Actor export

The original selected TD3 agent files were retained by the author. CPU deterministic actors were extracted and saved with 177 observation/expected-output probes per actor; the export log records zero maximum deviation for each actor. These are deployable MATLAB RL actor objects, not complete resumable agents. Full agents and raw traces are not included in this lightweight archive. The original hash chain is preserved, including the original source snapshot and the training and scenario locks. `main('check')` executes the saved probes on the user's current MATLAB. This does not certify numerical equality for all inputs or in a different release.

## Landing correction

The original full-loss audit covered all 64 full-loss rows and all legacy-positive rows (the single positive was already included). Eight were not airborne at fault; 56 failed crossing limits. The conservative historical corrected flag is `legacyQualifiedLanding AND strictProxyQualified` for audited rows; unaudited legacy negatives were not promoted. The live code implements the same stricter gate for any case, preserving the legacy flag separately in each new JSON summary. No control gains, actor parameters, scoring reference or tracking thresholds are changed. The correction is post hoc, not a new independent holdout. Ground contact was not checked.

## Release candidate status

The author executed the RC1 package on R2025b Update 5. All 104 packaged-file hashes and all 531 saved actor probes passed; fixed development case 2 replay was valid for Mode 1 and Mode 4, with strict tracking passing only in Mode 4. A healthy Mode 4 case was also rerun through the viewer. See `evidence/RELEASE_LOCAL_CHECK.md`. These are diagnostics, not a fresh holdout or validation of physical touchdown. The publication tree changes documentation only, with a regenerated integrity manifest. R2026a reproduction remains unverified.
