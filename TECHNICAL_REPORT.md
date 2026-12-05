# Project 235 — final bounded experiment

Simulation-only research product. The selected deployment was frozen on the development set before the independent holdout. No automatic retraining after holdout. No real flight, safety certification, or guarantee of general stability.

Scheduled GPU decisions: 294,912,000; active replay transitions: 263,327,587; optimizer updates: 514,310.
Frozen deployment: Transferred TD3 A. Learned candidate selected on development: Transferred TD3 A. Expert A/B selected waves: 21/6 (0 denotes original weights).
Simscape development cases scheduled: 30; holdout scheduled: 168; completed: 168; valid: 168.

## Independent holdout

| Payload (kg) | Controller | Scheduled | Valid | Tracking | Landing | Tracking and rated power | Landing and rated power |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Compensated PID | 21 | 21 | 5 | 0 | 5 | 0 |
| 1 | Transferred MoE | 21 | 21 | 5 | 0 | 5 | 0 |
| 1 | Frozen legacy MoE comparator | 21 | 21 | 3 | 0 | 3 | 0 |
| 1 | Transferred TD3 A | 21 | 21 | 8 | 0 | 8 | 0 |
| 0.05 | Compensated PID | 21 | 21 | 8 | 0 | 8 | 0 |
| 0.05 | Transferred MoE | 21 | 21 | 8 | 0 | 8 | 0 |
| 0.05 | Frozen legacy MoE comparator | 21 | 21 | 0 | 0 | 0 | 0 |
| 0.05 | Transferred TD3 A | 21 | 21 | 12 | 0 | 12 | 0 |

Tracking and landing are separate criteria; a controlled landing is not normal trajectory tracking. Invalid executions remain in the denominator. A low RMSE after a crash is not evidence of success. Detailed fault-level counts are in `results/holdout_summary.csv`.

## Methods and limitations
Two pretrained TD3 actors were fine-tuned in a GPU surrogate with randomized payload, inertia, damping, motor response, fault time, rotor, and reference displacement. Four baseline gain sets and six fusion schedules were screened only on the surrogate development set. The deployed controller uses a common calibrated mixer, bounded allocation and yaw-damping degradation. Simscape development selected among fixed, trained experts, trained fusion and frozen legacy fusion; only then were final independent scenarios evaluated.
Mass and thrust coefficient came from existing simulation logs. Roll/pitch effective inertia and damping were approximated from variable-step trajectories; yaw inertia was not reliably identified and was randomized. The surrogate is not a validated replica of Simscape; contact, propulsion, full multibody dynamics and timing differ. The 8.288 N cap is an estimated power-constrained command bound, not measured hardware capability. A full rotor loss may make level hover impossible; landing success is not assured.
The old v1.2 results are historical development evidence, not pooled with the new holdout. The vendor fault is idealized command attenuation with simulated thrust feedback. The exported visualization CSVs are downsampled; metrics use full-resolution variable-step source logs, retained locally and referenced by hashes.
The best learned model can be the initial checkpoint if no update improves validation. The final deployment can be fixed PID or frozen legacy fusion if it wins development selection. No post-holdout cherry-picking. No promise of MathWorks acceptance.

## Reproducibility
Open MATLAB R2025b, set this folder as Current Folder, run `main` for the saved-result viewer. For live repeat, select a stored scenario and provide the separately obtained official vendor project. See README. Original training and new scripts are included.
