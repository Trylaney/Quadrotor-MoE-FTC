# Reinforcement Learning-Based Fault-Tolerant Control of a Quadrotor — Technical Report

## 1. Research overview

This project investigates reinforcement learning-based adaptive control for quadrotors experiencing rotor thrust loss. GPU-parallel training, pretrained policy transfer and dynamics parameter randomization are used to improve adaptation across physical parameters and fault conditions. Independent validation uses the official Simscape multibody model, with comparisons against compensated PID and legacy reinforcement learning policies. The deployment strategy is selected on development data and frozen before independent testing.

## 2. Training and experimental scale

| Metric | Value |
|---|---:|
| Scheduled GPU decisions | 294,912,000 |
| Active replay transitions | 263,327,587 |
| Optimizer updates | 514,310 |
| Expert A selected wave | 21 |
| Expert B selected wave | 6 |
| Simscape development cases | 30 |
| Scheduled independent cases | 168 |
| Completed independent cases | 168 |
| Valid independent cases | 168 |
| Final deployment | Transferred TD3 A |

Wave 0 denotes the original weights.

## 3. Independent validation results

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

168 of 168 independent cases were valid; 0 met the controlled-landing criterion.

### Combined strict tracking results

| Controller | Passed / scheduled | Pass rate |
|---|---:|---:|
| Transferred TD3 A | 20/42 | 47.62% |
| Compensated PID | 13/42 | 30.95% |
| Transferred MoE | 13/42 | 30.95% |
| Frozen legacy MoE comparator | 3/42 | 7.14% |

The highest independent strict tracking pass rate was 47.62%, achieved by Transferred TD3 A.
The selected deployment differed from compensated PID by +16.67 percentage points in strict tracking pass rate.

Tracking and controlled landing use separate criteria. Controlled landing is not equivalent to normal trajectory tracking. Invalid cases remain in the scheduled denominator; low trajectory error after a crash is not evidence of control success. Detailed fault-level statistics are in `results/holdout_summary.csv`.

## 4. Reinforcement learning and control methods

Two pretrained TD3 actors were fine-tuned in a GPU surrogate with randomized payload, inertia, damping, motor response, fault time, rotor and reference displacement. Four baseline gain sets and six fusion schedules were screened on the surrogate development set only.
The control system uses a common calibrated mixer, bounded control allocation and degraded-mode yaw damping. Simscape development cases compare fixed-parameter control, transferred experts, transferred fusion and frozen legacy fusion. Model selection uses development performance and includes the initial network checkpoints as candidates.
The learned candidate selected on development was Transferred TD3 A. The final deployment was Transferred TD3 A, with parameters frozen before independent testing.

## 5. Physical modeling and calibration

Mass and thrust coefficient were obtained from existing simulation logs. Effective roll/pitch inertia and damping were approximated using variable-step trajectories. Yaw inertia was not reliably identifiable and was randomized during training. The 8.288 N per-rotor thrust cap is an estimated power-constrained command bound, not a measured hardware limit. See `docs/V13_CALIBRATION.md` for details.

## 6. Study limitations

The surrogate differs from Simscape in contact dynamics, propulsion, full multibody dynamics and timing. Training performance in the surrogate therefore cannot be equated directly with independent Simscape performance.
Full rotor loss may make level hover impossible, and sustained flight or controlled landing under severe faults remains subject to physical constraints.
Faults in the official simulation model are implemented as idealized command attenuation with simulated thrust feedback. No real flight or safety certification was performed, and the results do not constitute a guarantee of general stability or real-flight safety.
Historical v1.2 experiments are retained separately as development evidence and are not pooled with the v1.3 independent results. Exported visualization trajectories are downsampled. Metrics are calculated from full-resolution variable-step source logs, archived separately and referenced by hashes.

## 7. Reproducibility

Open the project directory in MATLAB R2025b and run `main` to launch the saved-result viewer. For live reproduction, select a stored scenario and load the separately obtained official Simscape project. See `README.md` for details. The product includes original training source, transfer-training scripts, model weights, controller configuration and independent validation results.
