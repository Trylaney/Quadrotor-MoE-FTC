# Data-Informed Dynamics Calibration

All parameter fits use completed v1.2 simulations as development evidence for building the dynamics model; these data are not part of the v1.3 independent holdout.

## 1. Mass and propulsion parameters

| Parameter | Value |
|---|---:|
| Loaded flight mass | 2.275340 kg |
| Light-payload flight mass | 1.323493 kg |
| Loaded payload | 1 kg |
| Light payload | 0.05 kg |
| Estimated per-rotor thrust cap | 8.288152 N |
| Thrust/RPM² coefficient | 1.518319745e-07 N/RPM² |
| Source motor rated-power parameter | 160 W |
| Source motor time-constant parameter | 0.02 s |

## 2. Effective inertia identification

| Payload condition | Roll inertia (kg·m²) | Pitch inertia (kg·m²) |
|---|---:|---:|
| Loaded | 0.01618493 | 0.01642569 |
| Light payload | 0.00938436 | 0.00947184 |

## 3. Effective damping identification

Effective roll/pitch damping fits are approximately 0.052–0.057 N·m·s/rad. Robust regression uses compensated PID logs from healthy, 10%, 25% and 50% fault conditions, approximating the dynamics by `torque ≈ J * angular_acceleration + D * angular_rate`, where J is effective inertia and D is effective damping. The fitted torque is obtained from the corresponding rows of the control allocation matrix and the thrust signals.

Data are resampled at 25 ms with 100 ms difference windows. Samples below 0.35 m altitude, at large tilt angles or above 5 rad/s angular rate are excluded.

| Metric | Value |
|---|---:|
| Loaded samples | 8,944 |
| Light-payload samples | 2,064 |
| Roll/pitch fit correlations | approximately 0.989–0.996 |

Cross-axis and gyroscopic effects were not independently identified; these are effective dynamics estimates, not exact CAD inertias.

## 4. Yaw parameter randomization

Yaw inertia could not be reliably identified with the same regression, so yaw parameters are randomized during training.

| Parameter | Randomization range |
|---|---|
| Yaw inertia | 0.012–0.065 kg·m² |
| Yaw damping | 0.025–0.095 N·m·s/rad |

These ranges are engineering assumptions, not measurements.

## 5. Effective motor response

A robust first-order regression estimates effective motor response using compensated PID logs from 10%, 25% and 50% fault conditions. Data are resampled at 10 ms; the next-sample change in actual absolute RPM is regressed against the current command-RPM mismatch. Samples are restricted to mismatch greater than 10 RPM, altitude above 0.35 m and tilt below 0.5 rad.

| Payload condition | Effective time constant | Samples |
|---|---:|---:|
| Loaded | 0.106140 s | 21,602 |
| Light payload | 0.034364 s | 12,576 |

These estimates incorporate closed-loop motor and measurement dynamics and are not physical motor time constants. Training randomizes the estimated plant responses while retaining a 0.02 s observer proxy.

## 6. Modeling assumptions and data sources

Translational drag, wind disturbances, yaw properties, parameter ranges, initial-state variations and simplified ground contact involve engineering modeling assumptions. The surrogate is not an exact replica of the Simscape model; independent Simscape experiments are used to evaluate the transferred policies.

Historical v1.2 aggregate results in the exported product are available in `results/historical_v12`. Full-resolution original logs and development-stage case records are archived separately and are not duplicated in the product.
