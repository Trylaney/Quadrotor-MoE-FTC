# Project 235 v1.2 evaluation

All numbers below are generated from completed simulation logs. Tracking and emergency landing are separate metrics. No real-flight or general stability guarantee.

Estimated cap: 8.2882 N; loaded mass: 2.2753 kg; low-payload warm-up estimate: 1.3235 kg.

| Suite | Mode | Tracking pass | Landing criterion pass | Mean fault RMSE (m) |
|---|---:|---:|---:|---:|
| test_loaded | 0 | 1/21 | 0 | 4.0802 |
| test_loaded | 1 | 5/21 | 0 | 3.8243 |
| test_loaded | 2 | 5/21 | 0 | 3.0912 |
| test_loaded | 3 | 5/21 | 0 | 5.2278 |
| test_loaded | 4 | 5/21 | 0 | 3.8008 |
| test_light | 0 | 1/5 | 0 | 7.0307 |
| test_light | 1 | 2/5 | 0 | 2.2472 |
| test_light | 2 | 2/5 | 0 | 3.0790 |
| test_light | 3 | 1/5 | 0 | 6.1321 |
| test_light | 4 | 1/5 | 0 | 14.0668 |

Mode 0: uncompensated PID; 1: compensated PID; 2: TD3 v05; 3: TD3 v084; 4: MoE. Frozen network weights; only output multiplier scale selected. Faults are command attenuation with ideal simulated thrust feedback. Yaw may be relinquished in degraded mode. No independent inertia identification.
