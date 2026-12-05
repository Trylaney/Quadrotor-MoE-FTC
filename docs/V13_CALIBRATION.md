# v1.3 data-informed calibration

All parameter fits use the previously completed v1.2 runs as **development evidence**; they are not v1.3 holdout data.

- Loaded mass 2.275340 kg; low-payload mass 1.323493 kg; nominal payloads 1 kg and 0.05 kg.
- Estimated cap 8.288152 N; thrust/RPM² 1.518319745e-07; source motor parameter 160 W, 0.02 s.
- Roll/pitch effective inertia fits in kg m²: loaded [0.01618493, 0.01642569]; light [0.00938436, 0.00947184].
- Roll/pitch effective damping fitted ~0.052–0.057 N m s/rad. A robust regression fits `B[1:]*thrust ≈ J*angular_acceleration + drag*angular_rate` using the compensated PID healthy/10/25/50% logs, resampled 25 ms with 100 ms difference windows. Data below 0.35 m, large tilt and angular rates above 5 rad/s are excluded. Loaded sample count 8944, light 2064. Roll/pitch fit correlations ~0.989–0.996. Cross-axis and gyroscopic terms are not identified, so these are effective estimates, not CAD inertias.
- Yaw inertia was not reliably identifiable with the same regression. Randomized range [0.012, 0.065] and damping range [0.025, 0.095] are engineering assumptions, not measurements.
- Motor effective response fit from 10 ms resampled 10/25/50% compensated PID logs: actual absolute RPM next-sample change vs current command-RPM mismatch (only mismatch >10 RPM; altitude >0.35 m; tilt <0.5 rad), robust first-order regression. Loaded effective time constant 0.106140 s (21602 samples); light 0.034364 s (12576 samples). These include closed-loop motor/measurement effects, not physical motor time constants. Training randomizes these plant response estimates and retains the 0.02 s observer proxy.
- Translation drag and wind, yaw properties, parameter ranges, initial-state variation and simple ground logic remain modeling assumptions. The resulting surrogate is not an exact replica. Simscape holdout is mandatory for validation.

All v1.2 aggregate results and 152 case summaries are retained in `runs/diagnostics/v12_evidence`. The original full-resolution RAR remains with the user; raw v1.2 logs are not duplicated into this package.
