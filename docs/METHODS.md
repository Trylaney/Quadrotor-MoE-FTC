# Technical method supplement — MATLAB-native revision

## V14 plant and control

The MATLAB `rlFunctionEnv` uses a scalar, double-precision implementation based on the V13 GPU surrogate. It is NOT a Simscape replica. Parameter randomization covers payload/mass, inertia, drag, wind, motor response, rotor and fault time. Each decision covers four 0.025 s integration steps (0.1 s), max 180 decisions. Rotor faults attenuate speed command by sqrt(1-loss), i.e. nominal thrust-equivalent loss. The original physical-model case generator retains the Step/Product fault injection and independent command-log verification. The source version uses ideal simulated rotor thrust feedback, not hardware-observed fault truth.

The KF models each efficiency eta as a random walk with process variance Q=2e-5. The measurement is y=f_proxy*eta+v, f_proxy derived from the previous commanded RPM through the first-order motor proxy. R=(0.055+0.15*abs(f_requested-f_proxy))^2; updates only when f_proxy>=0.5 N. Prediction covariance Pp=P+Q, K=Pp*f/(f^2*Pp+R), eta is clipped to [0,1], and covariance uses the Joseph scalar form (1-K*f)^2*Pp+K^2*R. Estimates above 0.965 use healthy deadband eta=1. Surrogate uses commanded thrust rather than vendor ratio-corrected RPM for the analogous observer. Yaw relaxation latches after 0.15 s when 4*fmax*min(eta)<1.08*m*g. Reduced-attitude collective bound 2*fmax*(min(eta1,eta4)+min(eta2,eta3)) is checked; if below 1.01*m*g for 0.2 s after yaw relaxation, emergency descent reference latches. Descent reference uses 0.22 m/s to z=0.18 m; no claim that this achieves landing. The yaw damper and anti-windup are preserved.

### 33-element observation

| indices (1-based) | features |
|---|---|
| 1–3 | position error / 2 |
| 4–6 | velocity error / 2 |
| 7–9 | Euler roll, pitch, wrapped yaw |
| 10–12 | body angular rates / 5 |
| 13–15 | position integral / 2 |
| 16–18 | attitude integral / 0.5 |
| 19–22 | reordered rotor efficiency minus 1 |
| 23–26 | reordered proxy thrust / fmax |
| 27–32 | previous applied gain multipliers minus 1 |
| 33 | min(1, physical step/480) |

The observation is clipped to [-5,5]. Rotor permutation [1 3 4 2] maps physical signals to the historical policy ordering. The six actions are position P/I/D and attitude P/I/D multipliers, respectively. They are clipped to [-1,1]. With d=clip(1-min(eta),0,1), `sc=1.25*clip((d-0.025)/0.2,0,1)` and `g=exp(sc*clip(a,-1,1))`. Healthy state yields exactly unit multipliers. The baseline six-channel expert fusion weights are frozen V13 values, not re-optimized on the new holdout. In Mode 4, `s=clip((d-0.3)/0.4,0,1)`, `wB=0.1+0.8*s`, and `a=0.5*((1-wB)*aA+wB*aB)` per channel. The remaining weight is the fixed zero-action baseline.

### Reward

For each integration substep the cost is `5*||r-pos||^2 + 1.5*max(abs(roll,pitch))^2 + 0.03*||omega_roll,pitch||^2 + 0.02*||G-1||^2 + 0.15*mean((max(0,cmd/fmax-0.92)/0.08)^2)`; reward is minus cost minus 150 on newly detected failure plus 10 on the surrogate descent threshold proxy, clipped to [-200,10]. The reward is divided by four for each decision. Termination: nonfinite state, tilt>1 rad, horizontal displacement norm>7 m, ground threshold crossed without a qualifying descent proxy, qualifying descent proxy, or time limit. Early terminal substeps stop the scalar rollout; V13's batched environment kept stepping its global time and masked already-done samples, so exact terminal state/counter equality is not assumed. The original training reward and termination are preserved; the Simscape descent reporting gate is separately corrected in the release candidate. Reward uses the original reference (or original latched emergency reference), not the governed horizontal reference.

Controller uses the original bounded active-set allocator and common PID gains. The V14 agent is native `rlTD3Agent` with deterministic 33-128-128-6 (actual widths read from original JSON) actor and twin independent Q networks with concatenated observation/action. Original weights are imported and checked against V13 exported inference probes. Critic and actor updates are performed by MATLAB `train`; critic starts from fresh initialization. Configured settings: gamma=.99, target smoothing factor=.005, actor LR 8e-5, critic LR 3e-4, delayed policy frequency 2, replay 200000, mini-batch 64, learning frequency 4 where supported. These are design choices, not a claim of optimality. All recorded agents must show a nonzero deterministic probe change after training.

## V15 experimental additions

- IMM: three per-rotor random-walk filters (Q multipliers 0.1, 5, 100), Markov mixing of previous model-conditioned means and covariance, measurement likelihood via normalized log probabilities. Healthy deadband unchanged. The reported variance is mixture variance, including between-model disagreement. The labels are dynamics hypotheses, not proven fault classification. The transition matrix and Q values are fixed design settings.
- Heuristic capacity-aware reference governor: lower efficiency surrogate etaL=clip(eta-2*sqrt(P),0,1), evaluate collective and level roll/pitch capacity using etaL. Scale horizontal position-error and reference velocity by available reserve / (0.30*m*g), clipped to [0,1]. No change to vertical reference or the original emergency latch. The governed reference is NOT used in evaluation metrics.
- Predictive risk supervisor: compare gain intervention alpha in {1, 0.5, 0}; gains become exp(alpha*log(g)). Roll out nominal model for eight 25 ms steps, with conservative efficiency, fixed reference, estimated mass and nominal inertia. Check tilt <=0.35, altitude >=0.22 and roll/pitch rate <=5; weighted risk includes tracking/tilt/rate and violations. Select largest feasible alpha with score no more than 105% of fixed-gain prediction; if none, select minimum predicted risk. This is a heuristic backup comparison, **not a formal safe set, robust guarantee, MPC certification or actual landing proof**. It only uses available estimated state and measured thrust, not injected truth.

These modules were included in the reported eight-arm evaluation; none has a formal safety guarantee. `trackingIMM`, `lsqlin`, Simulink external-gain PID blocks, SO(3) relaxed-hover recovery and real-flight tests are not implemented in this kit. The original suggestion to implement native RL is addressed in source; other toolbox suggestions remain optional. Sensor noise/delay/bias sensitivity is implemented in the surrogate only, not the high-fidelity vendor model.

## Historical V13 calibration and outcomes

The supplied mass, kf, effective inertias, damping and motor-response values are from the original `docs/V13_CALIBRATION.md` and `td3/v13_calibration.json`. The identification scripts were not available in the reviewed repository; the historical values are provided without reproducible identification code. Do not claim to reconstruct the fits without logs and scripts. The official model's kf/ratio check is preserved. V13 surrogate tracking: fixed 180/288; A 171/288; B 140/288; fusion 170/288. Simscape V13 TD3 A 20/42, compensated PID 13/42; controlled landings zero. Rankings differ between the surrogate and high-fidelity model; actuator/contact/solver timing and distribution shifts are hypotheses, not verified causal explanations. The reviewers reported scenario 6 (25% rotor 1 loss) passed in an R2026a replay though stored as failure. Retain this caveat. The new R2025b outcomes appear in `RESULTS.md`; cross-release comparisons are not paired.

## Literature pointers

IMM: Blom and Bar-Shalom, The Interacting Multiple Model Algorithm for Systems with Markovian Switching Coefficients (IEEE TAC, 1988). Reference governors: Garone, Di Cairano, Kolmanovsky, Reference and Command Governors for Systems with Constraints: A Survey on Theory and Applications (Automatica, 2017). Predictive safety filtering: Wabersich and Zeilinger, A Predictive Safety Filter for Learning-Based Control of Constrained Nonlinear Dynamical Systems (Automatica, 2021). These motivate design ideas; the implemented heuristic does not reproduce their formal guarantees.

## Reproducible assets and metric definitions

The serialized deployment configuration contains `mass=2.27533954 kg`, `lightMass=1.32349290 kg`, `fmax=8.28815233 N`, `motorPower=160 W`, `motorTau=0.02 s`, `estimatorQ=2e-5`. See the exact full configuration in `deployment_config.mat` and pinned V13 calibration JSON. The official case generator checks healthy calibration from the supplied `vendor_interface.csv` (median thrust / squared speed over 4–12 s and healthy speed ratios). Identification of the original effective inertia and damping is not independently reproducible from the available material.

Official-model simulation runs to 26 s with vendor warm-up and controller handover at 8 s. Validity requires finite outputs, complete duration and independent injected command verification (1 RPM tolerance). Strict tracking requires maneuver RMS position error <=0.25 m, last-two-second RMS <=0.20 m, maximum absolute roll/pitch <=0.35 rad after handover, minimum height >=0.20 m and terminal speed <=0.20 m/s. Rated power means maximum measured propeller mechanical power <=1.01 times configured motor rating after handover; this is not electrical power or a battery safety certification. `faultRMSE` is post-fault position RMSE, not fault-estimation error. `etaTailMAE` is the tail efficiency estimation error versus the nominal fault command.

The corrected descent proxy additionally requires at least 0.45 s of valid pre-fault history, at least 0.32 m throughout that history and at fault onset, sustained loss, a genuine post-fault downward crossing of 0.22 m, vertical and horizontal speeds <=0.5 m/s, roll/pitch <=0.25 rad at crossing and <=0.5 rad from fault to crossing, and at least 0.5 s terminal dwell with altitude <=0.22 m, speed <=0.20 m/s and roll/pitch <=0.25 rad. The previous infeasible-level-hover gate remains. No contact measurement exists. The training surrogate uses a different, simpler threshold, which is not physical landing validation.
