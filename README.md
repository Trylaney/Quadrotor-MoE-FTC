# Reinforcement Learning-Based Fault-Tolerant Control of a Quadrotor

**MathWorks Challenge Project 235 · v1.3**

This project investigates reinforcement learning-based fault-tolerant control for quadrotors under varying payloads and rotor thrust losses. It combines pretrained TD3 policy transfer, mixture-of-experts strategies, dynamics parameter randomization and bounded control allocation. Modeling and validation use MATLAB, Simulink and Simscape; reinforcement learning uses a GPU-parallel environment.

## Getting started

Open the project folder in MATLAB R2025b and run:

```matlab
main
```

The interactive application displays trajectories, attitude responses and controller performance from the independent tests. Live reproduction requires the separately obtained official Quadcopter-Drone-Model-Simscape v25.2.1.7 project and its Simscape dependencies.

Viewing saved results and performing MATLAB network inference require neither Python nor retraining.

## Experimental results

See [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) for experimental results, controller comparisons, calibration methods and study limitations. Full-resolution source logs and training checkpoints are archived separately.

This is a simulation research application, not a standalone executable or a real-flight control system.
