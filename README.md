# Project 235 — MATLAB-native TD3 fault-tolerant quadrotor control

**MathWorks review revision (RC1, locally checked). Simulation research only.** This package contains actual trained MATLAB deterministic actors and audited results from MATLAB R2025b Update 5. The author completed the portable package hash/probe check, the fixed development diagnostic replay, and the viewer replay on that release. See [local verification record](evidence/RELEASE_LOCAL_CHECK.md). R2026a has not been tested.

Project 235: Reinforcement Learning Based Fault Tolerant Control of a Quadrotor. The native implementation warm-starts from the reviewed V13 policies and trains in MATLAB, using `rlFunctionEnv`, `rlTD3Agent`, twin Q critics, `train`, saved MAT agents and deterministic `getAction` for deployment. The main reported policy is Mode 4, a severity-gated A/B actor mixture on top of the common bounded PID allocator. All results are simulations; there is no claim of real flight, formal safety, or successful physical landing.

## Quick start (no retraining)

Extract to a **new writable folder**; set it as MATLAB Current Folder. In a fresh MATLAB session:

```matlab
main('check')  % verify package hashes and run all 531 saved actor probes
main           % audited results viewer
```

The viewer shows archived aggregate outcomes; it has no bundled historical raw trajectories. Use **Re-run selected case** for actual new trajectory plots. The live replay saves to `live_runs/`, never to historical evidence.

Requirements for check: MATLAB, Reinforcement Learning Toolbox, Deep Learning Toolbox, JVM for SHA-256. The actors are MATLAB RL objects saved by R2025b Update 5. Other releases (including R2026a) may require adaptation or re-export; not yet verified.

## Official model, pinned baseline and replay

Download the official MathWorks project separately:
- [Quadcopter Drone Model in Simscape (File Exchange)](https://www.mathworks.com/matlabcentral/fileexchange/63580-quadcopter-drone-model-in-simscape)
- [Official GitHub repository](https://github.com/mathworks/Quadcopter-Drone-Model-Simscape)
- [Historical tag 25.2.1.7](https://github.com/mathworks/Quadcopter-Drone-Model-Simscape/tree/25.2.1.7)

Extract the whole vendor project, not just Models. The root contains `Quadcopter_Drone.prj` and `Models/quadcopter_package_delivery.slx`. Replay also uses `Libraries`, `Scripts_Data`, and `CAD`. Install Simulink, Simscape, Simscape Multibody, Simscape Electrical, Simscape Driveline and the battery library dependency (`batteryecm_lib`, check Simscape Battery availability). The historical model hash and installed product versions are recorded in `evidence/environment_metadata.json`.

The reviewed V13 baseline is pinned to commit [`c32eef724cd95f03a3595e92295094c992878b21`](https://github.com/Trylaney/Quadrotor-MoE-FTC/tree/c32eef724cd95f03a3595e92295094c992878b21). Setup downloads that exact archive if needed, or accepts its existing extracted local path. The baseline supplies the original allocator, reference, calibration, actor fixtures and legacy comparator. It is not rewritten; key original Git blob hashes are checked. Do not pass an arbitrary newer checkout. The official model is not distributed here.

```matlab
base = q235_upgrade_setup();  % requires Internet only if baseline not present
% Or: base = q235_upgrade_setup('path/to/extracted/pinned/V13');
main('check',base)            % additional baseline/environment checks
main('smoke',vendorRoot,base) % fixed development case 2, modes 1 and 4
main('replay',vendorRoot,20,9,base) % optional targeted regression for old false positive
```

`vendorRoot` and `base` are local paths, not URLs. `main('replay',vendorRoot,scenario,mode,base)` uses the frozen holdout case definition; the replay is a **diagnostic**, not a new independent holdout. Validity only means the simulation and command injection passed, not that tracking or descent succeeded. A different vendor model hash is reported, not silently presented as exact replication. No Python required for the MATLAB-native path.

## Re-run native training (optional)

For researchers who want to train complete agents rather than deploy the included actors:

```matlab
main('train','smoke','cpu',base)
main('train','full','auto',base)
main('validate',vendorRoot,'full')
```

The full profile trains three agents for 1,000 episodes each, saves the actual agents and checkpoints to `runs/full/`, and selects each checkpoint using development only. A and B use the standard surrogate; C uses the enhanced environment. GPU mode requires Parallel Computing Toolbox and supported GPU. New training and validation produce new results; do not expect bitwise-identical training or overwrite archived evidence. The complete selected native agents are separate release assets, not committed as ordinary Git files. The lightweight actors are not full resumable agents. Historical raw traces are retained separately by the author. See the full-agent download and checksum instructions below. The initial V13 actors were trained with Python, but this revision performs native MATLAB TD3 learning with newly initialized critics.

## Complete trained MATLAB agents (no retraining required)

The three original selected `rlTD3Agent` MAT files are to be provided individually in the [review release assets](https://github.com/Trylaney/Quadrotor-MoE-FTC/releases/tag/v2.0.0-mw-revision). Verify that all three assets are present before using the release for review. Download the desired file and use `load(fileName,'agent')` in MATLAB. These are the original selected agent files, not re-exports or reconstructed networks.

| Release asset | Selected episode | Bytes | Original SHA-256 |
|---|---:|---:|---|
| `expertA_agent.mat` | 500 | 695371368 | `b5b50c7445b483d92d1f91f73f440a95f96748fa17bd22baa323b982271183f7` |
| `expertB_agent.mat` | 250 | 296000193 | `6fac10bef227e661612b44eef87cb4022ea957a7cf45fb6dcbab461600c44453` |
| `expertC_agent.mat` | 750 | 917471145 | `e94a5984228a6388d6152060fb7f9828c776b16d76b1a8bd1a85ea0c63d2e6b5` |

SHA-256 values are recorded in `ACTOR_EXPORT.json` and the historical training lock. MATLAB `main('check')` verifies the bundled lightweight actors; complete agents can be checked independently with `q235v14.sha256(fileName)`. The default replay uses the bundled actors and does not require downloading the full agents.

## Evidence and modes

| Mode | Description | R2025b official-model strict tracking / 42 |
|---:|---|---:|
| 1 | Fixed compensated PID | 10 |
| 2 | TD3 A | 11 |
| 3 | TD3 B | 5 |
| 4 | TD3 A/B mixture (development-selected) | 17 |
| 6 | TD3 A + IMM | 2 |
| 7 | TD3 A + heuristic supervision | 17 |
| 8 | TD3 A + IMM and supervision | 1 |
| 9 | TD3 C + full supervision | 0 |

3,000 actual training episodes / 449,891 recorded RL decisions; 336/336 official-model holdout runs valid and within the declared measured propeller power gate. Mode 4's 17/42 vs Mode 1's 10/42 is a descriptive comparison. All 64 complete-loss cases failed the stricter descent proxy; one legacy false positive was removed. The original selection remained Mode 4 in a development-only correction sensitivity check. No new policy was selected using holdout. The surrogate results favor PID, and historical V13/new release comparisons are not paired across environments. See [Results](docs/RESULTS.md) and [Methods](docs/METHODS.md).

- `actors/`, `deployment_config.mat`, `ACTOR_EXPORT.json`: trained deployment assets and probes.
- `evidence/AUDITED_RESULTS.md`, `holdout_mode_summary_corrected.csv`, `holdout_results_compact.csv`: corrected historical results. In the compact table, **only `correctedQualifiedLanding`** is the corrected landing flag. `landing`, `qualifiedLanding`, and `legacyQualifiedLanding` are historical fields.
- `evidence/original_metadata/`: immutable historical metadata, including legacy landing flags and original selections.
- `evidence/validated_source_snapshot.zip`: original 56 source files and their source manifest. The active release code has a small path/loader/metrics/viewer patch; this is not the exact original runtime source.
- `release_manifest.csv`: SHA-256 of the packaged files (excluding itself). Git line endings must remain unchanged.
- `docs/RELEASE_CHANGES.md`: exact release scope and remaining verification.

The original V16 parameter-search experiments are not part of the deployed controller; no speed or landing improvements are attributed to them.

## License and acknowledgments

Project code: MIT, see `LICENSE`. The official MathWorks model retains its own license and is downloaded separately; no vendor models or geometry are redistributed. The pinned baseline supplies the original project code and calibration assets. ChatGPT was used to assist with project development and documentation. The author must review and understand the final release, execute the tests, and take responsibility for the interpretation. The historical calibration identification code is unavailable, and R2026a replay has not been validated.
