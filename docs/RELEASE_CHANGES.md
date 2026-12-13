# RC1 portability and evaluation changes

This candidate was assembled from the author-executed export dated 2026-12-13. The original 56-source-file manifest and all original files are in `evidence/validated_source_snapshot.zip`. All 56 source SHA-256 hashes and all three exported actor hashes were checked against that manifest/export metadata before patching.

Active changes:
- `main.m`, `q235_mw_check.m`, `q235_mw_load.m`, `q235_mw_replay.m`, `q235_mw_view.m`: portable check, deployment paths, fresh diagnostic replay, corrected historical results viewer.
- `q235_upgrade_setup.m`: reuse a valid baseline cache or download the exact pinned baseline, no regeneration of corrected case source.
- `+q235v14/loadActor.m`: accept either the extracted deterministic actor or a complete saved agent. The deterministic `getAction` path is unchanged.
- `q235_v14_case.m`: legacy descent flag preserved; stricter proxy AND gate added after simulation. No controller or reference change.
- `q235_upgrade_report.m` and `q235_upgrade_view.m`: distinguish fresh local results from corrected historical evidence; explicitly label descent proxy.
- `+q235v14/generateIntegration.m`, `q235_mw_evidence.m`, `q235_v16_audit.m`: archived original tools only, not active release entry points.
- README/methods/results/license and release integrity manifest added.
- The S-function, all trained actor bytes, configuration bytes, source snapshot, training code, and evidence are retained. No tuning against the holdout or retraining took place.

Local verification reported by the author: the 104-entry RC1 manifest and 531 actor probes passed; the fixed development case 2 replay passed simulation/injection validity for both Mode 1 and Mode 4; the viewer reran a healthy Mode 4 case and displayed fresh trajectories and efficiency estimates. See `evidence/RELEASE_LOCAL_CHECK.md`. The publication preparation changes documentation and regenerates the manifest only; it does not modify the checked controller, actors, configuration or historical evidence. The original logs and complete agents remain with the author pending release-asset upload. Author code review and R2026a replay remain separate obligations. No local MATLAB/Simulink runtime was available to the packaging assistant.
