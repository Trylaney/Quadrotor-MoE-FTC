# RC1 local release verification — 2026-12-13

These observations were transcribed from the author's MATLAB console output and viewer screenshot. They are not a bundled machine-generated live-run log. The immutable historical source snapshot, original training records, agent exports and audited evaluation data are unchanged.

- Environment: MATLAB 25.2.0.3177638 (R2025b) Update 5.
- `main('check')`: 104 RC1 file hashes verified; selected mode 4; three actors, 177 probes each; maximum observed error 0 for each; `MW RELEASE CHECK PASS (not flight validation)`.
- `main('smoke', vendorRoot, baselineRoot)`: reused the local V13 baseline after automatic download was unavailable. Development scenario 2 was replayed in modes 1 and 4. Both runs were valid and passed the rated-power gate. The reported replay completion indicates valid simulation/injection, not necessarily successful tracking.

| Diagnostic scenario | Mode | Valid | Qualified tracking | Qualified descent proxy | Rated power |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | true | false | false | true |
| 2 | 4 | true | true | false | true |

- Viewer: opened the archived 336-run table and used its replay control for scenario 1, Mode 4, 0% loss. The new diagnostic trajectory and rotor-efficiency estimate plots appeared. The footer reported tracking 1, descent proxy 0, rated power 1. This healthy-case UI check is not evidence of fault recovery.

These local checks do not establish R2026a compatibility or physical contact/landing. No new selection or training occurred. The publication tree differs from the checked RC1 tree only by documentation and the regenerated manifest.
