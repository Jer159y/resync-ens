# Repository audit and migration: v1.1.0

Baseline: `f188a77`, 2,896 tracked files, 40,833,432 bytes. The complete file-by-file role, disposition, old/new path, byte count and SHA-256 inventory is [inventory.csv](../provenance/refactor_v1.1.0/inventory.csv). The machine-readable [migration](../provenance/refactor_v1.1.0/migration.json) records reversible text edits. Files marked retain include uncertain dependencies; no numerical evidence was discarded.

## Dependency map

```mermaid
flowchart TD
  verify[make verify] --> integrity[content hashes and reversible source checks]
  verify --> observations[frozen run records and physical diagnostics]
  verify --> tables[15 evidence tables reaggregated]
  tests[make test] --> metrics[src metrics and selection]
  tests --> assignment[paper assignment contracts]
  cli[experiments/reproduce.jl] --> paper[experiments/paper]
  paper --> bootstrap[src/bootstrap.jl]
  bootstrap --> core[src core and engine]
  bootstrap --> systems[src systems]
  paper --> config[configs/paper]
  paper --> inputs[artifacts/inputs]
  paper --> results[ignored results and runs]
  figures[make figures] --> tables
  figures --> render[Julia renderers]
  render --> compact[frozen data and generated auxiliary rows]
  render --> generated[ignored build outputs]
```

Python invokes Julia for numerical execution and graphics. Default verification uses Python's standard library only. Julia uses the unchanged Project/Manifest and vendored DynamicsMetrics. TeX is needed only for an explicit concept-assembly redraw or the optional historical numerical report; it is not required for `make verify`, `make test`, `make figures`, or numerical prefixes. There is no `make paper` target.

## Separation and migration

| Baseline | Current | Role |
|---|---|---|
| `kernels/resync_v4_{metrics,evaluator}.jl`, `segment_dynamics.jl`, `climatology.jl` | `src/metrics/` | Reusable fixed diagnostics |
| `kernels/resync_v4_{calibration,bo}.jl` | `src/selection/` | Calibration and search |
| `kernels/csv_writer.jl` | `src/io/` | Exact CSV writer |
| `kernels/{physics_helpers,quick_highdim_systems,highdim_physics}.jl` | `src/systems/` | Physical generators and model reconstruction |
| `kernels/bootstrap.jl` | `src/bootstrap.jl` | Original loader order and BLAS setting |
| `kernels/resync_v4_operational.jl` | `src/engine/` | Compatibility rollout and required exception type |
| `kernels/matched_controls.jl` and root experiment Julia files | `experiments/paper/` | Paper-specific protocols and supporting helpers |
| `experiments/reproduce.jl` | Stable wrapper plus `experiments/paper/reproduce.jl` | Backward-compatible CLI |
| `configs/{protocol,segment_dynamics}.toml` | `configs/paper/` | Byte-identical frozen settings |
| Four analysis Python files | `scripts/analysis/` | Evidence/statistics aggregation |
| `scripts/freeze_manifest.py` | `scripts/maintenance/freeze_manifest.py` | Index-only maintainer operation |
| `kernels/scheme_bo_core.jl` | `archive/research/` | Unreferenced historical prototype |
| `scripts/{build,assemble_tables}.py` | `archive/manuscript/` | Historical, unsupported manuscript tooling |
| `data`, `paper`, `vendor`, existing validation receipts | Unchanged | Frozen observations and rights |

Affected includes and defaults are recorded individually in migration.json, including all five Julia test drivers, paper orchestration and the three numerical-verification scripts. Python callers use the new analysis locations; numerical source verification reverses the new path edits before applying the original extraction hash contract.

## Scientific invariants

The refactor does not change arithmetic, operation order, floating-point types, RNG calls, donor sampling, recipient ranking, initialization, model parameters/states, physical trajectories or selected hyperparameters. Original Julia text is recovered exactly by reversing the recorded path/root edits, and checked against baseline hashes. Config file bodies, numerical evidence, manuscript PDFs, package environments, vendor files, LICENSE, NOTICE and historical validation receipts remain byte-identical.

The donor rule is uniform random with replacement from finite nonrecipients. N=300, the original 450-model banks, fixed cohorts, validation seeds 2026121301–03, test seeds 2026121401–03 and physical seeds are unchanged. Selected (K,m): Duffing (30,1), CDV (30,1), KS (90,1), QG (90,1), Thomas (90,4). Own/returned semantics, finite-window observations, conditional forks and crossed bootstrap dependencies are preserved.

## Pre-existing issues

- `make verify` failed at CITATION.cff: expected `6c5a03a35d8cf8f91ed6575f3efbc514c1d1e2caac140f41cf1fee5f8f3f35c6`, actual `74905c89087bae8acbc6daa504477e10380f913bad634d21de853eb4f17968f5`. LICENSE was absent from that manifest. The old manifest is preserved under `provenance/baselines/f188a77/`.
- `make paper` skipped execution because the `paper/` directory exists and the target was not phony. A forced baseline build produced 29 pages; the owner subsequently removed manuscript building from scope.
- README and the 8 December validation document described 100 graphics and 22 pages. The current manuscript references all 175 retained graphics and has 29 pages. Historical validation is not rewritten as a new run.
- `prepare_auxiliary.py` wrote tracked data; it now writes `build/auxiliary`. The regenerated values are compared to the frozen observations during validation.
- The old manifest freezer scanned untracked files and did not exclude results/. The replacement reads reviewed index paths and rejects runtime directories and large additions.
- Existing shared engine defaults can write outputs/ and data/generated; those directories are now ignored.
- Initial Pkg.instantiate automatic precompilation failed to locate the optional GPUArrays parent source. Instantiation with allow_autoprecomp=false and the unchanged baseline tests succeeded; no package versions were changed.
- The original renderer also produces 55 panels not referenced by the retained paper. They are kept under build/extra_figures; 175 active PDFs are checked separately.

## Conservative retention

MAOOAM, qg2, experimental selectors and shared geometry helpers remain because the active loader includes them. The old control_rollout and v4_policy_rollout were not found in active call sites, but their files also define used helpers/types. Identical own/effective data files and cohorts remain because they document distinct roles. The two identical panel macro files serve separate concept/manuscript assemblies. Date-stamped analysis files remain active dependencies. Stale source_export.json comments describe extraction history; the actual retained source_extraction.json and baseline manifests are authoritative.

## Inputs, rights and archives

The 1.45 GB v2 input release contains 2,307 checksummed files, including 2,250 original model checkpoints. It is not added to Git. LSTM illustration paths are included, but its training pool is not in the archive; only figure reproduction is claimed for that example.

Root MIT, NOTICE and vendor MIT bytes are preserved. Existing Zenodo v1.0.0 licence metadata is CC-BY-4.0 and is documented separately, without changing that record or inventing a new grant. Original tags and version archives are immutable. Input Dataset deposition is separate from the code release and is not assumed complete.
