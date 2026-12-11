# v1.0.1 validation

Baseline: f188a77. Julia 1.12.5, arm64 macOS; Python 3.14.7. Package manifests and vendor files were not changed. Historical validation in VALIDATION.md and provenance/validation remains byte-identical.

| Check | Before refactor | Reorganized working tree |
|---|---|---|
| Julia tests | 77/77 executed | 77/77 executed |
| Evidence tables | 15 reaggregated and compared | 15 reaggregated and compared |
| Physical diagnostic derived tables | Reproduced | Reproduced; no new integration |
| Input archive | Existing frozen manifest | Public archive size/hash and all 2,307 files verified |
| Five-system prefixes | Original archived anchors | 10 policy runs, all 300 members, 20 base intervals |
| First-output hashes | Original reference | All ten exact |
| Maximum scalar prefix difference | 0.0 in historical extraction record | **0.0**, measured against original windows |
| Numerical graphics | Frozen PDFs | 174 paper data panels + four diagnostic figures regenerated; all 178 rasters exact at 72 dpi |
| Concept schematic | Frozen PDF and original source | Regenerated; differs from frozen PDF but exactly matches regeneration with baseline source in the same environment |
| Integrity | Failed at CITATION.cff | make verify passes with new manifest; original manifest retained |
| Clean checkout | Historical 8 December record | Independent clone passed verify, 77 tests, 2,307 input checks, graphics and all ten prefixes |
| Manuscript | Forced baseline build produced 29 pages | Removed from scope by owner; make paper removed |

The schematic difference exists with the unchanged baseline source as well; it is not a numerical or refactoring regression. All original PDFs remain byte-identical in paper/. Extra historical renderer panels are retained separately under build/extra_figures and are not counted among the 175 active paper PDFs.

Initial Pkg.instantiate automatic precompilation reported a missing GPUArrays parent source. Using the unchanged environment with allow_autoprecomp=false installed dependencies and the baseline/reorganized tests passed. The existing unused ABM54 warning remains. No package upgrades or scientific changes were used to make checks pass.

Machine-readable working-tree observations, per-policy differences and raster comparisons are under provenance/refactor_v1.0.1/. The old files/source manifests are under provenance/baselines/f188a77/. Those observations are distinct from historical validation receipts. No complete production sweeps, BO, retraining, long-time convergence or new LSTM training pool are claimed.

## Independent checkout

A fresh local clone of runtime commit `55b68992e8fbfa47342af9bc339a6fa1282fa74f` started without generated files and finished with no tracked changes. `JULIA_LOAD_PATH=@:@stdlib` excluded the global user environment. Only the already downloaded public inputs were supplied through an explicit input path; all 2,307 were checked again. The installed Julia package cache was reused with the unchanged Manifest.

`make verify`, `make test`, input checks, `make figures`, and the five-system prefix runner all exited zero. The ten first-output hashes match; every measured scalar-prefix difference is 0.0. All 175 active graphics match the retained PDF rasters at 72 dpi under the default command: 174 data panels are newly generated and the concept assembly is explicitly copied, while its components are newly generated. A separate explicit concept assembly regeneration was tested in the working tree, as described above.

The later 1.0.1 citation/documentation updates and provenance-directory rename do not change any Julia runtime source; source-manifest bytes are identical to the independently tested commit. The final candidate integrity is checked separately. Raw test output, command exits, input bindings, per-policy differences and figure checks are retained as small new records under provenance/refactor_v1.0.1. Large forecasts, checkpoints and runtime contexts are excluded from Git.

Publication remains with the owner: this PR creates no Release, retags no version and edits no Zenodo files.
