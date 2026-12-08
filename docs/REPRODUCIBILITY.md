# Paper-to-source contract

## Scope and records

The paper uses five systems, N=300, 200 base intervals, three fixed donor-assignment seeds, and correction parameters selected by BO12 on two separate validation origins and three validation assignment seeds. No correction is a final minimax candidate. There is no operational weight update or model replacement. Donors are random with replacement from finite nonrecipients; random recipients are a control, not an alternative donor rule.

Own outputs are candidates before current-segment record replacement and retain previous corrections. Returned outputs include current donor copies. The filenames `effective_*` are the original implementation alias for returned output, not a third record. Repeated factorial policies hold record replacement common; the untouched no-correction reference has none. Matched-event branches share the corrected parent and do not constitute independent experiments.

## Active figures

| Paper figure | Evidence / graphics source | Numerical replay |
|---|---|---|
| 1, concept | `figures/concept/draw.jl`, `figures/concept.tex`; schematic | No recovery experiment is implied |
| 2, returned W1/spread/CRPS | `data/evidence/evidence/cases/*/test`, calibration-CDF rows; `figures/render.jl` | `test`, `climatology` |
| 3, component effects on own W1 | `tables/factorial.csv`, `fork_events.csv` | `controls` |
| 4, endpoint snapshots and allocation | `data/snapshots` at base200; main-test correction schedules | `snapshots`, `test` |
| A1, long Duffing | Complete `long/{none,full}` windows and timing | `long` (Duffing) |
| A2, finite-history sensitivities and cost | All 25 settings per system and full-history parent | `history`, `controls` |
| A3, whole-horizon component conditions | All four boundary/replay combinations, own/returned | `controls` |
| A4, recipient selection | Three random-recipient controls and paired targeted policies | `controls` |
| A5, training vs peer histories | Three seeds per source; same fixed L=τ₀, source-consistent boundary input, no record copying | `controls` |
| A6, event contrasts | Four branches per event; 199 events except Thomas49 | `controls` |
| A7, crossed checks | Three model ensembles × two starts per system; six dependent cells | `replication` |

The former projected-movement Figure A1 and the detailed temporal comparison plots are **not** the paper's current Figure A1 and are not included. The only retained extra temporal summary is the small record supporting the paper's brief mixed-result qualification; it is not another plotted experiment in this package.

## Tables and analytical statements

- Table1 system/model settings: frozen case/config metadata.
- Table2 primary scores: all own/returned base windows and nonoverlapping ten-base distribution windows, reaggregated by the standard-library Python scripts.
- Appendix tables A1–A2: ESN presets, BO histories/scales and immutable selected schemes.
- A3: current truth vs calibration CDF, including the expected score for 300 independent draws; this is not a correction for correlated Resync members.
- A4: coverage, coordinate deviation and correlation-based effective dimension. Preserve unavailable full-population dimension; it is not an independent-member count. `dimension_reference` regenerates the additional512-draw QG/Thomas calibration references without changing selection losses.
- A5: full-state sliced W1 and ordered state-pair sliced W1; no pair crosses a correction boundary. `dynamics`/`dynamics_reference` execute these calculations.
- A6: long Duffing block scores and original recorded operation time.
- Appendix F: the CRPS conditional-information identity is an analytical argument. `experiments/analytic_example.py` reproduces the exact bounded-state counterexample, not the older uniform-truth oracle sweep.

The base-window records are observations used to reconstruct reported quantities, not independent experimental replicates. The crossed-bootstrap code resamples the three ensemble labels and two initial-condition labels independently and enumerates all108 ordered crossings; its limits are exploratory. Calibration-check quantiles and three donor-seed ranges are not independent-run policy-effect confidence intervals.

## Input roles and portability

The input archive includes exactly the five paper cases, all450 original models per case, original training prefixes, fixed targets/reference values, QG coefficients, and the fresh random-donor validation/test physical trajectories. No old test trajectory or sequential-model weights are shipped. Some original training/calibration metadata are retained to identify donor-independent reused inputs; `configs/protocol.toml` controls the current assignment rules and physical seeds.

Model checkpoints store unchanged `ps` and `st`. The ESN architecture is reconstructed from the original config; no anonymous initializer closure is needed. Calibration partitions are exported as Float64 after the same normalization expression used by the production diagnostic. The W1 target is checked exactly before extraction. Their fit/check boundary indices, forcing phase and original calibration SHA-256 are recorded. This removes an original-workspace reader without changing the numerical inputs.

The complete current physical trajectories preserve their original selection-freeze binding. The prefix/test entry points preload the published selection and cohorts. They refuse a different existing selection rather than silently retuning an inspected test. `bo` instead starts in a clean output directory and reads validation data only. Independent BO reproduction must not be relabeled a new held-out test.

## What the release actually verifies

The fast path checks archived evidence and reaggregates all reported numerical summaries; it does not rerun dynamics. Julia tests check numerical metrics, streaming scores, calibration, BO and assignment semantics. The extracted implementation is separately tested against original first-output hashes and 20-base score prefixes, as recorded in VALIDATION.md. These prefix checks do not assert that every long experiment was rerun while preparing the release.

Fixed seeds alone do not guarantee bit-identical chaotic rollouts on arbitrary hardware, BLAS builds or package versions. The committed Julia1.12.5 environment on arm64 macOS is the stronger exact-anchor reference. On that reference the first-output hash is required to match, with scalar-window tolerance1e-9. Archived evidence remains available on other platforms. Figures may differ in PDF metadata/fonts while reproducing numerical geometry. Recorded timing is hardware/concurrency dependent and is not an exact benchmark target.
