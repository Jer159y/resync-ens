# Paper-to-source contract

## Supported commands

`make verify` verifies hashes, scientific-source preservation, archived run records, physical diagnostics and all 15 evidence tables. `make test` executes the original 77 Julia tests. `make figures` regenerates graphics without a manuscript build. `make inputs` installs the immutable numerical input archive; `python3 scripts/verify_inputs.py` rechecks all 2,307 files. `make prefix` runs all five 20-base portability checks in fresh outputs. No default command compiles the manuscript.

## Current paper mapping

| Figure/table | Frozen source | Renderer / numerical stage |
|---|---|---|
| 1 concept | schematic | figures/concept/draw.jl; optional concept.tex assembly |
| 2 returned W1/spread/CRPS | primary own/effective windows and climatology | render.jl; test, climatology |
| 3 repeated component policies | factorial own windows | render_components.jl; controls |
| 4 snapshots/allocation | data/snapshots at base 200; correction schedules | render.jl; snapshots, test |
| A1 auxiliary population | primary seed scores, flags and dimension references | prepare_auxiliary.py, render_auxiliary.jl |
| A2 joint/lag dynamics | segment_dynamics and reference draws | render_time_summary.jl; dynamics, dynamics_reference |
| A3 long Duffing | 1,000-base windows/timing | render.jl; long |
| A4 history sensitivity | 25 lengths per system and full-history parent | render.jl; history, controls |
| A5 recipients | random-recipient controls and targeted policies | render_time_summary.jl; controls |
| A6 history sources | peer/training controls, three seeds | render_time_summary.jl; controls |
| A7 matched events | common-parent forks | render_time_summary.jl; controls |
| A8 crossed checks | 3 model pools x 2 physical starts | render_time_summary.jl; replication |
| A9 LSTM illustration | data/lstm_example | render_lstm.jl; no full LSTM rerun claim |
| Table 1 | fixed system/model metadata | retained paper/body.tex |
| Tables A1/A2 | ESN presets / validation selections | retained paper/layouts |
| Table A3 | long_blocks.csv and recorded timing | retained paper/layouts/long_table.tex |

There are 175 active paper PDFs: 60 standard panels, 15 component-time panels, 90 time summaries, six auxiliary panels, three LSTM panels and one concept assembly. The unchanged renderer additionally produces historical summaries not referenced by this paper; those go to build/extra_figures. Numerical-verification report graphics are a separate group of four.

The 15 evidence CSVs are computational summaries, not 15 separately numbered manuscript tables: controls, dynamics, factorial, fork_contrasts, fork_events, history_length, long_blocks, primary, primary_seeds, replication_base_window_flags, replication_pairs, replication_runs, replication_summary, replication_verification and verification.

## Numerical meaning and limits

The five systems use 300 operating members, 200 primary base intervals and three fixed donor assignment seeds. BO12 uses two separate validation origins and three seeds; no correction is a final minimax candidate. Published selections are preloaded for reproduction. Independent BO must use a fresh directory, and cannot silently overwrite them.

Donors are random with replacement from finite nonrecipients. No operational weight updates or model replacement occur. Own output precedes current record replacement and retains previous corrections; effective_* is the original filename alias for returned output. Factorial conditions share record replacement. Conditional forks share their parent and are not independent experiments. Crossed bootstrap resamples model-pool and physical-start labels independently, enumerating 108 ordered crossings; six cells are not iid replicates.

Input checkpoints preserve ps/st, physical trajectories preserve their selection-freeze binding, and calibration partitions retain their original normalization and Float64 export. The committed package environment and one BLAS thread are unchanged. Same seeds alone do not guarantee identical chaotic outputs on arbitrary hardware. On the Julia 1.12.5 arm64 macOS reference, first-output hashes must match exactly and scalar prefixes use the original 1e-9 tolerances. Actual maximum differences are reported separately.

Archived evidence verification does not run dynamics. Prefixes are installation/portability checks, not shorter replacements for full experiments. Retraining, full BO, all history sweeps and long runs are opt-in and are not claimed to have been newly rerun during refactoring. Physical-integrator diagnostics support short-time consistency at tested states, not long-time invariant-statistics convergence. Undefined dimensions remain unavailable rather than being filtered or replaced with zero.

Historical checks are retained in VALIDATION.md and provenance/validation. Current checks are documented separately in VALIDATION_V1.0.1.md. The per-file migration and preserved baseline hashes are in provenance/refactor_v1.0.1 and provenance/baselines/f188a77.

## Archive identifiers and input mirrors

For the exact software snapshot used in the paper, cite Software v1.0.1, DOI [10.5281/zenodo.25079771](https://doi.org/10.5281/zenodo.25079771). The Software Concept DOI [10.5281/zenodo.25078410](https://doi.org/10.5281/zenodo.25078410) identifies all versions and remains in CITATION.cff. The numerical inputs Dataset v2.0 DOI [10.5281/zenodo.25080013](https://doi.org/10.5281/zenodo.25080013) is reserved but not yet published. Use the existing GitHub input release until it is public.

`make inputs` retains the original GitHub route. After Dataset publication, `python3 scripts/fetch_artifacts.py --source zenodo` discovers the corresponding archive from the public record and enforces the unchanged archive size/SHA-256 and all 2,307 per-file checksums. A local copy can be installed using `--archive`; neither mode overwrites existing inputs. Dataset publication and a real Zenodo archive download have not yet been verified. See CITATION.md for current and post-publication availability statements.
