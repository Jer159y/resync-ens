# resync-ens

Reproducibility materials for **Peer-driven resynchronization for distributional fidelity in reservoir ensembles**, Soobin Choi and Pilwon Kim. Current Physica D working manuscript; reproduction version **0.2.0**, 8 December 2026.

This is a curated extraction of the paper's numerical dependencies and evidence. The default donor rule is uniform random sampling **with replacement from finite nonrecipients**. Earlier donor rules, sequential-model illustrations, development searches and professor-discussion figures are absent from this version. Historical version 0.1.0 remains available through its Git tag; do not combine its results with this release.

## Quick reproduction: no Julia or large input download

Python **3.13** and a TeX installation with `pdflatex`, `bibtex`, `elsarticle` and the standard packages used by the paper:

```sh
python3 scripts/verify.py
python3 scripts/build.py
```

The first command checks content hashes, paired initialization, all 20 primary run records, all 125 finite-history settings and all 30 crossed conditions. The build independently reaggregates 15 numerical evidence tables, checks them against the archived tables and builds `build/paper/manuscript.pdf`. It does **not** train models or generate new forecasts. All 100 graphics actually used by the paper are included; panel letters and layouts remain editable LaTeX.

## Regenerate the graphics

Julia **1.12.5**, the committed `Manifest.toml` and the vendored dependency reproduce the numerical package environment used on mac-studio. BLAS is single-threaded.

```sh
julia --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate()'
julia --project=. --startup-file=no tests/runtests.jl
python3 scripts/build.py --redraw
```

This regenerates the 99 data panels and the concept figure, then builds the paper. These plots use compact observations, not full forecast arrays. The five systems are Duffing, Charney–DeVore (CDV), Kuramoto–Sivashinsky (KS, 200-node ESNs), the QG model with 20 variables, and the cyclic Thomas system with 16 variables.

## Re-execute the numerical experiments

The separate [input release](https://github.com/Jer159y/resync-ens/releases/tag/reproduction-inputs-v2) contains 2,307 checksummed files (about 1.45 GB compressed): original training inputs, unchanged portable model weights, calibration targets/partitions, physical validation/test trajectories and QG coefficients. It contains no ensemble forecast cache. These files are kept out of Git history.

```sh
python3 scripts/fetch_artifacts.py
# Two original policies, all 300 members, first 20 base intervals; check original anchors
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing prefix
# Full 200-base test: no correction and all three prescribed assignment seeds
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing test
```

Substitute `cdv`, `ks200`, `rp20` or `thomas16`. The following stages retain the original counts, seeds and horizons:

```sh
# Four repeated component policies and common-parent event branches;
# random-recipient and peer/training-history controls
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing controls
# All 25 finite replay lengths at the selected budget
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing history
# The complete 1,000-base Duffing continuation
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing long
# Three newly trained model pools crossed with two physical initial conditions
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing replication
# Within-segment joint and ordered-lag-pair diagnostics, full original tests
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing dynamics
# Calibration-check ensembles for the joint/lag diagnostics
julia --project=. --startup-file=no experiments/reproduce.jl duffing dynamics_reference
# Figure 4's 200-base endpoint, with the full scalar tests checked
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing snapshots
# Calibration-CDF and finite-300 expected CRPS
julia --project=. --startup-file=no experiments/reproduce.jl duffing climatology
# Additional QG/Thomas dimension references in Table A4 (512 draws)
julia --project=. --startup-file=no experiments/reproduce.jl rp20 dimension_reference
# From-equation calibration regeneration and original-reference checks
julia --project=. --startup-file=no experiments/reproduce.jl duffing calibration
# Independent validation-only BO12 reproduction; use a clean result directory
PHYSICAD_RESULTS=runs/bo-reproduction julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing bo
# Optional retraining of the original 450-model pool, without overwriting frozen inputs
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing train
```

Full sweeps and retraining are opt-in and can be expensive. `prefix` is an installation/portability check, not a shorter replacement for a paper experiment. The selected parameters used by `test` are immutable published selections; rerunning BO does not silently change them. Outputs go under `results/` (`PHYSICAD_RESULTS`) or `runs/`; inputs are read-only. `RESYNC_ENS_INPUTS` overrides `artifacts/inputs`.

See [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for paper-to-command mappings and numerical limits, [VALIDATION.md](docs/VALIDATION.md) for checks actually completed, and [PROVENANCE.md](docs/PROVENANCE.md) for portability edits. This is a working reproduction release, not a DOI-bearing archive. Existing author/vendor rights are retained in [NOTICE](NOTICE); no new licence is invented.

## Working manuscript revision (9 December 2026)

The main branch now includes the revised motivation and terminology, explicit
physical equations and readout features, reordered appendices, and auxiliary
correlation-dimension, coverage and near-constant-output diagnostics. The published
`v0.2.0` tag and `reproduction-inputs-v2` archive remain unchanged.

`make verify` checks retained evidence; `make paper` builds the current source;
`make figures` also redraws the active graphics. Auxiliary diagnostics use existing
primary runs. Coverage at 50% and 90%, and coordinate MAD at 90%, are retained;
coordinate MAD at 50% is not reported. The exploratory LSTM panel can be rebuilt
from the included path data. Its frozen LSTM training pool is not included in the
v2 ESN input archive, so this is figure reproduction, not a full LSTM rerun.

Starting-state controls are running separately and are not part of this revision.
Physical-integrator refinement is complete; Appendix A summarizes the checks and
links to [the detailed numerical verification](docs/numerical_verification/README.md).
A new immutable release will follow the final analysis and manuscript integration. See
`provenance/manuscript_revision_20261209.json` for the exact scope.
