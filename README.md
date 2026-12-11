# resync-ens

[![Software Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25078410.svg)](https://doi.org/10.5281/zenodo.25078410)

Research code and frozen numerical evidence for **Peer-driven resynchronization for distributional fidelity in reservoir ensembles**, Soobin Choi and Pilwon Kim. Software **v1.0.1** is archived on Zenodo. For reproduction of the paper, cite the fixed [Software Version DOI: **10.5281/zenodo.25079771**](https://doi.org/10.5281/zenodo.25079771). The badge above links to the Software Concept DOI, which identifies the software across versions. Documentation and download guidance on `main` may be newer than the immutable release.

Donors are sampled uniformly **with replacement from finite nonrecipients**. The original model weights, operating cohorts, physical trajectories, normalization, random streams and selected hyperparameters are preserved. Historical releases must not be mixed across donor protocols.

## Verify the archived results

Python 3.13 or later; no Julia, TeX, credentials or large input download is needed:

```sh
make verify
```

This checks repository integrity, unchanged scientific sources after reversing recorded path edits, 20 primary run records, 125 history settings, 30 crossed conditions, all 15 reaggregated evidence tables, and retained physical-generator diagnostics. It does not run new forecasts. Generated files stay in ignored `build/`.

## Julia tests and graphics

Use Julia **1.12.5** and the committed environment; do not update or resolve package versions:

```sh
julia --project=. --startup-file=no -e 'using Pkg; Pkg.instantiate(;allow_autoprecomp=false)'
make test
make figures
```

The tests retain the original **77 assertions**. Graphics use compact observations: 174 data panels and the concept components are regenerated under `build/figures` and `build/concept_render`. The archived concept assembly is copied by default; to rebuild that single schematic assembly as well, run `python3 scripts/render_figures.py --concept` with `pdflatex` installed. There is no manuscript build target. Numerical diagnostics have four additional graphics, separate from the paper's 175 PDFs; see [their instructions](docs/numerical_verification/README.md).

## Re-execute the original numerical prefixes

The separate [input release](https://github.com/Jer159y/resync-ens/releases/tag/reproduction-inputs-v2) contains `physicad-inputs-v2.tar.gz` (1,445,557,527 bytes, approximately 1.45 GB compressed). Its **2,307 checksummed files** include 450 original models per system (2,250 total), training and calibration inputs, fixed validation/test physical trajectories, and QG coefficients. It contains no ensemble forecast cache. Large inputs are not tracked in Git.

The numerical inputs Dataset v2.0 has the reserved DOI [**10.5281/zenodo.25080013**](https://doi.org/10.5281/zenodo.25080013). **The Dataset is currently an unpublished draft**, so this DOI is not yet a public download. Continue to use the GitHub input release above. After the owner publishes the Dataset, its DOI landing page will provide the Zenodo download, and the optional command below will discover the archive through the public Zenodo API. Both sources must pass the same frozen archive SHA-256 and all 2,307 file checksums.

```sh
make inputs
python3 scripts/verify_inputs.py
make prefix
```

GitHub remains the default. Once the Dataset is public, select Zenodo explicitly:

```sh
python3 scripts/fetch_artifacts.py --source zenodo
```

If the Dataset is still a draft, this command explains that it is not publicly available. It does not silently substitute a different archive. For a manually downloaded copy from either source, use `python3 scripts/fetch_artifacts.py --archive /path/to/physicad-inputs-v2.tar.gz`. Use a fresh output directory; existing inputs are never overwritten.

`make prefix` executes five systems, two original policies per system, all 300 members and the first 20 base intervals, in a fresh results directory. It checks exact first-output hashes and original scalar-window tolerances, reports actual maximum differences, and preserves logs under `results/prefix-<UTC time>/`. Prefix checks do not replace full paper experiments.

For one case:

```sh
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing prefix
```

Cases: `duffing`, `cdv`, `ks200`, `rp20`, `thomas16`. The public CLI remains compatible. Defaults are rooted at the repository, even when launched elsewhere. Overrides: `RESYNC_ENS_INPUTS`, `RESYNC_ENS_RUNS`, `PHYSICAD_RESULTS`. Use a fresh output directory for each verification; inputs are immutable.

## Optional full experiments

```sh
julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing test
```

Replace `test` with `controls`, `history`, `replication`, `dynamics`, `dynamics_reference`, `snapshots`, `climatology`, `calibration` or `train`. `long` applies to Duffing; `dimension_reference` supplies the QG/Thomas references. These retain the original counts, horizons and seeds and can be expensive. Training writes a new pool, never the frozen weights. Independent BO requires a fresh directory:

```sh
PHYSICAD_RESULTS=results/independent-bo julia --project=. --startup-file=no -t 6 experiments/reproduce.jl duffing bo
```

BO does not overwrite published selections or turn an inspected test into new held-out evidence. Direct execution of `experiments/paper/run_random_only.jl` launches the complete research pipeline and is not an installation check.

## Layout and records

| Path | Purpose |
|---|---|
| `src/core`, `src/engine` | ESN training, ensemble contexts and state reconstruction |
| `src/metrics`, `src/selection` | Fixed metrics, streaming evaluation, calibration and BO |
| `src/systems` | Dynamical systems and compatibility helpers |
| `experiments/paper`, `configs/paper` | Paper protocols and frozen assignment/diagnostic settings |
| `data` | Frozen evidence, tables, snapshots and plotting observations |
| `artifacts/inputs` | Downloaded numerical inputs; ignored |
| `tests`, `scripts` | Tests, verification, input installation and orchestration |
| `provenance` | Historical receipts, baseline manifests and reversible migration records |
| `archive` | Unused BO prototype and historical manuscript tools |
| `paper` | Retained manuscript and 175 original graphics |
| `vendor` | Unchanged DynamicsMetrics dependency and original licence |

[Reproduction contract](docs/REPRODUCIBILITY.md), [audit and migration](docs/REFACTORING.md), [historical validation](docs/VALIDATION.md), [v1.0.1 validation](docs/VALIDATION_V1.0.1.md), [provenance](docs/PROVENANCE.md).

## Citation and rights

[CITATION.cff](CITATION.cff) uses the verified [Concept DOI](https://doi.org/10.5281/zenodo.25078410). For the paper, cite the immutable [v1.0.1 Version DOI](https://doi.org/10.5281/zenodo.25079771). The [v1.0.0 Version DOI](https://doi.org/10.5281/zenodo.25078411) continues to identify the older snapshot. English code/data availability text and BibTeX are in [CITATION.md](docs/CITATION.md) and [archive_references.bib](docs/archive_references.bib). The Dataset entry remains provisional until publication and metadata verification.

The original [LICENSE](LICENSE), [NOTICE](NOTICE), vendor licence, Git tags and prior Zenodo archives are preserved. The v1.0.0 Zenodo record's CC-BY-4.0 metadata differs from the repository's MIT software licence; this refactor does not alter existing rights or that record. The v1.0.0 record contains only a code ZIP, not the 1.45 GB numerical input asset. The separate Dataset DOI is reserved but unpublished; availability and checksum verification of a Zenodo copy are not yet claimed. See [archive status](docs/RELEASE.md).
