# Physical-generator numerical verification

Appendix A links to this completed sensitivity study. The full report is
[analysis.pdf](analysis.pdf); its source and four plot PDFs are in this folder.
Compact observations and summaries are in `data/numerical_verification`.

The study uses one stored physical start per system, three short checkpoints
from that trajectory, steps h, h/2 and h/4, and 200 base intervals with unchanged
save spacing. KS also uses 128/256 spatial points and a 3/2-padded product at 64
points. All comparisons use the same observed coordinates and frozen scales.
Training, BO, correction parameters and primary prediction scores are unchanged.

Short-time consistency is supported at the tested states. Long-time statistical
convergence is not established. Half-period contrasts are not error floors or
equivalence thresholds. The retained KS implementation leaves an initial Nyquist
component undamped; the report quantifies this convention and the refined-grid
contrasts. The finest trajectory is not exact truth.

## Check the retained evidence and reproduce the report

```sh
python3 scripts/verify_numerical.py
python3 scripts/reproduce_numerical.py --redraw
```

This reaggregates the retained CSV observations, compares all derived values,
redraws the four graphics and builds `build/numerical_verification/report/analysis.pdf`.
It performs no integration or training. Omit `--redraw` to use the retained graphics.

## Regenerate the physical continuations

After installing the locked Julia environment and fetching the existing v2 input
archive as described in the repository README:

```sh
python3 scripts/run_generator_refinement.py --case all
```

This runs generation and postprocessing sequentially and retains physical arrays
locally under `results/numerical_verification`. Use `--case duffing` (or cdv,
ks200, rp20, thomas16) for a single case. No model training is performed. The
published compact observations retain their original run receipts. Portability
edits affect only include paths and input/output locations; verification reverses
these edits and checks the original numerical source hash. Chaotic long-time
trajectories may diverge across numerical environments; the frozen observations
provide an exact aggregation/figure check, separately from a fresh physical rerun.

The published `v0.2.0` tag and `reproduction-inputs-v2` archive remain unchanged.
Unfinished starting-state controls are not included in this numerical study.
