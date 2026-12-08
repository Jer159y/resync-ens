# Validation completed: 8 December 2026

The current reproduction implementation was executed in an isolated mac-studio checkout using Julia1.12.5 and Python3.13. The numerical paths use only this checkout and its fetched artifact, not the original EESN source tree. Numerical inputs were installed through the public downloader's local-archive path and every2307 file was checked.

| Check | Actual outcome |
|---|---|
| Core metrics and protected selection | 33/33 passed |
| Fixed-window streaming scores | 12/12 passed |
| Calibration / exact pooled references | 9/9 passed |
| BO failures / reproducibility | 10/10 passed |
| Random donor / recipient / training-window contracts | 13/13 passed |
| Actual primary continuations | Five cases × two policies ×20 base intervals, all300 members |
| First own-output SHA256 | Exact original match in all10 continuations |
| Maximum scalar-prefix difference | **0.0** for spread, spread loss, CRPS and W1, both own/returned |
| Matched calibration-CDF CRPS | All five cases reproduced, tolerance1e-12 |
| Joint/lag calibration references | All32 draws in all five cases; output CSVs byte-identical to the original records |
| QG/Thomas auxiliary dimension references | All512 draws per case, CSVs byte-identical |
| Graphics | All99 active data panels and the concept schematic regenerated |
| Manuscript | Standalone 22-page build in the isolated checkout |
| Offline evidence reconstruction | All15 stored numerical evidence tables independently reaggregated and checked |

Compact completion records are in `provenance/validation/`. The build requires Julia and TeX binaries on PATH; the noninteractive SSH validation environment was configured accordingly. Tests do not require credentials, original-machine paths, SSH or messaging services.

These are extraction/installation checks, not additional independent experiments. The release does **not** claim that every200-base primary run, all125 history settings, the1000-base continuation, all BO evaluations or newly trained crossed pools were rerun while packaging. Executable stages preserve those original horizons/counts for an opt-in full reproduction. Full production evidence is included and checked separately. The source's unused optional `ABM54` import may emit a warning in this Julia environment; it is not used by the published stages tested here.
