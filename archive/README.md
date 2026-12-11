# Historical tools

These files are retained for traceability and are not supported execution entry points.

- `research/scheme_bo_core.jl`: earlier BO prototype; no active include or call was found in the audited baseline.
- `manuscript/build.py` and `manuscript/assemble_tables.py`: original manuscript build/assembly tools, preserved byte-for-byte. Their original paths describe the historical layout and they are not run by the supported commands.

The manuscript and its 175 graphics remain in `paper/`. The `make paper` target was removed at the repository owner's request. Figure regeneration uses `scripts/render_figures.py` and does not compile the manuscript. Original tags and archives remain unchanged.
