"""Regenerate paper panels without compiling a manuscript or modifying frozen evidence."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys

R = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--concept', action='store_true', help='Also rebuild the concept assembly (requires pdflatex)')
args = parser.parse_args()

def run(cmd, cwd=R):
    subprocess.run([str(v) for v in cmd], cwd=cwd, check=True)

run([sys.executable, R / 'scripts/reproduce_tables.py'])
run([sys.executable, R / 'scripts/prepare_auxiliary.py'])
out = R / 'build/figures'
out.mkdir(parents=True, exist_ok=True)
jobs = [
    ('render.jl', R / 'build/evidence', 'panels', [R / 'data/snapshots']),
    ('render_components.jl', R / 'data/evidence', 'component_time_20261208', ['--policies']),
    ('render_time_summary.jl', R / 'data/evidence', 'appendix_time_summary_20261208', []),
    ('render_lstm.jl', R / 'data/lstm_example', 'lstm_random_20261208', []),
    ('render_auxiliary.jl', R / 'build/auxiliary', 'auxiliary_20261209', []),
]
for script, source, folder, extra in jobs:
    run(['julia', f'--project={R}', '--startup-file=no', R / 'figures' / script, source, out / folder, *extra])
# The concept has no numerical inputs. Keep the archived assembly unless explicitly requested.
concept = R / 'build/concept_render'
shutil.copytree(R / 'figures', concept / 'figures', dirs_exist_ok=True)
run(['julia', f'--project={R}', '--startup-file=no', concept / 'figures/concept/draw.jl'], concept)
if args.concept:
    run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'figures/concept.tex'], concept)
    shutil.copy2(concept / 'concept.pdf', out / 'concept.pdf')
else:
    shutil.copy2(R / 'paper/figures/concept.pdf', out / 'concept.pdf')
expected = {str(p.relative_to(R / 'paper/figures')) for p in (R / 'paper/figures').rglob('*.pdf')}
actual = {str(p.relative_to(out)) for p in out.rglob('*.pdf')}
extras = actual - expected
for name in extras:
    target = R / 'build/extra_figures' / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out / name), target)
actual -= extras
assert expected == actual, ('Unexpected panel set', expected - actual, actual - expected)
assert len(expected) == 175
receipt = {
    'data_panels_regenerated': 174,
    'concept_components_regenerated': True,
    'concept_assembly': 'regenerated' if args.concept else 'archived',
    'manuscript_compiled': False,
    'additional_renderer_panels': sorted(extras),
    'pdf_sha256': {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in sorted(actual)},
}
(out / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
print('Regenerated 174 data panels and concept components;', receipt['concept_assembly'], 'concept assembly; no manuscript build')
