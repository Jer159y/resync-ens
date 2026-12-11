"""Recheck every installed input without modifying or reinstalling the archive."""
from pathlib import Path
import argparse
import hashlib
import json
import os

R = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--inputs', type=Path, default=Path(os.environ.get('RESYNC_ENS_INPUTS', R / 'artifacts/inputs')))
args = parser.parse_args()
manifest = json.loads((R / 'provenance/inputs_manifest.json').read_text())
assert len(manifest) == 2307
for name, record in manifest.items():
    path = args.inputs / name
    assert path.is_file() and path.stat().st_size == record['bytes'], name
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    assert h.hexdigest() == record['sha256'], name
print('VERIFIED:', len(manifest), 'original input files; no weights or trajectories modified')
