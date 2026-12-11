"""Verify reversible path edits and preservation of the pre-refactor scientific record."""
from pathlib import Path
import csv
import hashlib
import json

R = Path(__file__).resolve().parents[1]
MIGRATION = json.loads((R / 'provenance/refactor_v1.1.0/migration.json').read_text())


def baseline_source(old_path):
    record = MIGRATION['files'].get(old_path)
    if record is None:
        return (R / old_path).read_text()
    source = (R / record['path']).read_text()
    for old, new in reversed(record['edits']):
        assert new in source, (old_path, new)
        source = source.replace(new, old)
    assert hashlib.sha256(source.encode()).hexdigest() == record['baseline_sha256'], old_path
    return source


def verify():
    inventory = list(csv.DictReader((R / 'provenance/refactor_v1.1.0/inventory.csv').open()))
    assert len(inventory) == 2896
    protected = 0
    for row in inventory:
        old, new = row['old_path'], row['new_path']
        assert (R / new).is_file(), new
        if old.endswith('.jl') or new.startswith('scripts/analysis/'):
            source = baseline_source(old)
            assert hashlib.sha256(source.encode()).hexdigest() == row['baseline_sha256'], old
        if old.startswith(('data/', 'paper/', 'vendor/')) or new.startswith('archive/') or (
            old.startswith('configs/') and old != 'configs/source_hashes.json'
        ) or old in (
            'Project.toml', 'Manifest.toml', 'LICENSE', 'NOTICE'
        ) or old.startswith('provenance/validation/'):
            assert hashlib.sha256((R / new).read_bytes()).hexdigest() == row['baseline_sha256'], old
            protected += 1
    print('VERIFIED: reversible Julia path edits;', protected, 'frozen files unchanged')


if __name__ == '__main__':
    verify()
