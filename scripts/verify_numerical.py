"""Check archived refinement inputs and reversible portability edits, without Julia."""
from pathlib import Path
import hashlib, json, tomllib, subprocess, sys
from verify_refactor import baseline_source
R=Path(__file__).resolve().parents[1];D=R/'data/numerical_verification'
sources=json.loads((D/'source_manifest.json').read_text())
for name,record in sources.items():
    source=baseline_source(name)
    assert hashlib.sha256(source.encode()).hexdigest()==record['portable_sha256'],name
    for old,new in reversed(record['edits']):
        assert source.count(new)==1,(name,new)
        source=source.replace(new,old)
    assert hashlib.sha256(source.encode()).hexdigest()==record['original_sha256'],name
inputs=json.loads((R/'provenance/inputs_manifest.json').read_text())
for case in ['duffing','cdv','ks200','rp20','thomas16']:
    m=tomllib.loads((D/'raw'/case/'complete.toml').read_text())
    assert m['status']=='complete' and m['base_intervals']==200 and not m['new_training']
    assert m['physical_file_sha256']==inputs[f'physical/{case}/test_physical.jld2']['sha256']
    assert m['source_sha256']==sources['experiments/numerical_verification/generate.jl']['original_sha256']
assert tomllib.loads((D/'raw/full_period_analysis.toml').read_text())['status']=='complete'
subprocess.run([sys.executable,str(R/'scripts/reproduce_numerical.py'),'--tables-only'],check=True)
print('VERIFIED: five physical generators; archived input hashes; reversible path-only edits; derived numerical tables')
