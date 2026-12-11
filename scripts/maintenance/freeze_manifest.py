"""Bind reviewed index paths; never collect ignored or untracked runtime inputs."""
from pathlib import Path
import hashlib
import json
import subprocess

R = Path(__file__).resolve().parents[2]
paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=R).decode().split('\0')[:-1]
assert paths, 'Stage the reviewed source and documentation first'
for name in paths:
    assert not name.startswith(('artifacts/', 'results/', 'runs/', 'build/', 'outputs/', 'data/generated/')), name
    assert (R / name).is_file(), ('Index contains a missing file', name)
    assert (R / name).stat().st_size <= 5 * 1024 * 1024, ('Review large file separately', name)

def sha(name):
    return hashlib.sha256((R / name).read_bytes()).hexdigest()

source = {name: sha(name) for name in sorted(paths)
          if name.endswith('.jl') and name.startswith(('experiments/', 'src/'))}
(R / 'configs/source_hashes.json').write_text(json.dumps(source, indent=2) + '\n')
files = {name: sha(name) for name in sorted(paths) if name != 'provenance/files.json'}
(R / 'provenance/files.json').write_text(json.dumps(files, indent=2) + '\n')
print('Frozen', len(files), 'reviewed files; frozen numerical evidence was not regenerated')
