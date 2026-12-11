"""Execute all five original 20-base prefix checks in a fresh results directory."""
from pathlib import Path
import argparse
import csv
from datetime import datetime, timezone
import json
import hashlib
import os
import subprocess
import tomllib

R = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--inputs', type=Path, default=Path(os.environ.get('RESYNC_ENS_INPUTS', R / 'artifacts/inputs')))
parser.add_argument('--results', type=Path, default=R / 'results' / ('prefix-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
parser.add_argument('--threads', type=int, default=6)
args = parser.parse_args()
assert args.inputs.is_dir(), 'Install the checksummed inputs: make inputs'
assert not args.results.exists(), 'Use a fresh results directory; existing receipts are immutable'
args.results.mkdir(parents=True)
env = os.environ.copy()
env['RESYNC_ENS_INPUTS'] = str(args.inputs.resolve())
env['PHYSICAD_RESULTS'] = str(args.results.resolve())
env['RESYNC_ENS_RUNS'] = str(args.results.resolve() / 'runs')
checks = []
receipt = {'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running', 'checks': checks,
           'manifest_sha256': hashlib.sha256((R / 'Manifest.toml').read_bytes()).hexdigest(),
           'source_manifest_sha256': hashlib.sha256((R / 'configs/source_hashes.json').read_bytes()).hexdigest(),
           'input_manifest_sha256': hashlib.sha256((R / 'provenance/inputs_manifest.json').read_bytes()).hexdigest()}
path = args.results / 'validation.json'
try:
    for case in ['duffing', 'cdv', 'ks200', 'rp20', 'thomas16']:
        command = ['julia', f'--project={R}', '--startup-file=no', '-t', str(args.threads), str(R / 'experiments/reproduce.jl'), case, 'prefix']
        with (args.results / (case + '.log')).open('w') as log:
            subprocess.run(command, cwd=R, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        for marker in sorted((args.results / 'cases' / case / 'prefix20').glob('*/*/reproduction_check.toml')):
            check = tomllib.loads(marker.read_text())
            assert check['status'] == 'passed' and check['first_own_hash_exact'] and check['base_intervals'] == 20
            policy, seed = marker.parent.parent.name, marker.parent.name
            original = R / 'data/evidence/evidence/cases' / case / 'test' / policy / seed
            differences = {}
            for scope in ['own', 'effective']:
                for suffix, keys in [('base_windows', ['spread', 'spread_loss', 'crps']), ('distribution_windows', ['w1'])]:
                    name = scope + '_' + suffix + '.csv'
                    with (original / name).open() as f: expected = list(csv.DictReader(f))
                    with (marker.parent / name).open() as f: actual = list(csv.DictReader(f))
                    assert len(actual) == (20 if suffix == 'base_windows' else 2)
                    for key in keys:
                        differences[scope + '_' + key] = max(abs(float(a[key]) - float(b[key])) for a, b in zip(actual, expected))
            checks.append({'case': case, 'policy': policy, 'seed': seed, 'path': str(marker.relative_to(args.results)),
                           'maximum_scalar_difference': max(differences.values()), 'scalar_differences': differences, **check})
        assert sum(c['case'] == case for c in checks) == 2
        print('PREFIX OK:', case, flush=True)
    assert len(checks) == 10
    receipt['status'] = 'passed'
except BaseException as error:
    receipt['status'] = 'failed'
    receipt['error'] = str(error)
    raise
finally:
    receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(receipt, indent=2) + '\n')
