"""Verify the published Dataset from a GitHub-hosted runner, without a Zenodo token."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

R = Path(__file__).resolve().parents[2]
SOFTWARE_DOI = '10.5281/zenodo.25079771'
CONCEPT_DOI = '10.5281/zenodo.25078410'
DATASET_DOI = '10.5281/zenodo.25080013'
USER_AGENT = 'resync-ens-public-archive-verification/1.0'


def get(url):
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def validate_records(software, dataset):
    assert software['doi'] == SOFTWARE_DOI and software['conceptdoi'] == CONCEPT_DOI
    assert dataset['doi'] == DATASET_DOI
    assert software['metadata']['version'].lstrip('v') == '1.0.1'
    assert dataset['metadata']['version'].lstrip('v') == '2.0'
    assert any(r['identifier'] == DATASET_DOI for r in software['metadata'].get('related_identifiers', []))
    assert any(r['identifier'] == SOFTWARE_DOI for r in dataset['metadata'].get('related_identifiers', []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True)
    args = parser.parse_args()
    assert (os.environ.get('GITHUB_ACTIONS') == 'true'
            and os.environ.get('RUNNER_ENVIRONMENT') == 'github-hosted'
            and os.environ.get('GITHUB_EVENT_NAME') == 'workflow_dispatch'
            and os.environ.get('GITHUB_REPOSITORY') == 'Jer159y/resync-ens'), 'Use the manual GitHub-hosted public verification job'
    assert not args.work_dir.exists(), 'Use a fresh runner output directory'
    args.work_dir.mkdir(parents=True)
    software = json.loads(get('https://zenodo.org/api/records/25079771'))
    dataset = json.loads(get('https://zenodo.org/api/records/25080013'))
    validate_records(software, dataset)
    files = {item['key']: item for item in dataset['files']}
    spec = json.loads((R / 'provenance/artifact.json').read_text())
    assert files[spec['name']]['size'] == spec['bytes']
    checked = []
    for name in ['artifact.json', 'inputs_manifest.json']:
        data = get(files[name]['links']['self'])
        assert data == (R / 'provenance' / name).read_bytes(), name
        checked.append({'name': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    # This performs a real public archive download, frozen archive SHA-256 check,
    # safe extraction and every one of the 2,307 original per-file checks.
    subprocess.run([sys.executable, str(R / 'scripts/fetch_artifacts.py'), '--source', 'zenodo',
                    '--output', str(args.work_dir / 'installed')], check=True)
    count = sum(p.is_file() for p in (args.work_dir / 'installed/inputs').rglob('*'))
    assert count == spec['n_files'] == 2307
    report = {
        'checked_utc': datetime.now(timezone.utc).isoformat(), 'status': 'passed',
        'software_version_doi': SOFTWARE_DOI, 'software_concept_doi': CONCEPT_DOI,
        'dataset_version_doi': DATASET_DOI, 'dataset_concept_doi': dataset['conceptdoi'],
        'mutual_doi_links_verified': True, 'public_archive_download_verified': True,
        'archive_bytes': spec['bytes'], 'archive_sha256': spec['sha256'],
        'input_files_verified': count, 'checksum_files_verified': checked,
        'workflow_commit': os.environ.get('GITHUB_SHA'),
        'workflow_run_id': os.environ.get('GITHUB_RUN_ID'), 'zenodo_token_used': False,
        'dataset_metadata': {k: dataset['metadata'].get(k) for k in ['title', 'version', 'creators', 'publication_date']},
    }
    (args.work_dir / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(os.environ['GITHUB_STEP_SUMMARY']).open('a') as out:
            out.write('## Published Zenodo archive verified\n\n')
            out.write(f'Software: {SOFTWARE_DOI}\n\nDataset: {DATASET_DOI}\n\n')
            out.write(f'Archive SHA-256: `{spec["sha256"]}`\n\nAll **{count} input files** verified. Mutual DOI links verified. No Zenodo token used.\n')
    print('PUBLIC_ZENODO_VERIFIED: original archive SHA-256, 2307 files and mutual DOI links')


if __name__ == '__main__':
    main()
