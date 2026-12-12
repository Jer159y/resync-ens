"""Fetch immutable v2 inputs from GitHub, Zenodo, or a checked local archive."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request

R = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def download_url(spec, source):
    if source == 'github':
        return f"https://github.com/{spec['repository']}/releases/download/{spec['release_tag']}/{spec['name']}"
    locations = json.loads((R / 'provenance/archive_locations.json').read_text())
    dataset = locations['numerical_inputs']
    request = urllib.request.Request(
        f"https://zenodo.org/api/records/{dataset['record_id']}",
        headers={'User-Agent': 'resync-ens-reproduction'},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            record = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise RuntimeError(
                f"Zenodo Dataset {dataset['version_doi']} is not publicly available. "
                "Its DOI may still be reserved for an unpublished draft. "
                "Use --source github until the owner publishes the Dataset."
            ) from error
        raise
    if record.get('doi') != dataset['version_doi']:
        raise ValueError('Zenodo returned a different Dataset DOI')
    matches = [f for f in record.get('files', []) if f['key'] == spec['name']]
    if len(matches) != 1 or matches[0]['size'] != spec['bytes']:
        raise ValueError('Zenodo does not contain the expected immutable input archive name and size')
    # Remote metadata identifies the file; the frozen local SHA-256 decides acceptance.
    return matches[0]['links']['self']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--archive', type=Path, help='Install a manually downloaded archive')
    source.add_argument('--source', choices=['github', 'zenodo'], default='github', help='Public download source (default: github)')
    parser.add_argument('--output', type=Path, default=R / 'artifacts')
    args = parser.parse_args(argv)
    spec = json.loads((R / 'provenance/artifact.json').read_text())
    dest = args.output.resolve()
    assert not (dest / 'inputs').exists(), 'Use a fresh output directory; existing inputs are immutable'
    with tempfile.TemporaryDirectory(prefix='resync-v2-inputs-') as temp:
        temp = Path(temp)
        if args.archive:
            archive = args.archive.resolve()
        else:
            url = download_url(spec, args.source)
            request = urllib.request.Request(url, headers={'User-Agent': 'resync-ens-reproduction'})
            archive = temp / spec['name']
            with urllib.request.urlopen(request, timeout=60) as response, archive.open('wb') as target:
                shutil.copyfileobj(response, target, length=8 * 1024 * 1024)
        assert archive.stat().st_size == spec['bytes'] and sha(archive) == spec['sha256'], 'Archive mismatch; nothing installed'
        unpack = temp / 'unpacked'
        unpack.mkdir()
        with tarfile.open(archive, 'r:gz') as tar:
            for member in tar.getmembers():
                name = PurePosixPath(member.name)
                assert (not name.is_absolute() and '..' not in name.parts and name.parts
                        and name.parts[0] == 'inputs' and (member.isfile() or member.isdir())), 'Unsafe archive entry'
            tar.extractall(unpack, filter='data')
        manifest = json.loads((R / 'provenance/inputs_manifest.json').read_text())
        assert len(manifest) == spec['n_files'], 'Input manifest count mismatch'
        for name, record in manifest.items():
            path = unpack / 'inputs' / name
            assert path.is_file() and path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.move(str(unpack / 'inputs'), str(dest / 'inputs'))
    print('Installed', len(manifest), 'verified files in', dest / 'inputs')


if __name__ == '__main__':
    main()
