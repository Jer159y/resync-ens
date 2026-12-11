"""Runner-only, file-only transfer to existing Zenodo Dataset draft 25080013."""
from pathlib import Path
import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

R = Path(__file__).resolve().parents[2]
REPOSITORY = 'Jer159y/resync-ens'
DRAFT_ID = 25080013
DATASET_DOI = '10.5281/zenodo.25080013'
DRAFT_URL = f'https://zenodo.org/api/deposit/depositions/{DRAFT_ID}'
BLOCK = 8 * 1024 * 1024
USER_AGENT = 'resync-ens-input-archival/1.0 (+https://github.com/Jer159y/resync-ens)'


class TransferError(RuntimeError):
    """Only controlled, non-secret messages reach the runner log."""


def require(condition, message):
    if not condition:
        raise TransferError(message)


def digest_stream(stream):
    sha256, md5, size = hashlib.sha256(), hashlib.md5(), 0
    for block in iter(lambda: stream.read(BLOCK), b''):
        sha256.update(block)
        md5.update(block)
        size += len(block)
    return {'bytes': size, 'sha256': sha256.hexdigest(), 'md5': md5.hexdigest()}


def digest_file(path):
    with path.open('rb') as stream:
        return digest_stream(stream)


def validate_draft(draft):
    require(str(draft.get('id')) == str(DRAFT_ID), 'Unexpected deposition ID; no upload allowed')
    require(draft.get('submitted') is False, 'Dataset is submitted/published; no upload allowed')
    require(draft.get('state') in ('unsubmitted', 'inprogress'), 'Dataset is not an editable draft')
    metadata = draft.get('metadata', {})
    require(metadata.get('upload_type') == 'dataset', 'Target is not a Dataset draft')
    require(metadata.get('prereserve_doi', {}).get('doi') == DATASET_DOI, 'Reserved DOI differs; no upload allowed')
    return draft


def checked_bucket(url):
    parts = urllib.parse.urlsplit(url)
    require(parts.scheme == 'https' and parts.netloc == 'zenodo.org'
            and not parts.query and not parts.fragment
            and re.fullmatch(r'/api/files/[0-9a-fA-F-]{36}', parts.path),
            'Unexpected Zenodo bucket URL; no credentials sent')
    return url.rstrip('/')


class ZenodoClient:
    def __init__(self, token):
        require(bool(token) and token == token.strip() and '\n' not in token and '\r' not in token,
                'ZENODO_TOKEN is missing or malformed')
        self._token = token
        self._bucket = None

    def _open(self, method, url, path=None):
        # No POST, DELETE, publication, metadata update, or arbitrary authenticated URL.
        require(method in ('GET', 'PUT'), 'Unsupported API method')
        is_draft_get = method == 'GET' and url == DRAFT_URL
        is_object = self._bucket is not None and url.startswith(self._bucket + '/')
        if is_object:
            suffix = url[len(self._bucket) + 1:]
            require(bool(re.fullmatch(r'[A-Za-z0-9_.-]+', suffix)), 'Unexpected object name')
        require(is_draft_get or is_object, 'API endpoint outside the existing draft/bucket')
        parts = urllib.parse.urlsplit(url)
        connection = http.client.HTTPSConnection('zenodo.org', timeout=1800, blocksize=BLOCK)
        headers = {'Authorization': 'Bearer ' + self._token, 'User-Agent': USER_AGENT}
        try:
            if path is None:
                require(method == 'GET', 'Upload requires a source file')
                connection.request(method, parts.path, headers=headers)
            else:
                headers.update({'Content-Length': str(path.stat().st_size), 'Content-Type': 'application/octet-stream',
                                'If-None-Match': '*'})
                with path.open('rb') as body:
                    connection.request(method, parts.path, body=body, headers=headers)
            response = connection.getresponse()
            # Never follow authenticated redirects or log response bodies/headers.
            if response.status not in (200, 201):
                status = response.status
                connection.close()
                raise TransferError(f'Zenodo returned HTTP {status}; check draft access and deposit:write permission')
            return connection, response
        except BaseException:
            connection.close()
            raise

    def draft(self):
        connection, response = self._open('GET', DRAFT_URL)
        try:
            draft = validate_draft(json.loads(response.read()))
            bucket = checked_bucket(draft.get('links', {}).get('bucket', ''))
            require(self._bucket in (None, bucket), 'Draft bucket changed during transfer')
            self._bucket = bucket
            return draft
        finally:
            connection.close()

    def upload(self, name, path):
        self.draft()  # Refuse publication or target changes immediately before each PUT.
        connection, response = self._open('PUT', self._bucket + '/' + name, path)
        try:
            return json.loads(response.read())
        finally:
            connection.close()

    def readback(self, name):
        connection, response = self._open('GET', self._bucket + '/' + name)
        try:
            return digest_stream(response)
        finally:
            connection.close()


def expected_assets(root):
    spec_path = root / 'provenance/artifact.json'
    manifest_path = root / 'provenance/inputs_manifest.json'
    spec = json.loads(spec_path.read_text())
    require(spec['repository'] == REPOSITORY and spec['release_tag'] == 'reproduction-inputs-v2'
            and spec['name'] == 'physicad-inputs-v2.tar.gz', 'Unexpected source release')
    require(len(json.loads(manifest_path.read_text())) == spec['n_files'], 'Input manifest count differs')
    base = f"https://github.com/{REPOSITORY}/releases/download/reproduction-inputs-v2"
    assets = []
    for name, expected in [
        (spec['name'], {'bytes': spec['bytes'], 'sha256': spec['sha256']}),
        ('artifact.json', digest_file(spec_path)),
        ('inputs_manifest.json', digest_file(manifest_path)),
    ]:
        assets.append({'name': name, 'url': base + '/' + name, 'expected': expected})
    return assets


def download_asset(asset, directory):
    path = directory / asset['name']
    request = urllib.request.Request(asset['url'], headers={'User-Agent': USER_AGENT})
    # Public GitHub downloads never receive the Zenodo token.
    with urllib.request.urlopen(request, timeout=180) as response, path.open('wb') as target:
        for block in iter(lambda: response.read(BLOCK), b''):
            target.write(block)
    actual = digest_file(path)
    require(all(actual[key] == asset['expected'][key] for key in ('bytes', 'sha256')),
            'GitHub asset failed frozen size/SHA-256 check: ' + asset['name'])
    return path, actual


def remote_files(draft):
    files = {}
    for item in draft.get('files', []):
        name = item.get('filename', item.get('name', item.get('key')))
        require(isinstance(name, str) and name not in files, 'Unexpected or duplicate remote filename')
        files[name] = item
    return files


def check_remote_metadata(item, actual, name):
    size = item.get('filesize', item.get('size'))
    checksum = item.get('checksum', '')
    require(str(size) == str(actual['bytes']) and isinstance(checksum, str)
            and checksum.removeprefix('md5:').lower() == actual['md5'],
            'Remote file differs or is incomplete; no overwrite/delete performed: ' + name)


def transfer(client, root, directory, downloader=download_asset):
    before = client.draft()  # Fail before downloading the large archive if the target is wrong.
    directory.mkdir(parents=True, exist_ok=True)
    local = []
    for asset in expected_assets(root):
        path, actual = downloader(asset, directory)
        local.append((asset['name'], path, actual))
        print('Source SHA-256 verified:', asset['name'], flush=True)
    existing = remote_files(client.draft())
    # Check every existing collision before uploading anything; never replace user files.
    for name, path, actual in local:
        if name in existing:
            check_remote_metadata(existing[name], actual, name)
    checks = []
    for name, path, actual in local:
        action = 'existing'
        if name not in existing:
            current = remote_files(client.draft())
            require(name not in current, 'A concurrent upload created the file; rerun after review')
            uploaded = client.upload(name, path)
            check_remote_metadata(uploaded, actual, name)
            action = 'uploaded'
        require(client.readback(name) == actual, 'Remote read-back SHA-256 differs: ' + name)
        checks.append({'name': name, **actual, 'action': action, 'remote_md5_verified': True,
                       'remote_readback_sha256_verified': True})
        print('Remote size, MD5 and read-back SHA-256 verified:', name, flush=True)
    after = client.draft()
    require(after['metadata'] == before['metadata'] and after.get('conceptrecid') == before.get('conceptrecid'),
            'Draft metadata changed during transfer; review before publication')
    final_files = remote_files(after)
    for name, path, actual in local:
        require(name in final_files, 'Uploaded file missing from final draft: ' + name)
        check_remote_metadata(final_files[name], actual, name)
    return {'checked_utc': datetime.now(timezone.utc).isoformat(), 'status': 'verified_unpublished',
            'draft_id': DRAFT_ID, 'reserved_doi': DATASET_DOI, 'published': False,
            'metadata_unchanged': True, 'source_release': 'https://github.com/' + REPOSITORY + '/releases/tag/reproduction-inputs-v2',
            'files': checks}


def require_hosted_manual_runner(env):
    require(env.get('GITHUB_ACTIONS') == 'true' and env.get('RUNNER_ENVIRONMENT') == 'github-hosted'
            and env.get('GITHUB_EVENT_NAME') == 'workflow_dispatch'
            and env.get('GITHUB_REPOSITORY') == REPOSITORY and env.get('GITHUB_REF') == 'refs/heads/main',
            'Run only through workflow_dispatch on this repository main using a GitHub-hosted runner')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        require_hosted_manual_runner(os.environ)
        client = ZenodoClient(os.environ.get('ZENODO_TOKEN', ''))
        report = transfer(client, R, args.work_dir)
        (args.work_dir / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
        summary = os.environ.get('GITHUB_STEP_SUMMARY')
        if summary:
            with Path(summary).open('a') as out:
                out.write('## Existing Dataset draft upload verified\n\n')
                out.write(f'Draft **{DRAFT_ID}**, reserved DOI **{DATASET_DOI}**. Still unpublished.\n\n')
                out.write('| File | Bytes | SHA-256 | Result |\n|---|---:|---|---|\n')
                for item in report['files']:
                    out.write(f"| {item['name']} | {item['bytes']} | `{item['sha256']}` | {item['action']}; read-back verified |\n")
        print('Verified all three original files. Existing draft and reserved DOI preserved; not published.')
        return 0
    except TransferError as error:
        print('ERROR:', error, file=sys.stderr)
        return 1
    except Exception as error:
        # Do not print exception text, raw HTTP objects, headers, URLs or API payloads.
        print('ERROR: transfer stopped (' + type(error).__name__ + '); no response/credential details logged. Review the draft and rerun.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
