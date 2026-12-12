"""Offline fixtures only: no real dataset, token, archive download or upload."""
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import importlib.util
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

MODULE = importlib.util.spec_from_file_location('uploader', Path(__file__).resolve().parents[1] / 'scripts/maintenance/upload_zenodo_inputs.py')
uploader = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(uploader)
BUCKET = 'https://zenodo.org/api/files/11111111-1111-1111-1111-111111111111'


def draft(files=()):
    return {'id': uploader.DRAFT_ID, 'submitted': False, 'state': 'unsubmitted', 'conceptrecid': '25080012',
            'metadata': {'upload_type': 'dataset', 'prereserve_doi': {'doi': uploader.DATASET_DOI},
                         'title': 'Unit test draft', 'version': '2.0'},
            'links': {'bucket': BUCKET, 'publish': 'must-never-be-followed'}, 'files': list(files)}


class FakeClient:
    def __init__(self):
        self.contents = {}
        self.uploads = []
        self.reads = []
        self.bad_metadata = False
        self.bad_readback = False
        self.changed_metadata = False
        self.initial = draft()

    def draft(self):
        result = deepcopy(self.initial)
        result['files'] = [self.item(name, content) for name, content in self.contents.items()]
        if self.changed_metadata and len(self.reads) == 3:
            result['metadata']['title'] = 'concurrent change'
        return uploader.validate_draft(result)

    def item(self, name, content):
        hashes = uploader.digest_stream(io.BytesIO(content))
        return {'filename': name, 'filesize': hashes['bytes'], 'checksum': 'md5:' + hashes['md5']}

    def upload(self, name, path):
        self.uploads.append(name)
        self.contents[name] = path.read_bytes()
        result = self.item(name, self.contents[name])
        if self.bad_metadata:
            result['checksum'] = 'md5:' + '0' * 32
        return result

    def readback(self, name):
        self.reads.append(name)
        return uploader.digest_stream(io.BytesIO(b'tampered' if self.bad_readback else self.contents[name]))


class ZenodoDraftUploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'provenance').mkdir()
        archive = b'tiny archive fixture, never real numerical input'
        hashes = uploader.digest_stream(io.BytesIO(archive))
        spec = {'name': 'physicad-inputs-v2.tar.gz', 'repository': uploader.REPOSITORY,
                'release_tag': 'reproduction-inputs-v2', 'bytes': hashes['bytes'],
                'sha256': hashes['sha256'], 'n_files': 1}
        (self.root / 'provenance/artifact.json').write_text(json.dumps(spec))
        (self.root / 'provenance/inputs_manifest.json').write_text(json.dumps({'fixture': {'sha256': 'unused'}}))
        self.payloads = {spec['name']: archive,
                         'artifact.json': (self.root / 'provenance/artifact.json').read_bytes(),
                         'inputs_manifest.json': (self.root / 'provenance/inputs_manifest.json').read_bytes()}
        self.client = FakeClient()

    def downloader(self, asset, directory):
        def response(request, **kwargs):
            self.assertNotIn('Authorization', request.headers)
            self.assertTrue(request.full_url.startswith('https://github.com/Jer159y/resync-ens/releases/download/reproduction-inputs-v2/'))
            return io.BytesIO(self.payloads[asset['name']])
        with patch.object(uploader.urllib.request, 'urlopen', side_effect=response):
            return uploader.download_asset(asset, directory)

    def transfer(self):
        with redirect_stdout(io.StringIO()):
            return uploader.transfer(self.client, self.root, self.root / 'work', self.downloader)

    def test_only_three_original_files_uploaded_and_read_back(self):
        report = self.transfer()
        self.assertEqual(set(self.client.uploads), set(self.payloads))
        self.assertEqual(set(self.client.reads), set(self.payloads))
        self.assertEqual(report['status'], 'verified_unpublished')
        self.assertFalse(report['published'])
        self.assertTrue(report['metadata_unchanged'])
        self.assertTrue(all(f['remote_readback_sha256_verified'] for f in report['files']))

    def test_identical_existing_files_are_verified_without_upload(self):
        self.client.contents.update(self.payloads)
        report = self.transfer()
        self.assertEqual(self.client.uploads, [])
        self.assertEqual(len(self.client.reads), 3)
        self.assertTrue(all(f['action'] == 'existing' for f in report['files']))

    def test_mismatching_existing_file_stops_before_any_upload(self):
        self.client.contents['inputs_manifest.json'] = b'different existing file'
        with self.assertRaisesRegex(uploader.TransferError, 'no overwrite/delete'):
            self.transfer()
        self.assertEqual(self.client.uploads, [])
        self.assertEqual(self.client.contents['inputs_manifest.json'], b'different existing file')

    def test_unrelated_existing_file_is_preserved(self):
        self.client.contents['owner-notes.txt'] = b'preserve'
        self.transfer()
        self.assertEqual(self.client.contents['owner-notes.txt'], b'preserve')
        self.assertNotIn('owner-notes.txt', self.client.uploads)

    def test_wrong_draft_or_publication_stops_before_download(self):
        for field, value in [('id', 25079771), ('submitted', True), ('submitted', None), ('state', 'done')]:
            with self.subTest(field=field, value=value):
                self.client.initial = draft()
                self.client.initial[field] = value
                with self.assertRaises(uploader.TransferError):
                    self.transfer()
                self.assertFalse((self.root / 'work').exists())
                self.assertEqual(self.client.uploads, [])

    def test_wrong_reserved_doi_or_resource_type_rejected(self):
        for key, value in [('prereserve_doi', {'doi': '10.5281/zenodo.25079771'}), ('upload_type', 'software')]:
            with self.subTest(key=key):
                candidate = draft()
                candidate['metadata'][key] = value
                with self.assertRaises(uploader.TransferError):
                    uploader.validate_draft(candidate)

    def test_bucket_host_path_and_query_are_restricted(self):
        for value in ['http://zenodo.org/api/files/' + '1' * 36,
                      'https://example.org/api/files/' + '1' * 36,
                      'https://zenodo.org/api/deposit/depositions/25079771',
                      BUCKET + '?access_token=never-forward-this', BUCKET + '#fragment']:
            with self.subTest(value=value):
                with self.assertRaises(uploader.TransferError):
                    uploader.checked_bucket(value)
        self.assertEqual(uploader.checked_bucket(BUCKET), BUCKET)

    def test_transport_cannot_create_publish_delete_or_update_metadata(self):
        client = uploader.ZenodoClient('dummy-unit-test-token')
        client._bucket = BUCKET
        with patch.object(uploader.http.client, 'HTTPSConnection') as connection:
            for method, url in [('POST', uploader.DRAFT_URL + '/actions/publish'),
                                ('POST', 'https://zenodo.org/api/deposit/depositions'),
                                ('DELETE', BUCKET + '/artifact.json'),
                                ('PUT', uploader.DRAFT_URL),
                                ('GET', 'https://zenodo.org/api/deposit/depositions/25079771')]:
                with self.subTest(method=method, url=url):
                    with self.assertRaises(uploader.TransferError):
                        client._open(method, url)
            connection.assert_not_called()

    def test_upload_streams_file_with_header_only_auth_and_no_overwrite_condition(self):
        source = self.root / 'artifact.json'
        source.write_bytes(b'stream fixture')
        captured = {}

        class Connection:
            def request(self, method, path, body=None, headers=None):
                captured.update(method=method, path=path, headers=headers, payload=body.read())

            def getresponse(self):
                response = io.BytesIO(b'{}')
                response.status = 201
                return response

            def close(self):
                pass

        client = uploader.ZenodoClient('dummy-unit-test-token')
        client._bucket = BUCKET
        with patch.object(uploader.http.client, 'HTTPSConnection', return_value=Connection()):
            connection, response = client._open('PUT', BUCKET + '/artifact.json', source)
            connection.close()
        self.assertEqual(captured['payload'], b'stream fixture')
        self.assertEqual(captured['headers']['Content-Length'], str(source.stat().st_size))
        self.assertEqual(captured['headers']['If-None-Match'], '*')
        self.assertEqual(captured['headers']['Authorization'], 'Bearer dummy-unit-test-token')
        self.assertNotIn('token', captured['path'])

    def test_authenticated_redirect_is_not_followed(self):
        response = io.BytesIO(b'secret-bearing response must not be logged')
        response.status = 302
        with patch.object(uploader.http.client, 'HTTPSConnection') as factory:
            factory.return_value.getresponse.return_value = response
            client = uploader.ZenodoClient('dummy-unit-test-token')
            with self.assertRaisesRegex(uploader.TransferError, 'HTTP 302'):
                client._open('GET', uploader.DRAFT_URL)
        self.assertEqual(factory.call_count, 1)

    def test_uploaded_metadata_mismatch_stops(self):
        self.client.bad_metadata = True
        with self.assertRaisesRegex(uploader.TransferError, 'Remote file differs'):
            self.transfer()
        self.assertEqual(len(self.client.uploads), 1)
        self.assertEqual(self.client.reads, [])

    def test_remote_sha256_readback_mismatch_stops(self):
        self.client.bad_readback = True
        with self.assertRaisesRegex(uploader.TransferError, 'read-back SHA-256 differs'):
            self.transfer()
        self.assertEqual(len(self.client.uploads), 1)

    def test_source_archive_corruption_stops_before_upload(self):
        self.payloads['physicad-inputs-v2.tar.gz'] = b'corrupt source'
        with self.assertRaisesRegex(uploader.TransferError, 'frozen size/SHA-256'):
            self.transfer()
        self.assertEqual(self.client.uploads, [])

    def test_concurrent_metadata_change_is_not_claimed_as_success(self):
        self.client.changed_metadata = True
        with self.assertRaisesRegex(uploader.TransferError, 'Draft metadata changed'):
            self.transfer()

    def test_main_refuses_local_or_nonmanual_runner(self):
        with patch.dict(os.environ, {}, clear=True), redirect_stderr(io.StringIO()) as error:
            result = uploader.main(['--work-dir', str(self.root / 'work')])
        self.assertEqual(result, 1)
        self.assertIn('GitHub-hosted runner', error.getvalue())
        self.assertFalse((self.root / 'work').exists())

    def test_unexpected_api_error_text_and_token_not_logged(self):
        env = {'GITHUB_ACTIONS': 'true', 'RUNNER_ENVIRONMENT': 'github-hosted',
               'GITHUB_EVENT_NAME': 'workflow_dispatch', 'GITHUB_REPOSITORY': uploader.REPOSITORY,
               'GITHUB_REF': 'refs/heads/main', 'ZENODO_TOKEN': 'never-log-this-test-token'}
        with patch.dict(os.environ, env, clear=True), patch.object(uploader, 'transfer', side_effect=ValueError(env['ZENODO_TOKEN'])), redirect_stderr(io.StringIO()) as error:
            result = uploader.main(['--work-dir', str(self.root / 'work')])
        self.assertEqual(result, 1)
        self.assertNotIn(env['ZENODO_TOKEN'], error.getvalue())


if __name__ == '__main__':
    unittest.main()
