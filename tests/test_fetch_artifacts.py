"""Exercise source selection and immutable input checks without numerical fixtures or network."""
from pathlib import Path
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

MODULE = importlib.util.spec_from_file_location('fetch_artifacts', Path(__file__).resolve().parents[1] / 'scripts/fetch_artifacts.py')
fetch = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(fetch)


class FetchArtifactsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'provenance').mkdir()
        self.output = self.root / 'installed'
        self.payload = b'input integrity test fixture'
        self.archive = self.make_archive('inputs/sample.bin')
        self.spec = {
            'name': 'physicad-inputs-v2.tar.gz', 'repository': 'Jer159y/resync-ens',
            'release_tag': 'reproduction-inputs-v2', 'bytes': len(self.archive),
            'sha256': hashlib.sha256(self.archive).hexdigest(), 'n_files': 1,
        }
        self.manifest = {'sample.bin': {'bytes': len(self.payload), 'sha256': hashlib.sha256(self.payload).hexdigest()}}
        self.file_url = 'https://zenodo.org/api/records/25080013/files/physicad-inputs-v2.tar.gz/content'
        self.record = {'doi': '10.5281/zenodo.25080013', 'files': [
            {'key': self.spec['name'], 'size': len(self.archive), 'links': {'self': self.file_url}}
        ]}
        self.write_contract()
        (self.root / 'provenance/archive_locations.json').write_text(json.dumps({
            'numerical_inputs': {'record_id': '25080013', 'version_doi': self.record['doi']}
        }))
        self.addCleanup(patch.stopall)
        patch.object(fetch, 'R', self.root).start()

    def make_archive(self, name):
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode='w:gz') as tar:
            info = tarfile.TarInfo(name)
            info.size = len(self.payload)
            tar.addfile(info, io.BytesIO(self.payload))
        return out.getvalue()

    def write_contract(self):
        (self.root / 'provenance/artifact.json').write_text(json.dumps(self.spec))
        (self.root / 'provenance/inputs_manifest.json').write_text(json.dumps(self.manifest))

    def install(self, extra=()):
        with redirect_stdout(io.StringIO()):
            fetch.main(['--output', str(self.output), *extra])

    def remote(self, request, **kwargs):
        if request.full_url == 'https://zenodo.org/api/records/25080013':
            return io.BytesIO(json.dumps(self.record).encode())
        if request.full_url in [self.file_url, fetch.download_url(self.spec, 'github')]:
            return io.BytesIO(self.archive)
        self.fail('Unexpected URL: ' + request.full_url)

    def test_default_github_installs_without_zenodo_lookup(self):
        with patch.object(fetch.urllib.request, 'urlopen', side_effect=self.remote) as remote:
            self.install()
        self.assertEqual(remote.call_count, 1)
        self.assertTrue(remote.call_args.args[0].full_url.startswith('https://github.com/'))
        self.assertEqual((self.output / 'inputs/sample.bin').read_bytes(), self.payload)

    def test_zenodo_discovers_file_and_checks_payload(self):
        with patch.object(fetch.urllib.request, 'urlopen', side_effect=self.remote) as remote:
            self.install(['--source', 'zenodo'])
        self.assertEqual(remote.call_count, 2)
        self.assertEqual(remote.call_args.args[0].full_url, self.file_url)
        self.assertEqual((self.output / 'inputs/sample.bin').read_bytes(), self.payload)

    def test_unpublished_zenodo_has_no_fallback_or_install(self):
        error = urllib.error.HTTPError('https://zenodo.org/api/records/25080013', 404, 'Not Found', {}, None)
        self.addCleanup(error.close)
        with patch.object(fetch.urllib.request, 'urlopen', side_effect=error) as remote:
            with self.assertRaisesRegex(RuntimeError, 'not publicly available'):
                self.install(['--source', 'zenodo'])
        self.assertEqual(remote.call_count, 1)
        self.assertFalse(self.output.exists())

    def test_remote_doi_or_archive_mismatch_rejected(self):
        for field in ['doi', 'name', 'size']:
            with self.subTest(field=field):
                record = json.loads(json.dumps(self.record))
                if field == 'doi': record['doi'] = '10.5281/zenodo.1'
                if field == 'name': record['files'][0]['key'] = 'different.tar.gz'
                if field == 'size': record['files'][0]['size'] += 1
                with patch.object(fetch.urllib.request, 'urlopen', return_value=io.BytesIO(json.dumps(record).encode())):
                    with self.assertRaises(ValueError):
                        self.install(['--source', 'zenodo'])
                self.assertFalse(self.output.exists())

    def test_archive_sha256_mismatch_never_installs(self):
        self.spec['sha256'] = '0' * 64
        self.write_contract()
        with patch.object(fetch.urllib.request, 'urlopen', side_effect=self.remote):
            with self.assertRaisesRegex(AssertionError, 'Archive mismatch'):
                self.install(['--source', 'zenodo'])
        self.assertFalse(self.output.exists())

    def test_per_file_sha256_mismatch_never_installs(self):
        self.manifest['sample.bin']['sha256'] = '0' * 64
        self.write_contract()
        with patch.object(fetch.urllib.request, 'urlopen', side_effect=self.remote):
            with self.assertRaisesRegex(AssertionError, 'sample.bin'):
                self.install(['--source', 'zenodo'])
        self.assertFalse(self.output.exists())

    def test_unsafe_archive_never_extracts(self):
        self.archive = self.make_archive('inputs/../escape')
        self.spec['bytes'] = len(self.archive)
        self.spec['sha256'] = hashlib.sha256(self.archive).hexdigest()
        self.write_contract()
        with patch.object(fetch.urllib.request, 'urlopen', side_effect=self.remote):
            with self.assertRaisesRegex(AssertionError, 'Unsafe archive'):
                self.install()
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / 'escape').exists())

    def test_existing_inputs_refused_before_download(self):
        (self.output / 'inputs').mkdir(parents=True)
        sentinel = self.output / 'inputs/sentinel'
        sentinel.write_bytes(self.payload)
        with patch.object(fetch.urllib.request, 'urlopen') as remote:
            with self.assertRaisesRegex(AssertionError, 'existing inputs are immutable'):
                self.install()
        remote.assert_not_called()
        self.assertEqual(sentinel.read_bytes(), self.payload)

    def test_local_archive_does_not_use_network(self):
        path = self.root / self.spec['name']
        path.write_bytes(self.archive)
        with patch.object(fetch.urllib.request, 'urlopen') as remote:
            self.install(['--archive', str(path)])
        remote.assert_not_called()
        self.assertEqual((self.output / 'inputs/sample.bin').read_bytes(), self.payload)


if __name__ == '__main__':
    unittest.main()
