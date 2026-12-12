"""Public archive identity/link checks; no network or numerical inputs."""
from pathlib import Path
from copy import deepcopy
import importlib.util
import unittest

SPEC = importlib.util.spec_from_file_location('public_zenodo', Path(__file__).resolve().parents[1] / 'scripts/maintenance/verify_zenodo_public.py')
public = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(public)


class PublicZenodoTests(unittest.TestCase):
    def setUp(self):
        self.software = {'doi': public.SOFTWARE_DOI, 'conceptdoi': public.CONCEPT_DOI,
                         'metadata': {'version': 'v1.0.1', 'related_identifiers': [{'identifier': public.DATASET_DOI}]}}
        self.dataset = {'doi': public.DATASET_DOI, 'metadata': {'version': '2.0', 'related_identifiers': [{'identifier': public.SOFTWARE_DOI}]}}

    def test_fixed_versions_and_mutual_links(self):
        public.validate_records(self.software, self.dataset)

    def test_wrong_version_doi_rejected(self):
        self.software['doi'] = '10.5281/zenodo.25078411'
        with self.assertRaises(AssertionError):
            public.validate_records(self.software, self.dataset)

    def test_each_missing_reciprocal_link_rejected(self):
        for target in ['software', 'dataset']:
            software, dataset = deepcopy(self.software), deepcopy(self.dataset)
            (software if target == 'software' else dataset)['metadata']['related_identifiers'] = []
            with self.subTest(target=target), self.assertRaises(AssertionError):
                public.validate_records(software, dataset)


if __name__ == '__main__':
    unittest.main()
