# v1.0.1 release and archival contract

- Preserve v1.0.0 and every previous tag/release/archive.
- The verified code Concept DOI is **10.5281/zenodo.25078410**. The old Version DOI **10.5281/zenodo.25078411** identifies v1.0.0 only.
- CITATION.cff records software version 1.0.1, release date 2026-12-11 and the Concept DOI. Check the actual new Zenodo Version DOI after release; do not label the old Version DOI as the new version.
- GitHub/Zenodo are already connected. Verify the resulting record rather than assuming ingestion or DOI issuance succeeded.
- The v1.0.0 Zenodo record contains Jer159y/resync-ens-v1.0.0.zip (16,474,775 bytes), not the numerical input archive. Its metadata licence is CC-BY-4.0; software LICENSE and NOTICE remain unchanged.
- `reproduction-inputs-v2` supplies physicad-inputs-v2.tar.gz, 1,445,557,527 bytes, SHA-256 `12082abb35bece7d3f15fa16b545d654952436fc8c618d92d2a262c838d4a739`, plus its manifests. Do not alter this release or upload the inputs into Git.
- A future input Dataset should preserve those exact bytes and manifests, establish the applicable input rights, and link the code and Dataset records in both directions. No Dataset deposition or DOI is claimed by this code refactor.

Sources checked on 11 December 2026: https://api.github.com/repos/Jer159y/resync-ens/releases and https://zenodo.org/api/records/25078411.

## Publication status

These changes prepare version 1.0.1 for owner review. No new GitHub Release or Zenodo file modification is performed by this PR. The release date is prepared as 2026-12-11; the owner should use the actual publication date if releasing later. Existing v1.0.0 tags, code ZIP and Version DOI remain unchanged. Merge and publication remain owner-controlled.
