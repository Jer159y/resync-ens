# Published archives and maintenance status

| Object | Version | DOI | Status on 11 December 2026 |
|---|---|---|---|
| Software snapshot | v1.0.1 | [10.5281/zenodo.25079771](https://doi.org/10.5281/zenodo.25079771) | Published; public metadata verified |
| Software concept | All versions | [10.5281/zenodo.25078410](https://doi.org/10.5281/zenodo.25078410) | Verified Concept DOI |
| Earlier software snapshot | v1.0.0 | [10.5281/zenodo.25078411](https://doi.org/10.5281/zenodo.25078411) | Preserved unchanged |
| Numerical inputs Dataset | v2.0 | [10.5281/zenodo.25080013](https://doi.org/10.5281/zenodo.25080013) | Reserved DOI, unpublished draft; owner confirmed |

The public Software v1.0.1 record identifies Soobin Choi and Pilwon Kim, publication date 2026-12-11 and the MIT software licence. It includes `Jer159y/resync-ens-v1.0.1.zip` (16,756,549 bytes). Its related identifiers already refer to the reserved Dataset DOI; that link does not establish public Dataset availability.

The Dataset DOI resolver, Zenodo record/API and DataCite API returned 404 during this update. No public Dataset title, authors, publication date, file inventory or archive checksum has yet been verified. Dataset citation metadata is provisional. The owner must publish the existing draft before it is described as an available Zenodo download. No new Dataset or DOI is created by this update.

## Numerical input download contract

The existing [GitHub input release](https://github.com/Jer159y/resync-ens/releases/tag/reproduction-inputs-v2) remains available and unchanged. `physicad-inputs-v2.tar.gz` has 1,445,557,527 bytes and SHA-256 `12082abb35bece7d3f15fa16b545d654952436fc8c618d92d2a262c838d4a739`; its manifest covers 2,307 files. The Dataset should supply the same archive bytes and manifests.

The downloader defaults to GitHub. `--source zenodo` queries the Dataset's public API, selects the matching archive name and size, and then performs the same archive SHA-256, safe extraction and per-file checksum checks. A missing/unpublished record fails explicitly. Metadata alone is not accepted as proof of byte identity. `--archive` applies the same checks to a manually downloaded copy.

After Dataset publication, verify its public metadata, run `python3 scripts/fetch_artifacts.py --source zenodo --output /path/to/fresh/output`, and confirm installation of all 2,307 files. Then update the publication status and replace the provisional Dataset bibliography metadata with the actual Zenodo export.

## Preservation

This maintenance update does not modify v1.0.0/v1.0.1 Git tags, GitHub Releases or Zenodo files and creates no new Release. CITATION.cff remains at version 1.0.1, date 2026-12-11 and the Software Concept DOI. The fixed Version DOI belongs in the paper's software reference; the Concept DOI identifies the software family.

Original LICENSE, NOTICE, vendor licence, numerical evidence, input manifest and `provenance/artifact.json` are unchanged. Historical validation receipts describe the earlier executed checks; this documentation/downloader update does not claim new numerical experiments.
