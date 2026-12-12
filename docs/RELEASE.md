# Published archives and verification

| Object | Version | DOI | Status |
|---|---|---|---|
| Software snapshot | v1.0.1 | [10.5281/zenodo.25079771](https://doi.org/10.5281/zenodo.25079771) | Published |
| Software concept | All versions | [10.5281/zenodo.25078410](https://doi.org/10.5281/zenodo.25078410) | Verified Concept DOI |
| Earlier software snapshot | v1.0.0 | [10.5281/zenodo.25078411](https://doi.org/10.5281/zenodo.25078411) | Preserved unchanged |
| Numerical inputs Dataset | v2.0 | [10.5281/zenodo.25080013](https://doi.org/10.5281/zenodo.25080013) | Published |
| Dataset concept | All versions | [10.5281/zenodo.25080012](https://doi.org/10.5281/zenodo.25080012) | Verified Concept DOI |

The Dataset is public with its original reserved DOI. Software v1.0.1 and Dataset v2.0 link to one another through their public related identifiers. Both record publication date 2026-12-11; public metadata was checked on 2026-12-12. Dataset creator name capitalization is normalized in the final BibTeX while the underlying identities/ORCIDs are preserved. No published metadata or files are edited here.

The previous draft-only status and provisional Dataset citation are superseded by this public metadata. The earlier checks and upload records remain historical observations rather than being rewritten as new experiments.

## Original content contract

The existing [GitHub input Release](https://github.com/Jer159y/resync-ens/releases/tag/reproduction-inputs-v2) remains available and unchanged. `physicad-inputs-v2.tar.gz` has 1,445,557,527 bytes and SHA-256 `12082abb35bece7d3f15fa16b545d654952436fc8c618d92d2a262c838d4a739`. Its two original checksum JSON files cover the archive and all 2,307 inputs. Zenodo supplies the same three filenames.

`make inputs` retains the original GitHub route. `python3 scripts/fetch_artifacts.py --source zenodo` downloads from the public Dataset and enforces the same archive size/SHA-256, safe extraction and per-file checks. `--archive` applies those checks to a manually downloaded copy. Existing input trees are never overwritten.

The original hosted-runner upload [run 48735571282](https://github.com/Jer159y/resync-ens/actions/runs/48735571282) completed with unchanged draft metadata/DOI and remote SHA-256 read-back verification of all three files. The token-free public post-publication [verification run 48922840138](https://github.com/Jer159y/resync-ens/actions/runs/48922840138) downloaded the real Zenodo archive and verified its SHA-256, both original checksum files, all 2,307 extracted inputs and the reciprocal DOI links. The permanent reports are `provenance/zenodo_public_verification_20261212.json` and `provenance/zenodo_upload_verification_20261211.json`. No new integration, model training or forecast experiment is claimed.

## Citation and preservation

CITATION.cff retains Software Concept DOI 10.5281/zenodo.25078410, software version 1.0.1 and date 2026-12-11. The fixed Software Version DOI and Dataset Version DOI are used in [CITATION.md](CITATION.md) and [archive_references.bib](archive_references.bib). [ARCHIVE_HANDOFF.md](ARCHIVE_HANDOFF.md) is ready for forwarding to the professor.

Original LICENSE, NOTICE, vendor licence, scientific sources, numerical evidence, input manifest, original archive specification, v1.0.0/v1.0.1 tags, GitHub Releases and Zenodo files are unchanged. This maintenance update creates no Release or Dataset and performs no Publish action.

## Upload credential cleanup

After successful token-free public verification, repository Actions Secret `ZENODO_TOKEN` was removed on 2026-12-12. Public verification continues to work without it. Removing a GitHub Secret does not revoke the personal access token at Zenodo: the owner must revoke that upload token in the Zenodo account Applications settings. Account-level revocation is not claimed by this repository update.
