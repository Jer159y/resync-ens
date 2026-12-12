# Transfer and verify the numerical-input archive

The Dataset is now published. Use **operation: verify-public** (the default) to perform a token-free public download and all 2,307 per-file checks on a GitHub-hosted runner. This writes only a small verification report and changes no archive. The upload-draft mode described below is historical preparation support and refuses a published Dataset.

This manual GitHub Actions workflow transfers files directly between GitHub and Zenodo through a **GitHub-hosted Ubuntu runner**. The large numerical archive does not pass through the workstation. Local tests use tiny synthetic fixtures only.

## Fixed source and destination

- Source: [reproduction-inputs-v2](https://github.com/Jer159y/resync-ens/releases/tag/reproduction-inputs-v2).
- Existing Dataset draft ID: **25080013**.
- Already reserved Dataset DOI: **10.5281/zenodo.25080013**.
- Only these three original files are copied, with unchanged names and bytes:

| File | Bytes | SHA-256 |
|---|---:|---|
| `physicad-inputs-v2.tar.gz` | 1445557527 | `12082abb35bece7d3f15fa16b545d654952436fc8c618d92d2a262c838d4a739` |
| `artifact.json` | 265 | `f74f84587632e69a103703628d8c9b52ffe8f1a3530963ba611f3e5ffb6c82ba` |
| `inputs_manifest.json` | 350753 | `efbeed6e1dd2d720fed3e901bed9eb689fa868705741370fd949d1d1391ff87e` |

The two JSON files are the original checksum specifications: archive SHA-256 and individual checksums for all 2,307 inputs. Nothing is repacked or recompressed. No forecast cache is uploaded.

## Review and run

1. Review `.github/workflows/upload-zenodo-inputs.yml` and `scripts/maintenance/upload_zenodo_inputs.py`, then merge this workflow PR into **main**. The workflow is independent of PR #2; that documentation PR can remain open until the Dataset is published. GitHub only exposes manual dispatch once the workflow exists on the default branch.
2. In repository **Settings → Secrets and variables → Actions**, ensure repository Secret **ZENODO_TOKEN** contains the existing draft owner's Zenodo personal access token. The secret name was confirmed present during preparation; its value was not read. Only **deposit:write** is needed. A token without deposit:actions cannot publish records. Never put the value in workflow inputs, source files, shell commands or issue/PR comments.
3. Open **Actions → Transfer inputs to existing Zenodo draft → Run workflow**, select **main**, choose **upload-draft** only for the original unpublished draft, and run it. For the published Dataset choose **verify-public**. There are no destination-ID or URL inputs to accidentally redirect the transfer. No push, PR or scheduled trigger exists.
4. Wait for a successful run. Open the run summary and download the small artifact **zenodo-inputs-25080013-verification**. `verification.json` records each file's byte count, SHA-256, MD5, whether it was uploaded or already identical, and the remote read-back result. The numerical archive itself is not retained as an Actions artifact.

Equivalent manual dispatch after merging the workflow:

```sh
gh workflow run upload-zenodo-inputs.yml --ref main --field operation=verify-public --repo Jer159y/resync-ens
```

This command starts a hosted runner; it does not download the files to the local computer. Do not run the Python uploader locally: it refuses execution outside a manual GitHub-hosted run on this repository's main branch.

## What is verified

Before downloading anything large, the authenticated API must report the exact existing Dataset draft ID, an editable/unsubmitted state, resource type `dataset`, and the exact reserved DOI. The file bucket must be an HTTPS Zenodo bucket belonging to that response. Missing/inaccessible drafts fail; there is no create-record or reserve-DOI fallback.

On the runner, every source file is checked against the committed content contract. The archive uses the frozen bytes/SHA-256 in `provenance/artifact.json`; downloaded JSON files must be byte-identical to the repository's originals. The original manifest must retain its file count.

Uploads use streamed PUTs to the existing bucket, supporting the 1.45 GB archive. After each upload, server-reported size and MD5 are checked. Each stored file is then streamed back from Zenodo and its **SHA-256, MD5 and byte count** are compared with the verified source. A final draft check confirms all three files, unchanged metadata, unchanged reserved DOI and an unpublished state.

## Existing files, failures and retries

An existing file with the same name is skipped only when its size and checksum match; it still undergoes the full SHA-256 read-back check. Existing conflicting/incomplete files cause failure before any new upload. They are never deleted or overwritten automatically. Unrelated owner files are preserved. Uploads also send `If-None-Match: *` and runs share one concurrency group.

A network failure may leave completed or incomplete files in the draft. Review the draft before rerunning. Completed identical files are reused. If an incomplete/conflicting file blocks progress, the owner must review and remove that specific draft file manually before retrying. The script never resets or replaces the Dataset.

Failures log controlled messages and HTTP status codes, never token values, headers, API response bodies or authenticated URLs. Authenticated redirects are refused. The token is passed only as an Authorization header in the transfer step; public GitHub downloads do not receive it. The artifact and summary contain only non-secret verification results. Checkout credentials are not persisted, GitHub permissions are contents:read only, and actions are pinned to reviewed commit hashes.

## Finish in Zenodo

A successful workflow **does not publish** the Dataset. Check the three filenames, sizes and checksums in the existing Zenodo draft and compare them with the report. The server may display MD5 rather than SHA-256; the report includes both and separately verifies SHA-256 by reading back the stored file.

Then the owner can:

1. Confirm metadata, Dataset creator/title/version and the Software/Dataset related identifiers.
2. Click **Publish** on this same draft. Its reserved DOI is retained; no new record is needed.
3. Confirm both DOI pages are public and cross-linked. The uploader never edits either record's metadata or the Software archive.
4. Request verification of the now-public Zenodo download and update the provisional Dataset citation/status in PR #2 before merging it.
5. Revoke the upload token in Zenodo after the archival checks, and remove or replace the repository Secret if it is no longer needed.

Software Concept DOI **10.5281/zenodo.25078410**, Software v1.0.1 DOI **10.5281/zenodo.25079771**, the v1.0.0/v1.0.1 tags, code Releases, CITATION.cff and the published Software files remain unchanged.

## Validation status

Preparation was checked with offline tests for draft/DOI guards, wrong resource types, corrupt sources, conflicting existing files, safe reruns, server checksum mismatch, remote SHA-256 mismatch, concurrent metadata changes, allowed API methods, runner-only execution and secret-safe error handling. YAML was parsed and repository evidence verification was executed. Initial preparation claimed no live upload. Subsequently, upload run 48735571282 succeeded and the owner published the same Dataset. Public verification run 48922840138 then downloaded the archive without a token and passed all original checks; permanent reports are retained under provenance/.

References: [Zenodo REST API and large-file buckets](https://developers.zenodo.org/), [GitHub manual workflow dispatch](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_dispatch).

## Published Dataset verification

The verify-public operation does not receive ZENODO_TOKEN. It checks both public record identifiers and their reciprocal links, checks the two checksum files byte-for-byte, and invokes the public Zenodo downloader for the real archive and all original file checks. Only a small verification.json is retained as artifact `zenodo-public-inputs-verification`. The large archive and extracted inputs stay on the hosted runner. This read-only mode can run against a selected verification branch before a documentation PR is merged; upload-draft remains restricted to main and an unsubmitted existing Dataset.
