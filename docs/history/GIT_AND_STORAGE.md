# Repository and artifact storage

Repository: `itu-itis23-kaplang22/SG-Recover_ROBOTIC`. Package: `sg-recover`.

The release uses English throughout authored documentation, reports, notebook text and command messages. The configured commit author and committer display name is **Gonca**. Use descriptive topic branches.

## Versioned files

Code, tests, scripts, configurations, notebook sources, environment specifications, original proposal documents and small milestone evidence belong in Git. The actual checkout is the desktop `robotikproj/SG-Recover_ROBOTIC` folder.

## Large artifacts

Environments, package caches, vendor code, raw working runs, datasets and checkpoints are ignored by Git. Record their source, version, bytes and SHA-256 in the repository. Important models/videos can later be linked from versioned Kaggle outputs or releases. Ignored files are not automatically backed up or deleted.

`SOURCE_MANIFEST.json` is a local ZIP-export inventory and is not committed. Reports have their own evidence inventories. Public exports replace machine-specific workspace/home/temp prefixes with descriptive placeholders; original files are retained in a private local backup. Numerical outcomes and camera data are preserved. The metadata-redaction audit records old/new hashes.

## Release history

At the owner's request, the earlier draft history is backed up locally and replaced with one clean English initial release. This changes previous commit links. Public project development continues from the clean release rather than retaining the draft-language commits on main. A local commit alone does not prove upload; verify local and remote revisions after publishing.

## Validation

```bash
python -m unittest discover -s tests -v
python scripts/check_docs.py
```

Use `scripts/record_validation.py` for a new timestamped report. It refuses to overwrite a report directory. Preserve full run provenance, successful and failed attempts, and complete training checkpoint state.
