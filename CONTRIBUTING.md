# Contribution and research-recording guide

## Language

Use English for repository documentation, authored reports, notebook text, code comments and user-facing command messages. Conversation with the project owner may use Turkish. Preserve proper names, source documents and numerical evidence. Public logs may use documented machine-path placeholders; retain unredacted originals privately.

## At the end of a work session

1. Record the change and its reason in `docs/WORK_LOG.md`.
2. Record method/protocol decisions under `docs/decisions/`.
3. Run appropriate validation and store actual outputs under `reports/`.
4. Update `STATUS.md` with completed work, open issues and the next concrete step.
5. Update README/setup instructions when usage changes.

## Research integrity

- Separate synthetic checks from real Can/Square policy results.
- Record unsuccessful setup attempts and negative findings.
- Keep pilot/calibration/evaluation seeds separate and lock the main design before results.
- Run core tests with `python -m unittest discover -s tests -v`.
- CI verifies the core; it does not establish manipulation benchmark performance.
- Do not invent historical commits or individual contributions.

## Git conventions

The actual repository is `SG-Recover_ROBOTIC`; the package is `sg-recover`. Use the project root, not the parent directory containing other coursework. Use descriptive topic branches. Commit author and committer display names must be Gonca. Preserve the clean release history during normal development; history replacement requires an explicit owner request.

Version code, config, tests, documentation and small evidence. Keep environments, vendor code, datasets, checkpoints and large videos locally or in a recorded artifact store. Record locations and hashes.

## Session report template

```text
Date and objective:
Starting state:
Changes and rationale:
Commands and versions:
Validation and evidence files:
Failed attempts and limitations:
Next concrete step:
```
