# Decision 0001: Reproducibility and artifact storage

Date: December 15, 2026. Status: accepted.

## Context

Research results require code, environment, data and parameter provenance. Datasets/weights are large, while small validation evidence can be reviewed alongside code.

## Decision

- Version code, tests, config, explanations and selected small reports in Git.
- Give every run a new non-overwritten directory under `runs/`.
- Promote milestone evidence into `reports/`, retaining manifests and hashes.
- Store large datasets/weights separately, with URL/location, name, byte count, SHA-256 and related run ID recorded.
- Keep API keys in local secrets rather than Git.
- Label synthetic evidence `benchmark_results=false` in both manifests and narratives.
- Record source revision and protocol for each experiment; lock the main design before evaluating.
- Use English for authored repository content. Preserve exact raw evidence and document any narrative translation separately.

## Consequences

The repository stays reviewable and points to large artifacts. Ignored files are not automatically deleted or backed up. If a large artifact is removed, record that explicitly. README claims must be backed by an appropriate validation record.
