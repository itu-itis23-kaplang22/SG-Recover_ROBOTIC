# Recovery-core architecture

## Interfaces

`Environment` represents the physical world; `Models` supplies a frozen policy and detector/selection networks. Both contracts are defined in `src/sg_recover/engine.py`. The engine does not train networks or access simulator snapshots. Synthetic fixtures validate the control flow; real adapters require separate physics/model equivalence checks.

```mermaid
flowchart TD
    A[Fresh observation history] --> B[Observation anomaly score]
    B --> C{Above calibrated threshold?}
    C -->|No| D[Store eligible checkpoint]
    D --> E[Sample policy action chunk]
    C -->|Yes| F{Recovery allowed by method and budget?}
    F -->|No| G[Stop and record reason]
    F -->|Yes| H[Command robot-only rewind]
    H --> I[Clear stale observation history]
    I --> J[Sample K fresh candidates]
    J --> K[Random or score-guided selection]
    K --> L[Execute eight control steps]
    E --> L
    L --> M[Update cumulative budget and event log]
    M --> A
```

## Two clocks

**Cumulative control steps** count all policy execution and rewind motion. External perturbations and the 400-step episode budget use this clock; rewinding cannot reduce it.

**Task phase** indexes the calibrated band. After a completed rewind it returns to the selected checkpoint's phase. Objects do not return to historical states, so this phase reset does not restore the original rollout distribution or its coverage guarantee.

The engine never restores object poses or a full simulator snapshot. Physical contact may move an object during rewind and is part of the method's outcome.

## Conformal band

`fit_band` takes two disjoint successful-rollout matrices on a common phase grid. The first estimates the mean and scale. Each curve in the second contributes its maximum normalized upper excess. The finite-sample rank is `ceil((n+1)*(1-alpha))`.

When the required rank exceeds the sample count, the band is unbounded rather than providing a false small-sample guarantee. Out-of-grid indexing raises an error. Successful runs of different lengths are handled by `fit_running_band` without padding; see [decision 0006](decisions/0006-can-only-and-alarm-calibration.md).

The current sample-standard-deviation modulation has not been compared numerically with upstream Tfunc modulation. Synthetic tests do not establish exact reproduction or real-rollout coverage.

## Checkpoints and robot rewind

Store robot pose and phase when the score is at or below the calibrated mean. On alarm, choose the latest checkpoint at least 16 task steps old. Stop when no checkpoint is eligible, retry limits are reached or the budget is exhausted.

The geometric path lifts, traverses and descends, using quaternion SLERP. Every physical command consumes a step, and external perturbations still apply during rewind. Preserve the current gripper command. This is not a collision-free planner; real adapters must check workspace/controller limits.

## Candidate selection and failed-attempt memory

For the first five recovery replans, relevant methods sample eight chunks. Random-K and ranked methods evaluate the same candidate-score batch. Random selection has an independent RNG so it does not consume policy randomness.

Failure-aware selection combines standardized RND scores with a term favoring distance from corresponding failed chunks. Memory is keyed by checkpoint ID and task-phase offset. Missing counterparts reduce the rule to ordinary score ranking. Networks remain frozen.

## Early abort

Record the first two post-rewind replan scores. The first check cannot trigger another rewind. Early-abort stops if both are high; other methods resume normal alarm handling after the second check. Actions executed between checks consume budget.

## Action and pose conventions

With two observations, the upstream 16-step prediction executes `[1:9]`. Candidate distances use normalized policy coordinates. The real adapter must convert exactly once to the RND training representation and simulator command representation.

The modern smoke controller accepts seven absolute xyz/axis-angle/gripper values. The proposed policy produces ten xyz/6D-rotation/gripper values. These representations are not interchangeable without a verified conversion.

Absolute controller/rewind poses use the grip-site frame. Legacy policy proprioception may retain the body-frame quaternion used in its training data. Do not silently substitute one for the other.

## Logging and analysis

Episode results include monitor/action/rewind events, termination reason, step counts and timings. `wall_seconds` measures total elapsed time; `selection_seconds` measures only sampling/selection. Use total cost for operational comparisons.

The synthetic analyzer requires `benchmark_results=false` and all seven methods with matched seeds. Real benchmark analysis with provenance checks is still pending; prepared statistical functions are not actual experimental results.
