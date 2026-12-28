# Physical timing correction and two-condition reruns

Replay inspection by the collaborating team found that the original four-command gripper opening did not reliably release the Can, and displacement at physical step 48 could teleport an already grasped object. This is a manipulation-validity correction informed by inspection, not evidence that recovery has improved.

Protocol `physical-timing-v2` uses object displacement **before command 24** (zero-based physical clock), gripper opening before command **48**, and eight overridden gripper commands **48 through 55**. The wrapper also counts rewind commands. Observe/history refreshes do not reset this clock. Translation, models, seeds, method configurations and total action budget remain unchanged. A universal grasp phase or guaranteed object release across all starts is not asserted; check the actual event traces/videos.

## Kaggle actions

1. Preserve every original saved version and report. Do not overwrite, delete or silently relabel v1 episodes.
2. If the old notebook 19 is still queued, cancel that queued version and upload the updated notebook. Leave a running Square notebook 18 alone.
3. For notebook 17, upload `experiments/5_comparison/notebooks/17_can_comparison_ablation_timing_v2.ipynb`. For notebook 19, upload `experiments/5_comparison/notebooks/19_can_parameter_ablations_timing_v2.ipynb`. These are fresh runs: keep `RESUME_RUN = None`.
4. Attach the same four full saved inputs: prepared Demonstrations; selected SG-10 v3 policy; SG-09 score weights; real Can calibration. Confirm all four discovery roles say READY. Enable Internet and GPU.
5. Defaults plan 70 episodes for comparison (7 methods x 2 conditions x 5 starts), or 72 episodes for parameter ablations (12 variants x 2 conditions x 3 starts). All methods/variants share the original starts; no outcome-based seed selection.
6. Save the completed version and download its report ZIP. Reports retain every available episode, video, trace, configuration and error. Partial/error runs do not count as completed experiments. The regular notebook names now also contain corrected timing for future full-grid runs.

The two-condition plans form their own explicitly reduced contrast families (6 comparison contrasts or 20 parameter contrasts). Do not present their adjusted p-values as those of the original full-grid family. Leave unchanged-condition v1 outcomes separate until a documented compatibility audit: model/source identities, configuration, initial state hashes, seed coverage and method rotation must be checked. Changed condition ordering can change policy random consumption and must not be assumed irrelevant. Repeated starts after protocol inspection are exploratory, not an independent confirmation. Both v1 and v2 outcomes must remain available for disclosure.

Local tests check exact timing and action-coordinate isolation, plan size, evidence identity rejection and embedded sources. They do not prove a physical drop, valid contact, or a successful learned recovery. Those require the rerun evidence.

Do not merge PR 3. Use a replacement PR from `gonca/recovery-integration`; review its full base comparison before merging.

## Updated team coordination

The collaborator subsequently supplied a notebook-20 replacement plan for the two affected notebook-17 conditions, and recommended a corrected 300-episode notebook-19 run. Prefer one agreed workflow: if notebook 20 is used, do not also run our 70-episode notebook-17 correction. Likewise, do not duplicate the corrected 300-episode ablation with our 72-episode subset. Our subset notebooks are alternative economical rerun tools, not additional mandatory experiments. Nominal, camera-shift and initial-pose-shift v1 outcomes remain eligible evidence, subject to ordinary integrity and comparability checks. The disturbance corrections do not require retraining or refitting scores or nominal alarm calibration. Notebook 16 need not be rerun for benchmarking. The collaborator notebook-20 and 300-episode source have not been received or independently audited locally.
