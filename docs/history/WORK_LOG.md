## 2026-12-28 / Final Can comparison, ablations and gripper follow-up (Büşra)

Ran notebook 20 in all modes on Kaggle and Colab: 1,965 episodes without errors. The Colab session of the main run was lost after 263 episodes; the Drive copy kept 260 of them, with seven complete starts. Ranking showed no benefit on 40 paired starts. Rewinds with a closed, empty gripper always kept the alarm on, so a follow-up opened it during the rewind (decision 0010). [Results](../../experiments/5_comparison/results/README.md).

## 2026-12-27 / Two disturbances did not act as intended; corrected in notebook 20 (Büşra)

Notebook 19 was submitted unchanged on Kaggle as SG-19 version 1 (script version 389128463); it was waiting for a GPU when this was written.

Replaying notebook 15's recorded commands showed that the four-step gripper opening never drops the can, and that the displacement at step 48 hits a can that is already held and throws it. Both settings are used by notebooks 17 and 19. The corrected scene, the plan and notebook 20 are ready; [decision 0009](../decisions/0009-corrected-disturbances.md) has the evidence and rules. No corrected episode has run with the real policy.

**Planned next:** agree with Gonca on the corrected rules, then run notebook 20.

## 2026-12-28 / Square scores and calibration completed; main comparison split (Gonca)

Imported the final notebook-18 archive: 1186 inventory entries and 31 source hashes match, and refitting the band from the archived scores reproduces it. Scores: logpZO validation/fit AUROC 0.689, RND 0.994 (memorisation). Calibration: 200 successes in 256 attempts, quantile 4.452; 43 of 56 failures alarmed. One shape success (seed 45074) widens the late band; the band is kept as prespecified. [Report](../../experiments/6_square/evidence/2026-12-28-square-scores-calibration/README.md). The Kaggle page stopped updating at 224 attempts while collection continued normally.

Added `experiments/5_comparison/notebooks/20_can_main_gonca.ipynb`: Büşra's notebook 20 with `MODE='main'`, 25 starts from 56025, otherwise identical code. The plan was checked without a GPU; it has no result yet. Decided not to run notebook 17. Found that merging `fix-disturbances` with 9c57ced breaks `CorrectedDisturbances` through positional arguments; not fixed yet.

Added [EXPERIMENT_SUMMARY.md](../../experiments/README.md), a plain summary of every experiment and its result.

**Next:** collect both halves of notebook 20, audit them, then write the report, slides and demo.

## Gonca / Square baseline independently confirmed and video-export omission repaired

Audited the intermediate notebook-18 archive: 389 original files, all 388 inventory entries and 31 runtime-source hashes match. The selected Square EMA is step 13888, advertised SHA 11378d5761638113de3daa9717df797f836f9c00aa526a64ce64b74455a853f9. Five recorded replays passed; 12888 real updates applied with none skipped. Same ten fresh starts: parent step 1000 succeeds 0/10, selected policy 10/10, no errors or missing pairs. Verified 515 periodic training rows, 100 live record/CSV pairs and 29179 physical CSV rows; repeated selection starts are not independent test samples. The producer's empirical all-win bootstrap interval is degenerate and is not population certainty. Square logpZO epoch 1/200 is subsequently reported, but this archive has no completed score fit/band/recovery benchmark.

Found an archive defect: the generic filter expected episode.json beside MP4s; Square uses seed-N.json and calibration sibling episodes. The supplied ZIP contains zero videos. Fixed only future Square archive generation to recognize finalized seed records, with regression tests; no training code or active Kaggle runtime was changed. Added a standalone final export cell for the existing run, preserving all available videos from full output without retraining. Weight bytes remain outside report ZIPs. The earlier proposed startup fix was not applied after the owner asked to leave working notebook 18 alone. [Verified result](../../experiments/6_square/evidence/2026-12-27-square-baseline-confirmation/README.md), [export repair](../../experiments/6_square/guides/SQUARE_REPORT_EXPORT.md).

## Gonca / Square and remaining parameter experiments reopened before reporting

The owner explicitly requested the original second task and remaining experiments, with SG-04 Square outputs available. Added independent notebook 18: Square-only data/weight/source gates, named SquareNut replay, fast continuation reusing existing update/EMA logic, one-GPU synchronous or two-GPU asynchronous live selection, fresh paired confirmation and conditional Square score fitting/calibration. A fixed 6/10 fresh-success/no-error gate precedes score fitting; 200 seed-ordered successful Square rollouts are required for a completed separate band. Can scores/band cannot substitute. Added notebook 19: all proposal K and lambda values, minimum-checkpoint-age and abort contrasts on fresh 60000-range starts; optional fresh 52000-range 50-start Can grid. Both plans retain source/config/variant identities, all generated evidence and incomplete/error denominators. The already running notebook 17 and its source files are untouched. Prepared workflows do not establish model success, completed ablations or the eventual Square recovery benchmark. [Square](../../experiments/6_square/guides/SQUARE_PIPELINE.md), [Can parameter/large-grid options](../../experiments/5_comparison/guides/EXTENDED_EXPERIMENTS.md), [owner scope update](../decisions/0007-reopen-square-and-parameter-experiments.md).

## Gonca / real nominal policy-score-band integration verified

Imported notebook-15 run 20261227T140009851270Z unchanged: 119 original files, 118 verified inventory entries and 23 verified runtime-source hashes. All fourteen nominal episodes completed successfully: each of seven methods took 83 steps on seed 30000 and 108 on seed 30001. Cross-checked episode/engine/CSV records and 1,337 physical telemetry rows. All 175 learned monitor events stayed below the band; zero alarms, rewinds or recovery candidate selections occurred. Commands and actual EEF trajectories exactly match policy-only for each seed. Runtime identity fields match the selected policy, scores and real band; actual weight/band bytes remain external. Fourteen videos have MP4 container headers; no visual review is claimed. Reported episode times sum to 498.264 s, not the earlier observed two-hour UI wait. This validates nominal wiring on two starts, not fourteen independent samples or a recovery benefit. Next: notebook 17's disturbed exploratory comparison, with real intervention activation audited from its first blocks. [Evidence](../../experiments/4_rewind/evidence/2026-12-27-real-recovery-nominal-pilot/README.md).

## Gonca / combined real-policy comparison and component ablations prepared

Added notebook 17 with the same four real input roles, all seven methods, all five Can conditions and a prespecified exploratory five-start grid (175 planned episodes), a four-hour soft per-invocation deadline and up to two independent GPU workers. Integrated the existing physical-clock disturbance wrapper and requested/applied command telemetry without changing policy/score/calibration settings. Added immutable source/protocol identities, initial-state pair checks, verified resume, retained earlier attempts, per-step CSV/JSONL, all videos, per-episode and aggregate PNG/SVG figures, raw tables and paired statistics with explicit missing/error counts. Logged candidate scores, selected normalized chunks, actual selection mode and failed-memory counterpart count; core action selection is unchanged. Early-abort is compared with SG, not failure-aware. Intermediate ZIP snapshots preserve partial evidence; setup/error archival is exercised without real models. This is prepared exploratory execution, not a completed proposal benchmark. The running notebook 15 keeps its own embedded runtime snapshot and is not modified. Guide: [comparison and ablations](../../experiments/5_comparison/guides/COMPARISON_ABLATION.md). Real GPU execution remains pending.

## Gonca / final submission constraints and controlled ablations

Recorded the supplied course requirements: 5–8 page IEEE Conference LaTeX/PDF, mandatory detailed individual contributions, seven-minute maximum video with both members, accessible YouTube URL text file, slides PDF and complete code ZIP. Verified the engine's candidate-mode dispatch: early_abort uses rank, while failure_aware alone uses the failed-chunk penalty. Corrected the manuscript's previously inaccurate early-abort row. The clean contrasts are random-K versus SG, SG versus failure-aware and SG versus early-abort; no completed real-policy ablation outcome is claimed. Prioritized the primary comparison and required deliverables over new training or broad parameter sweeps. The supplied proposal uses IEEEtran conference mode; final instructor-template conformity still needs checking.

## Gonca / delivery-focused execution and evidence-backed report

Replaced conflicting accumulated status summaries with one current execution gate: obtain the four real inputs and execute notebook 15, without another training or diagnostic cycle. Preserved prior status/README snapshots as linked historical records. Added a four-gate finishing plan and an English final-report draft separating independently imported component evidence, contributor-reported selected-model/score/calibration results and absent main recovery measurements. Corrected current plan milestones and marked the notebook-12 percentage/ownership audit historical. Notebook 16 remains optional mechanics work, not a new blocker. Final Can-only scope is recommended for feasibility but is not silently treated as completion of the original Can-and-Square proposal. No new experiment, performance gain, scope approval or cloud execution is claimed by this documentation change.

## Gonca / independent disturbance components prepared while artifacts are pending

Added a deterministic DisturbedCanScene wrapper and CPU notebook 16, requiring no policy, scores, calibration or Dataset. Five fresh seeded scenes test nominal operation, one-time Can displacement, initial pose shift, temporary gripper-command override and persistent world-camera shift. The component probe schedules the one-time events at cumulative step 48 inside a 30-step physical return and records requested/applied commands separately. The wrapper never consumes policy randomness or resets event time on observation/task-phase rewind. Provisional bounds/timing are not inserted into the main protocol; initial-shift OOD membership and collision-free placement remain unverified. New tests exercise a one-time event during the actual recovery engine's rewind, precise fault window, persistent/idempotent camera behavior, invalid envelopes, random-stream preservation and notebook contracts. [Guide](../../experiments/4_rewind/guides/DISTURBANCE_COMPONENTS.md). Learned recovery and real five-condition cloud execution are not claimed.

## Gonca / recovery input gate made diagnosable

Preserved run 20261225T212501946046Z: setup was skipped because one or more input roles were missing/ambiguous; zero robot episodes executed. Verified the original inventory and runtime-source hashes. The previous first cell did not persist its role counts, so the supplied report cannot identify the missing role. Added dependency-free discovery with per-role states, actual file requirements, rejected identities, mount/archive listings, JSON persistence and an immediate input-check ZIP before installation. Regression fixtures cover old policy, absent score bytes, irrelevant JSON, complete inputs and duplicate candidates. No training or missing model reconstruction is performed. [Evidence](../../experiments/4_rewind/evidence/2026-12-25-recovery-input-gate/README.md).

## Gonca / consolidated branch and real-policy recovery pilot prepared

Created `gonca/recovery-integration` and rebased the seven Gonca commits onto reviewed contributor tip `2e758a8`, retaining the original published branch. Resolved Markdown conflicts by preserving both sides of the notes. Added strict selected-policy/score/calibration identity gates, real FrozenScoreModels wiring, physical adapter unnormalization/history conversion and notebook 15. It plans seven methods on two separate nominal pilot seeds (30000/30001), preserves all 14 videos/physical telemetry/engine events and retains failures. It neither trains nor substitutes synthetic alarms/bands. Current RND weakness and post-intervention calibration limits remain explicit. Setup/input failure ZIP flow was executed locally without GPU/network. Actual integrated GPU execution remains pending. [Guide](../../experiments/4_rewind/guides/REAL_RECOVERY_PILOT.md).

## Gonca / physical robot-only rewind component verified on Kaggle

Imported notebook-14 run `20261223T211729473826Z`: passed physical component probe, 70 logged physical steps, 30 rewind steps and approximately 0.106 mm final return error. All 32 inventory entries and 14 runtime-source hashes were checked; 70 CSV/JSONL rows, rewind range, preserved gripper command and final error were independently verified. The actual engine with a scripted alarm recorded one 30-step rewind inside the same 80-step budget, with monitoring resuming at step 46 after the step-16 alarm. Preserved all 33 original files, one video, figures and logs. No learned policy/detector/band or task recovery performance was used or established. This cloud result supersedes the earlier local missing-dependency blocker for component execution. [Verified result](../../experiments/4_rewind/evidence/2026-12-23-physical-rewind-complete/README.md). Notebook-13 appearance review remains next.

## Gonca / parallel appearance and physical-rewind workflows prepared

Prepared notebooks 13 and 14 so the visual-domain question and simulator recovery integration can advance independently while Büşra trains Can. Notebook 13 reuses her verbatim demo_look dependency from reviewed commit 11b898f, adds strict nonvisual XML/texture audits, pairs human-command physics traces and runs the two frozen-policy conditions on separate GPUs when available. Notebook 14 needs no inputs or GPU and exercises a new real-scene recovery adapter, physical 5 cm lift/traverse/return and the actual engine with an explicitly scripted alarm/constant band; it is not learned recovery evidence. New unit checks cover physics-edit refusal, paired/incomplete records, per-GPU isolation, grip-site orientation, single unnormalization, exact cumulative scheduling, no object restore and scripted engine accounting. Reports preserve videos, input/prediction arrays, CSV/JSONL, versions, errors and hashed source. [Parallel guide](../../experiments/2_can_policy/guides/PARALLEL_NOTEBOOKS.md). Full real-cloud validation remains pending. Browser automation was stopped at the owner's request; no new Kaggle job was launched by this task.

## Gonca / matched-policy report and full proposal audit

Imported notebook-12 run `20261223T184726744729Z` without changing its original files. Verified 225 inventory records and 11 runtime-source hashes; independently recomputed all 864 offline action-error rows and checked 1,200 policy telemetry rows. Human controls succeeded 3/3; the frozen Can policy succeeded 0/3 and never recorded grasp contact. Stored/live RGB mean position error was 3.410/3.911 cm at 100 sampler steps. Preserved nine MP4s, 28 PNGs, seven SVGs and raw prediction/input arrays. Read all five proposal PDF pages and matched commitments against implementation and executed evidence. Added an explicit weighted 45% work estimate (roughly 40–50%), with real score fitting, successful calibration, live recovery and the main benchmark still outstanding; documented the RND-reduction and runtime/platform deviations. Next: paired appearance control, while Büşra owns Can training. [Result](../../experiments/2_can_policy/evidence/2026-12-23-can-matched-policy/README.md); [proposal audit](PROPOSAL_PROGRESS_AUDIT.md).

## Gonca / CPU Can replay report verified

## Gonca / frozen Can matched-start comparison prepared

Prepared notebook 12 following the verified notebook-11 3/3 human-command replay. It pins the notebook-08 step-3,500 EMA checkpoint, verifies Dataset/split/source/checkpoint hashes, repeats reference controls and compares stored, live-RGB-only and live-all inputs with common noise seeds. Offline sampler ablation is 100 versus 20 steps; closed-loop comparison remains 100 steps, FP32 and eight actions per replan from exactly the checked starts. Logs include raw input/prediction arrays, physical action errors, contact/finger/height traces, videos, plots and source identities. Setup/process errors proceed to inventory/ZIP before preview. Runtime is isolated Python 3.12.3 with the verified simulator family and an official Torch/vision CUDA pair; cross-runtime compatibility and real GPU/replay execution remain unverified until the cloud result. Büşra's training code is unchanged. [Run instructions](../../experiments/2_can_policy/guides/CAN_MATCHED_POLICY_COMPARISON.md).

Imported notebook 11 run `20261223T170248926159Z`: 3/3 human-action replays succeeded from matched fit-demonstration starts. All 63 inventory entries and eight runtime-source hashes were verified; CSV lengths, final success flags and median recorded EEF errors were independently checked. Median recorded EEF errors were 0.316–0.503 mm. This is not learned-policy success or a held-out benchmark. Preserved all original videos, plots, XML and telemetry with an English interpretation and next-experiment plan in [the report](../../experiments/2_can_policy/evidence/2026-12-23-can-replay-diagnostic/README.md). Next: frozen-policy comparison on identical starts, while Büşra owns fast Can training; keep visual-domain shift and learning/closed-loop errors as open hypotheses.

# Research and development work log

Dates use the Europe/Istanbul project calendar. This log records completed work; planned tasks are identified explicitly. Actual commits, raw outputs and evidence inventories supplement these narratives.

## 2026-12-24 / Alarm calibrated; RND ranking is weak (Büşra)

Notebook 13 ran on Kaggle (SG-13 version 1, run `20261224T185938172393Z`, script version 387610637) in 46 minutes. Both steps ended without errors.

**Alarm:** 200 successes in 235 attempts, a success rate of 85.1% (95% Wilson 80.0-89.1) for the unmodified policy. This is a better estimate than the earlier 17/20. All 35 failed runs raised an alarm at some point, at a median of step 88. They were not used for fitting. The false-alarm rate on new runs is not measured.

**RND ranking:** one of the two verdicts fixed beforehand was not passed: the demonstrated action beat its 5 cm shifted copy in 89.7% of held-out windows, and the limit was 90%. The other passed with a small effect: RND's pick among eight policy samples is 0.19 cm closer than a random one, about 17% of the possible gain. Ranking may add little over random choice.

Details are in [score models](../../experiments/3_scores/guides/SCORE_MODELS.md#rnd-ranking-and-alarm-calibration-december-24). The figures were read from the saved Kaggle output; the report ZIP has not been downloaded or added to this repository.

**Planned next:** live recovery and the disturbance sizes (Gonca), then agree on the experiment grid and lock it.

## 2026-12-24 / Can-only scope; notebook 13 for the alarm and the action score (Büşra)

Büşra chose Can only for the final experiments; Square becomes future work. Gonca's agreement is pending. The rules for calibrating with successful runs of different lengths, and for judging RND's ranking, were fixed before any run ([decision 0006](../decisions/0006-can-only-and-alarm-calibration.md)).

New code: `fit_running_band` and `first_alarm` in `calibration.py`, `scripts/collect_calibration.py`, `scripts/check_action_ranking.py` and [notebook 13](../../experiments/3_scores/notebooks/13_calibrate_can_alarm.ipynb). In a simulation with runs of different lengths, false alarms on new successful runs stayed near the 5% target. Both scripts ran end to end on CPU with a small stand-in policy, and the collector used the real simulator with two parallel workers. The stand-in never succeeds, so fitting from real successful runs is covered only by unit tests.

**Planned next:** run notebook 13 on Kaggle.

## 2026-12-24 / Can scores fitted on Kaggle (Büşra)

Notebook 09 ran on Kaggle (SG-09 version 1, run `20261224T112205897370Z`) and fitted logpZO and RND on the step-10,300 Can policy with 17,470 fit windows. It took 2 h 10 min, against an earlier guess of 1-2 hours.

**Results:** logpZO validation vs fit AUROC 0.632 and shuffled vs validation 1.000. RND validation vs fit 0.998 and mismatched vs validation 0.961.

**Finding:** RND partly memorised the fit windows (median score 0.17 on fit, 0.48 on validation, 2.82 on mismatched pairs). It still separates wrong observation-action pairs on held-out data. Whether it ranks candidate actions correctly for one observation has not been tested. Details are in [score models](../../experiments/3_scores/guides/SCORE_MODELS.md#can-results-december-24).

The figures above were read from the saved Kaggle output. The report ZIP has not been downloaded or added to this repository.

**Planned next:** test RND's ranking on held-out windows, then collect calibration rollouts.

## 2026-12-24 / Notebook 09 prepared for the new Can policy (Büşra)

Notebook 09 now fits Can only and selects the step-10,300 policy by its SHA-256, ignoring other attached weights. Score bundles record the policy's live-test settings (sampler steps, fp16 sampling, scene look), and `FrozenScoreModels.from_bundle` samples candidates with them. Skipped fp16 updates are now counted in `training.csv`.

**Correction:** the entry below says score fitting uses 100 sampler steps. Fitting only runs the policy's image encoder and never samples actions, so fitted scores would not have been affected. The 100-step sampler was in the adapter that proposes candidates during recovery; that is what changed.

The fitting script ran end to end on CPU with a small stand-in policy and reduced score networks: it fitted, saved, reloaded, sampled with the recorded steps and reproduced the stored features. All 107 local tests pass. Nothing has run on a GPU yet.

**Planned next:** run notebook 09 on Kaggle, then collect calibration rollouts.

## 2026-12-24 / Can training succeeded: 17 of 20 fresh starts (Büşra)

Version 3 of the private Kaggle notebook SG-10 ran notebook 10 with `SMOKE_TEST = False` on two T4s (run `20261223T220257070430Z`, script version 387160077). It stopped after 52 minutes because the live tests reached the 9-of-10 target. Values are from its log and saved `summary.json`:

| Same 20 confirmation starts (seeds 11000-11019) | Step 3,500 (start) | Step 10,300 (chosen) |
| --- | --- | --- |
| Successes | 5/20 (95% Wilson 11-47%) | **17/20** (64-95%) |
| Can lifted | 8/20 | 18/20 |
| Median closest reach | 2.6 cm | 1.4 cm |

- Replay check: 10 of 10 demonstrations succeeded. All ten recordings use the live-test look. Mean pixel difference from the recordings: 3.3-3.5 (agentview) and 2.0-2.8 (wrist) of 255.
- Training: 7,344 updates at batch size 64, none skipped, to step 10,844 (28.5 passes over the data).
- Selection tests on ten other starts, in order: 1, 4, 5, 7, 8, 7 and 9 successes. The last one chose the weights. All live episodes finished without errors. Quote 17/20, not 9/10, because the 9/10 was used for choosing.
- Saved weights: `best.pt`, step 10,300, SHA-256 `2fca531c8ca0046e6151a473113e090d6084a35de506e284c9b469dfe52c9efd`. `last.pt` allows training to continue. Both are in the saved Kaggle output, not in Git.

**The starting weights also do better than before.** The same step-3,500 weights had never succeeded in notebooks 08 and 12 (0/3 each, old look, 100 sampler steps), and now succeed in 5 of 20. The look, the sampler steps and the starts all changed, and three episodes are few, so this does not show which one helped. Gonca's comparison of the two looks can.

These results hold for the demonstrations' look and 20 sampler steps. The two-look effect on the new weights is not measured.

**Planned next:** agree with Gonca to freeze these Can weights; make score fitting use 20 sampler steps (it still uses 100); then fit logpZO and RND and collect successful calibration rollouts. Square can now be trained the same way.

## 2026-12-23 / Live tests use the demonstrations' floor, walls and lights (Büşra)

`sg_recover.demo_look` changes the floor and wall textures and the scene lights of the modern Can scene to those in the recorded `model_file`. The three recordings archived with notebook 11 use exactly this look. On their first frames, with the can at its recorded position but the robot at a random start, the mean agentview pixel difference falls from about 25 to under 4 (of 255). The wrist camera needs the exact robot pose for a fair comparison; the replay check in notebook 10 now logs both cameras.

A test in the real simulator confirms that physics states stay identical for the same seed and that the change does not leak into other environments. Live arm starts also cover the three recorded ones. All 104 local tests pass. Notebook 10 uses this look for the replay check and for all live tests, including the starting weights. Its effect on policy success is not measured yet.

Other code can use it without changes: `with demonstration_look(): environment, configuration = make_environment(...)`.

**Planned next:** start the long run. Gonca compares the same model and starts under both looks.

## 2026-12-23 / Second Kaggle smoke test passed (Büşra)

Version 2 of the private Kaggle notebook SG-10 ran for 22 minutes on two T4s and passed all five checks. Values are from its log:

- Replay: 10 of 10 demonstrations succeeded.
- Training: 1,275 updates at batch size 64, none skipped, about 253 samples/s. Eight hours would give about 417 passes over the data.
- Memory: 6.9 of 14.6 GiB at peak.
- Checkpoints: saving takes 19 s. Training reloaded the state at step 4,775 and continued to step 5,200.
- Live tests: 16 episodes without errors, about 72 s each, 0 successes. This was about six minutes of training, so it says nothing about the long run.

The simulator does not yet look like the demonstrations. Their recorded scene uses the wood-tiles floor, cream-plaster walls and two lights; robosuite 1.5.1 uses a grey floor, grey walls and one brighter light. In a local render, applying the recorded floor, walls and lights left the physics state unchanged and brought average agentview colours within about 2 of 255 of a recorded frame, compared with differences of up to 47 before. Its effect on policy success is untested.

**Planned next:** decide on the simulator appearance, then start the long run.

## 2026-12-23 / First Kaggle smoke test: replay passed, training did not start (Büşra)

On Kaggle, 10 of 10 recorded demonstrations replayed successfully in the modern simulator (median hand position error 0.3–0.5 mm). Training then stopped at startup, so GPU memory, speed, checkpoint reload and live tests were not measured. The setup cell reused the variable `parent`, which overwrote the starting-weights folder. It is now called `starting_weights`, and a new test fails if any notebook cell overwrites a value set by an earlier cell. All 100 local tests pass, and running the cells in order offline gives the right folder in both modes.

**Planned next:** repeat the smoke test on Kaggle.

## 2026-12-23 / Fast Can training: changes from Gonca's review (Büşra)

An inconclusive or crashed demonstration replay now skips the long run but still saves a report. Before, training continued after a warning. Resumable checkpoints are saved every 15 minutes instead of 60, also during a pass. Updates skipped because of fp16 overflow no longer advance the step count, warmup or averaged weights; before, they were counted as normal updates.

Notebook 10 now starts in smoke-test mode, and the long run also tests the starting weights on the confirmation starts. Five tests were added, including injected overflows and all replay outcomes. All 99 local tests passed, and the smoke sequence (train, save, reload, continue, report) passed on CPU with the reduced policy.

**Planned next:** run the smoke test on Kaggle, then the long run if it passes. Büşra handles Can training; Gonca handles the simulator and interface checks.
## Gonca / CPU Can interface diagnostic prepared

Added a standalone notebook 11 for the agreed simulator/interface task. It requires only the prepared Dataset and CPU/Internet, produces stored-reference videos, transfers named robot/gripper/Can qpos and qvel, checks start position/orientation/finger/object fields and records grasp contact, actual finger joints, Can height and tracking. It reuses the current absolute/world factory and contributor live-scene mapping without changing notebook 10. Source, runtime, errors, plots, videos, CSV/JSONL and a final inventory are archived before optional preview. No verdict launches model training.

Local validation covers numerical start checks, quaternion equivalence, named velocity widths, partial-error report export, controller/source parity and report ZIP creation despite missing setup/input. Initial local checks caught and corrected a syntax typo and supplied an IPython display stub for the non-Jupyter archive fixture. Real human replay/rendering remains pending on Kaggle; no policy improvement is claimed.

## 2026-12-23 / Fast Can training notebook with live tests (Büşra)

Built notebook 10 after the notebook 08 result (0/3 live before and after). It replays recorded demonstrations to test the simulator, then trains Can from the step-3,500 weights at the official batch size with images held in GPU memory, while the second GPU runs live episodes. Weights are selected by live success and confirmed on separate starts. Reasons and settings are in [decision 0005](../decisions/0005-fast-can-training.md).

New code: `src/sg_recover/fast_policy.py`, `src/sg_recover/live_rollout.py`, `scripts/train_can_fast.py`, `scripts/live_evaluator.py`, `scripts/replay_demonstrations.py` and the notebook builder. All 94 local tests passed, and the scripts ran end to end on CPU with scripted demonstrations in the real simulator ([validation](validation/2026-12-23-fast-can-local-validation/README.md)). That run led to three fixes: hand-to-can distance no longer decides between unsuccessful snapshots, earlier passes over the data are counted, and one overflowed batch no longer ends a run.

Nothing has run on a GPU. **Planned next:** run notebook 10 on Kaggle. Square training and score fitting wait for a Can policy that succeeds.

## 2026-12-21 / logpZO and RND score models (Büşra)

Ported the FAIL-Detect score models from the pinned commit's `UQ_baselines` and `eval_load_baseline.py`: logpZO (flow matching from policy observation features to N(0, I), scored as ||O + v(O, 0)||²) and RND (frozen random U-Net target and trained predictor over observation and normalized action chunk, scored as the sum of per-step L2 distances). Added policy-feature extraction matching upstream `save_data.py`, a seeded build, bundles bound to the policy checkpoint hash, and `FrozenScoreModels`, which implements the engine's `Models` contract for live recovery.

`scripts/train_score_models.py` verifies policy/data/split/source hashes, extracts fp32 features for all fit and validation windows, fits both scores on fit windows only (upstream Adam 1e-4, batch 128, 200 epochs, plus fp16 autocast), and records per-epoch held-out losses, score distributions and sanity AUROCs (shuffled features; mismatched observation/action pairs). Notebook 09 runs Can and Square on two GPUs at once and exports a small report; score weights stay in the saved output. Choices are recorded in [decision 0004](../decisions/0004-score-model-fitting.md) and [score models](../../experiments/3_scores/guides/SCORE_MODELS.md).

Eight new tests check padding against the verbatim upstream function, both score reductions, frozen RND targets, learning on structured data, bundle round trips and policy-hash refusal, the `Models` adapter (seeded sampling, `global_eps` reset, encoding reuse, batch-independent scores), AUROC and identity verification. They skip without torch, so core CI is unchanged. All 77 local tests passed on Python 3.14 with CPU torch 2.16. Two first-run failures were test defects (an encoding counted during setup; pure-noise data with nothing to learn) and were fixed in the tests. A CPU smoke run of the training loop, held-out losses, scoring and figures passed on synthetic data. GPU fitting, real-feature results, calibration and detection accuracy are pending.

## 2026-12-18 UTC run / Can extension completed and published evidence imported

Imported 243 original evidence files from run `20261218T205342700319Z`, verified all 242 small-file inventory hashes/sizes and retained the complete raw ZIP privately. Preserved 64 PNGs, 12 SVGs, all six videos, source/license, numerical records and process logs without filtering. Independently checked raw physical metrics, source/config/normalizer identities, serialized continuation digests, all stage learning rates and complete episode logs. The first 1,000 optimizer CSV records exactly match the parent; all three canonical update/window logs contain 3,500 updates.

The stage completed 2,500 additional updates, selecting global step 3,500. Matched recorded validation position error fell 4.78 to 3.22 cm and rotation error 11.28 to 7.95 degrees. Both original and extended policies completed three matched 400-step live trials with no task success. Documented offline improvement separately from unchanged manipulation success, and kept the scene/control/grasp diagnosis gate open. No recovery benchmark or further training was launched.

Updated the main README, status, overview, report index and notebook guide with current measured results. Weight metadata records approximately 5.56 GB of new best/last payload outside the ZIP; actual weight bytes remain in the saved Kaggle output and were not verified locally. Original source data/model identities and raw archive bytes remain preserved.


## 2026-12-18 / Integrated Can continuation and paired comparison notebook

Implemented a single standalone notebook for parent/source/runtime verification, full Can state restore, explicit stage-local schedule, exact serialized next-update gate, bounded continuation, recorded before/after action diagnostics, and three matched live trials per policy with all six videos. The pinned original trainer/data/normalizer sources retain their original hashes; a separate wrapper records parent/new identities and preserves optimizer moments, EMA age, scaler and random streams. The inherited display-only training camera flip is corrected in the stage preview without changing training data.

Added single-task artifact eligibility and explicit paused-stage evaluation while retaining the default strict completed-stage behavior. Checkpoints are atomic with disk guards; canonical update/window records flush incrementally. Report/ZIP refreshes occur at phase boundaries, plotting errors are isolated, final process-log hashes are refreshed and optional previews occur after archival. New best/last weights remain outside the small ZIP in the saved output. Optional paused-stage continuation requires exact metadata and serialization-certificate identities.

Local tests cover schedule/config invariants, distinct panels, pairing, checkpoint eligibility, archive byte retention/exclusion, partial reports and actual subprocess orchestration with explicit replacement child fixtures. The initial archive test fixture assumed LF on Windows; writing fixture bytes fixed the cross-platform assertion. These are local implementation checks, not GPU learning or robot results. All 69 local tests passed, including real orchestration with replacement child fixtures. The new integrated GPU run is pending.

## 2026-12-18 / Full diagnostic archive verified and intervention specified

Imported all 71 report files from saved run `20261218T151556455989Z`, retained the original ZIP privately and recorded original/published hashes. Verified executed source/upstream and fit-normalizer identities, all 24 prediction shapes/finiteness, and independently recomputed physical position/rotation/sign metrics from raw predictions. Saved-run values agree with the earlier notebook's rounded displays; repeated windows/seeds are not new independent evidence.

Derived per-window records and plots. Can validation demo_66 averages 8.87 cm position error, while fit demo_72 averages 8.55 cm. Square's 21/64 wrong validation command signs occur in two windows and vary across stochastic draws. Specified a Can-only, at-most-2,500-update proposed extension, explicit stage schedule/state continuation and before/after evaluation gates. The original schedule ended at zero learning rate; existing strict resume cannot be bypassed by editing max_steps. This is a planned experiment, not an implemented or executed new training stage. No source code changed in this import.

## 2026-12-18 / Recorded-observation diagnostic executed

Preserved the supplied `sg-07-org.ipynb` unchanged, decoded 16 embedded PNG figures and extracted the displayed summary and full displayed executed-offset table. All 24 predictions completed on Tesla T4 with process return code zero in 194 seconds excluding setup. Checkpoint identities and normalizer gates passed. Model validation position errors are approximately 5 cm per task, better than a fit-only constant reference; Square validation command-sign agreement is 67.1875%. Previous-demonstrator-target persistence has lower errors on these selected windows.

Inspected aggregate/horizon plots and individual action plots, including a delayed Square closing-command transition. Can correctly predicts closing signs on the selected recorded validation examples, so the prior live opening-dominated behavior is not evidence of universal inability to close. Archived the bounded interpretation and correlated-sample limitations. The owner is saving the output version; the full report ZIP remains pending import. No new training or simulation was launched during this review.

## 2026-12-18 / Full alignment report imported and bounded policy diagnosis prepared

Imported all 84 files from saved run `20261217T203010090665Z`, preserving original/published identities and the private original ZIP. This differs from the earlier executed notebook run and repeats the same seeds; do not treat it as additional independent evidence. Verified runtime runner/adapter and pinned source hashes. Derived per-step position/gripper summaries and plots. Can's positive raw gripper command appeared on 2/400 steps; tracking differences include transient motion and do not independently prove a controller defect.

Implemented CPU-testable physical action metrics and a single self-contained GPU notebook for 24 frozen predictions on distinct recorded fit/validation trajectories. It verifies fit-only normalizer consistency, records two seeded predictions per window and compares simple diagnostic references. It exports all action errors, class counts, tables, source identities, camera/action plots and HTML/Markdown reports, with ZIP creation before optional preview. No training, simulator or score fitting is launched by this diagnostic.

The graph index does not cover this project; relevant code was inspected directly. The first local test invocation lacked the required src import path; rerunning with the normal project PYTHONPATH passed all 60 tests. Actual GPU execution of the new diagnostic remains pending; no manipulation fix or convergence claim is made.

## 2026-12-17 / Corrected camera pilot completed without manipulation success

Preserved the owner's executed notebook byte-for-byte and extracted five PNG figures and two MP4 clips with hashes. Both tasks completed 400 steps and 50 plans with no cell errors: Can 0/1 and Square 0/1 on seed 21001. The embedded implementation includes the image-row correction. Inspected nine frames per clip; no completed transfer/placement is visible. The notebook created its small report ZIP, but that separate full record has not yet been supplied.

Recorded a bounded baseline diagnosis plan: frozen-policy errors on recorded observations, physical component metrics, fit-only reference predictors, interface/scene audit and decision gates for any continuation. The initial 1,000-update budget is not convergence evidence. No new training, diagnostic inference, calibration or recovery experiment was executed during this review. Existing source code is unchanged.

## 2026-12-16 / Square pilot complete and RGB row convention corrected

Imported the completed 91-file Square report: three 400-step trials, 50 plans each, no success. Verified source identities and the recorded loaded model hash; inspected the silent 20.05-second video and reference/live images. CUDA inference and Mesa llvmpipe rendering are distinct workloads.

Found an image-convention defect from both original source and scene evidence: robomimic reverses RGB rows before dataset storage, while the raw modern simulator observations had been passed to the policy without that reversal. Corrected the live adapter once, pinned the raw renderer convention, preserved dataset/model weights and removed an incorrect HDF5 display flip. The actual policy inputs, not just previews, now match the intended row convention. Added a regression for row markers and already-oriented inputs. Prepared a one-seed-per-task alignment pilot to measure the effect; no corrected GPU episode was launched locally.

## 2026-12-16 / Saved-version logs confirm report and preview failures

Read the supplied batch-version log for run `20261216T182402579445Z`. It establishes Can 0/3 at 400 steps per trial, the negative-yerr report error and a subsequent Video filename-only TypeError that stopped Papermill before ZIP creation. This is a different run from the partial interactive export; duplicate seeds are not extra independent observations. Reconstructed only the console-supported outcome/progress records and preserved the original log.

Replaced the failing video constructor with guarded embedded HTML, moved ZIP generation ahead of optional displays, and added notebook-flow regressions. Added an explicit task selector and generated a Square-only follow-up without retraining or repeating Can. No cloud/GPU job was started during these fixes. Actual video/state artifacts still need recovery; the corrected GPU follow-up is unexecuted.

## 2026-12-16 / Partial pilot evidence and zero-success plot regression

Preserved the supplied SG-05 export unchanged. Its stream shows both pose holds passed, two completed unsuccessful Can episodes and part of a third. The terminal pilot error is absent; the later report-download exception belongs to the current session and must not be substituted as the pilot failure cause.

Independently reproduced a Wilson-roundoff plotting bug at 0/3: a tiny positive lower bound generated negative Matplotlib yerr. Corrected the interval/plot distances and added an end-to-end zero-success rendering regression. Separated CPU-only report rendering from the CUDA episode runner, enabling repair from preserved records without rerunning models. Actual saved-version terminal logs and remaining artifacts are still needed. No new GPU work was started.

## 2026-12-16 / Saved-policy rollout pilot prepared

Added notebook 05 to consume the prepared Dataset and saved training output directly, without downloading or copying large model files. It preserves the original source manifest/license, verifies both best checkpoint digests and training data identities, and loads frozen policies after a separate combined-runtime camera/controller pose-hold gate.

Implemented a live two-observation history, upstream-aligned eight-action execution, bounded episode loop, success/termination recording, incremental action/plan logs, controller/renderer records, descriptive tables/intervals and sample videos. Tests cover history timing, execution indices, budgets, success mid-chunk, invalid inputs, controller configuration, missing actual weights and partial-run denominators. The codebase graph does not index this project; relevant source files were inspected directly.

The modern GPU/NumPy simulator combination and actual policy rollouts have not yet executed. This is a prepared operational pilot, not measured robot success or recovery performance.

## 2026-12-16 / Initial training completed for Can and Square

Imported the latest 103-file report archive. Verified both 1,000-row canonical training histories, completed-stage manifests, exact serialized continuation digest matches and executed source identities. Preserved 18 PNG and eight SVG outputs with original/published inventories. Actual checkpoint weights are excluded from the report ZIP; recorded metadata lists four files totaling approximately 11.12 GB. These must remain in durable saved cloud outputs, outside Git. Closed-loop manipulation success has not yet been evaluated.

## 2026-12-16 / Executed notebook evidence and project overview

Preserved the supplied 2.32 MB executed notebook byte-for-byte, extracted its 17 PNG outputs without modifying image bytes and recorded per-file provenance. The displayed later run completed Can's initial 1,000-step stage and stopped Square at step 250 due to checkpoint storage requirements. The earlier report ZIP belongs to a different failed run; documented differences between notebook displays, complete metric artifacts and actual model weights.

Added an English overview of the research question, generative-policy/scoring/calibration/recovery pipeline, approximately 40% scope estimate, remaining validation and experiment stages. No task-success rate or recovery benefit is inferred from offline flow loss. Trained weights and the later full report remain external artifacts to locate and verify.

## 2026-12-16 / First GPU attempt and restore-device correction

Imported the supplied 61-file training report, including five PNG figures and one SVG. Verified pinned upstream source hashes, executed project source snapshots and Dataset identities. Kept the complete raw archive privately and documented the publication filtering of unrelated host-package-list lines in two logs.

The full 278M-parameter model executed on Tesla T4. The retained Can history contains one optimizer step; the serialized continuation failed after reloading CPU-mapped normalizer parameters, before Square training or validation. Corrected restore placement for the complete policy/EMA, added a tensor-device invariant and placement report, and made one-point dashboards visible. Original result files and images were not altered. The corrected GPU continuation remains unverified.

## 2026-12-16 / Combined initial GPU training workflow

Imported the owner's successful five-file real training-input audit. Verified the executed implementation hash, source data identities, normalizer split records and sample membership. Can has 17,470 fit / 4,337 validation windows; Square has 22,974 / 5,780. Rotation roundtrip errors are below 1.7e-7 rad. Preserved raw evidence and its inventory.

Prepared notebook 04 to combine input/hash checks, dependency/source bootstrap, the original full image policy, actual optimizer/checkpoint-resume verification, an initial 1,000-update training stage per task and report export. Added step-by-step metrics, fixed-noise held-out diagnostics, dataset/camera/action figures, PNG/SVG dashboards, CSV/JSON and Markdown/embedded-image HTML reports. Last checkpoints retain continuation state; best checkpoints retain EMA evaluation weights. Source/config/runtime/data/split identities and checkpoint hashes protect continuation. GPU 0 is used; no multi-GPU claim is made.

Added fit-only moment statistics for normalizer metadata. Corrected the preparation audit's legacy metadata assumption: the official converter overwrites actions but retains delta-controller environment metadata. A strict selected-official-member provenance guard and regression test cover this exception without rewriting raw HDF5.

All 44 local tests passed, including schema/provenance, streaming inputs, scheduler continuation and real report/figure export. Notebook/source syntax and local documentation links passed. No local Torch/CUDA runtime was available: the new full-policy training entry point, dependency combination and on-GPU continuation test are prepared but not yet executed. No training, convergence or manipulation success is reported in this entry.

## 2026-12-16 / Cloud evidence and streaming model inputs

Inspected the supplied 22-file Kaggle environment archive. Both Dataset checks and both 100-step simulator tests passed. Preserved original evidence, source archive digest and per-file hashes in the dated report directory.

Implemented direct HDF5 window reads with endpoint padding, two camera observations, 7D/10D absolute-action conversion and the upstream-aligned execution slice. Fit normalizers use only training trajectories; validation never contributes statistics. Added seven tests covering rotations including pi, row ordering, execution alignment, padding/image order, leakage, invalid rotations/splits, complete fixture audits and saved failures.

Notebook 03 embeds the implementation, audits both real tasks on CPU and creates a downloadable report ZIP. Local checks are complete; real-data execution is pending. Full encoder/flow-network GPU training and checkpoint resume remain pending. No trained-policy result is claimed.

## 2026-12-15 / 01 - From proposal to a working core

**Starting state:** the desktop project contained a proposal PDF and a LaTeX ZIP, without implementation code or trained models.

**Work:** preserve the source, define a 12-stage roadmap and draft protocol, pin official FAIL-Detect, and implement the finite-sample-corrected band, seven methods, checkpoint/rewind logic, failure-aware selection and statistics. Correct action execution to the upstream `[1:9]` slice.

**Validation:** 19 tests passed in both the development and desktop copies. A 175-episode synthetic run covered five conditions, five seeds and seven methods. The desktop snapshot matched its file hashes.

**Limits/failures:** the fixture is not MuJoCo; real logpZO/RND models are not connected. An early desktop test ran before environment creation finished and could not import NumPy; all tests passed once setup completed. No research success claim was drawn from synthetic outcomes.

**Source:** official commit `b758e55f7c0c988188f2e4876ffc03ae8a3c30ed`; details in `UPSTREAM_AUDIT.md`.

## 2026-12-15 / 02 - Persistent records and Git preparation

**Request:** preserve project work with explanations, reports and README files for GitHub.

**Work:** add changelog, contribution/recording rules, technical decisions, CI and line-ending attributes. Separate small versioned evidence from large local artifacts. Initially suggest `sg-recover` as a name; the user later selects `SG-Recover_ROBOTIC` for GitHub.

**Environment findings:** Docker's Linux engine was not running. The sandbox WSL query was denied; an authorized retry found an installed Ubuntu-24.04 distribution. No GitHub upload was claimed at this stage.

## 2026-12-15 / 03 - Linux simulator setup

**Findings:** WSL exposed Python 3.12.3 and the RTX 4070 Laptop GPU. Initial venv creation failed because ensurepip was missing. Install `python3.12-venv`, `libosmesa6` and `libglfw3`, preserving apt logs. Add compiler/Python headers for the evdev build.

**Environment choice:** venv creation on `/mnt/c` was slow. Stop that attempt and use `~/.local/share/sg-recover/venv-sim` on ext4. Record commands, exit codes, package versions and requirement/wheel hashes. Modern compatibility checks are not an exact legacy reproduction.

**Download diagnostics:** the 152 MB robosuite wheel was slow on one connection; a 1 MB probe took about 21 seconds. Stop duplicated installer/dry-run downloads, retain logs, and implement parallel ranges with official size/SHA-256 verification. Download the large NumPy/SciPy/LLVM/OpenCV/MuJoCo/Pillow dependencies using the same records. Passing local wheel paths directly avoids repeated index transfers.

**Added:** setup scripts, pinned/resolved dependencies and the real Can/Square camera/physics smoke utility. No learned policy was executed.

## 2026-12-15 / 04 - Linux validation and pose-frame correction

**Setup result:** the modern simulator environment installed successfully; the resolved package list is saved. All original 19 core tests passed in Linux/Python 3.12/NumPy 1.26.4.

**Attempts:** task constructors rejected the seed keyword. After correcting seeding, OSMesa terminated with native SIGSEGV; its exact native cause remains unresolved. EGL completed 100 steps and two cameras/task, but the initial body-frame orientation target produced approximately 9.1 cm hold drift.

**Fix:** upstream robot sensor source documented the body/site inconsistency between legacy `eef_quat` and `eef_pos`. Use `eef_quat_site` for the controller target. Policy proprioception was not changed; no policy was connected.

**Result:** the corrected EGL/site-frame check passed 100 steps and the 1 cm criterion in both tasks. Camera PNGs were visually inspected. The executed source snapshot matched its manifest SHA-256. OpenGL reported Mesa llvmpipe; GPU rendering was not claimed.

**Evidence:** `experiments/1_data/evidence/2026-12-15-simulator-validation` initially contained 34 evidence files and an inventory, including unsuccessful/diagnostic attempts. This was physical setup validation, not learned-policy performance.

## 2026-12-15 / 05 - Dataset and training readiness

Inspect only 3,998 bytes from the official 84.75-billion-byte ZIP directory. Required Can/Square PH absolute-action files total 4.61 GB uncompressed. Dataset contents and SHA-256 are not yet verified. Approximately 6.17 GB local free space does not cover the full data/CUDA/cache/checkpoint budget.

Add four bounded HTTP-transfer checks for 23 passing tests. Record the actual file sizes, resource limitations and pending model integration in the training-readiness report.

## 2026-12-15 / 06 - Cloud execution proposal

Propose GitHub for code/small reports, private Kaggle Datasets for demonstrations and saved outputs for resumable training states. Review the official session/output/GPU guidance without claiming account-specific availability. Begin with CPU runtime/metadata checks and a small single-GPU Can pilot after simulator/model compatibility passes. No cloud training has started.

## 2026-12-15 / 07 - Clean English release

Standardize authored repository text in English and rename the status/roadmap documents. Add a standalone English Kaggle preflight notebook and import guide. Preserve test results, numerical records, camera frames and captured scripts. Record narrative translation and machine-path redaction in audit manifests; keep original drafts in a private local backup.

At the owner's explicit request, prepare a clean initial release with author and committer display name Gonca, replacing the earlier draft history on main. This release records real setup checks and remaining work; it does not claim learned-policy results or completed cloud execution.

## 2026-12-15 / 08 - Actual demonstration preparation workflow

**Request:** explain where the demonstrations are stored and how to obtain them on Kaggle.

**Implementation:** add a bounded HTTP Range ZIP source, streaming extraction of only the two PH absolute-action members, CRC/length verification, computed SHA-256, free-space checks and completed-file reuse. Preserve invalid existing final files. Audit task metadata, all trajectory action/observation shapes and success reward evidence. Write deterministic 160/40 trajectory lists only after a passing audit; do not alter the HDF5 data or masks.

**Kaggle artifact:** add a self-contained English CPU notebook that prepares `/kaggle/working/sg-recover-dataset`, records implementation provenance and explains saved-output-to-private-Dataset creation. GPU work and model training are absent. The implementation is regenerated from the library using `scripts/build_data_notebook.py`.

**Validation:** 33 tests passed, including streaming selection, no full-response consumption, CRC rejection, existing-file preservation, disk guard, task/schema checks, split separation and verified restart reuse. A live probe transferred 12,389 bytes and checked 64-byte HDF5 headers for both real members. Full-file extraction and schema validation on Kaggle remain pending.


## Physical timing v2 and short presentation-demo preparation — Gonca

Replay inspection reported ineffective four-step gripper opening and held-object displacement at step 48. Separated object onset (24) from gripper onset (48), extended the gripper override to eight commands, and prepared separate 70-episode comparison / 72-episode parameter reruns with original starts and immutable protocol identities. Existing component-probe defaults remain compatible. No archived results were changed and no GPU rerun was executed locally. The latest received notebook-17 report still represents an input gate failure, not completed comparison evidence. Added a short silent qualitative demo exporter, retaining first/last frames, explicit speed and provenance; a synthetic encoding fixture passed, but no final robot clip has been exported. Do not merge PR 3; prepare replacement review from gonca/recovery-integration. See [timing revision](../../experiments/5_comparison/guides/TIMING_REVISION.md) and demo plan.
