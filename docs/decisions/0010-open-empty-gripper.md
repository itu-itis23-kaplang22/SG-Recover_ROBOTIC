# Decision 0010: open an empty gripper while going back (follow-up experiment)

Date: December 28, 2026. Status: agreed by Büşra; Gonca has not reviewed it yet. No result of this experiment was known when this was written.

## Finding

The original rewind keeps the last gripper command, so that a held object is not released. After a missed grasp or a drop, the arm therefore returns with a closed, empty gripper. In the first two completed runs, SG-19 (starts 60000-60004) and SG-20 (starts 50000-50004), the alarm was still on at the second check after

- 201 of 201 rewinds that ended with a closed, empty gripper,
- 2 of 100 rewinds that ended with an open gripper,
- 0 of 2 rewinds that ended with the can still held.

The second rewind then follows at once and the limit of two ends the episode. Only 2 of 118 SG-19 episodes with a rewind (early abort not counted) succeeded. Under these conditions a comparison of action choices says little, because the robot gets almost no real second attempt.

## Follow-up rule

During a rewind, a gripper that is commanded closed but is narrower than 3 cm holds nothing. It is opened for the rest of that rewind. A real robot can measure this with its own fingers. In the recorded runs, the fingers were at least 3.9 cm apart around the can and below 0.3 cm when closed and empty. Everything else stays the same: policy, scores, alarm, path, limits and budget.

In the simulator, the empty gripper opened from 0.1 to 7.9 cm in two replayed runs, and a held can was not released.

## Experiment

Notebook 20, `MODE='followup'`: blind retry, random-K, SG-Recover and failure-aware; object displacement, gripper opening and nominal; starts 56035-56049, 180 episodes. The starts are split over two sessions, 56035-56042 on Colab and 56043-56049 on Kaggle. The original rule runs on the same starts in SG-21, so the two rules can be compared in pairs. No start of this range was used to find the problem, and its results had not been looked at.

This is an exploratory follow-up, planned after seeing SG-19, SG-20 and interim counts of the main run on other starts. The main comparison keeps the original rule and is reported unchanged, whatever the follow-up shows.

## Result

Added after the runs. Each method won 3 or 4 of 30 disturbed episodes and lost at most 1. See the [final comparison](../../reports/2026-12-28-can-corrected-comparison/README.md).
