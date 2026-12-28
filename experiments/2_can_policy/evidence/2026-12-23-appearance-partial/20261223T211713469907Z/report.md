# Paired current versus recorded Can appearance

{
  "kind": "paired_can_appearance_diagnostic",
  "status": "incomplete_or_control_mismatch",
  "returncodes": {
    "current": 0,
    "recorded": 1
  },
  "nonvisual_xml_matches": false,
  "replay_state_traces_match": false,
  "rows": [
    {
      "appearance": "current",
      "reference_successes": 3,
      "policy_successes": 0,
      "completed_policy_episodes": 3,
      "grasped_episodes": 0,
      "position_error_cm": 3.911144320130998,
      "rotation_error_deg": 6.423818222629278
    },
    {
      "appearance": "recorded",
      "reference_successes": 0,
      "policy_successes": 0,
      "completed_policy_episodes": 0,
      "grasped_episodes": 0,
      "position_error_cm": null,
      "rotation_error_deg": null
    }
  ],
  "replay_checks": [
    {
      "demo": "demo_176",
      "comparable": false,
      "passed": false,
      "steps": null,
      "max_abs_difference": null
    },
    {
      "demo": "demo_152",
      "comparable": false,
      "passed": false,
      "steps": null,
      "max_abs_difference": null
    },
    {
      "demo": "demo_35",
      "comparable": false,
      "passed": false,
      "steps": null,
      "max_abs_difference": null
    }
  ],
  "training_started": false,
  "benchmark": false,
  "limits": "Three fit starts; no causal proof beyond controlled appearance sensitivity; no final benchmark claim"
}

Checkpoint, starts, policy-noise schedule, FP32, 100-step live sampler and dynamics XML are fixed. Compare both cameras and raw actions as well as task outcomes. A visually closer image need not improve manipulation. Controls verify allowlisted XML fields and measured replay state traces; they are not a universal simulator equivalence proof. Original full outputs, predictions and videos are under each appearance folder.
