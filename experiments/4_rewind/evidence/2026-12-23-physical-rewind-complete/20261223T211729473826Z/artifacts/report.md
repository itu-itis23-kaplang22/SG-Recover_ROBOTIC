# Physical rewind component probe

{
  "kind": "physical_robot_only_rewind_probe",
  "status": "passed_component_probe",
  "training_started": false,
  "learned_policy_loaded": false,
  "real_detector_used": false,
  "real_calibration_used": false,
  "benchmark": false,
  "rewind_motion_steps": 30,
  "physical_control_steps": 70,
  "final_position_error_m": 0.00010647994088345362,
  "scripted_engine": {
    "steps": 80,
    "rewinds": 1,
    "rewind_steps": 30,
    "detector": "scripted third-monitor alarm; not learned logpZO"
  },
  "passed": true
}

No learned policy or detector was used. The injected alarm and constant band validate wiring only. Objects evolve physically and are never restored. No task-success or real recovery advantage is established. Workspace bounds are explicit probe settings, not a certified collision-free envelope.
