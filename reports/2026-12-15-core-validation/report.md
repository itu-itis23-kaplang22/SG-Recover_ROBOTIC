# Synthetic software integration check

**Not robot benchmark results.** No Can/Square physics, trained policy, logpZO or RND used.

| Condition | Method | Checks | Fixture success | Mean steps |
|---|---|---:|---:|---:|
| synthetic_gripper_fault | blind_retry | 5 | 0.00 | 108.0 |
| synthetic_gripper_fault | detect_stop | 5 | 0.00 | 32.0 |
| synthetic_gripper_fault | early_abort | 5 | 0.00 | 70.0 |
| synthetic_gripper_fault | failure_aware | 5 | 0.00 | 108.0 |
| synthetic_gripper_fault | policy | 5 | 1.00 | 100.0 |
| synthetic_gripper_fault | random_k | 5 | 0.00 | 108.0 |
| synthetic_gripper_fault | sg_recover | 5 | 0.00 | 108.0 |
| synthetic_initial_shift | blind_retry | 5 | 0.00 | 0.0 |
| synthetic_initial_shift | detect_stop | 5 | 0.00 | 0.0 |
| synthetic_initial_shift | early_abort | 5 | 0.00 | 0.0 |
| synthetic_initial_shift | failure_aware | 5 | 0.00 | 0.0 |
| synthetic_initial_shift | policy | 5 | 1.00 | 100.0 |
| synthetic_initial_shift | random_k | 5 | 0.00 | 0.0 |
| synthetic_initial_shift | sg_recover | 5 | 0.00 | 0.0 |
| synthetic_nominal | blind_retry | 5 | 1.00 | 100.0 |
| synthetic_nominal | detect_stop | 5 | 1.00 | 100.0 |
| synthetic_nominal | early_abort | 5 | 1.00 | 100.0 |
| synthetic_nominal | failure_aware | 5 | 1.00 | 100.0 |
| synthetic_nominal | policy | 5 | 1.00 | 100.0 |
| synthetic_nominal | random_k | 5 | 1.00 | 100.0 |
| synthetic_nominal | sg_recover | 5 | 1.00 | 100.0 |
| synthetic_object_shift | blind_retry | 5 | 0.00 | 108.0 |
| synthetic_object_shift | detect_stop | 5 | 0.00 | 32.0 |
| synthetic_object_shift | early_abort | 5 | 0.00 | 70.0 |
| synthetic_object_shift | failure_aware | 5 | 0.00 | 108.0 |
| synthetic_object_shift | policy | 5 | 1.00 | 100.0 |
| synthetic_object_shift | random_k | 5 | 0.00 | 108.0 |
| synthetic_object_shift | sg_recover | 5 | 0.00 | 108.0 |
| synthetic_persistent | blind_retry | 5 | 0.00 | 100.0 |
| synthetic_persistent | detect_stop | 5 | 0.00 | 24.0 |
| synthetic_persistent | early_abort | 5 | 0.00 | 62.0 |
| synthetic_persistent | failure_aware | 5 | 0.00 | 100.0 |
| synthetic_persistent | policy | 5 | 1.00 | 100.0 |
| synthetic_persistent | random_k | 5 | 0.00 | 100.0 |
| synthetic_persistent | sg_recover | 5 | 0.00 | 100.0 |

Values exercise the software path only and cannot support research hypotheses.
summary.json contains paired analysis exercised on the fixture outcomes.
