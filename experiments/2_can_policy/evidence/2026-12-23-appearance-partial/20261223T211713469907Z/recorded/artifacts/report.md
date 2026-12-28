# Frozen Can policy versus successful human controls

Status: **incomplete_or_unmatched_diagnostic**. Human controls: 0/3; policy successes: 0/0 completed episodes.

These are matched fit starts, not a held-out benchmark. Failed or missing starts/episodes must not be hidden in a success percentage. No optimizer, EMA update or training runs here.

Stored inputs use HDF5 RGB directly. `live_rgb` changes only the two RGB histories and preserves stored low-dimensional inputs. `live_all` also changes low-dimensional inputs. Each intervention reuses the same random seed and sampler grid. Offline action rows use repeated endpoint padding and index 1:9 for executed actions.

A change between paired image conditions is evidence of model sensitivity to the visual domain; it does not uniquely prove a camera bug. Bad stored-input predictions suggest learning/action issues; accumulated rollout error can also reflect closed-loop distribution shift.

Use checkpoint provenance, physical errors, contact/finger/height traces and reference-versus-policy videos together. No automatic decision to retrain or accept a final policy is made.
