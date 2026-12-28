# Real simulator validation - December 15, 2026

**This is a setup check, not a learned-policy benchmark. No trained policy was used.**

Can and Square completed 100 control steps with two 84x84 cameras through EGL. After correcting the orientation frame, both tasks remained below the 1 cm hold-error threshold.

| Task | Body-frame target: maximum drift (m) | Site-frame target: maximum drift (m) |
|---|---:|---:|
| can | 9.106064e-02 | 5.714232e-08 |
| square | 9.106064e-02 | 5.714232e-08 |

These values come from ideal fixed-target simulation. They do not establish real-robot precision, task completion or an advantage for SG-Recover.

Active renderer: Mesa llvmpipe software rendering. NVIDIA visibility in WSL does not make this a GPU-rendering result.

## Preserved attempts

- [Seed API mismatch](attempt1-seed-api/manifest.json): task constructors rejected the seed argument.
- [OSMesa native crash](attempt2-native-crash/failure.json): SIGSEGV; the error log is retained.
- [Initial EGL/body-frame run](attempt3-body-frame/report.md): cameras/physics worked, but hold drift was about 9.1 cm.
- [Corrected EGL/site-frame run](attempt4-site-frame/report.md): 100 steps and the 1 cm criterion passed in both tasks.
- [Linux core tests](linux-core-tests.log): the original 19 tests passed.

The final executed source snapshot matches its manifest SHA-256. The body-frame run is a diagnostic attempt, not a recovery-algorithm ablation.

## Pending work

Demonstration data, legacy/modern equivalence, real model adapters, CUDA training, calibration and paired main evaluation are not complete.
