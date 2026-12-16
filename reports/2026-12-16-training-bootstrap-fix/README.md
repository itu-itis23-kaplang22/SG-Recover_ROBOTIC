# Training dependency bootstrap correction

The owner supplied the installation log after enabling a GPU. Dependency resolution reached robomimic 0.2.0 but failed building egl_probe 1.0.2. The log confirms the package-build failure; it does not include a native diagnostic or the CMake version, so its underlying cause is not established from this output alone. No optimizer updates are shown.

An upstream [robomimic issue](https://github.com/ARISE-Initiative/robomimic/issues/323) documents egl_probe build failure with CMake 4 and a CMake 3 workaround. The corrected notebook installs CMake 3.31.6, setuptools 80.9.0 and wheel 0.45.1 into the isolated training environment, selects CMake's native binary explicitly, records its version and builds egl_probe with verbose output and build isolation disabled before installing robomimic. Protected CUDA/Torch constraints remain in place.

The setup cell can reuse its existing virtual environment after an interrupted dependency installation. Notebook syntax and local links were checked; the corrected native build has not yet executed on the user's Kaggle instance. Subsequent failure requires the newly captured native diagnostics rather than assuming the same cause.
