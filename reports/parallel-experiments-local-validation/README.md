# Square pipeline and independent Can experiments: local validation

The full suite ran 179 tests: **153 passed, 26 skipped**. Ten new tests cover Square-specific object/parent lineage, named state mapping, fresh paired confirmation with errors, notebook-source contracts, missing-input archival, exact parameter values, fresh seed separation, complete/error denominators and both notebook-19 protocol modes. [Summary and source hashes](summary.json).

Notebook 17 and its underlying Can engine/comparison files were checked against the prior commit and are unchanged. No new GPU training, learned Square success, fitted Square scores/band, or parameter-ablation result is claimed.

## Limited actual simulator check

The separate local robosuite environment constructed NutAssemblySquare with the new Square appearance adapter, reset it, executed two physical steps, obtained both 84x84x3 camera streams, read SquareNut position and called the Square grasp API successfully. [Actual component record](square-component.json), [portable reproduction script](square-component.py).

This check used an import-only h5py stub for an unused data dependency in that environment. It performed **no HDF5 read**, no model inference and no absolute-controller validation. It does not replace the real-data replay gate, Kaggle training/confirmation, score fitting or calibration. Native simulator warnings and unavailable optional robot models did not prevent the limited scene check.
