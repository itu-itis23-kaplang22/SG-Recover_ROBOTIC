# Offline training-input validation

All 40 local tests passed on Python 3.10.11, including seven new training-input tests. See `tests.txt` and `summary.json` for results and implementation/notebook hashes. Markdown link and notebook syntax checks also passed.

New checks cover the row-based 6D rotation convention, physical rotation roundtrips including pi, the eight-action execution offset, endpoint padding, stored image orientation, partition isolation and fit-only normalization. A small HDF5 fixture exercises complete audit output and failure persistence.

These are offline checks using fixtures, not learned-policy benchmarks. Real demonstrations remain on Kaggle. Notebook 03 must still run against them; full image-policy GPU training and resume validation are pending.
