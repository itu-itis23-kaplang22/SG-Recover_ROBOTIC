# Working on this repository

Authors: Büşra Şahin and Gonca Kaplan. Commits carry only their names.

- Write code comments, notebooks and documentation in English.
- Put notebooks, guides and evidence into the matching folder under `experiments/`, and update its README.
- Do not edit a generated notebook by hand. Change its builder in `scripts/notebook_builders/` and run it.
- Record changes of the method or the protocol in `docs/decisions/`.
- Report failed runs too, and keep selection, calibration and evaluation seeds separate.
- Keep datasets, weights and large videos out of Git. Record their source and SHA-256 instead.

Before pushing:

```bash
python -m unittest discover -s tests
python scripts/check_docs.py
```
