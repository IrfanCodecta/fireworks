"""Data doctor: checks a training dataset before a run and improves it.

checks.py  deterministic, free checks (duplicates, contradictions, length
           outliers, broken rows, held-out leakage, thin coverage, size advice)
           and the pure row selection behind each one-tap fix
grow.py    optional paid "write N more examples like these" with the GLM
           teacher; written rows wait in a review queue and are never trained
           on until the owner accepts them
api.py     storage (cached analyses, new dataset versions, audit), the app
           screen's routes and the agent tool output

A fix or an accepted batch never edits a dataset: it saves a new version
(parent_id, version, changes) and the original stays as it was.
"""
