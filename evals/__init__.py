"""Fireworks Lab evaluation: is the tuned model better at the job than its base?

scorers.py  automatic checks (exact, contains, regex, JSON fields, token F1, stops correctly)
judge.py    rubric templates and the pairwise LLM judge with position swapping
report.py   win/tie/loss, per-criterion scores, worst examples and the verdict line
harness.py  eval records, cost estimate and hard cap, the resumable runner tick,
            and the routes/tools the service exposes

Judge outputs are evaluation data only. They live under evals/ in app storage,
carry not_for_training, and nothing in the lab reads them into a dataset.
"""
