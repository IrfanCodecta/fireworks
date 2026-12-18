#!/usr/bin/env python3
"""Fireworks Lab background tick, run once a minute by the Möbius job scheduler.

Advances training runs and publications (runner), evaluations (evals) and
use-case dataset generation (usecases) and data-doctor example writing (datadoctor) from their saved state, side by side,
until ~15 s before the third minute boundary; the scheduler skips the minutes a
tick overlaps. Each part returns at once when it has nothing to do. A closed
app, a restart or a killed tick loses nothing: the next tick resumes from the
last saved state.
"""
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lab  # noqa: E402
import runner  # noqa: E402
from evals import harness as evals  # noqa: E402
from usecases import jobs as usecase_jobs  # noqa: E402
from datadoctor import api as doctor  # noqa: E402


def run_part(name, fn):
    try:
        fn()
    except Exception as exc:  # one part failing must not stop the others
        print(f"{name}: {type(exc).__name__}", file=sys.stderr)


if __name__ == "__main__":
    app_id = sys.argv[1]
    os.environ.setdefault("APP_ID", app_id)
    store = lab.Store(Path(os.environ.get("DATA_DIR", "/data")) / "apps" / app_id)
    now = time.time()
    budget = max(30.0, (int(now // 60) + 3) * 60 - 15 - now)
    parts = [
        ("runner", lambda: runner.Runner(store).tick(budget=budget)),
        ("evals", lambda: evals.tick(store, budget=budget)),
        ("usecases", lambda: usecase_jobs.tick(store, budget_s=budget)),
        ("datadoctor", lambda: doctor.tick(store, budget)),
    ]
    threads = [threading.Thread(target=run_part, args=part) for part in parts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
