"""Run a use-case job outside the app's scheduler, as an agent, with the
agent's own Möbius token (AGENT_TOKEN) for the key vault and the web proxy.

    python3 -m usecases.cli estimate spec.json --store DIR
    python3 -m usecases.cli run JOB_ID --store DIR [--max-ticks 30]
    python3 -m usecases.cli export JOB_ID --store DIR --out DIR

spec.json is the body of POST /usecases/jobs. The store is any directory (use
a scratch one; the app's own storage belongs to its service and runner).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lab  # noqa: E402
from usecases import api, jobs  # noqa: E402

AGENT = {"kind": "agent", "chat_id": os.environ.get("MOBIUS_CHAT_ID"), "helper": True}


def _summary(st, job_id):
    view = api.get_job(st, job_id)
    keep = ("id", "status", "status_detail", "estimate", "usage", "progress", "review", "stopped_reason")
    return {k: view.get(k) for k in keep}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("estimate", "run", "export"))
    parser.add_argument("target")
    parser.add_argument("--store", required=True)
    parser.add_argument("--out")
    parser.add_argument("--max-ticks", type=int, default=30)
    args = parser.parse_args(argv)
    st = lab.Store(args.store)
    token = os.environ["AGENT_TOKEN"]
    if args.command == "estimate":
        spec = json.loads(Path(args.target).read_text("utf-8"))
        job = jobs.create_job(st, spec, AGENT)
        while job["status"] == "ingesting":
            jobs.tick(st, 50, fetcher=jobs.ProxyFetcher(token=token))
            job = jobs.load_job(st, job["id"])
        print(json.dumps(_summary(st, job["id"]), indent=1))
    elif args.command == "run":
        from fw_client import Fireworks
        client = Fireworks(token=token)
        if jobs.can_start(jobs.load_job(st, args.target)):
            jobs.start_generation(st, args.target, {}, AGENT)
        for i in range(args.max_ticks):
            jobs.tick(st, 50, client=client, fetcher=jobs.ProxyFetcher(token=token))
            job = jobs.load_job(st, args.target)
            print(f"tick {i}: {job['status']} - {job['status_detail']} - tokens {jobs._spent_tokens(job):,} ${job['usage']['cost_usd']:.4f}", flush=True)
            if job["status"] not in jobs.ACTIVE:
                break
            time.sleep(1)
        print(json.dumps(_summary(st, args.target), indent=1))
    else:
        files = api.export_jsonl(st, args.target)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for split in ("train", "eval"):
            shutil.copyfile(files[split], out / f"{split}.jsonl")
        print(json.dumps(files, indent=1))


if __name__ == "__main__":
    main()
