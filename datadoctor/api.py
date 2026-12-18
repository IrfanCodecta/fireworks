"""Data doctor seam for the service: cached checks, new dataset versions,
routes and the agent tool output.

service.py wires:
    routes:  out = datadoctor.api.route(st, method, parts, body, query, by)   (NotImplemented when not ours)
    upload:  create_dataset() attaches summary(); the upload_dataset tool adds tool_check() / tool_doctor()
    runs:    require_runnable() before a run or plan starts; version_of() lets a plan start on a fixed version
and tick.py calls tick(store, budget).

Routes (under /api/apps/<id>/service/):
    GET  datasets/<id>/doctor?max_seq_len=&base_model=   full check
    POST datasets/<id>/doctor/fix {fix, max_seq_len?}     new version without the flagged rows
    GET  datasets/<id>/grow                               latest writing job for the dataset
    POST datasets/<id>/grow/estimate {n, seed_rows?}      cost before writing (free)
    POST datasets/<id>/grow {n, seed_rows?, max_cost_usd?} start writing (billed per token)
    GET  grow/<job>  /  POST grow/<job>/review {actions}  /  POST grow/<job>/apply  /  POST grow/<job>/cancel
"""
from __future__ import annotations

import re

import lab

from . import checks, grow

CACHE = "doctor/checks"


def get_dataset(st: lab.Store, dataset_id: str) -> dict:
    if not re.fullmatch(r"ds_[0-9a-f]{10}", str(dataset_id or "")):
        raise lab.LabError("No such dataset.", 404)
    ds = st.read(f"datasets/{dataset_id}.json")
    if not ds:
        raise lab.LabError("No such dataset.", 404)
    return ds


def analysis_for(st: lab.Store, ds: dict) -> dict:
    """The dataset's analysis, computed once per content (sha256) and checks version."""
    cached = st.read(f"{CACHE}/{ds['id']}.json")
    if cached and cached.get("sha256") == ds.get("sha256") and cached.get("version") == checks.CHECKS_VERSION:
        return cached
    analysis = checks.analyze(ds)
    st.write(f"{CACHE}/{ds['id']}.json", analysis)
    return analysis


def lineage(st: lab.Store, ds: dict) -> list[str]:
    """This dataset's id and its ancestors' (fixes and grown versions keep parent_id)."""
    ids, seen = [], set()
    while ds and ds["id"] not in seen:
        seen.add(ds["id"])
        ids.append(ds["id"])
        parent = ds.get("parent_id")
        ds = st.read(f"datasets/{parent}.json") if parent else None
    return ids


def history(st: lab.Store, ds: dict) -> list[dict]:
    """Verdicts of finished runs on this data or an earlier version of it, newest first."""
    ids = set(lineage(st, ds))
    out = []
    for name in st.list("runs"):
        if not name.endswith(".json") or name.count(".") != 1:
            continue
        run = st.read(f"runs/{name}") or {}
        if run.get("dataset_id") not in ids or run.get("status") not in ("completed", "stopped"):
            continue
        verdict = getattr(lab, "training_health", None)  # the run-feedback code owns it; absent means no history
        health = (verdict(run) if verdict else None) or {}
        out.append({"label": run.get("label"), "created_at": run.get("created_at"), "pattern": health.get("pattern"),
                    "plateau_step": health.get("plateau_step"), "steps_per_epoch": (run.get("estimate") or {}).get("steps_per_epoch")})
    return sorted(out, key=lambda h: h.get("created_at") or 0, reverse=True)


def training_context(st: lab.Store, base_model: str | None) -> int | None:
    if not base_model:
        return None
    import runner  # app root; the service and tick already load it
    info = runner.model_info(st, base_model) or {}
    return info.get("training_context") or None


def check(st: lab.Store, ds: dict, max_seq_len=None, base_model: str | None = None, examples: bool = True) -> dict:
    max_len = _int_or_none(max_seq_len)
    out = checks.report(ds, analysis_for(st, ds), max_len, training_context(st, base_model), history(st, ds), examples=examples)
    jobs = grow.jobs_for(st, ds["id"])
    out |= {"dataset_id": ds["id"], "dataset_name": ds["name"], "version": ds.get("version", 1), "parent_id": ds.get("parent_id"),
            "changes": ds.get("changes") or [], "growth": grow.view(jobs[0]) if jobs else None}
    return out


def summary(st: lab.Store, ds: dict, compute: bool = True) -> dict | None:
    """Headline for lists (the app's state, agent status). None when the
    analysis isn't cached and compute is False."""
    cached = st.read(f"{CACHE}/{ds['id']}.json")
    fresh = cached and cached.get("sha256") == ds.get("sha256") and cached.get("version") == checks.CHECKS_VERSION
    if not fresh and not compute:
        return None
    r = checks.report(ds, cached if fresh else analysis_for(st, ds), examples=False)
    return {"headline": r["headline"], "blocking": r["blocking"], "issues": sum(1 for f in r["findings"] if f["severity"] != "info"),
            "ok": r["ok"], "version": ds.get("version", 1), "parent_id": ds.get("parent_id")}


def summaries(st: lab.Store, datasets: list[dict], compute_budget: int = 1) -> dict[str, dict | None]:
    """Summaries for the state listing; computes at most compute_budget
    missing analyses per call so a list of big datasets never stalls it."""
    out = {}
    for ds in datasets:
        got = summary(st, ds, compute=False)
        if got is None and compute_budget > 0:
            compute_budget -= 1
            got = summary(st, ds, compute=True)
        out[ds["id"]] = got
    return out


def require_runnable(st: lab.Store, dataset_id: str, max_seq_len=None) -> None:
    """Refuse to train on a dataset with a blocking problem (empty, broken
    rows, held-out leakage, nothing short enough to train on)."""
    ds = get_dataset(st, dataset_id)
    r = checks.report(ds, analysis_for(st, ds), _int_or_none(max_seq_len), examples=False)
    blocks = [f for f in r["findings"] if f["severity"] == "block"]
    if blocks:
        fixes = "; ".join(f"{f['title']} (fix: {f['fixes'][0]['id']})" if f["fixes"] else f["title"] for f in blocks)
        raise lab.LabError(f"The data check found problems that would spoil this run: {fixes}. Fix them in Fireworks Lab "
                           "(the dataset's Data check), which saves a fixed version, then start again.", 409)


def version_of(st: lab.Store, dataset_id: str, original_id: str) -> dict:
    """A dataset that is the original or a later version of it (for starting a plan on a fixed version)."""
    ds = get_dataset(st, dataset_id)
    if original_id not in lineage(st, ds):
        raise lab.LabError("That dataset is not a version of this plan's dataset.", 409)
    return ds


def _int_or_none(value):
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        raise lab.LabError(f"max_seq_len must be a whole number (got {str(value)[:40]!r}).") from None


# ---------------------------------------------------------------- new versions

def save_version(st: lab.Store, parent: dict, train: list, held: list, change: dict, by: dict) -> dict:
    """A new dataset with the parent's name, split share and lineage; the
    parent is never modified. change: {fix, text, ...} for the audit."""
    root = parent.get("root_name") or parent["name"]
    number = _next_version(st, parent)
    ds = lab.build_dataset(f"{root} · version {number}"[:80], train, [], parent.get("eval_fraction", 0.1), by,
                           f"data check of {parent['id']}: {change['text']}", held=held)
    ds |= {"parent_id": parent["id"], "root_name": root, "version": number,
           "changes": (parent.get("changes") or []) + [{"text": change["text"], "fix": change["fix"], "by": by, "at": lab.now()}]}
    for split, rows, key in (("train", parent.get("train") or [], "train_meta"), ("eval", parent.get("eval") or [], "eval_meta")):
        meta = parent.get(key)
        removed = set((change.get("removed") or {}).get(split, []))
        if meta and len(meta) == len(rows) and not change.get("added"):
            ds[key] = [m for i, m in enumerate(meta) if i not in removed]
    with st.lock():
        st.write(f"datasets/{ds['id']}.json", ds)
    st.append_audit({"action": "dataset_fixed" if change["fix"] != "grow" else "dataset_grown", "by": by, "dataset_id": ds["id"],
                     "parent_id": parent["id"], "fix": change["fix"], "change": change["text"],
                     "removed": {k: len(v) for k, v in (change.get("removed") or {}).items()}, "added": change.get("added", 0),
                     "name": ds["name"], "sha256": ds["sha256"], "counts": ds["counts"], "outcome": "created"})
    analysis_for(st, ds)
    return ds


def _next_version(st: lab.Store, parent: dict) -> int:
    """One more than the highest version in this dataset's family."""
    root_id = lineage(st, parent)[-1]
    highest = parent.get("version", 1)
    for name in st.list("datasets"):
        if name.endswith(".json") and name.count(".") == 1:
            other = st.read(f"datasets/{name}") or {}
            if other.get("parent_id") and root_id in lineage(st, other):
                highest = max(highest, other.get("version", 1))
    return highest + 1


def apply_fix(st: lab.Store, dataset_id: str, body: dict, by: dict) -> dict:
    parent = get_dataset(st, dataset_id)
    fix = str(body.get("fix") or "")
    train, held, change = checks.fix_rows(parent, analysis_for(st, parent), fix, _int_or_none(body.get("max_seq_len")))
    ds = save_version(st, parent, train, held, change, by)
    return {"dataset": lab.dataset_summary(ds) | {"check": summary(st, ds)}, "change": change["text"],
            "check": check(st, ds, body.get("max_seq_len"), body.get("base_model"))}


def apply_growth(st: lab.Store, job_id: str, by: dict) -> dict:
    if by.get("kind") != "owner":
        raise lab.LabError("Only the owner adds written examples to a dataset, on the Fireworks Lab screen.", 403)
    job = grow.load_job(st, job_id)
    if job["status"] != "review":
        raise lab.LabError("These examples are not waiting for review.", 409)
    rows = grow.accepted_rows(job)
    if not rows:
        raise lab.LabError("Accept at least one example first.", 409)
    parent = get_dataset(st, job["dataset_id"])
    change = {"fix": "grow", "text": f"Added {checks.plural(len(rows), 'written example')} ({grow.TEACHER.rsplit('/', 1)[-1]}, reviewed by you)",
              "added": len(rows), "job_id": job_id}
    ds = save_version(st, parent, list(parent["train"]) + rows, list(parent.get("eval") or []), change, by)
    grow.mark_applied(st, job_id, ds["id"])
    return {"dataset": lab.dataset_summary(ds) | {"check": summary(st, ds)}, "change": change["text"], "check": check(st, ds)}


# ---------------------------------------------------------------- routes

def route(st: lab.Store, method: str, parts: list[str], body: dict, query: dict, by: dict):
    query = {k: (v[0] if isinstance(v, list) and v else v) for k, v in (query or {}).items()}  # repeated keys arrive as lists
    if len(parts) >= 3 and parts[0] == "datasets" and parts[2] in ("doctor", "grow"):
        ds = get_dataset(st, parts[1])
        tail = parts[2:]
        if method == "GET" and tail == ["doctor"]:
            return check(st, ds, query.get("max_seq_len"), query.get("base_model"))
        if method == "POST" and tail == ["doctor", "fix"]:
            return apply_fix(st, ds["id"], body, by)
        if method == "GET" and tail == ["grow"]:
            jobs = grow.jobs_for(st, ds["id"])
            return {"job": grow.view(jobs[0]) if jobs else None}
        if method == "POST" and tail == ["grow", "estimate"]:
            return grow.estimate(ds, body.get("n", 5), body.get("seed_rows"))
        if method == "POST" and tail == ["grow"]:
            return {"job": grow.view(grow.start(st, ds, body, by))}
    if len(parts) >= 2 and parts[0] == "grow":
        if method == "GET" and len(parts) == 2:
            return {"job": grow.view(grow.load_job(st, parts[1]))}
        if method == "POST" and len(parts) == 3 and parts[2] == "review":
            return {"job": grow.view(grow.review(st, parts[1], body, by))}
        if method == "POST" and len(parts) == 3 and parts[2] == "apply":
            return apply_growth(st, parts[1], by)
        if method == "POST" and len(parts) == 3 and parts[2] == "cancel":
            return {"job": grow.view(grow.cancel(st, parts[1], by))}
    return NotImplemented


def tick(st: lab.Store, budget: float) -> list[str]:
    return grow.tick(st, budget_s=budget, analysis_for=lambda ds: analysis_for(st, ds))


# ---------------------------------------------------------------- agent tool output

def tool_check(st: lab.Store, ds: dict, max_seq_len=None, base_model=None) -> dict:
    """The check as agents see it: plain lines, fix ids, two short examples per finding."""
    r = check(st, ds, max_seq_len, base_model)
    for f in r["findings"]:
        f["examples"] = f["examples"][:2]
    growth = r.get("growth")
    if growth:
        r["growth"] = {k: growth.get(k) for k in ("id", "status", "status_detail", "n", "spent_usd", "max_cost_usd", "counts", "dataset_version_id")}
    r["how_to_fix"] = ("Fixes never edit this dataset: upload_dataset {dataset_id, fix: '<fix id>'} saves a new version without the "
                       "flagged rows (fix ids are in findings[].fixes; kind 'setting' means change the run setting instead, kind 'grow' "
                       "means write more examples). Blocking findings stop runs from starting until fixed.")
    return r


def tool_doctor(st: lab.Store, args: dict, by: dict) -> dict:
    """upload_dataset with dataset_id: check it, apply a fix, or write more examples."""
    ds = get_dataset(st, args.get("dataset_id"))
    if args.get("fix"):
        out = apply_fix(st, ds["id"], {"fix": args["fix"], "max_seq_len": args.get("max_seq_len")}, by)
        return {"dataset": out["dataset"], "change": out["change"], "data_check": tool_check(st, get_dataset(st, out["dataset"]["id"]), args.get("max_seq_len"))}
    if isinstance(args.get("grow"), dict):
        g = args["grow"]
        if g.get("estimate_only"):
            return {"grow_estimate": grow.estimate(ds, g.get("n", 5), g.get("seed_rows"))}
        job = grow.start(st, ds, g, by)
        return {"grow": grow.view(job) | {"rows": []},
                "note": "Writing runs in the background within a minute or two. The owner reviews every written example in Fireworks Lab "
                        "(accept, edit or reject) and adds the accepted ones as a new dataset version; nothing trains on them before."}
    return {"dataset": lab.dataset_summary(ds), "data_check": tool_check(st, ds, args.get("max_seq_len"), args.get("base_model"))}
