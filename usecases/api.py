"""Service seam for use cases: the app screen's routes and the agent tools.

service.py wires two things:
    routes:  if parts[:1] == ["usecases"]:
                 return usecases.api.route(st, method, parts[1:], body, query, by, create_dataset)
    tools:   usecases.api.TOOLS  (name -> handler(st, args, by, create_dataset))
and tick.py calls usecases.jobs.tick(store, budget_s) after the training runner.

`create_dataset(st, body, by)` is the lab's own dataset creator; export hands
it {name, rows, eval_rows, source} so the held-out rows stay held out.
Nothing here waits on the network: requests validate, save and return.
"""
from __future__ import annotations

import json

import lab

from . import catalog, jobs, quality

ROW_PAGE = 50


# ---------------------------------------------------------------- views

def job_view(job: dict, rows: list[dict] | None = None, sources: dict | None = None) -> dict:
    """What the screen and agents see: status in plain words, estimate, usage,
    sources read, the review summary and a few accepted samples."""
    tasks = job["plan"]["tasks"]
    verify = job["plan"]["verify_tasks"]
    view = {k: job.get(k) for k in ("id", "name", "template_id", "status", "status_detail", "created_at", "updated_at", "by",
                                     "started_by", "brief", "system_prompt", "settings", "estimate", "usage", "stopped_reason",
                                     "dataset_id", "source_errors", "approval", "exported_at", "export_stale")}
    view["usage"] = dict(job["usage"]) | {"total_tokens": jobs._spent_tokens(job)}
    view["progress"] = {
        "generation": {s: sum(1 for t in tasks if t["state"] == s) for s in ("pending", "inflight", "done", "failed", "skipped")},
        "verification": {s: sum(1 for t in verify if t["state"] == s) for s in ("pending", "inflight", "done", "failed", "skipped")},
        "pages_read": job["crawl"]["fetched"],
        "pages_skipped": job["crawl"]["skipped"][-20:],
    }
    view["can_start"] = jobs.can_start(job)
    view["events"] = job.get("events", [])[-15:]
    if sources is not None:
        view["sources"] = {"pages": [{"url": p["url"], "title": p.get("title"), "chars": len(p["text"])} for p in sources["pages"]],
                           "chunks": len(sources["chunks"])}
    if rows is not None:
        counts = jobs.review_counts(rows)
        view["review"] = counts | {"flag_labels": {k: quality.FLAG_LABELS.get(k, k) for k in counts["by_flag"]}}
        view["samples"] = [_row_view(r, None) for r in rows if r["status"] == "accepted"][:3]
    return view


def _row_view(row: dict, chunks: dict | None) -> dict:
    out = {k: row.get(k) for k in ("id", "kind", "split", "status", "flags", "messages", "metadata", "reviewed", "checks")}
    out["flags"] = [f | {"label": quality.FLAG_LABELS.get(f["code"], f["code"])} for f in row.get("flags", [])]
    if chunks is not None and row["metadata"].get("chunk_id") in chunks:
        out["source_excerpt"] = chunks[row["metadata"]["chunk_id"]]["text"][:1500]
    return out


def list_jobs(st: lab.Store) -> list[dict]:
    out = []
    for name in st.list(jobs.PREFIX):
        if name.endswith(".json") and name.count(".") == 1:
            job = st.read(f"{jobs.PREFIX}/{name}")
            if job:
                out.append({k: job.get(k) for k in ("id", "name", "template_id", "status", "status_detail", "created_at", "counts", "dataset_id")}
                           | {"cost_usd": job["usage"]["cost_usd"]})
    return sorted(out, key=lambda j: j.get("created_at") or 0, reverse=True)


def get_job(st: lab.Store, job_id: str) -> dict:
    job = jobs.load_job(st, job_id)
    return job_view(job, jobs.load_rows(st, job_id), jobs.load_sources(st, job_id))


def list_rows(st: lab.Store, job_id: str, query: dict) -> dict:
    """One page of rows for review, filtered by status, flag code, split or kind."""
    jobs.load_job(st, job_id)
    rows = jobs.load_rows(st, job_id)
    chunks = {c["id"]: c for c in jobs.load_sources(st, job_id)["chunks"]}
    status, flag, split, kind = (query.get(k) for k in ("status", "flag", "split", "kind"))
    picked = [r for r in rows
              if (not status or r["status"] == status)
              and (not flag or any(f["code"] == flag for f in r["flags"]))
              and (not split or r.get("split") == split)
              and (not kind or r["kind"] == kind)]
    offset = int(query.get("offset") or 0) if str(query.get("offset") or "0").isdigit() else 0
    limit = min(ROW_PAGE, int(query.get("limit") or ROW_PAGE)) if str(query.get("limit") or "1").isdigit() else ROW_PAGE
    return {"total": len(picked), "offset": offset, "rows": [_row_view(r, chunks) for r in picked[offset:offset + max(1, limit)]]}


# ---------------------------------------------------------------- review

def review(st: lab.Store, job_id: str, body: dict, by: dict) -> dict:
    """Apply review decisions. body.actions: [{action, row_ids | flag, messages | answer, split}]
    - accept / reject: rows by id, or every needs_review row with a flag code;
    - edit: one row; give the full messages or just the new final answer;
      checks re-run and the row counts as accepted by a person;
    - move: one row to 'train' or 'eval' (held out)."""
    job = jobs.load_job(st, job_id)
    if job["status"] not in ("review", "exported"):
        raise lab.LabError("Rows can be reviewed once generation and checking have finished.", 409)
    actions = body.get("actions")
    if not isinstance(actions, list) or not actions:
        raise lab.LabError("Send actions: [{action: accept|reject|edit|move, row_ids: [...]}].")
    tpl = catalog.get(job["template_id"])
    chunks = {c["id"]: c for c in jobs.load_sources(st, job_id)["chunks"]}
    stamp = {"by": by, "at": lab.now()}
    applied = {"accept": 0, "reject": 0, "edit": 0, "move": 0}

    def apply(rows):
        by_id = {r["id"]: r for r in rows}
        for item in actions:
            action = item.get("action") if isinstance(item, dict) else None
            if action not in applied:
                raise lab.LabError("Each action needs action: accept, reject, edit or move.")
            targets = [by_id[i] for i in item.get("row_ids") or [] if i in by_id]
            if item.get("flag"):
                targets += [r for r in rows if r["status"] == "needs_review" and any(f["code"] == item["flag"] for f in r["flags"])]
            if not targets:
                raise lab.LabError(f"No rows matched the {action} action.")
            if action in ("edit", "move") and len(targets) != 1:
                raise lab.LabError(f"{action} works on one row at a time.")
            for row in targets:
                if action == "accept":
                    row["status"] = "accepted"
                elif action == "reject":
                    row["status"] = "rejected"
                elif action == "edit":
                    _edit_row(job, tpl, row, item, chunks)
                else:
                    if item.get("split") not in ("train", "eval"):
                        raise lab.LabError("move needs split: train or eval.")
                    if item["split"] == "eval" and sum(1 for r in rows if r.get("split") == "eval" and r["status"] != "rejected") >= jobs.MAX_EVAL_ROWS:
                        raise lab.LabError(f"At most {jobs.MAX_EVAL_ROWS} held-out rows.")
                    row["split"] = item["split"]
                row["reviewed"] = stamp | {"action": action}
                applied[action] += 1
        return rows

    rows = st.update(jobs.rows_path(job_id), apply, [])
    counts = jobs.review_counts(rows)

    def note(j):
        j["counts"] = counts
        if j.get("dataset_id"):
            j["export_stale"] = True
        j["status_detail"] = f"{counts['accepted']} rows accepted, {counts['needs_review']} still to review."
        return j
    st.update(jobs.job_path(job_id), note)
    st.append_audit({"action": "usecase_rows_reviewed", "by": by, "job_id": job_id, "applied": applied, "outcome": "saved"})
    return {"applied": applied, "review": counts}


def _edit_row(job: dict, tpl: dict, row: dict, item: dict, chunks: dict) -> None:
    system = row["messages"][0] if row["messages"] and row["messages"][0]["role"] == "system" else None
    if isinstance(item.get("messages"), list):
        try:
            convo = [m for m in lab.normalize_row({"messages": item["messages"]}) if m["role"] != "system"]
        except ValueError as exc:
            raise lab.LabError(f"Edited row: {exc}.") from None
    elif isinstance(item.get("answer"), str) and item["answer"].strip():
        convo = [m for m in row["messages"] if m["role"] != "system"]
        convo[-1] = {"role": "assistant", "content": item["answer"].strip()}
    else:
        raise lab.LabError("edit needs messages or answer.")
    row["messages"] = ([system] if system else []) + convo
    chunk = chunks.get(row["metadata"].get("chunk_id"))
    check = catalog.kinds().get(row["kind"], {}).get("check", "grounded")
    remaining = quality.check_row(row, check, chunk["text"] if chunk else "", jobs._context(job, tpl)) if row["kind"] in catalog.kinds() else []
    row["flags"] = remaining
    row["status"] = "accepted"  # a person wrote it; remaining flags stay visible as notes
    row["metadata"]["edited"] = True


# ---------------------------------------------------------------- export

def export_rows(st: lab.Store, job_id: str) -> dict:
    """Accepted rows in the lab's {messages} shape with provenance metadata,
    split into training rows and held-out rows. Rows still waiting for review
    are left out and counted."""
    job = jobs.load_job(st, job_id)
    rows = jobs.load_rows(st, job_id)
    tpl = catalog.get(job["template_id"])
    shaped = {"train": [], "eval": []}
    for r in rows:
        if r["status"] == "accepted" and r.get("split") in shaped:
            shaped[r["split"]].append({"messages": r["messages"], "metadata": r["metadata"] | {"row_id": r["id"], "flags": [f["code"] for f in r["flags"]]}})
    return {
        "name": job["name"],
        "rows": shaped["train"],
        "eval_rows": shaped["eval"],
        "waiting_review": sum(1 for r in rows if r["status"] == "needs_review"),
        "system_prompt": job["system_prompt"],
        "eval_rubric": tpl["eval_rubric"],
        "source": f"use case {tpl['id']} job {job_id}",
    }


def export_jsonl(st: lab.Store, job_id: str) -> dict:
    """Write train.jsonl / eval.jsonl under app storage (downloads, agents)."""
    data = export_rows(st, job_id)
    paths = {}
    for split, key in (("train", "rows"), ("eval", "eval_rows")):
        rel = f"usecases/exports/{job_id}/{split}.jsonl"
        target = st.path(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data[key]), "utf-8")
        paths[split] = str(target)
    return paths | {"train_rows": len(data["rows"]), "eval_rows": len(data["eval_rows"]), "waiting_review": data["waiting_review"]}


def export_dataset(st: lab.Store, job_id: str, body: dict, by: dict, create_dataset) -> dict:
    """Create a Fireworks Lab dataset from the accepted rows (held-out rows stay held out)."""
    job = jobs.load_job(st, job_id)
    if job["status"] not in ("review", "exported"):
        raise lab.LabError("Export after generation and checking have finished.", 409)
    data = export_rows(st, job_id)
    if data["waiting_review"] and not body.get("skip_unreviewed"):
        raise lab.LabError(f"{data['waiting_review']} rows still need review. Review them, or export with skip_unreviewed: true to leave them out.", 409)
    if len(data["rows"]) < 1:
        raise lab.LabError("No accepted training rows yet.")
    files = export_jsonl(st, job_id)
    summary = create_dataset(st, {"name": body.get("name") or data["name"], "rows": data["rows"], "eval_rows": data["eval_rows"],
                                  "source": data["source"]}, by)

    def mark(j):
        j["dataset_id"], j["exported_at"], j["export_stale"] = summary.get("id"), lab.now(), False
        jobs._set_status(j, "exported", f"Exported {len(data['rows'])} training and {len(data['eval_rows'])} held-out rows as dataset {summary.get('name')}.")
        return j
    st.update(jobs.job_path(job_id), mark)
    st.append_audit({"action": "usecase_exported", "by": by, "job_id": job_id, "dataset_id": summary.get("id"),
                     "counts": {"train": len(data["rows"]), "eval": len(data["eval_rows"])}, "outcome": "created"})
    return {"dataset": summary, "files": files}


def delete_job(st: lab.Store, job_id: str, by: dict) -> dict:
    job = jobs.load_job(st, job_id)
    if job["status"] in jobs.ACTIVE:
        raise lab.LabError("Cancel the job before deleting it.", 409)
    with st.lock():
        for rel in (jobs.job_path(job_id), jobs.sources_path(job_id), jobs.rows_path(job_id)):
            st.path(rel).unlink(missing_ok=True)
    st.append_audit({"action": "usecase_job_deleted", "by": by, "job_id": job_id, "outcome": "deleted"})
    return {"deleted": job_id}


# ---------------------------------------------------------------- HTTP routes (under /usecases)

def route(st: lab.Store, method: str, parts: list[str], body: dict, query: dict, by: dict, create_dataset):
    """GET  templates                      use cases with fields, rubric, kinds
       GET  jobs                           job list
       POST jobs                           create {template_id, brief, urls, texts, files, examples, settings, name}
       GET  jobs/<id>                      job view (status, estimate, usage, review summary, samples)
       POST jobs/<id>/settings             re-estimate before starting {settings}
       POST jobs/<id>/start                start / resume generation {max_tokens?, owner_approval?}
       POST jobs/<id>/cancel
       GET  jobs/<id>/rows                 ?status=&flag=&split=&kind=&offset=&limit=
       POST jobs/<id>/review               {actions: [...]}
       GET  jobs/<id>/export               preview counts + JSONL file paths
       POST jobs/<id>/export               create the lab dataset {name?, skip_unreviewed?}
       POST jobs/<id>/delete"""
    if method == "GET" and parts == ["templates"]:
        return {"templates": catalog.summaries(), "flag_labels": quality.FLAG_LABELS}
    if parts == ["jobs"]:
        if method == "GET":
            return {"jobs": list_jobs(st)}
        if method == "POST":
            return get_job(st, jobs.create_job(st, body, by)["id"])
    if len(parts) >= 2 and parts[0] == "jobs":
        job_id, rest = parts[1], parts[2:]
        if method == "GET" and not rest:
            return get_job(st, job_id)
        if method == "GET" and rest == ["rows"]:
            return list_rows(st, job_id, query)
        if method == "GET" and rest == ["export"]:
            return export_jsonl(st, job_id)
        if method == "POST" and rest == ["settings"]:
            jobs.replan(st, job_id, body.get("settings"), by)
            return get_job(st, job_id)
        if method == "POST" and rest == ["start"]:
            jobs.start_generation(st, job_id, body, by)
            return get_job(st, job_id)
        if method == "POST" and rest == ["cancel"]:
            jobs.cancel_job(st, job_id, by)
            return get_job(st, job_id)
        if method == "POST" and rest == ["review"]:
            return review(st, job_id, body, by)
        if method == "POST" and rest == ["export"]:
            return export_dataset(st, job_id, body, by, create_dataset)
        if method == "POST" and rest == ["delete"]:
            return delete_job(st, job_id, by)
    raise lab.LabError("Not found.", 404)


# ---------------------------------------------------------------- agent tools

def tool_create(st, args, by, create_dataset=None):
    if not args.get("template_id"):
        return {"templates": catalog.summaries(), "hint": "Pick a template_id and fill its brief fields."}
    return get_job(st, jobs.create_job(st, args, by)["id"])


def tool_status(st, args, by, create_dataset=None):
    if args.get("job_id"):
        view = get_job(st, args["job_id"])
        if args.get("show_rows"):
            view["rows"] = list_rows(st, args["job_id"], {"status": args.get("status") or "needs_review", "flag": args.get("flag"), "limit": 20})
        return view
    return {"jobs": list_jobs(st), "templates": [{"id": t["id"], "name": t["name"], "purpose": t["purpose"]} for t in catalog.summaries()]}


def tool_generate(st, args, by, create_dataset=None):
    if args.get("settings"):
        jobs.replan(st, args["job_id"], args["settings"], by)
    jobs.start_generation(st, args["job_id"], args, by)
    return get_job(st, args["job_id"])


def tool_review(st, args, by, create_dataset=None):
    return review(st, args["job_id"], args, by)


def tool_export(st, args, by, create_dataset=None):
    if create_dataset is None:
        return export_jsonl(st, args["job_id"])
    return export_dataset(st, args["job_id"], args, by, create_dataset)


TOOLS = {
    "usecase_create": tool_create,
    "usecase_status": tool_status,
    "usecase_generate": tool_generate,
    "usecase_review": tool_review,
    "usecase_export": tool_export,
}
