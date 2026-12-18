"""Use-case jobs: from a company's website and documents to a reviewed dataset.

    create_job ─► ingesting (tick crawls the site) ─► ready (estimate shown)
    start_generation ─► generating (tick; resumable; hard token cap)
    ─► checking (teacher verification, dedupe, held-out split) ─► review
    review actions ─► export (train rows + held-out rows for the lab)

All slow work happens in tick(), called by the app's once-a-minute job, never
in a service request. Every step is saved as it finishes, so a killed tick or
a restart loses at most the calls in flight; those are charged at their
worst-case token size, which keeps the hard cap a true upper bound.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures

import lab

from . import catalog, ingest, quality, teacher

PREFIX = "usecases/jobs"
DEFAULT_PAGES, MAX_PAGES = 15, 40
MAX_START_URLS = 5
MAX_TEXTS = 50
MAX_TOTAL_SOURCE_CHARS = 3_000_000
MAX_CHUNKS = 400
MAX_TRAIN_ROWS = 2000
MAX_EVAL_ROWS = lab.MAX_EVAL_ROWS
OVERGENERATE = 1.25            # flagged and duplicate rows are expected; aim a little high
ABS_MAX_TOKENS = 5_000_000
AGENT_ALLOWANCE_USD = 0.25     # above this an agent needs the owner's explicit approval
CONCURRENCY = 3                # the vault allows 8 borrows per app; training needs some too
MIN_CALL_SECONDS = 25          # don't start a teacher call with less tick time left
MIN_FETCH_SECONDS = 22
MAX_ATTEMPTS = 4
ACTIVE = ("ingesting", "generating", "checking")


def job_path(job_id: str) -> str:
    if not re.fullmatch(r"uc_[0-9a-f]{10}", job_id or ""):
        raise lab.LabError("No such use-case job.", 404)
    return f"{PREFIX}/{job_id}.json"


def sources_path(job_id: str) -> str:
    return f"{PREFIX}/{job_id}.sources.json"


def rows_path(job_id: str) -> str:
    return f"{PREFIX}/{job_id}.rows.json"


def load_job(store: lab.Store, job_id: str) -> dict:
    job = store.read(job_path(job_id))
    if not job:
        raise lab.LabError("No such use-case job.", 404)
    return job


def load_rows(store: lab.Store, job_id: str) -> list[dict]:
    return store.read(rows_path(job_id), []) or []


def load_sources(store: lab.Store, job_id: str) -> dict:
    return store.read(sources_path(job_id), {}) or {"pages": [], "chunks": []}


def _event(job: dict, text: str) -> None:
    job.setdefault("events", []).append({"t": lab.now(), "text": text})
    job["events"] = job["events"][-60:]


def _set_status(job: dict, status: str, detail: str) -> None:
    job["status"], job["status_detail"], job["updated_at"] = status, detail, lab.now()
    _event(job, detail)


# ---------------------------------------------------------------- creating a job

def _clean_settings(tpl: dict, raw: dict | None) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    recipe = tpl["recipe"]

    def whole(key, default, low, high):
        value = raw.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value or not low <= value <= high:
            raise lab.LabError(f"'{key}' must be a whole number from {low} to {high}.")
        return int(value)

    out = {
        "teacher": raw.get("teacher") or teacher.DEFAULT_TEACHER,
        "train_rows": whole("train_rows", recipe["default_train_rows"], 1, MAX_TRAIN_ROWS),
        "eval_rows": whole("eval_rows", recipe["default_eval_rows"], 0, MAX_EVAL_ROWS),
        "page_limit": whole("page_limit", DEFAULT_PAGES, 1, MAX_PAGES),
        "context_mode": raw.get("context_mode") or recipe["context_mode"],
        "verify": bool(raw.get("verify", recipe["verify_with_teacher"])),
        "max_tokens": raw.get("max_tokens"),
        "max_cost_usd": raw.get("max_cost_usd"),
        "include_examples_as_rows": bool(raw.get("include_examples_as_rows", False)),
    }
    if out["teacher"] not in teacher.TEACHERS:
        raise lab.LabError("The teacher must be an open model on Fireworks: " + ", ".join(teacher.TEACHERS) + ".")
    if out["context_mode"] not in ("closed_book", "with_context"):
        raise lab.LabError("context_mode must be 'closed_book' or 'with_context'.")
    if out["max_tokens"] is not None:
        out["max_tokens"] = whole("max_tokens", out["max_tokens"], 1000, ABS_MAX_TOKENS)
    if out["max_cost_usd"] is not None and (isinstance(out["max_cost_usd"], bool) or not isinstance(out["max_cost_usd"], (int, float)) or out["max_cost_usd"] <= 0):
        raise lab.LabError("max_cost_usd must be a positive number.")
    return out


def _pii_keep(brief: dict, roots: list[str] = ()) -> set[str]:
    """The job's own public contact details survive the personal-data scrub,
    and so does any address on the organisation's own domains (the contact's
    domain and the crawled sites): a published data@ or press@ is not private."""
    keep = set()
    for value in (brief.get("contact", ""), brief.get("extra_rules", "")):
        emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", value)
        keep |= set(emails) | {"@" + e.split("@")[1].lower() for e in emails}
        keep |= {m.strip() for m in re.findall(r"\+?\d[\d ().-]{7,}\d", value)}
    for root in roots:
        host = (urllib.parse.urlsplit(root).hostname or "").lower().removeprefix("www.")
        if host:
            keep.add("@" + host)
    return keep


def _text_pages(body: dict, keep: set[str]) -> tuple[list[dict], list[dict]]:
    """Pasted texts and uploaded documents -> pages, and per-item errors."""
    pages, errors = [], []
    for i, item in enumerate((body.get("texts") or [])[:MAX_TEXTS]):
        if isinstance(item, str):
            item = {"title": f"Pasted text {i + 1}", "text": item}
        text = item.get("text") if isinstance(item, dict) else None
        if not isinstance(text, str) or not text.strip():
            errors.append({"source": f"text {i + 1}", "error": "empty"})
            continue
        title = str(item.get("title") or f"Pasted text {i + 1}")[:120]
        pages.append({"url": f"text:{i + 1}", "title": title, "text": ingest.scrub_pii(text[:ingest.MAX_SOURCE_CHARS], keep)[0], "kind": "text"})
    for i, item in enumerate((body.get("files") or [])[:MAX_TEXTS]):
        name = str((item or {}).get("name") or f"file {i + 1}")[:160] if isinstance(item, dict) else f"file {i + 1}"
        try:
            if not isinstance(item, dict):
                raise ValueError("send {name, text} or {name, data_base64}")
            if isinstance(item.get("text"), str):
                text = item["text"] if not name.lower().endswith((".html", ".htm")) else ingest.html_to_text(item["text"])["text"]
            elif isinstance(item.get("data_base64"), str):
                raw = base64.b64decode(item["data_base64"], validate=True)
                if len(raw) > 10 * 1024 * 1024:
                    raise ValueError("larger than 10 MB")
                text = ingest.document_to_text(name, raw)
            else:
                raise ValueError("send {name, text} or {name, data_base64}")
        except (ValueError, TypeError) as exc:
            errors.append({"source": name, "error": str(exc)})
            continue
        if text.strip():
            pages.append({"url": f"file:{name}", "title": name, "text": ingest.scrub_pii(text, keep)[0], "kind": "file"})
        else:
            errors.append({"source": name, "error": "no text found"})
    return pages, errors


def _style_examples(raw, keep: set[str]) -> tuple[list[str], list[list[dict]]]:
    """Owner's example conversations -> scrubbed tone samples for the teacher,
    and (when asked) rows. Accepts {messages}, {prompt, completion}, Alpaca rows or plain text."""
    samples, convos = [], []
    for item in (raw or [])[:20]:
        if isinstance(item, str):
            if item.strip():
                samples.append(ingest.scrub_pii(item.strip()[:1500], keep)[0])
            continue
        try:
            messages = lab.normalize_row(item)
        except ValueError:
            continue
        messages = [{"role": m["role"], "content": ingest.scrub_pii(m["content"], keep)[0]} for m in messages if m["role"] != "system"]
        convos.append(messages)
        samples.append("\n".join(f"{m['role']}: {m['content']}" for m in messages)[:1500])
    return samples[:5], convos


def create_job(store: lab.Store, body: dict, by: dict) -> dict:
    """Validate the brief and sources and save a new job. Pasted text and
    documents are processed now (no network); websites are crawled by tick()."""
    tpl = catalog.get(body.get("template_id"))
    try:
        brief = catalog.resolve_brief(tpl, body.get("brief"))
    except catalog.TemplateError as exc:
        raise lab.LabError(str(exc)) from None
    settings = _clean_settings(tpl, body.get("settings"))
    keep = _pii_keep(brief)
    raw_urls = body.get("urls") or []
    raw_urls = [raw_urls] if isinstance(raw_urls, str) else raw_urls
    urls = []
    for u in raw_urls[:MAX_START_URLS]:
        url = ingest.normalize_url(u if "://" in str(u) else f"https://{u}")
        if not url:
            raise lab.LabError(f"'{u}' is not a website address.")
        urls.append(url)
    pages, errors = _text_pages(body, keep)
    if not urls and not pages:
        raise lab.LabError("Give a website address, pasted text or documents to learn from.")
    samples, example_convos = _style_examples(body.get("examples"), keep)
    job_id = "uc_" + uuid.uuid4().hex[:10]
    job = {
        "id": job_id,
        "name": str(body.get("name") or f"{brief['org_name']}: {tpl['name']}")[:100],
        "template_id": tpl["id"],
        "created_at": lab.now(),
        "updated_at": lab.now(),
        "by": by,
        "brief": brief,
        "system_prompt": catalog.system_prompt(tpl, brief),
        "settings": settings,
        "style_examples": samples,
        "crawl": {"roots": urls, "queue": list(urls), "seen": list(urls), "fetched": 0, "robots": {}, "skipped": []},
        "source_errors": errors,
        "usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "lost_tokens": 0, "cost_usd": 0.0},
        "plan": {"tasks": [], "verify_tasks": [], "verify_planned": False},
        "estimate": None,
        "approval": None,
        "stopped_reason": None,
        "dataset_id": None,
        "lease_until": 0,
        "events": [],
    }
    rows = []
    if settings["include_examples_as_rows"]:
        for convo in example_convos:
            rows.append(_make_row(job, tpl, "owner_example", convo, None, "", [{"code": "owner_example", "detail": "added from your examples"}]))
    with store.lock():
        store.write(sources_path(job_id), {"pages": pages, "chunks": []})
        store.write(rows_path(job_id), rows)
    if urls:
        _set_status(job, "ingesting", f"Reading {urls[0]} (up to {settings['page_limit']} pages).")
        with store.lock():
            store.write(job_path(job_id), job)
    else:
        with store.lock():
            store.write(job_path(job_id), job)
        _finish_ingest(store, job_id)
        job = load_job(store, job_id)
    store.append_audit({"action": "usecase_job_created", "by": by, "job_id": job_id, "template": tpl["id"],
                        "sources": {"urls": urls, "texts": len(pages)}, "outcome": job["status"]})
    return job


# ---------------------------------------------------------------- planning and estimates

def _topics(sources: dict) -> list[str]:
    seen, out = set(), []
    for page in sources["pages"]:
        for line in [page.get("title", "")] + re.findall(r"^#+ (.+)$", page.get("text", ""), flags=re.M):
            line = re.sub(r"\s*·.*$", "", line).strip()
            if line and line.lower() not in seen and len(line) < 140:
                seen.add(line.lower())
                out.append(line)
    return out[:40]


def plan_tasks(job: dict, tpl: dict, chunks: list[dict], topics: list[str]) -> list[dict]:
    """Generation calls for the target row count, mixing kinds by the recipe's
    weights and spreading chunk-based kinds over every chunk before reusing one."""
    settings, recipe = job["settings"], tpl["recipe"]
    target = math.ceil((settings["train_rows"] + settings["eval_rows"]) * OVERGENERATE)
    per_call = recipe["items_per_call"]
    order = list(chunks)
    random.Random(job["id"]).shuffle(order)
    style_chars = sum(len(s) for s in job.get("style_examples", [])[:3])
    tasks, cursor = [], 0
    for kind, weight in recipe["kinds"].items():
        spec = catalog.kinds()[kind]
        wanted = max(1, round(target * weight)) if weight > 0 else 0
        if spec["needs_chunk"] and not order:
            continue
        while wanted > 0:
            n = min(per_call, wanted)
            chunk = None
            if spec["needs_chunk"]:
                chunk = order[cursor % len(order)]
                cursor += 1
            source_chars = len(chunk["text"]) if chunk else sum(len(t) + 3 for t in topics)
            tasks.append({
                "id": f"g{len(tasks)}", "kind": kind, "n": n, "chunk_id": chunk["id"] if chunk else None,
                "state": "pending", "attempts": 0, "error": None,
                "budget": teacher.call_budget(kind, n, source_chars, style_chars + 600),
            })
            wanted -= n
    return tasks


def _verify_budgets(job: dict, tpl: dict, tasks: list[dict], chunks: dict) -> list[dict]:
    """Expected teacher-verification calls: grounded rows batched per chunk."""
    if not job["settings"]["verify"]:
        return []
    per_chunk: dict[str, int] = {}
    for t in tasks:
        if t["chunk_id"] and catalog.kinds()[t["kind"]]["check"] in ("grounded", "grounded_loose"):
            per_chunk[t["chunk_id"]] = per_chunk.get(t["chunk_id"], 0) + t["n"]
    out = []
    for chunk_id, n in per_chunk.items():
        for start in range(0, n, teacher.VERIFY_BATCH):
            out.append(teacher.verify_budget(min(teacher.VERIFY_BATCH, n - start), len(chunks[chunk_id]["text"])))
    return out


def estimate_job(job: dict, tpl: dict, sources: dict) -> dict:
    chunks = {c["id"]: c for c in sources["chunks"]}
    tasks = plan_tasks(job, tpl, sources["chunks"], _topics(sources))
    calls = [t["budget"] for t in tasks] + _verify_budgets(job, tpl, tasks, chunks)
    est = teacher.estimate(job["settings"]["teacher"], calls)
    est["rows_requested"] = sum(t["n"] for t in tasks)
    est["generation_calls"] = len(tasks)
    est["verify_calls"] = len(calls) - len(tasks)
    return est | {"tasks": tasks}


def _finish_ingest(store: lab.Store, job_id: str) -> None:
    """Pages -> boilerplate removed -> chunks -> plan and estimate -> ready."""
    job = load_job(store, job_id)
    tpl = catalog.get(job["template_id"])
    sources = load_sources(store, job_id)
    web = ingest.strip_boilerplate([p for p in sources["pages"] if p["kind"] == "web"])
    pages = web + [p for p in sources["pages"] if p["kind"] != "web"]
    chunks, seen = [], set()
    for page in pages:
        for chunk in ingest.chunk_text(page["text"], page["url"], page.get("title", "")):
            if chunk["id"] not in seen:
                seen.add(chunk["id"])
                chunks.append(chunk)
    chunks = ingest.spread(chunks, MAX_CHUNKS)
    sources = {"pages": pages, "chunks": chunks}
    with store.lock():
        store.write(sources_path(job_id), sources)

    def finish(j):
        if not chunks and any(catalog.kinds()[k]["needs_chunk"] for k in tpl["recipe"]["kinds"]):
            _set_status(j, "failed", "No readable text was found in the sources. Try other pages or paste the text.")
            return j
        est = estimate_job(j, tpl, sources)
        j["plan"]["tasks"] = est.pop("tasks")
        j["estimate"] = est
        if j["settings"]["max_tokens"] is None:
            j["settings"]["max_tokens"] = min(ABS_MAX_TOKENS, est["worst_case_tokens"])
        _set_status(j, "ready", f"Read {len(pages)} source(s) into {len(chunks)} passages. "
                    f"Generating about {est['rows_requested']} rows would use about {est['total_tokens']:,} teacher tokens "
                    f"(${est['cost_usd']:.4f}; at most ${est['worst_case_cost_usd']:.4f}).")
        return j

    store.update(job_path(job_id), finish)


def replan(store: lab.Store, job_id: str, settings: dict | None, by: dict) -> dict:
    """New row counts / teacher / verification for a job that hasn't started generating."""
    job = load_job(store, job_id)
    if job["status"] != "ready":
        raise lab.LabError("Settings can only change before generation starts.", 409)
    tpl = catalog.get(job["template_id"])
    merged = {**job["settings"], **(settings or {})}
    if "max_tokens" not in (settings or {}):
        merged["max_tokens"] = None
    clean = _clean_settings(tpl, merged)
    sources = load_sources(store, job_id)

    def apply(j):
        if j["status"] != "ready":
            raise lab.LabError("Settings can only change before generation starts.", 409)
        j["settings"] = clean
        est = estimate_job(j, tpl, sources)
        j["plan"]["tasks"] = est.pop("tasks")
        j["estimate"] = est
        if clean["max_tokens"] is None:
            j["settings"]["max_tokens"] = min(ABS_MAX_TOKENS, est["worst_case_tokens"])
        _event(j, "Settings changed; estimate updated.")
        return j

    return store.update(job_path(job_id), apply)


# ---------------------------------------------------------------- starting generation (who pays)

def start_generation(store: lab.Store, job_id: str, body: dict, by: dict) -> dict:
    """Start (or resume after a cap / balance stop) teacher generation. The
    hard cap is settings.max_tokens (and max_cost_usd when set). An agent may
    start a job whose worst-case cost is within AGENT_ALLOWANCE_USD; above it
    the owner's explicit approval is required, like a paid training run."""
    job = load_job(store, job_id)
    if not can_start(job):
        raise lab.LabError(f"This job is {job['status']}; generation starts from 'ready', or resumes after a token-cap or balance stop.", 409)
    settings = dict(job["settings"])
    if body.get("max_tokens") is not None:
        settings["max_tokens"] = _clean_settings(catalog.get(job["template_id"]), {**settings, "max_tokens": body["max_tokens"]})["max_tokens"]
    approval = body.get("owner_approval") if isinstance(body.get("owner_approval"), dict) else None
    spent = _spent_tokens(job)
    cap_cost = _cap_cost(job, settings)
    if by.get("kind") == "agent" and cap_cost > AGENT_ALLOWANCE_USD:
        if not (approval and approval.get("approved") is True and isinstance(approval.get("owner_message"), str) and approval["owner_message"].strip()):
            raise lab.LabError(
                f"Generating could cost up to ${cap_cost:.2f} on the owner's Fireworks account (more than the ${AGENT_ALLOWANCE_USD:.2f} agents may spend "
                "on their own). Show the owner the estimate and pass owner_approval {approved: true, owner_message, max_cost_usd}.", 403)
        limit = approval.get("max_cost_usd")
        if isinstance(limit, (int, float)) and not isinstance(limit, bool) and limit > 0:
            settings["max_cost_usd"] = float(limit)

    def start(j):
        if not can_start(j):
            raise lab.LabError(f"This job is {j['status']}.", 409)
        j["settings"] = settings
        j["approval"] = approval if approval else j.get("approval")
        j["started_by"] = by
        j["stopped_reason"] = None
        for task in j["plan"]["tasks"] + j["plan"]["verify_tasks"]:
            if task["state"] == "skipped":
                task["state"] = "pending"
        phase = "generating" if any(t["state"] == "pending" for t in j["plan"]["tasks"]) else "checking"
        _set_status(j, phase, f"Generating with {teacher.TEACHERS[settings['teacher']]['label']} (cap {settings['max_tokens']:,} tokens"
                    + (f", ${settings['max_cost_usd']:.2f}" if settings.get("max_cost_usd") else "") + f"; {spent:,} used so far).")
        return j

    job = store.update(job_path(job_id), start)
    store.append_audit({"action": "usecase_generation_started", "by": by, "job_id": job_id, "teacher": settings["teacher"],
                        "max_tokens": settings["max_tokens"], "max_cost_usd": settings.get("max_cost_usd"),
                        "estimate_usd": (job.get("estimate") or {}).get("cost_usd"), "approval": approval, "outcome": job["status"]})
    return job


def can_start(job: dict) -> bool:
    """Ready to start, or stopped early by the cap / an empty balance with work left (resume)."""
    if job["status"] == "ready":
        return True
    resumable = job["status"] == "review" and job.get("stopped_reason") in ("token_cap", "out_of_credit") and not job.get("dataset_id")
    return resumable and any(t["state"] == "skipped" for t in job["plan"]["tasks"] + job["plan"]["verify_tasks"])


def _spent_tokens(job: dict) -> int:
    u = job["usage"]
    return u["prompt_tokens"] + u["completion_tokens"] + u.get("lost_tokens", 0)


def _cap_cost(job: dict, settings: dict) -> float:
    """Worst-case USD this start can add: remaining planned calls, bounded by the token cap."""
    pending = [t["budget"] for t in job["plan"]["tasks"] + job["plan"]["verify_tasks"] if t["state"] in ("pending", "skipped")]
    if not job["plan"]["verify_planned"] and job["settings"]["verify"]:
        pending += [{"prompt": 0, "max_tokens": 0}]  # verification is planned later; covered by the token cap below
    worst_prompt = sum(b["prompt"] for b in pending)
    worst_out = sum(b["max_tokens"] for b in pending)
    room = max(0, settings["max_tokens"] - _spent_tokens(job))
    if worst_prompt + worst_out > room:  # the cap stops it first; price the room as output (dearer)
        return teacher.cost_usd(settings["teacher"], 0, room)
    return teacher.cost_usd(settings["teacher"], worst_prompt, worst_out)


def cancel_job(store: lab.Store, job_id: str, by: dict) -> dict:
    """Stop a job. Before generation it is simply cancelled; during generation
    or checking the remaining calls are dropped and the rows made so far go to
    review, so nothing already paid for is thrown away."""
    def cancel(j):
        if j["status"] in ("ingesting", "ready"):
            _set_status(j, "cancelled", "Cancelled before generation; nothing was spent on the teacher.")
        elif j["status"] in ("generating", "checking"):
            _stop_pending(j, "cancelled")
            _set_status(j, "checking", "Stopping; rows generated so far go to review.")
        return j

    job = store.update(job_path(job_id), cancel)
    store.append_audit({"action": "usecase_job_cancelled", "by": by, "job_id": job_id, "outcome": job["status"]})
    return job


# ---------------------------------------------------------------- the tick

def tick(store: lab.Store, budget_s: float = 40.0, client=None, fetcher=None, clock=time.monotonic) -> list[str]:
    """Advance every active job for up to budget_s seconds. Returns the ids
    advanced. Safe to call when nothing is active (one directory listing)."""
    deadline = clock() + budget_s
    advanced = []
    for name in store.list(PREFIX):
        if not re.fullmatch(r"uc_[0-9a-f]{10}\.json", name):
            continue
        job = store.read(f"{PREFIX}/{name}")
        if not job or job.get("status") not in ACTIVE:
            continue
        if clock() > deadline - MIN_FETCH_SECONDS:
            break
        lease = _claim(store, job["id"], budget_s)
        if not lease:
            continue
        try:
            _advance(store, job["id"], deadline, client, fetcher, clock)
            advanced.append(job["id"])
        except Exception as exc:  # noqa: BLE001 - one broken job must not stall the others
            # Calls left "inflight" are charged at worst case when the lease is next claimed.
            def note(j, name=type(exc).__name__):
                _event(j, f"Unexpected error ({name}); retrying on the next run.")
                return j
            store.update(job_path(job["id"]), note)
        finally:
            _release(store, job["id"], lease)
    return advanced


class _Leased(Exception):
    pass


def _claim(store: lab.Store, job_id: str, budget_s: float) -> str | None:
    """One runner per job. A lease left by a dead tick expires; its in-flight
    calls are charged at their worst case (their answers are lost)."""
    token = uuid.uuid4().hex

    def claim(j):
        if not j or j.get("status") not in ACTIVE:
            raise _Leased
        if j.get("lease_until", 0) > time.time():
            raise _Leased
        for task in j["plan"]["tasks"] + j["plan"]["verify_tasks"]:
            if task["state"] == "inflight":
                task["state"] = "pending"
                j["usage"]["lost_tokens"] = j["usage"].get("lost_tokens", 0) + task["budget"]["prompt"] + task["budget"]["max_tokens"]
        j["lease"], j["lease_until"] = token, time.time() + budget_s + 120
        return j

    try:
        store.update(job_path(job_id), claim)
    except _Leased:
        return None
    return token


def _release(store: lab.Store, job_id: str, token: str) -> None:
    def release(j):
        if j and j.get("lease") == token:
            j["lease_until"] = 0
        return j
    store.update(job_path(job_id), release)


def _advance(store, job_id, deadline, client, fetcher, clock) -> None:
    job = load_job(store, job_id)
    if job["status"] == "ingesting":
        _crawl(store, job, deadline, fetcher or ProxyFetcher(), clock)
    elif job["status"] == "generating":
        _generate(store, job_id, deadline, client or _default_client(), clock)
    elif job["status"] == "checking":
        _check(store, job_id, deadline, client, clock)


# ---------------------------------------------------------------- crawling

class ProxyFetcher:
    """GET a public page through Möbius's guarded /api/proxy (SSRF checks,
    redirects validated, 2 MB cap) with the app's own token."""

    def __init__(self, token: str | None = None, base: str | None = None, timeout: float = 20):
        self.token = token or os.environ.get("APP_TOKEN", "")
        self.base = (base or os.environ.get("API_BASE_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.timeout = timeout

    def __call__(self, url: str) -> tuple[int, str, str]:
        request = urllib.request.Request(f"{self.base}/api/proxy?url={urllib.parse.quote(url, safe='')}",
                                         headers={"Authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, response.headers.get("Content-Type", ""), response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, "", ""
        except (urllib.error.URLError, TimeoutError, OSError):
            return 0, "", ""


def _sitemap_urls(text: str) -> list[str]:
    return re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", text or "")[:500]


def _crawl(store, job, deadline, fetch, clock) -> None:
    crawl, limit = job["crawl"], job["settings"]["page_limit"]
    sources = load_sources(store, job["id"])
    keep = _pii_keep(job["brief"], crawl["roots"])
    total_chars = sum(len(p["text"]) for p in sources["pages"])
    while crawl["queue"] and crawl["fetched"] < limit and total_chars < MAX_TOTAL_SOURCE_CHARS and deadline - clock() >= MIN_FETCH_SECONDS:
        url = crawl["queue"].pop(0)
        root = next((r for r in crawl["roots"] if ingest.same_site(url, r)), crawl["roots"][0])
        host = urllib.parse.urlsplit(root).netloc
        if host not in crawl["robots"]:
            status, _, text = fetch(f"https://{host}/robots.txt")
            crawl["robots"][host] = text if status == 200 else ""
            sitemaps = re.findall(r"(?im)^sitemap:\s*(\S+)", crawl["robots"][host]) or [f"https://{host}/sitemap.xml"]
            status, _, xml = fetch(sitemaps[0])
            if status == 200:
                for found in ingest.crawlable_links(root, _sitemap_urls(xml), root):
                    if found not in crawl["seen"]:
                        crawl["seen"].append(found)
                        crawl["queue"].append(found)
        if not ingest.robots_allows(crawl["robots"][host], url):
            crawl["skipped"].append({"url": url, "reason": "robots.txt asks crawlers not to read it"})
            continue
        status, ctype, body = fetch(url)
        if status != 200 or ("html" not in ctype and "text/plain" not in ctype):
            crawl["skipped"].append({"url": url, "reason": f"could not read it ({status or 'no answer'})" if status != 200 else f"not a web page ({ctype or 'unknown type'})"})
            continue
        if "html" in ctype:
            page = ingest.html_to_text(body)
            for link in ingest.crawlable_links(url, page["links"], root):
                if link not in crawl["seen"] and len(crawl["seen"]) < limit * 10:
                    crawl["seen"].append(link)
                    crawl["queue"].append(link)
        else:
            page = {"title": url, "text": ingest.document_to_text("page.txt", body.encode("utf-8"))}
        text = ingest.scrub_pii(page["text"], keep)[0]
        crawl["fetched"] += 1
        if len(text) >= ingest.CHUNK_MIN_CHARS:
            sources["pages"].append({"url": url, "title": page["title"][:200], "text": text, "kind": "web"})
            total_chars += len(text)
        with store.lock():
            store.write(sources_path(job["id"]), sources)

        def progress(j, crawl=dict(crawl)):
            j["crawl"] = crawl
            j["status_detail"] = f"Read {crawl['fetched']} of up to {limit} pages."
            return j
        store.update(job_path(job["id"]), progress)
    if not crawl["queue"] or crawl["fetched"] >= limit or total_chars >= MAX_TOTAL_SOURCE_CHARS:
        _finish_ingest(store, job["id"])


# ---------------------------------------------------------------- teacher calls

def _default_client():
    from fw_client import Fireworks  # app root; imported here so pure helpers stay testable without it
    return Fireworks()


def _over_cap(job: dict, reserved: list[dict], budget: dict) -> bool:
    settings = job["settings"]
    tokens = _spent_tokens(job) + sum(b["prompt"] + b["max_tokens"] for b in reserved) + budget["prompt"] + budget["max_tokens"]
    if tokens > settings["max_tokens"]:
        return True
    if settings.get("max_cost_usd"):
        worst = job["usage"]["cost_usd"] + sum(teacher.cost_usd(settings["teacher"], b["prompt"], b["max_tokens"]) for b in reserved + [budget])
        worst += teacher.cost_usd(settings["teacher"], 0, job["usage"].get("lost_tokens", 0))
        return worst > settings["max_cost_usd"]
    return False


def _run_calls(store, job_id, task_list_key, build, client, deadline, clock) -> tuple[list[tuple[dict, dict | None, str | None]], str | None]:
    """Run up to CONCURRENCY pending tasks of plan[task_list_key] in parallel.

    Returns ([(task, answer or None, error kind or None)], stop reason or None).
    Stop reasons: 'token_cap', 'out_of_credit', 'key_denied', 'out_of_time'."""
    job = load_job(store, job_id)
    pending = [t for t in job["plan"][task_list_key] if t["state"] == "pending"]
    batch, stop = [], None
    for task in pending[:CONCURRENCY]:
        if _over_cap(job, [t["budget"] for t in batch], task["budget"]):
            stop = "token_cap"
            break
        batch.append(task)
    left = deadline - clock()
    if not batch or left < MIN_CALL_SECONDS:
        return [], stop or ("out_of_time" if pending else None)
    ids = {t["id"] for t in batch}

    def mark(j):
        for t in j["plan"][task_list_key]:
            if t["id"] in ids:
                t["state"] = "inflight"
        return j
    store.update(job_path(job_id), mark)
    timeout = max(10.0, min(150.0, left - 3))
    settings = job["settings"]

    def call(task):
        messages = build(job, task)
        extra = {"reasoning_effort": "low", "response_format": {"type": "json_object"}}
        return client.chat(settings["teacher"], messages, max_tokens=task["budget"]["max_tokens"],
                           temperature=0.8 if task_list_key == "tasks" else 0.0, timeout=timeout, **extra)

    results = []
    pool = ThreadPoolExecutor(max_workers=len(batch))
    try:
        futures = {pool.submit(call, t): t for t in batch}
        done, _ = wait_futures(futures, timeout=timeout + 2)
        for future, task in futures.items():
            if future not in done:
                results.append((task, None, "busy"))  # stays pending; charged as lost below
                continue
            try:
                results.append((task, future.result(), None))
            except Exception as exc:  # noqa: BLE001 - classified below; unknown errors re-raise
                if not hasattr(exc, "kind"):
                    raise
                if getattr(exc, "status", None) == 402 or "insufficient" in str(getattr(exc, "message", "")).lower():
                    results.append((task, None, "out_of_credit"))
                elif exc.kind == "denied":
                    results.append((task, None, "key_denied"))
                elif exc.kind == "busy":
                    results.append((task, None, "busy"))
                else:
                    results.append((task, None, f"rejected: {getattr(exc, 'message', str(exc))[:200]}"))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    errors = {r[2] for r in results if r[2]}
    stop = stop or ("out_of_credit" if "out_of_credit" in errors else "key_denied" if "key_denied" in errors else None)
    return results, stop


def _record(job: dict, task_list_key: str, results: list) -> None:
    """Fold call outcomes into the job: usage, task states, attempts."""
    usage = job["usage"]
    by_id = {t["id"]: t for t in job["plan"][task_list_key]}
    for task, answer, error in results:
        t = by_id[task["id"]]
        if answer is not None:
            u = answer.get("usage") or {}
            prompt = int(u.get("prompt_tokens") or 0)
            completion = int(u.get("completion_tokens") or 0)
            usage["calls"] += 1
            usage["prompt_tokens"] += prompt
            usage["completion_tokens"] += completion
            usage["reasoning_tokens"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            usage["cost_usd"] = round(usage["cost_usd"] + teacher.cost_usd(job["settings"]["teacher"], prompt, completion), 6)
            t["state"], t["error"] = "done", None
            t["used"] = {"prompt": prompt, "completion": completion, "finish": answer.get("finish_reason")}
        elif error in ("busy", "out_of_credit", "key_denied"):
            t["attempts"] += 1 if error == "busy" else 0
            if error == "busy":
                # A timed-out call may still have been billed; count it at worst case.
                usage["lost_tokens"] = usage.get("lost_tokens", 0) + t["budget"]["prompt"] + t["budget"]["max_tokens"]
            t["state"] = "failed" if t["attempts"] >= MAX_ATTEMPTS else "pending"
            t["error"] = error
        else:
            t["state"], t["error"] = "failed", error
            t["attempts"] += 1


def _stop_pending(job: dict, reason: str) -> None:
    for task in job["plan"]["tasks"] + job["plan"]["verify_tasks"]:
        if task["state"] in ("pending", "inflight"):
            task["state"] = "skipped"
    job["stopped_reason"] = reason


STOP_TEXT = {
    "token_cap": "Stopped at the token cap; rows generated so far are kept. Raise the cap and resume to continue.",
    "out_of_credit": "Fireworks says the account balance is too low (402); rows generated so far are kept. Top up and resume.",
}


# ---------------------------------------------------------------- generation

def _context(job: dict, tpl: dict) -> dict:
    brief = job["brief"]
    return {
        "system_prompt": job["system_prompt"],
        "brief_text": " ".join(str(brief.get(k, "")) for k in ("org_name", "bot_name", "contact", "audience", "scope")),
        "contact": brief.get("contact", ""),
        "max_answer_words": tpl["recipe"]["max_answer_words"],
        "max_turns": tpl["recipe"]["max_turns"],
        "schema_fields": [f["name"] for f in brief.get("schema_fields_list", [])],
        "routes": [r["name"] for r in brief.get("routes_list", [])],
    }


def _make_row(job, tpl, kind, convo, chunk, evidence, flags) -> dict:
    system = job["system_prompt"]
    if job["settings"]["context_mode"] == "with_context" and chunk:
        system += "\n\nReference:\n" + chunk["text"]
    messages = [{"role": "system", "content": system}] + convo
    digest = hashlib.sha1(json.dumps(convo, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return {
        "id": f"r_{digest}",
        "kind": kind,
        "split": None,
        "status": "candidate",
        "flags": flags,
        "messages": messages,
        "metadata": {
            "job_id": job["id"], "template": tpl["id"], "kind": kind,
            "source_url": chunk["source"] if chunk else None, "chunk_id": chunk["id"] if chunk else None,
            "source_title": chunk.get("title") if chunk else None, "evidence": evidence,
            "teacher_model": job["settings"]["teacher"],
        },
    }


def rows_from_answer(job: dict, tpl: dict, task: dict, text: str, chunk: dict | None) -> list[dict]:
    """Teacher answer -> checked rows (personal data masked, flags attached)."""
    keep = _pii_keep(job["brief"], job["crawl"]["roots"])
    kind = catalog.kinds()[task["kind"]]
    ctx = _context(job, tpl)
    rows = []
    for item in teacher.parse_items(text)[: task["n"]]:
        flags, convo = [], []
        for m in item["messages"]:
            clean, found = ingest.scrub_pii(m["content"], keep)
            if found:
                flags.append({"code": "personal_data", "detail": "masked: " + ", ".join(sorted(set(found)))})
            convo.append({"role": m["role"], "content": clean})
        row = _make_row(job, tpl, task["kind"], convo, chunk, item["evidence"], flags)
        row["flags"] = quality._merge(row["flags"] + quality.check_row(row, kind["check"], chunk["text"] if chunk else "", ctx))
        rows.append(row)
    return rows


def _generate(store, job_id, deadline, client, clock) -> None:
    job = load_job(store, job_id)
    tpl = catalog.get(job["template_id"])
    sources = load_sources(store, job_id)
    chunks = {c["id"]: c for c in sources["chunks"]}
    topics = _topics(sources)

    def build(j, task):
        chunk = chunks.get(task["chunk_id"]) if task["chunk_id"] else None
        instruction = catalog.kind_instruction(task["kind"], j["brief"], task["n"], {"max_answer_words": tpl["recipe"]["max_answer_words"]})
        return teacher.teacher_messages(j["system_prompt"], instruction, chunk["text"] if chunk else None, topics, j.get("style_examples", []))

    while True:
        results, stop = _run_calls(store, job_id, "tasks", build, client, deadline, clock)
        new_rows = []
        job = load_job(store, job_id)
        for task, answer, _ in results:
            if answer is not None:
                chunk = chunks.get(task["chunk_id"]) if task["chunk_id"] else None
                new_rows += rows_from_answer(job, tpl, task, answer.get("text", ""), chunk)
        if new_rows:
            def add(rows, new_rows=new_rows):
                have = {r["id"] for r in rows}
                return rows + [r for r in new_rows if r["id"] not in have]
            store.update(rows_path(job_id), add, [])

        def fold(j, results=results, stop=stop, made=len(new_rows)):
            _record(j, "tasks", results)
            done = sum(1 for t in j["plan"]["tasks"] if t["state"] == "done")
            j["status_detail"] = f"Generated {done} of {len(j['plan']['tasks'])} batches."
            if stop in ("token_cap", "out_of_credit"):
                _stop_pending(j, stop)
                _set_status(j, "checking", STOP_TEXT[stop])
            elif stop == "key_denied":
                j["status_detail"] = "Waiting: Fireworks Lab's key request needs approval (open the app)."
            elif not any(t["state"] in ("pending", "inflight") for t in j["plan"]["tasks"]):
                _set_status(j, "checking", f"Generation finished ({done} batches). Checking rows.")
            return j

        job = store.update(job_path(job_id), fold)
        if job["status"] != "generating" or stop or not results:
            return


# ---------------------------------------------------------------- checking, verification, split

def _plan_verification(job: dict, rows: list[dict]) -> list[dict]:
    groups: dict[str, list[str]] = {}
    for r in rows:
        check = catalog.kinds().get(r["kind"], {}).get("check")
        if r["status"] == "candidate" and not r["flags"] and check in ("grounded", "grounded_loose") and r["metadata"].get("chunk_id"):
            groups.setdefault(r["metadata"]["chunk_id"], []).append(r["id"])
    tasks = []
    for chunk_id, ids in groups.items():
        for start in range(0, len(ids), teacher.VERIFY_BATCH):
            part = ids[start:start + teacher.VERIFY_BATCH]
            tasks.append({"id": f"v{len(tasks)}", "chunk_id": chunk_id, "row_ids": part, "state": "pending", "attempts": 0,
                          "error": None, "budget": teacher.verify_budget(len(part), 2600)})
    return tasks


def _check(store, job_id, deadline, client, clock) -> None:
    job = load_job(store, job_id)
    rows = load_rows(store, job_id)
    if job["settings"]["verify"] and not job["plan"]["verify_planned"] and job["stopped_reason"] is None:
        tasks = _plan_verification(job, rows)

        def planned(j, tasks=tasks):
            j["plan"]["verify_tasks"], j["plan"]["verify_planned"] = tasks, True
            return j
        job = store.update(job_path(job_id), planned)
    if any(t["state"] == "pending" for t in job["plan"]["verify_tasks"]):
        _verify(store, job_id, deadline, client or _default_client(), clock)
        job = load_job(store, job_id)
        if job["status"] != "checking" or any(t["state"] in ("pending", "inflight") for t in job["plan"]["verify_tasks"]):
            return
    finalize_rows(store, job_id)


def _verify(store, job_id, deadline, client, clock) -> None:
    sources = load_sources(store, job_id)
    chunks = {c["id"]: c for c in sources["chunks"]}

    def build(j, task):
        by_id = {r["id"]: r for r in load_rows(store, job_id)}
        answers = []
        for n, rid in enumerate(task["row_ids"], start=1):
            convo = [m for m in by_id[rid]["messages"] if m["role"] != "system"]
            answers.append((n, quality.user_text(convo), quality.assistant_text(convo)))
        return teacher.verify_messages(chunks[task["chunk_id"]]["text"], answers, j["brief"].get("contact", ""))

    while True:
        results, stop = _run_calls(store, job_id, "verify_tasks", build, client, deadline, clock)
        verdicts = {}
        for task, answer, _ in results:
            if answer is not None:
                for n, verdict in teacher.parse_verdicts(answer.get("text", "")).items():
                    if 1 <= n <= len(task["row_ids"]):
                        verdicts[task["row_ids"][n - 1]] = verdict
        if verdicts:
            def judge(rows, verdicts=verdicts):
                for r in rows:
                    v = verdicts.get(r["id"])
                    r.setdefault("checks", {})
                    if v is not None:
                        r["checks"]["teacher_verified"] = v["supported"]
                        if not v["supported"]:
                            r["flags"] = quality._merge(r["flags"] + [{"code": "judge_unsupported", "detail": v["problem"] or "the teacher found a claim the source doesn't support"}])
                return rows
            store.update(rows_path(job_id), judge, [])

        def fold(j, results=results, stop=stop):
            _record(j, "verify_tasks", results)
            if stop in ("token_cap", "out_of_credit"):
                _stop_pending(j, stop)
                _event(j, STOP_TEXT[stop] + " Verification was cut short.")
            done = sum(1 for t in j["plan"]["verify_tasks"] if t["state"] == "done")
            j["status_detail"] = f"Teacher checked {done} of {len(j['plan']['verify_tasks'])} batches of answers."
            return j

        job = store.update(job_path(job_id), fold)
        if stop or not results or not any(t["state"] == "pending" for t in job["plan"]["verify_tasks"]):
            return


def finalize_rows(store: lab.Store, job_id: str) -> dict:
    """Dedupe, choose the held-out split, set review status, move to review."""
    job = load_job(store, job_id)
    tpl = catalog.get(job["template_id"])
    settings = job["settings"]

    def finalize(rows):
        dupes = quality.find_duplicates(rows)
        for r in rows:
            if r["id"] in dupes:
                r["flags"] = quality._merge(r["flags"] + [{"code": "duplicate", "detail": f"repeats {dupes[r['id']]}"}])
        split = quality.split_rows(rows, settings["eval_rows"], tpl["recipe"]["split_by"], job_id)
        for r in rows:
            r["split"] = "train" if r["kind"] == "owner_example" else split[r["id"]]
        leaks = quality.find_eval_leaks(rows)
        for r in rows:
            if r["id"] in leaks:
                r["flags"] = quality._merge(r["flags"] + [{"code": "eval_leak", "detail": f"close to training row {leaks[r['id']]}"}])
            if r["status"] == "candidate":
                r["status"] = "needs_review" if r["flags"] else "accepted"
        return rows

    rows = store.update(rows_path(job_id), finalize, [])
    counts = review_counts(rows)

    def to_review(j):
        reason = j.get("stopped_reason")
        lead = STOP_TEXT[reason] + " " if reason in STOP_TEXT else ""
        _set_status(j, "review", lead + f"{counts['accepted']} rows ready, {counts['needs_review']} to review "
                    f"({counts['by_split'].get('train', 0)} training, {counts['by_split'].get('eval', 0)} held out).")
        j["counts"] = counts
        return j

    return store.update(job_path(job_id), to_review)


def review_counts(rows: list[dict]) -> dict:
    out = {"total": len(rows), "accepted": 0, "needs_review": 0, "rejected": 0, "candidate": 0, "by_split": {}, "by_flag": {}, "by_kind": {}}
    for r in rows:
        out[r["status"]] = out.get(r["status"], 0) + 1
        if r["status"] != "rejected":
            out["by_split"][r.get("split") or "unsplit"] = out["by_split"].get(r.get("split") or "unsplit", 0) + 1
            out["by_kind"][r["kind"]] = out["by_kind"].get(r["kind"], 0) + 1
        if r["status"] == "needs_review":
            for f in r["flags"]:
                out["by_flag"][f["code"]] = out["by_flag"].get(f["code"], 0) + 1
    return out
