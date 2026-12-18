"""Grow a small dataset: "write N more examples like these" with the GLM teacher.

    estimate (free) ─► start (owner, or an agent within the allowance)
    ─► writing (once-a-minute tick, hard cost cap) ─► review
    ─► owner accepts / edits / rejects each row ─► apply: a new dataset version

Written rows live only in the job record (doctor/grow/<id>.json) until the
owner accepts them and applies the batch; nothing trains on them before.
The teacher is an open-weight model on the owner's Fireworks account from
usecases.teacher.TEACHERS (GLM 5.3 Flash by default), never Claude,
Codex/OpenAI or another closed provider whose terms forbid training on
outputs. Agents follow the use-case rule: up to $0.25 worst case on their
own, above that only with the owner's explicit approval.
"""
from __future__ import annotations

import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures

import lab
from usecases import ingest, quality, teacher
from usecases.jobs import AGENT_ALLOWANCE_USD

from . import checks

PREFIX = "doctor/grow"
TEACHER = teacher.DEFAULT_TEACHER
MAX_ROWS = 50               # per job
PER_CALL = 5                # examples one teacher call writes
MAX_ROW_TOKENS = 1500       # longest example a call is asked to write
EXAMPLE_PROMPT_CHARS = 2400  # style examples are shortened to this in the teacher prompt
EXAMPLE_ANSWER_CHARS = 1600
MAX_ATTEMPTS = 3
MIN_CALL_SECONDS = 30
ACTIVE = ("queued", "writing")

GROW_RULES = """You write new training examples for a model that is being fine-tuned on the EXAMPLES below.
Copy their task, format, tone, answer length and level of detail exactly. Write NEW cases: different topics, names, details and wording. Never copy or lightly reword an example.
Each example must be realistic and self-consistent, and its answer must be right for its question.
Return ONLY a JSON object: {"items": [{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}]} with one user message and one assistant answer per item."""
SYSTEM_NOTE = "The assistant being trained follows this system prompt:\n<<<{system}>>>"

FLAG_LABELS = {
    "duplicate": "Repeats an existing example",
    "leak": "Close to a held-out question (would spoil the check)",
    "too_long": "Much longer than your answers",
    "too_short": "Much shorter than your answers",
    "personal_data": "Personal data was masked; check the wording",
}


def job_path(job_id: str) -> str:
    if not job_id.startswith("gr_") or not job_id[3:].isalnum():
        raise lab.LabError("No such writing job.", 404)
    return f"{PREFIX}/{job_id}.json"


def load_job(st: lab.Store, job_id: str) -> dict:
    job = st.read(job_path(job_id))
    if not job:
        raise lab.LabError("No such writing job.", 404)
    return job


def jobs_for(st: lab.Store, dataset_id: str | None = None) -> list[dict]:
    out = []
    for name in st.list(PREFIX):
        job = st.read(f"{PREFIX}/{name}") if name.endswith(".json") else None
        if job and (dataset_id is None or job.get("dataset_id") == dataset_id):
            out.append(job)
    return sorted(out, key=lambda j: j.get("created_at", 0), reverse=True)


def _event(job: dict, text: str) -> None:
    job.setdefault("events", []).append({"t": lab.now(), "text": text})
    job["events"] = job["events"][-40:]


def _status(job: dict, status: str, detail: str) -> None:
    job["status"], job["status_detail"], job["updated_at"] = status, detail, lab.now()
    _event(job, detail)


# ---------------------------------------------------------------- the prompt

def common_system(ds: dict) -> str | None:
    """The system prompt every training row shares, if there is one."""
    systems = {c[0]["content"] for c in ds.get("train") or [] if c and c[0]["role"] == "system"}
    rows = ds.get("train") or []
    if len(systems) == 1 and all(c[0]["role"] == "system" for c in rows):
        return systems.pop()
    return None


def pick_examples(ds: dict, seed_rows: list[int] | None = None, k: int = 3) -> list[int]:
    """Training rows the teacher copies the style of: the given seed rows
    (a thin group), else rows spread over the file, preferring answers that
    differ from the dataset's stock answer."""
    train = ds.get("train") or []
    if seed_rows:
        return [i for i in seed_rows if 0 <= i < len(train)][:k]
    counts: dict[str, int] = {}
    for c in train:
        key = checks.norm(c[-1]["content"])
        counts[key] = counts.get(key, 0) + 1
    varied = [i for i, c in enumerate(train) if counts[checks.norm(c[-1]["content"])] == 1] or list(range(len(train)))
    if len(varied) <= k:
        return varied
    step = len(varied) / k
    return [varied[int(j * step)] for j in range(k)]


def _cut(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    head = text[: int(limit * 0.7)].rstrip()
    tail = text[-int(limit * 0.25):].lstrip()
    return f"{head}\n…\n{tail}", True


def teacher_messages(ds: dict, example_rows: list[int], n: int) -> list[dict]:
    train = ds["train"]
    parts, shortened = [], False
    for k, i in enumerate(example_rows, start=1):
        ask, cut_a = _cut(checks.ask_text(train[i]), EXAMPLE_PROMPT_CHARS)
        answer, cut_b = _cut(checks.answer_text(train[i]), EXAMPLE_ANSWER_CHARS)
        shortened = shortened or cut_a or cut_b
        parts.append(f"EXAMPLE {k}\nUser:\n{ask}\n\nAssistant:\n{answer}")
    system = common_system(ds)
    rules = GROW_RULES + ("\n" + SYSTEM_NOTE.format(system=system) if system else "")
    ask = "EXAMPLES:\n\n" + "\n\n---\n\n".join(parts) + f"\n\nWrite {n} new examples."
    if shortened:
        ask += f" (The examples are shortened here with “…”. Write complete examples; keep each one under about {MAX_ROW_TOKENS} tokens.)"
    return [{"role": "system", "content": rules}, {"role": "user", "content": ask}]


def per_row_tokens(ds: dict, example_rows: list[int]) -> int:
    sizes = sorted(lab.approx_tokens(ds["train"][i][-2:]) for i in example_rows) or [200]
    return max(60, min(MAX_ROW_TOKENS, sizes[len(sizes) // 2]))


def plan_calls(ds: dict, n: int, seed_rows: list[int] | None = None) -> tuple[list[int], list[dict]]:
    """Example rows and one budget per teacher call: expected and worst-case
    tokens (max_tokens bounds each call's output, so prompt + max_tokens
    bounds its cost)."""
    example_rows = pick_examples(ds, seed_rows)
    row_tokens = per_row_tokens(ds, example_rows)
    tasks = []
    left = n
    while left > 0:
        k = min(PER_CALL, left)
        prompt = sum(math.ceil(len(m["content"]) / teacher.CHARS_PER_TOKEN) + 8 for m in teacher_messages(ds, example_rows, k))
        expected = row_tokens * k + teacher.REASONING_ALLOWANCE
        worst = min(16000, math.ceil(row_tokens * k * 1.8) + 2 * teacher.REASONING_ALLOWANCE + 200)
        tasks.append({"id": f"t{len(tasks)}", "n": k, "state": "pending", "attempts": 0, "error": None,
                      "budget": {"prompt": prompt, "expected_completion": expected, "max_tokens": worst}})
        left -= k
    return example_rows, tasks


def estimate(ds: dict, n: int, seed_rows: list[int] | None = None) -> dict:
    n = clean_n(n)
    example_rows, tasks = plan_calls(ds, n, seed_rows)
    est = teacher.estimate(TEACHER, [t["budget"] for t in tasks])
    long_examples = max((lab.approx_tokens(ds["train"][i]) for i in example_rows), default=0)
    note = None
    if long_examples > MAX_ROW_TOKENS * 1.5:
        note = (f"Your examples are long (up to about {long_examples:,} tokens). Written ones are kept under about "
                f"{MAX_ROW_TOKENS:,} tokens each, so they will be shorter and simpler than the real ones.")
    return est | {"n": n, "teacher_label": teacher.TEACHERS[TEACHER]["label"], "example_rows": example_rows, "note": note,
                  "agent_allowance_usd": AGENT_ALLOWANCE_USD}


def clean_n(n) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, float)) or int(n) != n or not 1 <= n <= MAX_ROWS:
        raise lab.LabError(f"n must be a whole number from 1 to {MAX_ROWS}.")
    return int(n)


# ---------------------------------------------------------------- start, cancel

def start(st: lab.Store, ds: dict, body: dict, by: dict) -> dict:
    """Queue a writing job. The cap is the owner's limit (default: the worst
    case, rounded up to the cent). An agent may spend up to the allowance on
    its own; above it the owner's approval with their words is required."""
    n = clean_n(body.get("n", 5))
    seed = body.get("seed_rows") if isinstance(body.get("seed_rows"), list) else None
    seed = [i for i in (seed or []) if isinstance(i, int) and not isinstance(i, bool)] or None
    est = estimate(ds, n, seed)
    worst = est["worst_case_cost_usd"]
    cap = body.get("max_cost_usd")
    if cap is None:
        cap = math.ceil(worst * 100) / 100 or 0.01
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or cap <= 0:
        raise lab.LabError("max_cost_usd must be a positive number.")
    approval = body.get("owner_approval") if isinstance(body.get("owner_approval"), dict) else None
    if by.get("kind") != "owner" and min(cap, worst) > AGENT_ALLOWANCE_USD:
        ok = approval and approval.get("approved") is True and str(approval.get("owner_message") or "").strip()
        if not ok:
            raise lab.LabError(
                f"Writing {n} examples could cost up to ${worst:.2f} on the owner's Fireworks account, more than the "
                f"${AGENT_ALLOWANCE_USD:.2f} agents may spend on their own. Show the owner the estimate and pass "
                "owner_approval {approved: true, owner_message: their exact words, max_cost_usd}.", 403)
        if isinstance(approval.get("max_cost_usd"), (int, float)) and not isinstance(approval.get("max_cost_usd"), bool):
            cap = min(float(cap), float(approval["max_cost_usd"]))
    for other in jobs_for(st, ds["id"]):
        if other["status"] in ACTIVE:
            raise lab.LabError("Examples are already being written for this dataset. Wait for them, or cancel that job.", 409)
    example_rows, tasks = plan_calls(ds, n, seed)
    job = {
        "id": f"gr_{uuid.uuid4().hex[:10]}", "dataset_id": ds["id"], "dataset_name": ds["name"], "dataset_sha256": ds["sha256"],
        "status": "queued", "status_detail": "", "created_at": lab.now(), "updated_at": lab.now(), "by": by, "n": n,
        "teacher": TEACHER, "example_rows": example_rows, "estimate": {k: est[k] for k in ("calls", "cost_usd", "worst_case_cost_usd", "total_tokens", "worst_case_tokens")},
        "max_cost_usd": round(float(cap), 4), "approval": approval if by.get("kind") != "owner" else None,
        "usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "lost_tokens": 0},
        "tasks": tasks, "rows": [], "stopped_reason": None, "events": [],
    }
    _status(job, "queued", f"Queued: {n} examples with {est['teacher_label']}, capped at ${job['max_cost_usd']:.2f}. Writing starts within a minute.")
    with st.lock():
        st.write(job_path(job["id"]), job)
    st.append_audit({"action": "examples_requested", "by": by, "job_id": job["id"], "dataset_id": ds["id"], "n": n, "teacher": TEACHER,
                     "estimate_usd": est["cost_usd"], "max_cost_usd": job["max_cost_usd"], "approval": job["approval"], "outcome": "queued"})
    return job


def cancel(st: lab.Store, job_id: str, by: dict) -> dict:
    def apply(j):
        if j["status"] in ACTIVE:
            for t in j["tasks"]:
                if t["state"] in ("pending", "inflight"):
                    t["state"] = "skipped"
            j["stopped_reason"] = "cancelled"
            _status(j, "review" if j["rows"] else "cancelled",
                    "Cancelled; the examples written so far wait for your review." if j["rows"] else "Cancelled before anything was written.")
        return j
    job = st.update(job_path(job_id), apply)
    st.append_audit({"action": "examples_cancelled", "by": by, "job_id": job_id, "outcome": job["status"]})
    return job


# ---------------------------------------------------------------- checking written rows

class Screen:
    """Flags for written rows against the dataset (and each other)."""

    def __init__(self, ds: dict, analysis: dict):
        self.train = {i: checks.Features(checks.ask_text(c)) for i, c in enumerate(ds.get("train") or [])}
        self.held = {i: checks.Features(checks.ask_text(c)) for i, c in enumerate(ds.get("eval") or [])}
        out = analysis.get("outliers") or {}
        q1, _, q3 = out.get("typical") or (0, 0, 0)
        self.long_at = max(4 * q3, q3 + 40) if q3 else None
        self.short_at = q1 / 4 if q1 >= 8 else 0
        self.written: list[checks.Features] = []

    def flags(self, conversation: list[dict]) -> list[dict]:
        f = checks.Features(checks.ask_text(conversation))
        out = []
        if any(f.similarity(o) >= checks.DUPLICATE for o in list(self.train.values()) + self.written):
            out.append({"code": "duplicate", "detail": "nearly the same question as an existing example"})
        if any(f.similarity(o) >= checks.LEAK for o in self.held.values()):
            out.append({"code": "leak", "detail": "close to a held-out question"})
        words = quality.word_count(checks.answer_text(conversation))
        if self.long_at and words > self.long_at:
            out.append({"code": "too_long", "detail": f"{words} words"})
        elif self.short_at and words < self.short_at:
            out.append({"code": "too_short", "detail": f"{words} words"})
        self.written.append(f)
        return out


def rows_from_answer(job: dict, ds: dict, text: str, screen: Screen) -> list[dict]:
    system = common_system(ds)
    rows = []
    for item in teacher.parse_items(text):
        flags, convo = [], []
        for m in item["messages"]:
            clean, found = ingest.scrub_pii(m["content"])
            if found:
                flags.append({"code": "personal_data", "detail": "masked: " + ", ".join(sorted(set(found)))})
            convo.append({"role": m["role"], "content": clean})
        messages = ([{"role": "system", "content": system}] if system else []) + convo
        try:
            messages = lab.normalize_row({"messages": messages})
        except ValueError:
            continue
        flags += screen.flags(messages)
        rows.append({"id": f"w_{uuid.uuid4().hex[:8]}", "status": "pending", "messages": messages, "flags": flags,
                     "teacher_model": job["teacher"], "edited": False})
    return rows


# ---------------------------------------------------------------- the tick

def tick(st: lab.Store, budget_s: float = 40.0, client=None, analysis_for=None, clock=time.monotonic) -> list[str]:
    """Advance queued/writing jobs until the deadline. analysis_for(ds) gives
    the dataset's cached check (for length flags)."""
    deadline = clock() + budget_s
    advanced = []
    for job in jobs_for(st):
        if job["status"] not in ACTIVE or clock() > deadline - MIN_CALL_SECONDS:
            continue
        token = _claim(st, job["id"], budget_s)
        if not token:
            continue
        try:
            _write(st, job["id"], deadline, client, analysis_for, clock)
            advanced.append(job["id"])
        finally:
            _release(st, job["id"], token)
    return advanced


class _Busy(Exception):
    pass


def _claim(st, job_id, budget_s) -> str | None:
    token = uuid.uuid4().hex

    def claim(j):
        if not j or j["status"] not in ACTIVE or j.get("lease_until", 0) > time.time():
            raise _Busy
        for t in j["tasks"]:
            if t["state"] == "inflight":  # a tick died mid-call: its answer is lost, count it at worst case
                t["state"] = "pending"
                j["usage"]["lost_tokens"] += t["budget"]["prompt"] + t["budget"]["max_tokens"]
        j["lease"], j["lease_until"] = token, time.time() + budget_s + 120
        return j
    try:
        st.update(job_path(job_id), claim)
    except _Busy:
        return None
    return token


def _release(st, job_id, token) -> None:
    def release(j):
        if j and j.get("lease") == token:
            j["lease_until"] = 0
        return j
    st.update(job_path(job_id), release)


def spent_usd(job: dict) -> float:
    u = job["usage"]
    return u["cost_usd"] + teacher.cost_usd(job["teacher"], 0, u.get("lost_tokens", 0))


def _write(st, job_id, deadline, client, analysis_for, clock) -> None:
    job = load_job(st, job_id)
    ds = st.read(f"datasets/{job['dataset_id']}.json")
    if not ds:
        st.update(job_path(job_id), lambda j: (_status(j, "failed", "The dataset was removed."), j)[1])
        return
    if client is None:
        from fw_client import Fireworks  # app root; imported late so the pure parts test without it
        client = Fireworks()
    screen = Screen(ds, analysis_for(ds) if analysis_for else checks.analyze(ds))
    for row in job["rows"]:
        screen.written.append(checks.Features(checks.ask_text(row["messages"])))
    while True:
        job = load_job(st, job_id)
        pending = [t for t in job["tasks"] if t["state"] == "pending"]
        if not pending:
            _finish(st, job_id)
            return
        task = pending[0]
        budget = task["budget"]
        if spent_usd(job) + teacher.cost_usd(job["teacher"], budget["prompt"], budget["max_tokens"]) > job["max_cost_usd"] + 1e-9:
            _stop(st, job_id, "cost_cap", f"Stopped at the ${job['max_cost_usd']:.2f} limit.")
            return
        left = deadline - clock()
        if left < MIN_CALL_SECONDS:
            return

        def mark(j, tid=task["id"]):
            next(t for t in j["tasks"] if t["id"] == tid)["state"] = "inflight"
            if j["status"] == "queued":
                _status(j, "writing", f"Writing with {teacher.TEACHERS[j['teacher']]['label']}.")
            return j
        st.update(job_path(job_id), mark)
        timeout = max(20.0, min(150.0, left - 5))
        answer, error = None, None
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(client.chat, job["teacher"], teacher_messages(ds, job["example_rows"], task["n"]),
                                 max_tokens=budget["max_tokens"], temperature=0.9, timeout=timeout,
                                 reasoning_effort="low", response_format={"type": "json_object"})
            done, _ = wait_futures([future], timeout=timeout + 3)
            if not done:
                error = "busy"
            else:
                try:
                    answer = future.result()
                except Exception as exc:  # noqa: BLE001 - classified; unknown errors re-raise
                    if not hasattr(exc, "kind"):
                        raise
                    if exc.kind == "no_credits" or getattr(exc, "status", None) == 402:
                        error = "out_of_credit"
                    elif exc.kind in ("denied", "locked"):
                        error = "waiting_key"
                    elif exc.kind == "busy":
                        error = "busy"
                    else:
                        error = "rejected: " + str(getattr(exc, "message", exc))[:200]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        new_rows = rows_from_answer(job, ds, answer.get("text", ""), screen) if answer else []

        def record(j, tid=task["id"], answer=answer, error=error, new_rows=new_rows):
            t = next(x for x in j["tasks"] if x["id"] == tid)
            u = j["usage"]
            if answer is not None:
                usage = answer.get("usage") or {}
                prompt, completion = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
                u["calls"] += 1
                u["prompt_tokens"] += prompt
                u["completion_tokens"] += completion
                u["cost_usd"] = round(u["cost_usd"] + teacher.cost_usd(j["teacher"], prompt, completion), 6)
                t["state"], t["error"] = "done", None
                j["rows"] += new_rows[: t["n"]]
                _event(j, f"Wrote {len(new_rows[: t['n']])} of {t['n']} examples (${u['cost_usd']:.4f} so far).")
            elif error == "busy":
                t["attempts"] += 1
                u["lost_tokens"] += budget["prompt"] + budget["max_tokens"]  # a timed-out call may still bill
                t["state"] = "failed" if t["attempts"] >= MAX_ATTEMPTS else "pending"
                t["error"] = "Fireworks was busy or slow"
            elif error in ("out_of_credit", "waiting_key"):
                t["state"] = "pending"
            else:
                t["state"], t["error"] = "failed", error
                t["attempts"] += 1
            return j
        st.update(job_path(job_id), record)
        if error == "out_of_credit":
            _stop(st, job_id, "out_of_credit", "Fireworks says the account balance is too low (402).")
            return
        if error == "waiting_key":
            st.update(job_path(job_id), lambda j: (_status(j, "writing", "Waiting: the Fireworks key needs your approval or is locked (open Fireworks Lab)."), j)[1])
            return


def _stop(st, job_id, reason, why) -> None:
    def apply(j):
        for t in j["tasks"]:
            if t["state"] in ("pending", "inflight"):
                t["state"] = "skipped"
        j["stopped_reason"] = reason
        kept = len(j["rows"])
        if kept:
            _status(j, "review", f"{why} The {kept} example{'s' if kept != 1 else ''} written so far wait for your review.")
        else:
            _status(j, "stopped", f"{why} Nothing was written.")
        return j
    job = st.update(job_path(job_id), apply)
    st.append_audit({"action": "examples_written", "by": {"kind": "system"}, "job_id": job_id, "rows": len(job["rows"]),
                     "cost_usd": round(job["usage"]["cost_usd"], 6), "stopped_reason": reason, "outcome": job["status"]})


def _finish(st, job_id) -> None:
    def apply(j):
        if j["status"] not in ACTIVE:
            return j
        made = len(j["rows"])
        failed = sum(1 for t in j["tasks"] if t["state"] == "failed")
        if made:
            _status(j, "review", f"Wrote {made} example{'s' if made != 1 else ''} for ${j['usage']['cost_usd']:.4f}"
                    + (f" ({failed} call{'s' if failed != 1 else ''} failed)" if failed else "") + ". Review them before they can be trained on.")
        else:
            _status(j, "failed", "The teacher returned no usable examples" + (f" ({failed} call{'s' if failed != 1 else ''} failed)." if failed else "."))
        return j
    job = st.update(job_path(job_id), apply)
    st.append_audit({"action": "examples_written", "by": {"kind": "system"}, "job_id": job_id, "rows": len(job["rows"]),
                     "cost_usd": round(job["usage"]["cost_usd"], 6), "outcome": job["status"]})


# ---------------------------------------------------------------- review and apply (owner)

def review(st: lab.Store, job_id: str, body: dict, by: dict) -> dict:
    """actions: [{row_id, action: accept|reject|edit, prompt?, answer?}] or
    [{action: accept_clean}] (every pending row without flags)."""
    if by.get("kind") != "owner":
        raise lab.LabError("Only the owner reviews written examples, on the Fireworks Lab screen.", 403)
    actions = body.get("actions")
    if not isinstance(actions, list) or not actions:
        raise lab.LabError("actions must be a non-empty list.")
    counts = {"accepted": 0, "rejected": 0, "edited": 0}

    def apply(j):
        if j["status"] != "review":
            raise lab.LabError("These examples are not waiting for review.", 409)
        rows = {r["id"]: r for r in j["rows"]}
        for act in actions:
            kind = act.get("action") if isinstance(act, dict) else None
            if kind == "accept_clean":
                for r in j["rows"]:
                    if r["status"] == "pending" and not r["flags"]:
                        r["status"] = "accepted"
                        counts["accepted"] += 1
                continue
            row = rows.get(act.get("row_id")) if isinstance(act, dict) else None
            if not row or kind not in ("accept", "reject", "edit"):
                raise lab.LabError("Each action needs a row_id of this job and action accept, reject or edit.")
            if kind == "edit":
                for field, role in (("prompt", "user"), ("answer", "assistant")):
                    text = act.get(field)
                    if text is not None:
                        if not isinstance(text, str) or not text.strip():
                            raise lab.LabError(f"The {field} can't be empty.")
                        target = [m for m in row["messages"] if m["role"] == role]
                        target[-1 if role == "assistant" else 0]["content"] = text.strip()[:60000]
                row["edited"] = True
                row["flags"] = [f for f in row["flags"] if f["code"] == "personal_data"]
                row["status"] = "accepted"
                counts["edited"] += 1
            else:
                row["status"] = "accepted" if kind == "accept" else "rejected"
                counts["accepted" if kind == "accept" else "rejected"] += 1
            row["reviewed"] = {"by": by, "at": lab.now()}
        return j
    job = st.update(job_path(job_id), apply)
    st.append_audit({"action": "examples_reviewed", "by": by, "job_id": job_id, **counts, "outcome": "saved"})
    return job


def accepted_rows(job: dict) -> list[list[dict]]:
    return [r["messages"] for r in job["rows"] if r["status"] == "accepted"]


def mark_applied(st: lab.Store, job_id: str, dataset_id: str) -> dict:
    def apply(j):
        j["dataset_version_id"] = dataset_id
        _status(j, "applied", f"Added {len(accepted_rows(j))} accepted examples to a new version of the dataset.")
        return j
    return st.update(job_path(job_id), apply)


def view(job: dict) -> dict:
    rows = job.get("rows") or []
    counts = {s: sum(1 for r in rows if r["status"] == s) for s in ("pending", "accepted", "rejected")}
    out = {k: job.get(k) for k in ("id", "dataset_id", "dataset_name", "status", "status_detail", "created_at", "updated_at", "by", "n",
                                   "teacher", "estimate", "max_cost_usd", "usage", "stopped_reason", "dataset_version_id", "approval")}
    out["teacher_label"] = teacher.TEACHERS.get(job.get("teacher"), {}).get("label")
    out["spent_usd"] = round(spent_usd(job), 6)
    out["counts"] = counts | {"flagged": sum(1 for r in rows if r["status"] == "pending" and r["flags"])}
    out["rows"] = [{"id": r["id"], "status": r["status"], "edited": r.get("edited"), "messages": r["messages"],
                    "flags": [f | {"label": FLAG_LABELS.get(f["code"], f["code"])} for f in r["flags"]]} for r in rows]
    out["events"] = (job.get("events") or [])[-8:]
    return out
