"""Eval runs: base vs tuned on held-out examples, scored and judged.

Lifecycle of an eval record (app storage evals/<id>.json):
  queued -> generating -> judging -> completed
  or stopped (asked to), capped (the spending cap was reached), out_of_credit
  (Fireworks answered 402), failed (with a plain error). Every ending keeps the
  answers and verdicts gathered so far and builds the report from them.

The service only validates, estimates and creates records (no network, well
inside its 15 s limit) and writes evals/<id>.control.json to stop one. The
runner job (tick) is the only writer of a record after creation; it saves after
every batch of calls, so a killed tick or a restart resumes where it stopped and
never pays for an answer twice.
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import lab
from fw_client import Fireworks, FireworksError

from . import judge as judge_mod
from . import report as report_mod

FOLDER = "evals"
ACTIVE = {"queued", "generating", "judging"}
DONE = {"completed", "stopped", "capped", "out_of_credit", "failed"}
MAX_EXAMPLES = 100
DEFAULTS = {"max_examples": 50, "max_tokens": 512, "judge_max_tokens": 800, "reasoning_effort": "low"}
LIMITS = {"max_examples": (1, MAX_EXAMPLES), "max_tokens": (16, 4096), "judge_max_tokens": (200, 4000)}
EFFORTS = ("low", "medium", "high")
CONCURRENCY = 4
MAX_BUSY_RETRIES = 4
MAX_REJECT_STREAK = 3
AGENT_SELF_LIMIT_USD = 0.50
JUDGE_OVERHEAD_TOKENS = 450
# Fireworks publishes no pricing API. Without a listed price we assume this
# (USD per 1M tokens), on the high side so the cap errs toward stopping early.
FALLBACK_PRICE = {"prefill": 3.0, "sample": 15.0}


def event(record: dict, text: str, level: str = "info") -> None:
    events = record.setdefault("events", [])
    events.append({"t": lab.now(), "level": level, "text": text})
    del events[:-100]


# ---------------------------------------------------------------- pricing and estimate

def price_of(model: str, base_model: str | None = None) -> dict:
    """USD per 1M tokens for inference. Lab's table holds Fireworks' sampling
    prices for trainable bases, an upper bound for serverless inference. A
    tuned adapter is priced as its base."""
    return lab.price_for(model) or (base_model and lab.price_for(base_model)) or FALLBACK_PRICE


def call_cost(price: dict, prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * price["prefill"] + completion_tokens * price["sample"]) / 1_000_000


def approx(text: str) -> int:
    return math.ceil(len(text or "") / 3.6)


def prompt_tokens(item: dict) -> int:
    return lab.approx_tokens(item["prompt"]) + 10


def plan_calls(item: dict, config: dict, likely: bool) -> list[tuple[str, int, int]]:
    """(price key, prompt tokens, completion tokens) for every call one example needs."""
    p = prompt_tokens(item)
    ref = approx(item.get("reference", ""))
    answer = config["max_tokens"] if not likely else min(config["max_tokens"], int(ref * 1.5) + 60)
    calls = [("base", p, answer), ("tuned", p, answer)]
    if config["rubric"]["judge"]:
        judge_in = JUDGE_OVERHEAD_TOKENS + p + ref + 2 * answer + approx(config["rubric"].get("policy", ""))
        judge_out = config["judge_max_tokens"] if not likely else min(config["judge_max_tokens"], 300)
        calls += [("judge", judge_in, judge_out)] * 2
    return calls


def prices(config: dict) -> dict:
    return {"base": price_of(config["base_model"]), "tuned": price_of(config["tuned_model"], config["base_model"]),
            "judge": price_of(config["judge_model"])}


def estimate(items: list[dict], config: dict) -> dict:
    table = prices(config)
    out = {"examples": len(items), "calls": 0, "prices_per_million": table, "prices_as_of": lab.PRICES_AS_OF,
           "note": "Upper bound priced at Fireworks' published sampling rates; serverless inference usually costs less. The run stops at the cap either way."}
    for name, likely in (("worst", False), ("likely", True)):
        tokens_in = tokens_out = cost = 0
        calls = 0
        for item in items:
            for key, tin, tout in plan_calls(item, config, likely):
                tokens_in += tin
                tokens_out += tout
                cost += call_cost(table[key], tin, tout)
                calls += 1
        out[name] = {"prompt_tokens": tokens_in, "completion_tokens": tokens_out, "cost_usd": round(cost, 4)}
        out["calls"] = calls
    return out


# ---------------------------------------------------------------- building an eval

def _records(st: lab.Store, folder: str) -> list[dict]:
    out = []
    for name in st.list(folder):
        if name.endswith(".json") and name.count(".") == 1:
            value = st.read(f"{folder}/{name}")
            if value:
                out.append(value)
    return sorted(out, key=lambda r: r.get("created_at", 0), reverse=True)


def prompt_key(messages: list[dict]) -> str:
    return json.dumps([[m["role"], " ".join(m["content"].split()).casefold()] for m in messages], ensure_ascii=False)


def to_item(index: int, messages: list[dict], expect: dict | None) -> dict:
    return {"index": index, "prompt": messages[:-1], "reference": messages[-1]["content"], "expect": expect or {}}


def custom_rows(rows) -> tuple[list[tuple[list[dict], dict]], list[dict]]:
    """Owner-supplied eval rows (same formats as datasets) plus an optional
    per-row expect {contains, regex, json_fields}. Returns (rows, errors)."""
    if not isinstance(rows, list) or not rows:
        raise lab.LabError("rows must be a non-empty list of examples.")
    good, errors = [], []
    for number, row in enumerate(rows, start=1):
        try:
            expect = row.get("expect") if isinstance(row, dict) else None
            if expect is not None and not isinstance(expect, dict):
                raise ValueError("expect must be an object {contains, regex, json_fields}")
            clean = {k: v for k, v in row.items() if k != "expect"} if isinstance(row, dict) else row
            good.append((lab.normalize_row(clean), expect or {}))
        except ValueError as exc:
            errors.append({"line": number, "error": str(exc)})
    return good, errors


def _number(body: dict, key: str) -> int:
    value = body.get(key, DEFAULTS[key])
    low, high = LIMITS[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != int(value) or not low <= value <= high:
        raise lab.LabError(f"'{key}' must be a whole number between {low} and {high}.")
    return int(value)


def resolve(st: lab.Store, body: dict) -> tuple[dict, list[dict], dict]:
    """Request -> (config, items, leak check). No network."""
    run = None
    if body.get("run_id"):
        run = st.read(f"runs/{body['run_id']}.json")
        if not run:
            raise lab.LabError("No such run.", 404)
    base_model = str(body.get("base_model") or (run or {}).get("base_model") or "")
    tuned_model = str(body.get("tuned_model") or "")
    if not tuned_model and run:
        pub = next((p for p in _records(st, "publishes") if p.get("run_id") == run["id"] and p.get("status") == "published"), None)
        if not pub:
            raise lab.LabError("This run's model is not published yet. Publish it first (the eval calls it on Fireworks serverless), or pass tuned_model.", 409)
        tuned_model = pub["model"]
    if not base_model.startswith("accounts/") or not tuned_model.startswith("accounts/"):
        raise lab.LabError("Give run_id (of a published run), or base_model and tuned_model as Fireworks model ids.")
    if base_model == tuned_model:
        raise lab.LabError("base_model and tuned_model are the same model.")
    try:
        rubric = judge_mod.load_rubric(body.get("rubric"), body.get("rubric_overrides"))
        judge_model = judge_mod.check_judge_model(body.get("judge_model") or judge_mod.DEFAULT_JUDGE)
    except judge_mod.RubricError as exc:
        raise lab.LabError(str(exc)) from None
    effort = body.get("reasoning_effort", DEFAULTS["reasoning_effort"])
    effort = None if effort in (None, "off") else effort
    if effort is not None and effort not in EFFORTS:
        raise lab.LabError("reasoning_effort must be low, medium, high or off (sends none, for non-reasoning models).")

    dataset_id = str(body.get("dataset_id") or (run or {}).get("dataset_id") or "")
    dataset = st.read(f"datasets/{dataset_id}.json") if dataset_id else None
    if dataset_id and not dataset:
        raise lab.LabError("No such dataset.", 404)
    row_errors = []
    if body.get("rows") is not None:
        rows, row_errors = custom_rows(body["rows"])
        source = "rows"
    elif dataset:
        rows = [(c, {}) for c in dataset.get("eval") or []]
        source = f"held-out split of {dataset.get('name') or dataset_id}"
        if not rows:
            raise lab.LabError("This dataset has no held-out examples (it was made with eval_fraction 0). Pass rows, or make a dataset with a held-out split.")
    else:
        raise lab.LabError("Give run_id or dataset_id (its held-out split is used), or rows.")

    # Leak check: an example whose prompt also appears in the training split
    # measures memory, not skill. Drop it.
    trained = {prompt_key(c[:-1]) for c in (dataset or {}).get("train") or []}
    kept = [(m, e) for m, e in rows if prompt_key(m[:-1]) not in trained]
    leak = {"checked_against": dataset_id or None, "dropped": len(rows) - len(kept), "rejected_rows": row_errors[:50]}
    limit = _number(body, "max_examples")
    items = [to_item(i, m, e) for i, (m, e) in enumerate(kept[:limit])]
    if not items:
        raise lab.LabError("No examples left to evaluate" + (" (all of them also appear in the training data)." if leak["dropped"] else "."))
    config = {
        "base_model": base_model, "tuned_model": tuned_model, "judge_model": judge_model,
        "rubric_id": rubric["id"], "rubric": rubric,
        "max_tokens": _number(body, "max_tokens"), "judge_max_tokens": _number(body, "judge_max_tokens"),
        "reasoning_effort": effort, "temperature": 0.0,
        "run_id": (run or {}).get("id"), "dataset_id": dataset_id or None, "dataset_sha256": (dataset or {}).get("sha256"),
        "source": source,
    }
    return config, items, leak


def estimate_eval(st: lab.Store, body: dict) -> dict:
    config, items, leak = resolve(st, body)
    est = estimate(items, config)
    return {"estimate": est, "leak_check": leak, "config": public_config(config),
            "agent_limit_usd": AGENT_SELF_LIMIT_USD,
            "approval_needed_for_agents": est["worst"]["cost_usd"] > AGENT_SELF_LIMIT_USD}


def public_config(config: dict) -> dict:
    rubric = config["rubric"]
    return {k: v for k, v in config.items() if k != "rubric"} | {"rubric": {
        "id": rubric["id"], "name": rubric["name"], "criteria": [{k: c.get(k) for k in ("id", "name", "weight")} for c in rubric["criteria"]],
        "automatic": rubric["automatic"], "primary": rubric["primary"], "judge": rubric["judge"], "has_policy": bool(rubric.get("policy"))}}


def start_eval(st: lab.Store, body: dict, by: dict) -> dict:
    config, items, leak = resolve(st, body)
    est = estimate(items, config)
    cap = body.get("max_cost_usd")
    approval = body.get("owner_approval") if isinstance(body.get("owner_approval"), dict) else None
    if cap is None:
        cap = (approval or {}).get("max_cost_usd")
    if cap is None and by.get("kind") != "agent":
        cap = math.ceil(est["worst"]["cost_usd"] * 100) / 100 or 0.01
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or cap <= 0:
        raise lab.LabError(f"Set max_cost_usd, the hard spending cap for this eval (estimate: about ${est['likely']['cost_usd']:.2f}, at most ${est['worst']['cost_usd']:.2f}).")
    if cap < est["likely"]["cost_usd"]:
        raise lab.LabError(f"The cap ${cap:.2f} is below the likely cost ${est['likely']['cost_usd']:.2f}; raise it or evaluate fewer examples (max_examples).")
    if by.get("kind") == "agent" and min(cap, est["worst"]["cost_usd"]) > AGENT_SELF_LIMIT_USD:
        if not approval or approval.get("approved") is not True or not str(approval.get("owner_message") or "").strip():
            raise lab.LabError(
                f"This eval can bill your Fireworks account up to ${min(cap, est['worst']['cost_usd']):.2f}. Agents may run evals up to "
                f"${AGENT_SELF_LIMIT_USD:.2f} on their own. Show the owner the models, example count and estimate, then call again with "
                "owner_approval {approved: true, owner_message: '<their exact words>', max_cost_usd: <their limit>}.", 403)
    eval_id = lab.new_id("eval")
    label = (str(body.get("label") or "").strip() or f"{config['tuned_model'].rsplit('/', 1)[-1]} vs {config['base_model'].rsplit('/', 1)[-1]}")[:80]
    record = {
        "id": eval_id, "label": label, "status": "queued", "created_at": lab.now(), "by": by,
        "not_for_training": True,
        "config": config, "estimate": est, "leak_check": leak, "max_cost_usd": round(float(cap), 4),
        "approval": approval and {**approval, "recorded_at": lab.now()},
        "items": items,
        "spend": {"cost_usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "calls": 0},
        "events": [],
    }
    event(record, f"Queued {len(items)} held-out examples by {lab.actor_label(by).lower()}; spending cap ${cap:.2f}. The background runner starts within a minute.")
    with st.lock():
        st.write(f"{FOLDER}/{eval_id}.json", record)
    st.append_audit({"action": "eval_started", "by": by, "eval_id": eval_id, "label": label, "base_model": config["base_model"],
                     "tuned_model": config["tuned_model"], "judge_model": config["judge_model"], "rubric": config["rubric_id"],
                     "examples": len(items), "dataset_id": config["dataset_id"], "dataset_sha256": config["dataset_sha256"],
                     "estimate_usd": est["worst"]["cost_usd"], "cap_usd": cap, "approval": record["approval"], "outcome": "queued"})
    return summary(record)


def progress(record: dict) -> dict:
    items = record.get("items", [])
    generated = sum(1 for i in items for s in ("base", "tuned") if s in i)
    judging = record["config"]["rubric"]["judge"]
    judgeable = [i for i in items if report_mod._usable(i.get("base")) and report_mod._usable(i.get("tuned"))]
    return {"generated": generated, "generate_total": 2 * len(items),
            "judged": sum(len(i.get("judge") or {}) for i in items) if judging else 0,
            "judge_total": 2 * len(judgeable) if judging else 0}


def summary(record: dict) -> dict:
    keep = ("id", "label", "status", "created_at", "started_at", "finished_at", "by", "error", "waiting", "max_cost_usd", "spend", "leak_check")
    verdict = (record.get("report") or {}).get("verdict") or {}
    return {k: record.get(k) for k in keep} | {
        "config": public_config(record["config"]), "progress": progress(record),
        "estimate": {k: record["estimate"][k] for k in ("examples", "calls", "worst", "likely")},
        "verdict": {k: verdict.get(k) for k in ("level", "line", "wins", "ties", "losses", "n", "ship_ready")} if verdict else None,
    }


def get_eval(st: lab.Store, eval_id: str) -> dict:
    record = st.read(f"{FOLDER}/{eval_id}.json") if eval_id else None
    if not record:
        raise lab.LabError("No such eval.", 404)
    return record


def eval_status(st: lab.Store, eval_id: str, examples: bool = True) -> dict:
    record = get_eval(st, eval_id)
    control = st.read(f"{FOLDER}/{eval_id}.control.json", {}) or {}
    rep = record.get("report") or report_mod.build(record, record["config"]["rubric"])
    if not examples:
        rep = {k: v for k, v in rep.items() if k != "examples"}
    return summary(record) | {"report": rep, "final": "report" in record, "events": record.get("events", [])[-30:],
                              "stop_requested": bool(control.get("stop"))}


def list_evals(st: lab.Store, run_id: str | None = None) -> dict:
    return {"evals": [summary(r) for r in _records(st, FOLDER) if not run_id or r["config"].get("run_id") == run_id][:50]}


def stop_eval(st: lab.Store, eval_id: str, by: dict) -> dict:
    record = get_eval(st, eval_id)
    if record["status"] not in ACTIVE:
        return {"id": eval_id, "status": record["status"], "note": "The eval is not running."}
    st.update(f"{FOLDER}/{eval_id}.control.json", lambda c: (c or {}) | {"stop": True, "by": by, "at": lab.now()}, {})
    st.append_audit({"action": "eval_stop_requested", "by": by, "eval_id": eval_id, "outcome": "requested"})
    return {"id": eval_id, "status": record["status"], "note": "Stopping after the calls in flight; the report covers what finished."}


def rubrics() -> dict:
    return {"rubrics": [{k: r.get(k) for k in ("id", "name", "description", "criteria", "automatic", "primary")} | {"judge": r.get("judge", True) is not False}
                        for r in judge_mod.list_rubrics()],
            "default_judge": judge_mod.DEFAULT_JUDGE, "defaults": DEFAULTS, "limits": LIMITS}


# ---------------------------------------------------------------- the runner

class EvalRunner:
    def __init__(self, store: lab.Store, client_factory=None, clock=time.time):
        self.store = store
        self.client_factory = client_factory or (lambda: Fireworks())
        self.clock = clock

    def active(self) -> list[str]:
        return [r["id"] for r in _records(self.store, FOLDER) if r.get("status") in ACTIVE]

    def tick(self, budget: float = 50.0) -> bool:
        """Advance active evals until the budget is spent. True if any is still active."""
        deadline = self.clock() + budget
        for eval_id in self.active():
            while self.clock() < deadline and self.advance(eval_id, deadline):
                pass
        return bool(self.active())

    def save(self, record: dict) -> None:
        with self.store.lock():
            self.store.write(f"{FOLDER}/{record['id']}.json", record)

    def advance(self, eval_id: str, deadline: float) -> bool:
        """One batch of work. True when it made progress and more may follow."""
        record = self.store.read(f"{FOLDER}/{eval_id}.json")
        if not record or record.get("status") not in ACTIVE:
            return False
        if record.get("retry_at") and self.clock() < record["retry_at"]:
            return False
        control = self.store.read(f"{FOLDER}/{eval_id}.control.json", {}) or {}
        if control.get("stop"):
            return self.finish(record, "stopped", "Stopped on request.")
        if record["status"] == "queued":
            record.update(status="generating", started_at=lab.now())
            event(record, "Asking the base and tuned models for answers (temperature 0).")
            self.save(record)
            return True
        tasks = self.pending(record)
        if not tasks:
            if record["status"] == "generating" and record["config"]["rubric"]["judge"]:
                record["status"] = "judging"
                event(record, f"Answers in. Judging each example twice with the answers swapped ({record['config']['judge_model'].rsplit('/', 1)[-1]}).")
                self.save(record)
                return True
            return self.finish(record, "completed", "Done.")
        batch = self.affordable(record, tasks)
        if not batch:
            return self.finish(record, "capped", f"Stopped at the ${record['max_cost_usd']:.2f} spending cap.")
        return self.run_batch(record, batch, deadline)

    def pending(self, record: dict) -> list[tuple]:
        items = record["items"]
        if record["status"] == "generating":
            return [(i["index"], side) for i in items for side in ("base", "tuned") if side not in i]
        return [(i["index"], order) for i in items
                if report_mod._usable(i.get("base")) and report_mod._usable(i.get("tuned"))
                for order in judge_mod.ORDERS if order not in (i.get("judge") or {})]

    def worst_cost(self, record: dict, task: tuple) -> float:
        config, table = record["config"], prices(record["config"])
        item = record["items"][task[0]]
        p = prompt_tokens(item)
        if task[1] in ("base", "tuned"):
            return call_cost(table[task[1]], p, config["max_tokens"])
        answers = sum(approx((item.get(s) or {}).get("text", "")) for s in ("base", "tuned"))
        tin = JUDGE_OVERHEAD_TOKENS + p + approx(item.get("reference", "")) + answers + approx(config["rubric"].get("policy", ""))
        return call_cost(table["judge"], tin, config["judge_max_tokens"])

    def affordable(self, record: dict, tasks: list[tuple]) -> list[tuple]:
        """The next tasks whose worst-case cost still fits under the cap."""
        room = record["max_cost_usd"] - record["spend"]["cost_usd"]
        batch = []
        for task in tasks[:CONCURRENCY]:
            cost = self.worst_cost(record, task)
            if cost > room:
                break
            room -= cost
            batch.append(task)
        return batch

    def call(self, fw, record: dict, task: tuple, timeout: float) -> dict:
        config = record["config"]
        item = record["items"][task[0]]
        extra = {"reasoning_effort": config["reasoning_effort"]} if config.get("reasoning_effort") else {}
        started = self.clock()
        if task[1] in ("base", "tuned"):
            model = config[f"{task[1]}_model"]
            answer = fw.chat(model, item["prompt"], max_tokens=config["max_tokens"], temperature=0.0, timeout=timeout, **extra)
        else:
            a, b = judge_mod.order_answers(task[1], item["base"].get("text", ""), item["tuned"].get("text", ""))
            messages = judge_mod.judge_messages(config["rubric"], item["prompt"], item.get("reference", ""), a, b)
            answer = fw.chat(config["judge_model"], messages, max_tokens=config["judge_max_tokens"], temperature=0.0, timeout=timeout, **extra)
        answer["latency_s"] = round(self.clock() - started, 3)
        return answer

    def run_batch(self, record: dict, batch: list[tuple], deadline: float) -> bool:
        fw = self.client_factory()
        timeout = max(30.0, min(120.0, deadline - self.clock() + 30))
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = [(task, pool.submit(self.call, fw, record, task, timeout)) for task in batch]
            outcomes = []
            for task, future in futures:
                try:
                    outcomes.append((task, future.result(), None))
                except FireworksError as exc:
                    outcomes.append((task, None, exc))
                except Exception as exc:  # a malformed answer must not kill the tick
                    outcomes.append((task, None, FireworksError("rejected", f"unreadable answer ({type(exc).__name__})")))
        table = prices(record["config"])
        stop_reason = None
        for task, answer, exc in outcomes:
            item = record["items"][task[0]]
            key = task[1]
            if answer is not None:
                usage = answer.get("usage") or {}
                price = table[key if key in ("base", "tuned") else "judge"]
                spend = record["spend"]
                spend["prompt_tokens"] += usage.get("prompt_tokens") or 0
                spend["completion_tokens"] += usage.get("completion_tokens") or 0
                spend["calls"] += 1
                spend["cost_usd"] = round(spend["cost_usd"] + call_cost(price, usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0), 6)
                record["reject_streak"] = 0
                if key in ("base", "tuned"):
                    item[key] = {k: answer.get(k) for k in ("text", "finish_reason", "usage", "latency_s")} | {"reasoning_chars": len(answer.get("reasoning") or "")}
                else:
                    self.store_verdict(record, item, key, answer)
                continue
            stop_reason = self.handle_error(record, item, key, exc) or stop_reason
        if all(answer is not None for _, answer, _ in outcomes):
            record.update(busy_errors=0, waiting=None, retry_at=None)
        if stop_reason:
            status, message = stop_reason
            return self.finish(record, status, message)
        self.save(record)
        return True

    def store_verdict(self, record: dict, item: dict, order: str, answer: dict) -> None:
        verdicts = item.setdefault("judge", {})
        meta = {"latency_s": answer.get("latency_s"), "usage": answer.get("usage")}
        try:
            verdicts[order] = judge_mod.parse_verdict(answer.get("text") or "", record["config"]["rubric"]) | meta
        except ValueError as exc:
            reason = str(exc) if answer.get("finish_reason") != "length" else "the judge ran out of tokens (raise judge_max_tokens)"
            verdicts[order] = {"error": reason, "raw": (answer.get("text") or "")[:300]} | meta

    def handle_error(self, record: dict, item: dict, key: str, exc: FireworksError):
        """Record one failed call. Returns (status, message) when the whole eval must end."""
        what = {"base": "base model", "tuned": "tuned model"}.get(key, "judge")
        low = (exc.message or "").lower()
        if exc.status == 402 or "insufficient" in low and ("balance" in low or "credit" in low) or "payment required" in low:
            return "out_of_credit", f"Fireworks refused for lack of credit (402): {exc.message}. Add credit on Fireworks; the report covers what finished."
        if exc.kind == "denied":
            message = "Waiting for you to allow Fireworks Lab to use your Fireworks key for inference. Open Fireworks Lab and approve the request."
            if record.get("waiting") != message:
                event(record, message, "warn")
            record.update(waiting=message, retry_at=self.clock() + 60)
            return None
        if exc.kind in ("busy", "slot_taken"):
            record["busy_errors"] = record.get("busy_errors", 0) + 1
            retries = item.setdefault("retries", {})
            retries[key] = retries.get(key, 0) + 1
            if retries[key] > MAX_BUSY_RETRIES:
                self.mark_failed(item, key, f"Fireworks stayed busy ({exc.message})")
                event(record, f"Example {item['index'] + 1}: gave up on the {what} after {MAX_BUSY_RETRIES} retries ({exc.message}).", "warn")
            else:
                delay = min(120, 10 * 2 ** min(record["busy_errors"], 4))
                record.update(retry_at=self.clock() + delay, waiting=f"Fireworks is busy; retrying in {delay} s.")
            return None
        if exc.kind == "gone":
            hint = " Publish (load) the tuned model first." if key == "tuned" else ""
            return "failed", f"Fireworks does not serve the {what} ({exc.message}).{hint}"
        record["reject_streak"] = record.get("reject_streak", 0) + 1
        if record["reject_streak"] >= MAX_REJECT_STREAK:
            return "failed", f"Fireworks refused {record['reject_streak']} calls in a row; last: {exc.message}"
        self.mark_failed(item, key, exc.message)
        event(record, f"Example {item['index'] + 1}: Fireworks refused the {what} call ({exc.message}).", "warn")
        return None

    @staticmethod
    def mark_failed(item: dict, key: str, message: str) -> None:
        if key in ("base", "tuned"):
            item[key] = {"error": message}
        else:
            item.setdefault("judge", {})[key] = {"error": message}

    def finish(self, record: dict, status: str, message: str) -> bool:
        record.update(status=status, finished_at=lab.now(), waiting=None, retry_at=None)
        if status != "completed":
            record["error"] = message if status == "failed" else None
            event(record, message, "warn" if status != "failed" else "error")
        record["report"] = report_mod.build(record, record["config"]["rubric"])
        if status == "completed":
            event(record, record["report"]["verdict"]["line"])
        self.save(record)
        self.store.append_audit({"action": "eval_finished", "eval_id": record["id"], "by": {"kind": "system"}, "outcome": status,
                                 "verdict": record["report"]["verdict"]["level"], "cost_usd": record["spend"]["cost_usd"]})
        return False


def tick(store: lab.Store, budget: float = 50.0, client_factory=None) -> bool:
    """Entry point for the app's runner job."""
    return EvalRunner(store, client_factory).tick(budget)


# ---------------------------------------------------------------- service hooks

def route(st: lab.Store, method: str, parts: list[str], body: dict, query: dict, by: dict):
    """HTTP routes under /evals. Returns NotImplemented for paths it does not own."""
    if parts[:1] != ["evals"]:
        return NotImplemented
    rest = parts[1:]
    if method == "GET" and rest == ["rubrics"]:
        return rubrics()
    if method == "POST" and rest == ["estimate"]:
        return estimate_eval(st, body)
    if method == "POST" and rest == []:
        return start_eval(st, body, by)
    if method == "GET" and rest == []:
        return list_evals(st, query.get("run_id"))
    if method == "GET" and len(rest) == 1:
        return eval_status(st, rest[0])
    if method == "POST" and len(rest) == 2 and rest[1] == "stop":
        return stop_eval(st, rest[0], by)
    raise lab.LabError("Not found.", 404)


def tool_estimate_eval(st, args, by):
    return estimate_eval(st, args)


def tool_start_eval(st, args, by):
    return start_eval(st, args, by)


def tool_eval_status(st, args, by):
    if not args.get("eval_id"):
        return list_evals(st, args.get("run_id"))
    out = eval_status(st, str(args["eval_id"]), examples=False)
    out["events"] = out["events"][-10:]
    return out


def tool_stop_eval(st, args, by):
    return stop_eval(st, str(args.get("eval_id") or ""), by)


TOOLS = {"estimate_eval": tool_estimate_eval, "start_eval": tool_start_eval,
         "eval_status": tool_eval_status, "stop_eval": tool_stop_eval}
