"""The training and publishing state machine, advanced by the once-a-minute job.

Every run and publication is a JSON record in app storage. The runner is the
only writer of runs/<id>.json and publishes/<id>.json after creation; the
service and agent tools only create records and write the separate
*.control.json files (stop, unpublish). Each step persists before and after
every Fireworks call, so a closed app, a killed job or a server restart resumes
from the last saved point: submitted futures are polled again by request id
and seq_id continues where it stopped.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import lab
from evals import harness as evals
from fw_client import Fireworks, FireworksError

DUMMY_A, DUMMY_B = "Zq", "Wv"
PREP_CHUNK = 24
MAX_BUSY_RETRIES = 12
SLOT_WAIT_LIMIT = 60 * 60
CATALOG_MAX_AGE = 6 * 3600
# End-of-run report (write_reports): written once when a run finishes, with
# the verdict, the version to publish and a few real answers to held-out
# questions. The answers come from the run's published model: a saved version
# that is not published cannot be sampled through the key vault. Fireworks
# needs more than a minute to load a saved GLM version before its first byte
# and the vault stops waiting after 60 s. Probed 2026-12-15 on a live free run:
# 8 of 8 streamed tries on the session and standalone sampler routes failed at
# 60 s; the Tinker futures path (create_sampling_session / asample) is not
# served on serverless (404). Published versions answer in seconds. The base
# model is no comparison at this size: GLM 5.3 Flash spends all 200 tokens
# thinking and returns no visible answer.
REPORT_QUESTIONS = 3
SAMPLE_MAX_TOKENS = 200
SAMPLE_TRIES = 3
SAMPLE_BLOCKED_RETRY = 1800  # after "out of credits", look again in 30 min
# Publishing the recommended version also scores it once: a small eval of
# the published model against its base on a few held-out examples, under the
# owner's cap (settings auto_score_max_usd). Saved versions can't be scored
# before publishing for the same reason they can't answer (see above).
AUTO_SCORE_EXAMPLES = 8


def event(record: dict, text: str, level: str = "info") -> None:
    events = record.setdefault("events", [])
    events.append({"t": lab.now(), "level": level, "text": text})
    del events[:-200]


# ---------------------------------------------------------------- shared lookups

def account_id(store: lab.Store, fw: Fireworks, refresh: bool = False) -> str:
    cached = store.read("account.json")
    if cached and cached.get("account") and not refresh:
        return cached["account"]
    account = fw.account()
    store.write("account.json", {"account": account, "checked_at": lab.now()})
    return account


def catalog(store: lab.Store, fw: Fireworks | None, refresh: bool = False) -> dict:
    cached = store.read("catalog.json")
    fresh = cached and lab.now() - cached.get("fetched_at", 0) < CATALOG_MAX_AGE
    if fw is None or (fresh and not refresh):
        return cached or {"fetched_at": 0, "models": []}
    models = fw.trainable_models()
    for m in models:
        m["free"] = m["id"] in lab.FREE_TIER_MODELS
        price = lab.price_for(m["id"])
        m["train_price"] = price["train"] if price else None
    models.sort(key=lambda m: (not m["free"], not m["servable_after_tuning"], m["name"].lower()))
    value = {"fetched_at": lab.now(), "models": models, "prices_as_of": lab.PRICES_AS_OF}
    store.write("catalog.json", value)
    return value


def model_info(store: lab.Store, model: str) -> dict | None:
    return next((m for m in catalog(store, None)["models"] if m["id"] == model), None)


def picker_request(method: str, body: dict | None = None) -> tuple[int, dict]:
    """The Möbius runtime-models API for this app's model provider."""
    base = (os.environ.get("API_BASE_URL") or "http://127.0.0.1:8000").rstrip("/")
    url = f"{base}/api/auth/providers/app-{os.environ['APP_ID']}/runtime-models"
    headers = {"Authorization": f"Bearer {os.environ['APP_TOKEN']}"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except ValueError:
            return exc.code, {}
    except (urllib.error.URLError, OSError):
        return 0, {}


# ---------------------------------------------------------------- runner

class Runner:
    def __init__(self, store: lab.Store, client_factory=None, clock=time.time, sleep=time.sleep, picker=picker_request):
        self.store = store
        self.client_factory = client_factory or (lambda free: Fireworks(free_tier=free))
        self.clock = clock
        self.sleep = sleep
        self.picker = picker

    # -- the tick
    def tick(self, budget: float = 50.0) -> None:
        deadline = self.clock() + budget
        if budget > 60:
            self.write_reports(deadline - 30)
        while self.clock() < deadline:
            moved = False
            for run_id in self.active_runs():
                if self.clock() >= deadline:
                    break
                moved = self.advance_run(run_id, deadline) or moved
            for pub_id in self.active_publishes():
                if self.clock() >= deadline:
                    break
                moved = self.advance_publish(pub_id) or moved
            if not moved:
                if not self.active_runs() and not self.active_publishes():
                    return
                self.sleep(min(3.0, max(0.0, deadline - self.clock())))

    def active_runs(self) -> list[str]:
        out = []
        for name in self.store.list("runs"):
            if name.endswith(".json") and name.count(".") == 1:
                run = self.store.read(f"runs/{name}")
                if run and run.get("status") in lab.ACTIVE_RUN_STATES:
                    out.append(run["id"])
        return out

    def active_publishes(self) -> list[str]:
        out = []
        for name in self.store.list("publishes"):
            if name.endswith(".json") and name.count(".") == 1:
                pub = self.store.read(f"publishes/{name}")
                if not pub:
                    continue
                control = self.store.read(f"publishes/{pub['id']}.control.json", {}) or {}
                waiting_picker = pub.get("status") == "published" and (pub.get("picker") or {}).get("state") != "registered"
                if pub.get("status") in {"queued", "promoting", "loading", "deploying", "registering", "unpublishing"} or waiting_picker or (
                        control.get("unpublish") and pub.get("status") in {"published", "failed"}):
                    out.append(pub["id"])
        return out

    # -- end-of-run report (see REPORT_QUESTIONS)
    def write_reports(self, deadline: float) -> bool:
        """Give every finished run its report once (again after Continue
        training), then fill its sample answers from a published version of
        it. Kept in runs/<id>.report.json, which only this runner writes; the
        run record itself is never touched."""
        moved = False
        pubs = [p for p in (self.store.read(f"publishes/{n}") for n in self.store.list("publishes") if n.count(".") == 1) if p]
        for name in self.store.list("runs"):
            if self.clock() >= deadline:
                break
            if not (name.endswith(".json") and name.count(".") == 1):
                continue
            run = self.store.read(f"runs/{name}") or {}
            if run.get("status") not in ("completed", "stopped"):
                continue
            key = f"runs/{run['id']}.report.json"
            report = self.store.read(key)
            step = (run.get("progress") or {}).get("step")
            if not report or report.get("as_of_step") != step:
                report = new_report(self.store, run)
                self.store.write(key, report)
                moved = True
            moved = self.fill_samples(run, report, pubs, key, deadline) or moved
            moved = self.start_auto_score(run, report, pubs, key) or moved
        return moved

    def start_auto_score(self, run: dict, report: dict, pubs: list[dict], key: str) -> bool:
        """Once the report's recommended version is live from a publish that
        asked for it (publish auto_score), start its eval with the harness.
        Publications from before this existed have no auto_score: never
        scored behind the owner's back (they press Score it)."""
        recommended = (report.get("recommended") or {}).get("step")
        if report.get("score") or recommended is None:
            return False
        final_step = (run.get("checkpoint") or {}).get("step")
        pub = next((p for p in pubs if p.get("run_id") == run["id"] and p.get("status") == "published" and p.get("auto_score")
                    and (p.get("step") if p.get("step") is not None else final_step) == recommended), None)
        if not pub:
            return False
        cap = (self.store.read("settings.json", {}) or {}).get("auto_score_max_usd", lab.DEFAULT_SETTINGS["auto_score_max_usd"])
        dataset = self.store.read(f"datasets/{run.get('dataset_id')}.json") or {}
        body = {"run_id": run["id"], "tuned_model": pub["model"], "rubric": pick_rubric(dataset), "max_examples": AUTO_SCORE_EXAMPLES,
                "max_cost_usd": cap, "label": f"Automatic score: {run.get('label') or run['id']}, step {recommended}"[:80]}
        try:
            started = evals.start_eval(self.store, body, {"kind": "system"})
            score = {"eval_id": started["id"], "publish_id": pub["id"], "step": recommended, "rubric": body["rubric"], "at": lab.now()}
        except lab.LabError as exc:
            score = {"error": exc.message, "publish_id": pub["id"], "step": recommended, "at": lab.now()}
        report["score"] = score
        self.store.write(key, report)
        return True

    def fill_samples(self, run: dict, report: dict, pubs: list[dict], key: str, deadline: float) -> bool:
        samples = report["samples"]
        if samples["status"] in ("ready", "none") or self.clock() - (samples.get("blocked_at") or -1e12) < SAMPLE_BLOCKED_RETRY:
            return False
        final_step = (run.get("checkpoint") or {}).get("step")
        live = [p for p in pubs if p.get("run_id") == run["id"] and p.get("status") == "published"]
        if not live:
            return False
        recommended = (report.get("recommended") or {}).get("step")
        pub = next((p for p in live if (p.get("step") if p.get("step") is not None else final_step) == recommended), live[0])
        pub_step = pub.get("step") if pub.get("step") is not None else final_step
        fw = self.client_factory(False)
        moved = False
        for item in samples["items"]:
            if self.clock() >= deadline:
                break
            if item.get("answer") is not None and item.get("model") == pub["model"] or item.get("tries", 0) >= SAMPLE_TRIES:
                continue
            try:
                answer = fw.chat(pub["model"], item["messages"], max_tokens=SAMPLE_MAX_TOKENS, temperature=0, timeout=55)
                item.update(answer=clean_answer(answer["text"]), finish=answer.get("finish_reason"), model=pub["model"], step=pub_step, at=lab.now())
                item.pop("error", None)
            except FireworksError as exc:
                if exc.kind == "no_credits":
                    samples.update(status="blocked", blocked=exc.message, blocked_at=self.clock())
                    self.store.write(key, report)
                    return True
                item["tries"] = item.get("tries", 0) + 1
                item["error"] = exc.message[:300]
            moved = True
        done = all(i.get("answer") is not None and i.get("model") == pub["model"] or i.get("tries", 0) >= SAMPLE_TRIES for i in samples["items"])
        samples.update(status="ready" if done else "writing", model=pub["model"], step=pub_step, blocked=None)
        self.store.write(key, report)
        return moved

    # -- runs
    def save_run(self, run: dict) -> None:
        with self.store.lock():
            self.store.write(f"runs/{run['id']}.json", run)

    def advance_run(self, run_id: str, deadline: float) -> bool:
        """Do the next piece of work for one run. True when something moved."""
        run = self.store.read(f"runs/{run_id}.json")
        if not run or run.get("status") not in lab.ACTIVE_RUN_STATES:
            return False
        if run.get("retry_at") and self.clock() < run["retry_at"]:
            return False
        control = self.store.read(f"runs/{run_id}.control.json", {}) or {}
        fw = self.client_factory(run["free"])
        try:
            if control.get("stop") and run["status"] not in ("stopping", "saving"):
                return self.begin_stop(run, fw)
            moved = getattr(self, f"_{run['status']}")(run, fw, deadline)
            if run.get("busy_errors") or run.get("waiting"):
                run["busy_errors"], run["waiting"], run["retry_at"] = 0, None, None
                self.save_run(run)
            return moved
        except FireworksError as exc:
            self.handle_error(run, fw, exc)
            return False

    def handle_error(self, run: dict, fw: Fireworks, exc: FireworksError) -> None:
        if exc.kind == "denied":
            message = "Waiting for you to allow Fireworks Lab to use your Fireworks key on the training addresses. Open Fireworks Lab and approve the request."
            if run.get("waiting") != message:
                event(run, f"{message} (Key vault: {exc.message})", "warn")
            run.update(waiting=message, retry_at=self.clock() + 60)
        elif exc.kind in ("locked", "no_credits"):
            # The owner fixes these outside the app; keep the run paused and
            # look again every few minutes instead of failing or hammering.
            if run.get("waiting") != exc.message:
                event(run, exc.message, "warn")
            run.update(waiting=exc.message, retry_at=self.clock() + (120 if exc.kind == "locked" else 300))
        elif exc.kind == "slot_taken":
            run.setdefault("slot_wait_since", self.clock())
            message = "Fireworks runs one free training session per model at a time, and another session is using it. The run will start as soon as it is free (you can end the other session under Connection)."
            if self.clock() - run["slot_wait_since"] > SLOT_WAIT_LIMIT:
                return self.fail(run, fw, "The free training slot for this model stayed busy for an hour. End the other training session under Connection, then start the run again.")
            if run.get("waiting") != message:
                event(run, message, "warn")
            run.update(waiting=message, retry_at=self.clock() + 120)
        elif exc.kind == "busy":
            run["busy_errors"] = run.get("busy_errors", 0) + 1
            if run["busy_errors"] > MAX_BUSY_RETRIES:
                return self.fail(run, fw, f"Fireworks kept failing ({exc.message}). Start the run again later.")
            delay = min(300, 10 * 2 ** min(run["busy_errors"], 5))
            event(run, f"Fireworks is busy ({exc.message}); trying again in {delay} s.", "warn")
            run.update(waiting=f"Fireworks is busy; retrying ({run['busy_errors']}/{MAX_BUSY_RETRIES}).", retry_at=self.clock() + delay)
        else:
            return self.fail(run, fw, exc.message)
        self.save_run(run)

    def fail(self, run: dict, fw: Fireworks, reason: str) -> None:
        run.update(status="failed", failed_phase=run.get("status"), error=reason, finished_at=lab.now(), pending=[], waiting=None)
        event(run, f"Failed: {reason}", "error")
        self.end_session(run, fw)
        self.save_run(run)
        self.store.append_audit({"action": "run_failed", "run_id": run["id"], "by": {"kind": "system"}, "outcome": reason})

    def end_session(self, run: dict, fw: Fireworks) -> None:
        session = (run.get("fw") or {}).get("session_id")
        if not session or run["fw"].get("session_ended"):
            return
        try:
            fw.end_session(run["account"], session)
            run["fw"]["session_ended"] = True
            event(run, "Ended the Fireworks training session (frees the training slot).")
        except FireworksError as exc:
            event(run, f"Could not end the Fireworks training session ({exc.message}); it expires on its own.", "warn")

    # queued -> preparing
    def _queued(self, run, fw, deadline) -> bool:
        run["status"] = "preparing"
        run["started_at"] = lab.now()
        event(run, "Preparing the data with the model's own chat template.")
        self.save_run(run)
        return True

    # preparing: tokenize every example through the model's chat template
    def _preparing(self, run, fw, deadline) -> bool:
        model = run["base_model"]
        tok_key = f"tokenizer/{lab.slugify(model, 80)}.json"
        tok = self.store.read(tok_key) or {}
        if "tail" not in tok:
            probe = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]
            a = fw.render(model, probe + [{"role": "user", "content": DUMMY_A}])
            b = fw.render(model, probe + [{"role": "user", "content": DUMMY_B}])
            tok = {"tail": lab.tail_length(a, b), "model": model}
            self.store.write(tok_key, tok)
        dataset = self.store.read(f"datasets/{run['dataset_id']}.json")
        if not dataset:
            raise FireworksError("rejected", "The dataset for this run was deleted.")
        prepared = self.store.read(f"runs/{run['id']}.tokens.json") or {"train": [], "eval": [], "skipped": []}
        max_len = run["params"]["max_seq_len"]
        for split in ("train", "eval"):
            source = dataset[split]
            done = len(prepared[split]) + sum(1 for s in prepared["skipped"] if s["split"] == split)
            while done < len(source) and self.clock() < deadline:
                chunk = list(range(done, min(len(source), done + PREP_CHUNK)))
                with ThreadPoolExecutor(max_workers=6) as pool:
                    renders = list(pool.map(lambda i: self._render_example(fw, model, source[i], tok["tail"]), chunk))
                for i, example in zip(chunk, renders):
                    if isinstance(example, str):
                        prepared["skipped"].append({"split": split, "row": i, "reason": example})
                    elif len(example["tokens"]) > max_len:
                        prepared["skipped"].append({"split": split, "row": i, "reason": f"{len(example['tokens'])} tokens, longer than the maximum sequence length {max_len}"})
                    else:
                        prepared[split].append(example)
                done += len(chunk)
                self.store.write(f"runs/{run['id']}.tokens.json", prepared)
                run["prep"] = {"done": len(prepared["train"]) + len(prepared["eval"]) + len(prepared["skipped"]),
                               "total": len(dataset["train"]) + len(dataset["eval"])}
                self.save_run(run)
            if done < len(source):
                return True
        if not prepared["train"]:
            raise FireworksError("rejected", "No training example fits the maximum sequence length.")
        train_tokens = sum(len(e["tokens"]) for e in prepared["train"])
        eval_tokens = sum(len(e["tokens"]) for e in prepared["eval"])
        run["estimate"] = lab.estimate_run(run["base_model"], len(prepared["train"]), len(prepared["eval"]), train_tokens, eval_tokens, run["params"], exact=True)
        run["progress"]["total_steps"] = run["estimate"]["total_steps"]
        run["counts"] = {"train": len(prepared["train"]), "eval": len(prepared["eval"]), "skipped": len(prepared["skipped"])}
        skipped = f" Skipped {len(prepared['skipped'])} example(s) that did not fit." if prepared["skipped"] else ""
        event(run, f"Data ready: {len(prepared['train'])} training and {len(prepared['eval'])} held-out examples, {train_tokens:,} training tokens per epoch.{skipped}")
        run["status"] = "starting"
        event(run, "Starting a Fireworks training session.")
        self.save_run(run)
        return True

    @staticmethod
    def _render_example(fw, model, messages, tail):
        try:
            prompt = fw.render(model, messages[:-1])
            followed = fw.render(model, messages + [{"role": "user", "content": DUMMY_A}])
            return lab.answer_span(prompt, followed, tail)
        except ValueError as exc:
            return f"could not be prepared ({exc})"

    # starting: session + LoRA model
    def _starting(self, run, fw, deadline) -> bool:
        state = run.setdefault("fw", {})
        if not run.get("account"):
            run["account"] = account_id(self.store, fw)
        if not state.get("session_id"):
            state["session_id"] = fw.create_session(["fireworks-lab", run["id"]])
            state["next_seq"] = 1
            event(run, f"Training session {state['session_id']} opened.")
            self.save_run(run)
            return True
        if not state.get("create_request"):
            state["create_request"] = fw.submit("create_model", {
                "session_id": state["session_id"], "model_seq_id": 0, "base_model": run["base_model"],
                "lora_config": {"rank": run["params"]["lora_rank"]},
            })
            self.save_run(run)
            return True
        result = fw.poll(state["create_request"])
        if result is None:
            return self.keepalive(run, fw)
        state["model_id"] = result["model_id"]
        run["status"] = "training"
        run["slot_wait_since"] = None
        event(run, f"LoRA adapter created (rank {run['params']['lora_rank']}). Training begins; the first step warms up and can take a couple of minutes.")
        self.save_run(run)
        return True

    def keepalive(self, run, fw) -> bool:
        state = run.get("fw") or {}
        if state.get("session_id") and self.clock() - state.get("heartbeat_at", 0) > 60:
            try:
                fw.heartbeat(state["session_id"])
            except FireworksError as exc:
                if exc.kind in ("denied", "rejected", "gone"):
                    raise
            state["heartbeat_at"] = self.clock()
            self.save_run(run)
        return False

    def submit(self, run, fw, op: str, body: dict, kind: str, **meta) -> None:
        state = run["fw"]
        seq = state["next_seq"]
        request_id = fw.submit(op, {**body, "model_id": state["model_id"], "seq_id": seq})
        state["next_seq"] = seq + 1
        run.setdefault("pending", []).append({"kind": kind, "request_id": request_id, "seq_id": seq, "submitted_at": self.clock(), **meta})
        self.save_run(run)

    def prepared(self, run) -> dict:
        return self.store.read(f"runs/{run['id']}.tokens.json") or {"train": [], "eval": []}

    # training: one optimizer step at a time, futures pipelined
    def _training(self, run, fw, deadline) -> bool:
        if run.get("pending"):
            return self.collect(run, fw)
        progress = run["progress"]
        step, total = progress["step"], progress["total_steps"]
        data = self.prepared(run)
        evaluated = {e["step"] for e in run.get("evals", [])}
        auto = bool(run["params"].get("auto_stop") and data["eval"])
        submitted = False
        if data["eval"] and step in run["estimate"]["eval_steps"] and step not in evaluated:
            datums = [lab.to_datum(e) for e in data["eval"]]
            weight = sum(lab.weighted_tokens(e) for e in data["eval"])
            tokens = sum(len(e["tokens"]) for e in data["eval"])
            self.submit(run, fw, "forward", {"forward_input": {"data": datums, "loss_fn": "cross_entropy"}}, "eval", step=step, weight=weight, tokens=tokens)
            submitted = True
            if auto:
                return True  # auto-stop decides on this check before training on
        every = run["params"].get("checkpoint_every") or 0
        if auto and step in evaluated and step not in run.setdefault("best_checks", []):
            # The check at `step` measured the weights as they are now: stop
            # here if it stopped improving, else save them if they are the best yet.
            run["best_checks"].append(step)
            decision = lab.auto_stop_check(run)
            if decision:
                return self.auto_stop(run, fw, decision)
            periodic = every and step % every == 0
            if 0 < step < total and not periodic and lab.is_new_best(run, step):
                event(run, f"Best held-out loss so far at step {step}; saving this version.")
                self.submit(run, fw, "save_weights_for_sampler", {"path": f"b{step}"}, "save", step=step, save_name=f"b{step}")
                submitted = True
        saved = {c["step"] for c in run.get("checkpoints", [])}
        if every and 0 < step < total and step % every == 0 and step not in saved:
            # Pipelined like the rest: the save sees the weights after `step`.
            event(run, f"Saving a checkpoint at step {step}.")
            self.submit(run, fw, "save_weights_for_sampler", {"path": f"s{step}"}, "save", step=step, save_name=f"s{step}")
            submitted = True
        if any(not c.get("name") for c in run.get("checkpoints", [])):
            try:
                self.resolve_checkpoints(run, fw)
            except FireworksError:
                pass  # listing again after the next step is fine
        if step < total:
            picks = lab.batch_indices(len(data["train"]), step, run["params"], run["id"])
            batch = [data["train"][i] for i in picks]
            lr = lab.learning_rate_at(step, total, run["params"])
            self.submit(run, fw, "forward_backward", {"forward_backward_input": {"data": [lab.to_datum(e) for e in batch], "loss_fn": "cross_entropy"}},
                        "train", step=step, weight=sum(lab.weighted_tokens(e) for e in batch), tokens=sum(len(e["tokens"]) for e in batch), lr=lr)
            self.submit(run, fw, "optim_step", {"adam_params": {"learning_rate": lr, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.0}}, "optim", step=step)
            return True
        if submitted:
            return True
        return self.begin_save(run, fw, f"c{step}" if run.get("segments") else "final")

    def collect(self, run, fw) -> bool:
        """Poll pending futures in submission order; apply a step when all are in."""
        moved = False
        for item in run["pending"]:
            if "result" in item:
                continue
            try:
                result = fw.poll(item["request_id"])
            except FireworksError as exc:
                # A refused training-state save only costs the Continue option;
                # the publishable adapter is saved separately, so keep going.
                if item["kind"] != "state" or exc.kind != "rejected":
                    raise
                item["result"] = {"metrics": {}, "path": None, "error": exc.message, "done_at": self.clock()}
                event(run, f"Could not keep a resumable training state ({exc.message}); Continue training won't be available for this run.", "warn")
                self.save_run(run)
                continue
            if result is None:
                self.keepalive(run, fw)
                return moved
            item["result"] = {"metrics": result.get("metrics") or {}, "path": result.get("path"), "done_at": self.clock()}
            if item["kind"] in ("eval", "train") and "loss:sum" not in item["result"]["metrics"]:
                item["result"]["loss_sum"] = loss_from_outputs(result, self.prepared(run), item)
            moved = True
            self.save_run(run)
        self.apply_results(run)
        return True

    def apply_results(self, run) -> None:
        progress = run["progress"]
        price = (run["estimate"].get("price_per_million") or 0) if not run["free"] else 0
        for item in run["pending"]:
            metrics = item["result"]["metrics"]
            seconds = round(item["result"]["done_at"] - item["submitted_at"], 1)
            if item["kind"] == "eval":
                loss = metrics.get("loss:sum", item["result"].get("loss_sum"))
                point = {"step": item["step"], "loss": round(loss / max(1, item["weight"]), 5) if loss is not None else None, "tokens": item["tokens"], "t": lab.now()}
                run.setdefault("evals", []).append(point)
                progress["tokens_evaluated"] = progress.get("tokens_evaluated", 0) + item["tokens"]
                progress["cost_usd"] = round(progress.get("cost_usd", 0) + item["tokens"] * price / 1e6, 5)
            elif item["kind"] == "train":
                loss = metrics.get("loss:sum", item["result"].get("loss_sum"))
                run.setdefault("metrics", []).append({
                    "step": item["step"] + 1, "loss": round(loss / max(1, item["weight"]), 5) if loss is not None else None,
                    "lr": item["lr"], "tokens": item["tokens"], "seconds": seconds, "t": lab.now(),
                })
                progress["tokens_trained"] = progress.get("tokens_trained", 0) + item["tokens"]
                progress["cost_usd"] = round(progress.get("cost_usd", 0) + item["tokens"] * price / 1e6, 5)
            elif item["kind"] == "optim":
                progress["step"] = item["step"] + 1
                progress["epoch"] = item["step"] // run["estimate"]["steps_per_epoch"] + 1
            elif item["kind"] == "save":
                run.setdefault("checkpoint", {})["path"] = item["result"].get("path")
                run.setdefault("checkpoints", []).append({
                    "step": item.get("step", progress["step"]), "save_name": item.get("save_name"), "path": item["result"].get("path"),
                    "train_loss": (run.get("metrics") or [{}])[-1].get("loss"), "eval_loss": (run.get("evals") or [{}])[-1].get("loss"),
                    "saved_at": lab.now()})
            elif item["kind"] == "state" and item["result"].get("path"):
                run["resume"] = {"path": item["result"]["path"], "step": item.get("step", progress["step"]),
                                 "session_id": run["fw"].get("session_id"), "saved_at": lab.now()}
            elif item["kind"] == "load":
                event(run, f"Loaded the saved training state from step {item.get('step')}. Training continues.")
        run["pending"] = []
        durations = [m["seconds"] for m in run.get("metrics", [])[-5:]]
        remaining = progress["total_steps"] - progress["step"]
        progress["eta_seconds"] = round(sum(durations) / len(durations) * remaining) if durations and remaining > 0 else 0
        self.save_run(run)

    # stop and save
    def auto_stop(self, run, fw, decision: dict) -> bool:
        run["auto_stopped"] = decision | {"at": lab.now()}
        event(run, f"Held-out loss stopped improving after step {decision['plateau_step']}, so training stops automatically at step "
                   f"{decision['at_step']} of {decision['planned_steps']}. The best version (step {decision['best_step']}) is saved.")
        self.store.append_audit({"action": "run_auto_stopped", "run_id": run["id"], "by": {"kind": "system"}, "at_step": decision["at_step"],
                                 "best_step": decision["best_step"], "planned_steps": decision["planned_steps"], "outcome": "stopping"})
        return self.begin_stop(run, fw, why=None)

    def begin_stop(self, run, fw, why: str | None = "Stop requested.") -> bool:
        if why:
            event(run, why)
        segment_start = (run.get("segments") or [{}])[-1].get("from_step", 0)
        if run["status"] == "training" and run["progress"]["step"] > segment_start:
            run["status"] = "stopping"
            self.save_run(run)
            return True
        run["status"] = "stopped"
        run["finished_at"] = lab.now()
        if segment_start:
            run["progress"]["total_steps"] = run["progress"]["step"]
        self.end_session(run, fw)
        event(run, "Stopped before any new step finished; the model saved earlier is unchanged." if segment_start
              else "Stopped before any training step finished, so there is nothing to publish.")
        self.save_run(run)
        return True

    def _stopping(self, run, fw, deadline) -> bool:
        if run.get("pending"):
            return self.collect(run, fw)
        return self.begin_save(run, fw, f"stop-{run['progress']['step']}")

    def begin_save(self, run, fw, name: str) -> bool:
        """Save the publishable adapter, then the full training state
        (weights + optimizer) that Continue training resumes from."""
        step = run["progress"]["step"]
        run["stop_after_save"] = run["status"] == "stopping"
        run["status"] = "saving"
        event(run, f"Saving the trained adapter after step {step}.")
        self.submit(run, fw, "save_weights_for_sampler", {"path": name[:17]}, "save", step=step, save_name=name[:17])
        self.submit(run, fw, "save_weights", {"path": f"st{step}"[:17]}, "state", step=step)
        return True

    # resuming: a finished run continues from its saved training state in a
    # new session (Fireworks allows one free session per base, so the old one
    # was ended). The fresh LoRA model numbers its seq_ids from 1 again.
    def _resuming(self, run, fw, deadline) -> bool:
        state = run.setdefault("fw", {})
        segment = run["segments"][-1]
        if not state.get("session_id"):
            state["session_id"] = fw.create_session(["fireworks-lab", run["id"], "continue"])
            state["next_seq"] = 1
            event(run, f"Training session {state['session_id']} opened to continue.")
            self.save_run(run)
            return True
        if not state.get("create_request"):
            state["create_request"] = fw.submit("create_model", {
                "session_id": state["session_id"], "model_seq_id": 0, "base_model": run["base_model"],
                "lora_config": {"rank": run["params"]["lora_rank"]},
            })
            self.save_run(run)
            return True
        result = fw.poll(state["create_request"])
        if result is None:
            return self.keepalive(run, fw)
        state["model_id"] = result["model_id"]
        self.submit(run, fw, "load_weights", {"path": segment["resume_path"], "optimizer": True}, "load", step=segment["from_step"])
        run["status"] = "training"
        run["slot_wait_since"] = None
        event(run, f"Loading the training state saved at step {segment['from_step']}.")
        self.save_run(run)
        return True

    def resolve_checkpoints(self, run, fw) -> list[dict]:
        """Attach Fireworks' promotable checkpoint name to every save. Server
        ids embed the save name (run-<hex>-<name>[-<8hex>]), never equal it."""
        unresolved = [c for c in run.get("checkpoints", []) if not c.get("name")]
        if not unresolved:
            return run.get("checkpoints", [])
        listed = [c for c in fw.checkpoints(run["account"], run["fw"]["session_id"]) if c.get("promotable")]
        for ckpt in unresolved:
            tag = f"-{ckpt.get('save_name')}"
            match = [c for c in listed if (c["name"].rsplit("/", 1)[-1] + "-").find(tag + "-") >= 0]
            if match:
                ckpt["name"] = max(match, key=lambda c: c.get("createTime", ""))["name"]
        return run["checkpoints"]

    def _saving(self, run, fw, deadline) -> bool:
        if run.get("pending"):
            self.collect(run, fw)
            if run.get("pending"):
                return False
        final = self.resolve_checkpoints(run, fw)[-1] if run.get("checkpoints") else {}
        if not final.get("name"):
            raise FireworksError("busy", "the saved adapter is not listed yet")
        run.setdefault("checkpoint", {}).update(name=final["name"], step=final["step"], saved_at=lab.now())
        run["status"] = "stopped" if run.get("stop_after_save") else "completed"
        run["finished_at"] = lab.now()
        event(run, "Training finished. The adapter is saved and ready to publish." if run["status"] == "completed"
              else f"Stopped after step {run['progress']['step']}. What was trained so far is saved and can be published.")
        self.end_session(run, fw)
        self.save_run(run)
        self.store.append_audit({"action": "run_finished", "run_id": run["id"], "by": {"kind": "system"},
                                 "outcome": run["status"], "steps": run["progress"]["step"],
                                 "final_loss": (run.get("metrics") or [{}])[-1].get("loss"),
                                 "final_eval_loss": (run.get("evals") or [{}])[-1].get("loss")})
        return True

    # -- publications
    def save_pub(self, pub: dict) -> None:
        with self.store.lock():
            self.store.write(f"publishes/{pub['id']}.json", pub)

    def advance_publish(self, pub_id: str) -> bool:
        pub = self.store.read(f"publishes/{pub_id}.json")
        if not pub or (pub.get("retry_at") and self.clock() < pub["retry_at"]):
            return False
        control = self.store.read(f"publishes/{pub_id}.control.json", {}) or {}
        fw = self.client_factory(False)
        try:
            if control.get("unpublish") and pub["status"] not in ("unpublishing", "unpublished"):
                pub["status"] = "unpublishing"
                event(pub, "Unpublish requested.")
                self.save_pub(pub)
                return True
            status = pub["status"]
            if status == "published":
                return self.register_picker(pub)
            if pub.get("waiting") or pub.get("busy_errors"):
                pub.update(waiting=None, busy_errors=0)
                self.save_pub(pub)
            moved = getattr(self, f"_pub_{status}")(pub, fw)
            return moved
        except FireworksError as exc:
            if exc.kind in ("locked", "no_credits"):
                if pub.get("waiting") != exc.message:
                    event(pub, exc.message, "warn")
                pub.update(waiting=exc.message, retry_at=self.clock() + 300)
                self.save_pub(pub)
                return False
            if exc.kind in ("busy", "denied") and pub.get("busy_errors", 0) < MAX_BUSY_RETRIES:
                pub["busy_errors"] = pub.get("busy_errors", 0) + 1
                pub["retry_at"] = self.clock() + (60 if exc.kind == "denied" else 30)
                pub["waiting"] = exc.message
                self.save_pub(pub)
                return False
            pub.update(status="failed", error=exc.message, failed_phase=pub["status"])
            event(pub, f"Failed: {exc.message}", "error")
            self.save_pub(pub)
            self.store.append_audit({"action": "publish_failed", "publish_id": pub["id"], "by": {"kind": "system"}, "outcome": exc.message})
            return False

    def _pub_queued(self, pub, fw) -> bool:
        pub["status"] = "promoting"
        event(pub, f"Turning the saved adapter into the Fireworks model {pub['model']}.")
        self.save_pub(pub)
        return True

    def _pub_promoting(self, pub, fw) -> bool:
        try:
            existing = fw.get(pub["model"])
            if existing.get("state") == "READY":
                pub["status"] = "loading"
                event(pub, "The model already exists on Fireworks.")
                self.save_pub(pub)
                return True
        except FireworksError as exc:
            if exc.kind != "gone":
                raise
        fw.promote(pub["checkpoint"], pub["model"], pub["base_model"])
        pub["status"] = "loading"
        event(pub, "Model created on Fireworks.")
        self.save_pub(pub)
        return True

    def _pub_loading(self, pub, fw) -> bool:
        loaded = [d for d in fw.deployed(pub["account"]) if d.get("model") == pub["model"]]
        if loaded:
            pub["deployed_name"] = loaded[0]["name"]
        else:
            try:
                answer = fw.load_serverless(pub["account"], pub["model"])
            except FireworksError as exc:
                if exc.status == 429:
                    raise FireworksError("rejected", "Fireworks allows 3 loaded adapters per base model and all 3 are in use. Unload one under Published models, then publish again.", 429) from None
                raise
            pub["deployed_name"] = answer["name"]
        pub["status"] = "deploying"
        event(pub, "Loading the adapter onto Fireworks serverless (usually under a minute, up to 5).")
        self.save_pub(pub)
        return True

    def _pub_deploying(self, pub, fw) -> bool:
        state = fw.get(pub["deployed_name"]).get("state")
        if state == "DEPLOYED":
            pub["status"] = "published"
            pub["published_at"] = lab.now()
            pub["picker"] = {"state": "pending"}
            event(pub, f"Live on Fireworks as {pub['model']}.")
            self.save_pub(pub)
            self.store.append_audit({"action": "model_live", "publish_id": pub["id"], "model": pub["model"], "by": {"kind": "system"}, "outcome": "deployed"})
            return self.register_picker(pub)
        if state in ("FAILED", "ERROR", "UNDEPLOYED"):
            raise FireworksError("rejected", f"Fireworks could not load the adapter (state {state}).")
        pub["retry_at"] = self.clock() + 10
        self.save_pub(pub)
        return False

    def register_picker(self, pub) -> bool:
        picker = pub.setdefault("picker", {})
        if picker.get("state") == "registered" or self.clock() - picker.get("checked_at", 0) < 300 and picker.get("state") == "waiting_restart":
            return False
        status, body = self.picker("PATCH", {"upsert": [runtime_row(self.store, pub)], "remove": []})
        picker["checked_at"] = self.clock()
        if status == 200:
            picker.update(state="registered", message=None)
            event(pub, "Added to the Möbius model picker.")
        elif status in (404, 409, 405):
            picker.update(state="waiting_restart", message="Möbius needs a restart before it can list this model in the picker. It will be added automatically afterwards.")
        else:
            picker.update(state="error", message=f"The model picker refused it ({status}: {str(body)[:200]}).")
        self.save_pub(pub)
        return picker["state"] == "registered"

    def _pub_unpublishing(self, pub, fw) -> bool:
        if pub.get("deployed_name"):
            try:
                fw.unload(pub["deployed_name"])
            except FireworksError as exc:
                if exc.kind != "gone":
                    raise
        status, _ = self.picker("PATCH", {"upsert": [], "remove": [pub["model"]]})
        pub["status"] = "unpublished"
        pub["unpublished_at"] = lab.now()
        pub["picker"] = {"state": "removed" if status == 200 else "not_listed"}
        event(pub, "Unloaded from Fireworks and removed from the model picker. The model itself stays in your Fireworks account.")
        self.save_pub(pub)
        self.store.append_audit({"action": "model_unloaded", "publish_id": pub["id"], "model": pub["model"], "by": {"kind": "system"}, "outcome": "unpublished"})
        return True


def loss_from_outputs(result: dict, data: dict, item: dict) -> float | None:
    """Summed weighted cross-entropy when a future reports per-token outputs
    instead of a loss:sum metric (Tinker's forward returns target logprobs)."""
    outputs = result.get("loss_fn_outputs")
    if not isinstance(outputs, list) or not outputs:
        return None
    if item["kind"] == "eval":
        examples = data["eval"]
    else:
        return None
    total = 0.0
    for out, example in zip(outputs, examples):
        weights = lab.to_datum(example)["loss_fn_inputs"]["weights"]["data"]
        if isinstance(out.get("elementwise_loss"), dict):
            values, sign = out["elementwise_loss"].get("data") or [], 1.0
        elif isinstance(out.get("logprobs"), dict):
            values, sign = out["logprobs"].get("data") or [], -1.0
        else:
            return None
        total += sign * sum(v * w for v, w in zip(values, weights))
    return total


def new_report(store: lab.Store, run: dict) -> dict:
    """The report as the run finished: verdict, the version to publish, and the
    held-out questions its sample answers will reply to (filled once a version
    of the run is published)."""
    health = lab.training_health(run) or {}
    best = lab.best_saved_version(run)
    dataset = store.read(f"datasets/{run.get('dataset_id')}.json") or {}
    held = dataset.get("eval") or []
    prepared = store.read(f"runs/{run['id']}.tokens.json")
    rows = [r for r in (lab.held_out_rows(prepared) if prepared else range(len(held))) if r < len(held)][:REPORT_QUESTIONS]
    items = [{"row": r, "messages": held[r][:-1], "expected": held[r][-1]["content"], "answer": None} for r in rows]
    return {
        "as_of_step": (run.get("progress") or {}).get("step"), "generated_at": lab.now(), "status": run.get("status"),
        "verdict": {k: health.get(k) for k in ("headline", "pattern", "tone", "line", "suggestion", "plateau_step")},
        "recommended": {k: best.get(k) for k in ("step", "eval_loss", "name")} if best else None,
        "samples": {"status": "after_publish" if items else "none", "items": items, "max_tokens": SAMPLE_MAX_TOKENS},
    }


REVIEW_ANSWER = re.compile(r"^\s*(\d+\.\s+)?[\w./-]+\.\w+:\d+:", re.M)


def pick_rubric(dataset: dict) -> str:
    """code-review for review-style data (named so, or answers that cite
    file:line or say there are no issues), else general."""
    name = f"{dataset.get('name') or ''} {dataset.get('source') or ''}".lower()
    answers = [c[-1]["content"] for c in (dataset.get("eval") or dataset.get("train") or [])[:20] if c]
    review_like = sum(1 for a in answers if REVIEW_ANSWER.search(a) or a.strip().lower().startswith("no issues"))
    return "code-review" if "review" in name or (answers and review_like >= len(answers) / 2) else "general"


def clean_answer(text: str) -> str:
    """The visible answer: GLM-style output opens by closing its think block
    and ends at the next turn's special token."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    cut = text.find("<|")
    return (text[:cut] if cut >= 0 else text).strip()


def runtime_row(store: lab.Store, pub: dict) -> dict:
    info = model_info(store, pub["base_model"]) or {}
    context = 200000 if pub["base_model"].endswith("glm-5p3-flash") else min(max(info.get("context") or 131072, 1024), 262144)
    return {"id": pub["model"], "label": pub["label"][:100], "effort_levels": ["low", "medium", "high"],
            "context_window": context, "auto_compact_token_limit": int(context * 0.8), "input_modalities": ["text"]}
