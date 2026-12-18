"""Fireworks Lab service: the app screen's routes and the fireworks_* agent tools.

Each request is a fresh process with a 15 s limit (agent tools get longer), so
nothing here waits on training: it validates, records who asked for what, and
leaves the long work to the runner job (tick.py), which advances runs and
publications from their saved state.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
from pathlib import Path

import lab
import runner
from evals import harness as evals
from fw_client import Fireworks, FireworksError
from usecases import api as usecases_api
from datadoctor import api as doctor

HERE = Path(__file__).resolve().parent
PROTECTED = ("/data/cli-auth", "/data/.secret-key", "/data/service-token.txt")


def store() -> lab.Store:
    return lab.Store(os.environ.get("APP_STORAGE_DIR") or Path(os.environ.get("DATA_DIR", "/data")) / "apps" / os.environ["APP_ID"])


def fw(free: bool = False) -> Fireworks:
    return Fireworks(free_tier=free)


def usd(value: float) -> str:
    return f"${value:.2f}" if value >= 0.01 else f"${value:.4f}"


def explain(exc: FireworksError) -> lab.LabError:
    if exc.kind in ("locked", "no_credits"):
        return lab.LabError(exc.message, 409)
    if exc.kind == "denied":
        return lab.LabError("Fireworks Lab is not allowed to use your Fireworks key here yet. Open Fireworks Lab and approve the key request it shows.", 409)
    return lab.LabError(f"Fireworks: {exc.message}", 502 if exc.kind == "busy" else 400)


# ---------------------------------------------------------------- reads

def with_control(st: lab.Store, run: dict) -> dict:
    label = (st.read(f"runs/{run['id']}.control.json", {}) or {}).get("label")
    return run | {"label": label} if label else run


def run_summary(run: dict) -> dict:
    keep = ("id", "label", "status", "base_model", "model_name", "free", "servable", "dataset_id", "dataset_name", "created_at", "started_at",
            "finished_at", "by", "params", "progress", "error", "waiting", "checkpoint", "counts", "prep", "plan")
    out = {k: run.get(k) for k in keep}
    out["last_loss"] = (run.get("metrics") or [{}])[-1].get("loss")
    out["last_eval_loss"] = (run.get("evals") or [{}])[-1].get("loss")
    out["estimate"] = {k: (run.get("estimate") or {}).get(k) for k in ("cost_usd", "tokens_trained", "tokens_evaluated", "total_steps", "steps_per_epoch", "tokens_exact")}
    out["can_continue"] = bool((run.get("resume") or {}).get("path")) and run.get("status") in ("completed", "stopped")
    return out


def records(st: lab.Store, folder: str) -> list[dict]:
    out = []
    for name in st.list(folder):
        if name.endswith(".json") and name.count(".") == 1:
            value = st.read(f"{folder}/{name}")
            if value:
                out.append(value)
    return sorted(out, key=lambda r: r.get("created_at", 0), reverse=True)


def connection(st: lab.Store) -> dict:
    return {"account": (st.read("account.json") or {}).get("account"), "key": st.read("key-status.json") or {}}


def state(st: lab.Store) -> dict:
    cat = runner.catalog(st, None)
    return {
        "settings": settings(st),
        "connection": connection(st),
        "catalog": {"fetched_at": cat.get("fetched_at"), "models": cat.get("models", []), "prices_as_of": lab.PRICES_AS_OF},
        "datasets": dataset_list(st),
        "runs": [run_summary(with_control(st, r)) for r in records(st, "runs")],
        "publishes": [publish_view(p) for p in records(st, "publishes")],
        "audit": st.audit(60),
        "defaults": lab.DEFAULT_PARAMS,
        "limits": lab.PARAM_LIMITS,
    }


def dataset_list(st: lab.Store) -> list[dict]:
    """Dataset summaries, each with its data-check headline (doctor.summaries
    computes at most one missing check per call)."""
    datasets = records(st, "datasets")
    checks = doctor.summaries(st, datasets)
    return [lab.dataset_summary(d) | {"check": checks.get(d["id"]), "version": d.get("version", 1), "parent_id": d.get("parent_id")} for d in datasets]


def publish_view(pub: dict) -> dict:
    keep = ("id", "run_id", "model", "label", "base_model", "status", "by", "created_at", "published_at", "picker", "error", "waiting", "deployed_name", "unpublished_at", "step")
    return {k: pub.get(k) for k in keep} | {"events": (pub.get("events") or [])[-10:]}


def get_run(st: lab.Store, run_id: str) -> dict:
    run = st.read(f"runs/{run_id}.json")
    if not run:
        raise lab.LabError("No such run.", 404)
    control = st.read(f"runs/{run_id}.control.json", {}) or {}
    run = with_control(st, run)
    return run_summary(run) | {"checkpoints": lab.checkpoint_list(run), "segments": run.get("segments", []),
        "metrics": run.get("metrics", []), "evals": run.get("evals", []), "events": run.get("events", [])[-80:],
        "estimate": run.get("estimate"), "approval": run.get("approval"), "stop_requested": bool(control.get("stop")),
        "dataset_sha256": run.get("dataset_sha256"), "publishes": [publish_view(p) for p in records(st, "publishes") if p.get("run_id") == run_id],
        "report": report_view(st, run),
    }


def cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def report_view(st: lab.Store, run: dict) -> dict | None:
    """The end-of-run report (runner.write_reports) in the owner's words: None
    while the run is not finished, {status: preparing} until the job writes it."""
    if run.get("status") not in ("completed", "stopped"):
        return None
    report = st.read(f"runs/{run['id']}.report.json")
    if not report or report.get("as_of_step") != (run.get("progress") or {}).get("step"):
        return {"status": "preparing"}
    samples = report.get("samples") or {}
    items = []
    for item in samples.get("items") or []:
        question = next((m["content"] for m in reversed(item.get("messages") or []) if m["role"] == "user"), "")
        items.append({"row": item.get("row"), "question": cut(question, 600), "expected": cut(item.get("expected") or "", 1200),
                      "answer": item.get("answer"), "finish": item.get("finish"), "step": item.get("step"), "error": item.get("error")})
    return {"status": "ready", "as_of_step": report.get("as_of_step"), "generated_at": report.get("generated_at"),
            "verdict": report.get("verdict"), "recommended": report.get("recommended"),
            "samples": {k: samples.get(k) for k in ("status", "model", "step", "blocked", "max_tokens")} | {"items": items},
            "score": score_view(st, report.get("score"))}


def score_view(st: lab.Store, score: dict | None) -> dict | None:
    """The automatic score of the published recommended version: the eval's
    status and verdict line, or why it could not start."""
    if not score:
        return None
    if not score.get("eval_id"):
        return {"status": "not_started", "error": score.get("error"), "step": score.get("step")}
    record = st.read(f"{evals.FOLDER}/{score['eval_id']}.json")
    if not record:
        return {"status": "missing", "eval_id": score["eval_id"], "step": score.get("step")}
    summary = evals.summary(record)
    return {"status": summary["status"], "eval_id": score["eval_id"], "step": score.get("step"), "verdict": summary["verdict"],
            "error": summary.get("error"), "waiting": summary.get("waiting"), "max_cost_usd": summary.get("max_cost_usd"),
            "cost_usd": (summary.get("spend") or {}).get("cost_usd"), "examples": (summary.get("estimate") or {}).get("examples")}


# ---------------------------------------------------------------- connection

def check_connection(st: lab.Store, body: dict, by: dict) -> dict:
    """Store what the app screen's key request answered, then confirm the
    account through the vault and refresh the trainable-model list."""
    if isinstance(body.get("key_status"), dict):
        allowed = {k: body["key_status"].get(k) for k in ("status", "sites_not_allowed", "sites_request")}
        st.write("key-status.json", allowed | {"checked_at": lab.now()})
    out = {"connection": connection(st)}
    client = fw()
    try:
        out["connection"]["account"] = runner.account_id(st, client, refresh=True)
        out["catalog"] = runner.catalog(st, client, refresh=bool(body.get("refresh_models")))
        out["ok"] = True
    except FireworksError as exc:
        out["ok"] = False
        out["error"] = explain(exc).message
    return out


def fireworks_sessions(st: lab.Store) -> dict:
    account = require_account(st)
    try:
        sessions = fw().sessions(account)
    except FireworksError as exc:
        raise explain(exc)
    ours = {(r.get("fw") or {}).get("session_id"): r for r in records(st, "runs")}
    out = []
    newest_first = sorted(sessions, key=lambda s: s.get("createTime") or "", reverse=True)
    for s in sorted(newest_first, key=lambda s: s.get("state") == "EXPIRED"):
        sid = s["name"].rsplit("/", 1)[-1]
        run = ours.get(sid)
        out.append({"name": s["name"], "session_id": sid, "base_model": s.get("baseModel"), "state": s.get("state"),
                    "created": s.get("createTime"), "run_id": run and run["id"], "run_label": run and run.get("label"),
                    "run_status": run and run.get("status")})
    return {"sessions": out}


def end_fireworks_session(st: lab.Store, body: dict, by: dict) -> dict:
    account = require_account(st)
    session_id = str(body.get("session_id") or "")
    run = next((r for r in records(st, "runs") if (r.get("fw") or {}).get("session_id") == session_id), None)
    if run and run.get("status") in lab.ACTIVE_RUN_STATES:
        raise lab.LabError("That session belongs to a run that is still active. Stop the run instead.", 409)
    try:
        fw().end_session(account, session_id)
    except FireworksError as exc:
        if exc.kind != "gone":
            raise explain(exc)
    st.append_audit({"action": "session_ended", "by": by, "session_id": session_id, "outcome": "ended"})
    return {"ended": session_id}


def loaded_adapters(st: lab.Store) -> dict:
    account = require_account(st)
    client = fw()
    try:
        deployed = client.deployed(account)
    except FireworksError as exc:
        raise explain(exc)
    ours = {p.get("deployed_name"): p for p in records(st, "publishes")}

    def describe(d):
        base = None
        try:
            base = ((client.get(d["model"]).get("peftDetails") or {}).get("baseModel")) or None
        except FireworksError:
            pass
        pub = ours.get(d["name"])
        return {"name": d["name"], "model": d.get("model"), "state": d.get("state"), "base_model": base,
                "created": d.get("createTime"), "publish_id": pub and pub["id"], "label": pub and pub.get("label")}

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(describe, deployed[:12]))
    return {"loaded": rows, "limit_per_base": 3}


def unload_adapter(st: lab.Store, body: dict, by: dict) -> dict:
    """Unload an adapter that Fireworks Lab did not publish itself (one it did
    publish goes through unpublish so the picker is updated too)."""
    name = str(body.get("deployed_name") or "")
    account = require_account(st)
    if not name.startswith(f"accounts/{account}/deployedModels/"):
        raise lab.LabError("That is not a loaded adapter on your account.")
    pub = next((p for p in records(st, "publishes") if p.get("deployed_name") == name), None)
    if pub:
        return unpublish(st, {"publish_id": pub["id"]}, by)
    try:
        fw().unload(name)
    except FireworksError as exc:
        if exc.kind != "gone":
            raise explain(exc)
    st.append_audit({"action": "adapter_unloaded", "by": by, "deployed_name": name, "outcome": "unloaded"})
    return {"unloaded": name}


def require_account(st: lab.Store) -> str:
    account = (st.read("account.json") or {}).get("account")
    if account:
        return account
    try:
        return runner.account_id(st, fw())
    except FireworksError as exc:
        raise explain(exc)


# ---------------------------------------------------------------- datasets

def starter_rows() -> list:
    return [json.loads(line) for line in (HERE / "starter.jsonl").read_text("utf-8").splitlines() if line.strip()]


def read_agent_file(path: str) -> str:
    real = os.path.realpath(path)
    if not real.startswith("/data/") or any(real == p or real.startswith(p + "/") for p in PROTECTED):
        raise lab.LabError("path must be a JSONL file under /data (protected credential files are refused).")
    if not os.path.isfile(real):
        raise lab.LabError(f"No file at {path}.")
    if os.path.getsize(real) > 8 * 1024 * 1024:
        raise lab.LabError("The file is larger than 8 MB.")
    return Path(real).read_text("utf-8")


def validate_rows(body: dict) -> dict:
    conversations, errors = lab.parse_rows(text=body.get("text"), rows=body.get("rows"))
    fraction = float(body.get("eval_fraction", 0.1))
    train, held = lab.split_eval(conversations, fraction, "preview")
    return {"valid": len(conversations), "rejected": len(errors), "errors": errors[:200],
            "split": {"train": len(train), "eval": len(held)},
            "approx_tokens": sum(lab.approx_tokens(c) for c in conversations)}


def create_dataset(st: lab.Store, body: dict, by: dict, path: str | None = None) -> dict:
    if body.get("starter"):
        conversations, errors = lab.parse_rows(rows=starter_rows())
        source, name = "starter", body.get("name") or "Starter: short answers"
    elif path:
        conversations, errors = lab.parse_rows(text=read_agent_file(path))
        source, name = f"file {path}", body.get("name") or Path(path).stem
    elif body.get("rows") is not None:
        if not isinstance(body["rows"], list):
            raise lab.LabError("rows must be a list of objects.")
        conversations, errors = lab.parse_rows(rows=body["rows"])
        source, name = "rows", body.get("name")
    elif isinstance(body.get("text"), str):
        conversations, errors = lab.parse_rows(text=body["text"])
        source, name = body.get("source") or "pasted", body.get("name")
    else:
        raise lab.LabError("Send text (JSONL), rows, a path, or starter: true.")
    fraction = body.get("eval_fraction", 0.1)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 <= fraction <= 0.5:
        raise lab.LabError("eval_fraction must be between 0 and 0.5.")
    held = None
    if body.get("eval_rows") is not None:
        # Exact held-out rows (use cases keep their own split); never trained on.
        if not isinstance(body["eval_rows"], list):
            raise lab.LabError("eval_rows must be a list of objects.")
        held, eval_errors = lab.parse_rows(rows=body["eval_rows"][:lab.MAX_EVAL_ROWS])
        errors = errors + [{**e, "split": "eval"} for e in eval_errors]
    dataset = lab.build_dataset(name, conversations, errors, float(fraction), by, source, held=held)
    for split, key in (("train", "rows"), ("eval", "eval_rows")):
        meta = [r.get("metadata") for r in (body.get(key) or []) if isinstance(r, dict) and r.get("metadata")]
        if meta:
            dataset[f"{split}_meta"] = meta[:lab.MAX_ROWS]
    with st.lock():
        st.write(f"datasets/{dataset['id']}.json", dataset)
    st.append_audit({"action": "dataset_created", "by": by, "dataset_id": dataset["id"], "name": dataset["name"],
                     "sha256": dataset["sha256"], "counts": dataset["counts"], "source": source, "outcome": "created"})
    return lab.dataset_summary(dataset) | {"check": doctor.summary(st, dataset)}


def get_dataset(st: lab.Store, dataset_id: str) -> dict:
    ds = st.read(f"datasets/{dataset_id}.json")
    if not ds:
        raise lab.LabError("No such dataset.", 404)
    return ds


# ---------------------------------------------------------------- runs

def model_entry(st: lab.Store, model: str) -> dict:
    info = runner.model_info(st, model)
    if info:
        return info
    try:
        cat = runner.catalog(st, fw(), refresh=True)
    except FireworksError as exc:
        raise explain(exc)
    info = next((m for m in cat["models"] if m["id"] == model), None)
    if not info:
        raise lab.LabError(f"{model} is not offered for serverless training. Call list_models for the current list.")
    return info


def eval_fraction_of(body: dict, ds: dict) -> float:
    fraction = body.get("eval_fraction", ds.get("eval_fraction", 0.1))
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 <= fraction <= 0.5:
        raise lab.LabError("eval_fraction must be between 0 and 0.5.")
    return float(fraction)


def estimate(st: lab.Store, body: dict) -> dict:
    """Steps, tokens and cost for a run. With eval_fraction other than the
    dataset's own, the counts are those of the re-split a plan would train on."""
    ds = get_dataset(st, str(body.get("dataset_id") or ""))
    model = str(body.get("base_model") or "")
    info = model_entry(st, model)
    params = lab.clean_params(body.get("params"), info["servable_after_tuning"])
    fraction = eval_fraction_of(body, ds)
    train, held = (ds["train"], ds["eval"]) if fraction == ds.get("eval_fraction") else lab.resplit(ds, fraction)
    counts = {"train": len(train), "eval": len(held), "rejected": ds["counts"].get("rejected", 0)}
    out = lab.estimate_run(model, len(train), len(held), sum(lab.approx_tokens(c) for c in train), sum(lab.approx_tokens(c) for c in held), params, exact=False)
    out |= {"params": params, "servable_after_tuning": info["servable_after_tuning"], "model_name": info["name"], "eval_fraction": fraction,
            "dataset": {"id": ds["id"], "name": ds["name"], "counts": counts, "sha256": ds["sha256"]}}
    if info.get("training_context") and params["max_seq_len"] > info["training_context"]:
        raise lab.LabError(f"{info['name']} trains on at most {info['training_context']} tokens per example.")
    if not out["free"] and out["cost_usd"] is None:
        out["warning"] = "There is no price on record for this model, so Fireworks Lab cannot start a paid run on it."
    return out


def settings(st: lab.Store) -> dict:
    saved = st.read("settings.json", {}) or {}
    return lab.DEFAULT_SETTINGS | {k: v for k, v in saved.items() if k in lab.DEFAULT_SETTINGS}


def update_settings(st: lab.Store, body: dict, by: dict) -> dict:
    """Owner settings: agent_runs (auto_free | always_ask) and/or
    auto_score_max_usd (spending cap of the automatic score after publishing)."""
    require_owner(by, "change Fireworks Lab settings")
    change = {}
    if "agent_runs" in body:
        if body["agent_runs"] not in lab.AGENT_RUN_POLICIES:
            raise lab.LabError(f"agent_runs must be one of {', '.join(lab.AGENT_RUN_POLICIES)}.")
        change["agent_runs"] = body["agent_runs"]
    if "auto_score_max_usd" in body:
        cap, (low, high) = body["auto_score_max_usd"], lab.AUTO_SCORE_CAP_LIMITS
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not low <= cap <= high:
            raise lab.LabError(f"auto_score_max_usd must be between ${low:.2f} and ${high:.2f}.")
        change["auto_score_max_usd"] = round(float(cap), 2)
    if not change:
        raise lab.LabError(f"agent_runs must be one of {', '.join(lab.AGENT_RUN_POLICIES)}.")
    st.update("settings.json", lambda s: (s or {}) | change, {})
    st.append_audit({"action": "settings_changed", "by": by, **change, "outcome": "saved"})
    return settings(st)


def require_owner(by: dict, what: str) -> None:
    if by.get("kind") != "owner":
        raise lab.LabError(f"Only the owner can {what}, on the Fireworks Lab screen.", 403)


def check_paid(est: dict, approval: dict | None) -> dict:
    """The owner's spending confirmation for a paid run: a limit at least the estimate."""
    if est["cost_usd"] is None:
        raise lab.LabError(est["warning"])
    approval = approval or {}
    ceiling = approval.get("max_cost_usd")
    if isinstance(ceiling, bool) or not isinstance(ceiling, (int, float)) or ceiling < est["cost_usd"]:
        raise lab.LabError(f"The estimate is {usd(est['cost_usd'])}; confirm a spending limit at least that high to start this paid run.", 403)
    return approval


def check_free_slot(st: lab.Store, est: dict, exclude: str | None = None) -> None:
    if not est["free"]:
        return
    for other in records(st, "runs"):
        if other["id"] != exclude and other.get("status") in lab.ACTIVE_RUN_STATES and other.get("base_model") == est["model"]:
            raise lab.LabError(f"Run '{other.get('label')}' is already training {est['model_name']} on the free tier, which allows one run per model. Wait for it or stop it first.", 409)


def new_run_record(st: lab.Store, est: dict, ds: dict, label: str, by: dict, status: str) -> dict:
    return {
        "id": lab.new_id("run"), "label": label, "status": status, "created_at": lab.now(), "by": by,
        "base_model": est["model"], "model_name": est["model_name"], "free": est["free"], "servable": est["servable_after_tuning"],
        "dataset_id": ds["id"], "dataset_name": ds["name"], "dataset_sha256": ds["sha256"], "params": est["params"],
        "estimate": {k: v for k, v in est.items() if k not in ("dataset", "params")},
        "approval": None,
        "account": (st.read("account.json") or {}).get("account"),
        "progress": {"step": 0, "total_steps": est["total_steps"], "epoch": 0, "tokens_trained": 0, "tokens_evaluated": 0, "cost_usd": 0.0},
        "metrics": [], "evals": [], "events": [], "pending": [],
    }


def start_run(st: lab.Store, body: dict, by: dict, approval: dict | None) -> dict:
    """The owner starts a run at once. An agent's request becomes a plan the
    owner starts or rejects, except a free run while the owner lets agents
    start those on their own. A paid run always waits for the owner."""
    est = estimate(st, body)
    if not est["free"] and est["cost_usd"] is None:
        raise lab.LabError(est["warning"])
    doctor.require_runnable(st, est["dataset"]["id"], est["params"]["max_seq_len"])
    if by["kind"] == "agent" and (not est["free"] or settings(st)["agent_runs"] != "auto_free"):
        return propose_plan(st, body, est, by, approval)
    if not est["free"]:
        if by["kind"] == "agent":  # unreachable while paid agent runs are plans; kept as the money guard
            raise lab.LabError("Agents cannot start paid runs; they become plans for the owner.", 403)
        approval = check_paid(est, approval)
    ds = get_dataset(st, est["dataset"]["id"])
    check_free_slot(st, est)
    label = (str(body.get("label") or "").strip() or f"{est['model_name']} on {ds['name']}")[:80]
    run = new_run_record(st, est, ds, label, by, "queued")
    run["approval"] = None if est["free"] else {**approval, "by": by, "recorded_at": lab.now()}
    if by["kind"] == "agent":
        run["plan"] = {"proposed_by": by, "proposed_at": run["created_at"], "note": clean_note(body.get("note")),
                       "decision": {"status": "auto_started", "by": {"kind": "system"}, "at": run["created_at"],
                                    "reason": "Free-tier run; your setting lets agents start those on their own."}}
    runner.event(run, f"Queued by {lab.actor_label(by).lower()}. The background runner picks it up within a minute.")
    with st.lock():
        st.write(f"runs/{run['id']}.json", run)
    st.append_audit({"action": "run_started", "by": by, "run_id": run["id"], "label": label, "base_model": est["model"],
                     "dataset_id": ds["id"], "dataset_sha256": ds["sha256"], "params": est["params"], "free": est["free"],
                     "estimate_usd": est["cost_usd"], "approval": run["approval"], "outcome": "queued"})
    return run_summary(run)


# ---------------------------------------------------------------- plans

def clean_note(note) -> str | None:
    text = str(note or "").strip()
    return text[:600] or None


def sample_rows(ds: dict, n: int = 3) -> list[dict]:
    def cut(text):
        return text if len(text) <= 400 else text[:400] + "…"
    out = []
    for conversation in (ds.get("train") or [])[:n]:
        prompt = next((m["content"] for m in reversed(conversation[:-1]) if m["role"] == "user"), "")
        out.append({"prompt": cut(prompt), "answer": cut(conversation[-1]["content"])})
    return out


def propose_plan(st: lab.Store, body: dict, est: dict, by: dict, approval: dict | None) -> dict:
    ds = get_dataset(st, est["dataset"]["id"])
    label = (str(body.get("label") or "").strip() or f"{est['model_name']} on {ds['name']}")[:80]
    run = new_run_record(st, est, ds, label, by, "planned")
    why = "paid" if not est["free"] else "owner_asks"
    run["plan"] = {
        "proposed_by": by, "proposed_at": run["created_at"], "note": clean_note(body.get("note")), "why": why,
        "proposed": {"label": label, "base_model": est["model"], "params": est["params"], "eval_fraction": est["eval_fraction"]},
        "dataset": {"id": ds["id"], "name": ds["name"], "counts": est["dataset"]["counts"], "approx_tokens": ds.get("approx_tokens"),
                    "samples": sample_rows(ds)},
        # What the agent said the owner approved; shown to the owner, never a substitute for their Start.
        "agent_says_owner_approved": ({k: approval.get(k) for k in ("owner_message", "max_cost_usd")} if (approval or {}).get("approved") else None),
        "decision": None,
    }
    runner.event(run, f"Proposed by {lab.actor_label(by).lower()}. Waiting for you to start or reject it"
                 + (" (paid runs always wait for you)." if why == "paid" else " (your setting: always ask me)."))
    with st.lock():
        st.write(f"runs/{run['id']}.json", run)
    st.append_audit({"action": "plan_proposed", "by": by, "run_id": run["id"], "label": label, "base_model": est["model"],
                     "dataset_id": ds["id"], "dataset_sha256": ds["sha256"], "params": est["params"], "free": est["free"],
                     "estimate_usd": est["cost_usd"], "note": run["plan"]["note"], "outcome": "waiting_for_owner"})
    report_badge(st)
    return run_summary(run) | {"note": "This is a plan, not a running job: the owner starts it (possibly with changed settings) or rejects it "
                               "in Fireworks Lab. Check fireworks_run_status with this run_id to see their decision."}


def changes_text(changes: dict) -> str:
    return "; ".join(f"{key} {change['from']} → {change['to']}" for key, change in changes.items())


def planned_run(st: lab.Store, run_id: str) -> dict:
    run = st.read(f"runs/{run_id}.json")
    if not run:
        raise lab.LabError("No such plan.", 404)
    if run.get("status") != "planned":
        raise lab.LabError(f"This plan was already {'rejected' if run.get('status') == 'rejected' else 'started'}.", 409)
    return run


def start_plan(st: lab.Store, run_id: str, body: dict, by: dict) -> dict:
    """The owner starts an agent's plan, with any settings they changed."""
    require_owner(by, "start a training plan")
    run = planned_run(st, run_id)
    proposed = run["plan"]["proposed"]
    chosen = {
        "label": (str(body.get("label") if body.get("label") is not None else run["label"]).strip() or run["label"])[:80],
        "base_model": str(body.get("base_model") or run["base_model"]),
        "eval_fraction": body.get("eval_fraction", proposed["eval_fraction"]),
        "params": run["params"] | {k: v for k, v in (body.get("params") or {}).items()},
    }
    unknown = set(body.get("params") or {}) - set(lab.DEFAULT_PARAMS)
    if unknown:
        raise lab.LabError(f"Unknown setting {', '.join(sorted(unknown))}.")
    # The owner may start the plan on a fixed version of its dataset (data check).
    dataset_id = doctor.version_of(st, body["dataset_id"], run["dataset_id"])["id"] if body.get("dataset_id") else run["dataset_id"]
    est = estimate(st, {"dataset_id": dataset_id, "base_model": chosen["base_model"], "params": chosen["params"],
                        "eval_fraction": chosen["eval_fraction"]})
    doctor.require_runnable(st, dataset_id, est["params"]["max_seq_len"])
    chosen["params"], chosen["eval_fraction"] = est["params"], est["eval_fraction"]
    approval = None if est["free"] else {**check_paid(est, body.get("confirm_paid")), "by": by, "recorded_at": lab.now()}
    check_free_slot(st, est, exclude=run_id)
    ds = get_dataset(st, dataset_id)
    if est["eval_fraction"] != ds.get("eval_fraction"):
        ds = resplit_dataset(st, ds, est["eval_fraction"], by, run_id)
    changes = lab.plan_changes(proposed, chosen)
    if dataset_id != run["dataset_id"]:
        changes["dataset"] = {"from": run.get("dataset_name") or run["dataset_id"], "to": ds["name"]}
    decided = {"status": "started", "by": by, "at": lab.now(), "changes": changes}

    def apply(current):
        if not current or current.get("status") != "planned":
            raise lab.LabError("This plan was decided meanwhile.", 409)
        current.update(status="queued", label=chosen["label"], base_model=est["model"], model_name=est["model_name"], free=est["free"],
                       servable=est["servable_after_tuning"], dataset_id=ds["id"], dataset_name=ds["name"], dataset_sha256=ds["sha256"],
                       params=est["params"], estimate={k: v for k, v in est.items() if k not in ("dataset", "params")}, approval=approval,
                       progress=current["progress"] | {"total_steps": est["total_steps"]})
        current["plan"]["decision"] = decided
        edited = changes_text(changes)
        runner.event(current, "You started this plan" + (f" with changes: {edited}." if edited else " as proposed.") + " The background runner picks it up within a minute.")
        return current
    run = st.update(f"runs/{run_id}.json", apply)
    if changes:
        st.append_audit({"action": "plan_edited", "by": by, "run_id": run_id, "changes": changes, "outcome": "edited"})
    st.append_audit({"action": "plan_started", "by": by, "run_id": run_id, "label": run["label"], "proposed_by": run["plan"]["proposed_by"],
                     "base_model": run["base_model"], "dataset_id": ds["id"], "dataset_sha256": ds["sha256"], "params": run["params"],
                     "free": run["free"], "estimate_usd": est["cost_usd"], "approval": approval, "outcome": "queued"})
    report_badge(st)
    return run_summary(run)


def reject_plan(st: lab.Store, run_id: str, body: dict, by: dict) -> dict:
    require_owner(by, "reject a training plan")
    planned_run(st, run_id)
    reason = clean_note(body.get("reason"))

    def apply(current):
        if not current or current.get("status") != "planned":
            raise lab.LabError("This plan was decided meanwhile.", 409)
        current["status"] = "rejected"
        current["finished_at"] = lab.now()
        current["plan"]["decision"] = {"status": "rejected", "by": by, "at": lab.now(), "reason": reason}
        runner.event(current, "You rejected this plan." + (f" Reason: {reason}" if reason else ""))
        return current
    run = st.update(f"runs/{run_id}.json", apply)
    st.append_audit({"action": "plan_rejected", "by": by, "run_id": run_id, "label": run["label"], "proposed_by": run["plan"]["proposed_by"],
                     "reason": reason, "outcome": "rejected"})
    report_badge(st)
    return run_summary(run)


def resplit_dataset(st: lab.Store, ds: dict, fraction: float, by: dict, run_id: str) -> dict:
    """A new dataset with the same rows and the owner's held-out share; the original stays as it was."""
    train, held = lab.resplit(ds, fraction)
    new = lab.build_dataset(ds["name"], train, [], fraction, by, f"re-split of {ds['id']} for {run_id}", held=held)
    new["eval_fraction"] = fraction
    with st.lock():
        st.write(f"datasets/{new['id']}.json", new)
    st.append_audit({"action": "dataset_created", "by": by, "dataset_id": new["id"], "name": new["name"], "sha256": new["sha256"],
                     "counts": new["counts"], "source": new["source"], "outcome": "created"})
    return new


def report_badge(st: lab.Store) -> None:
    """Plans waiting for the owner, as the count on Fireworks Lab's sidebar row (best effort)."""
    import urllib.request
    try:
        count = sum(1 for r in records(st, "runs") if r.get("status") == "planned")
        rev = st.update("badge.json", lambda b: {"revision": int((b or {}).get("revision", 0)) + 1}, {})["revision"]
        base = (os.environ.get("API_BASE_URL") or "http://127.0.0.1:8000").rstrip("/")
        request = urllib.request.Request(f"{base}/api/apps/{os.environ['APP_ID']}/badge", method="PUT",
                                         data=json.dumps({"count": count, "revision": rev}).encode(),
                                         headers={"Authorization": f"Bearer {os.environ['APP_TOKEN']}", "Content-Type": "application/json"})
        urllib.request.urlopen(request, timeout=4).read()
    except Exception:  # the badge is a convenience; the board shows the plans either way
        pass


# ---------------------------------------------------------------- continue training

def continue_estimate(st: lab.Store, run: dict, add: int) -> dict:
    est = run.get("estimate") or {}
    per_epoch = est.get("steps_per_epoch") or 1
    per_step = (est.get("train_tokens_per_epoch") or 0) / per_epoch
    evals = len([s for s in lab.extend_eval_steps([], run["progress"]["step"], run["progress"]["step"] + add, run["params"]["eval_every"])])
    tokens = round(per_step * add) + (est.get("eval_tokens_per_check") or 0) * evals
    price = est.get("price_per_million")
    cost = 0.0 if run.get("free") else (None if price is None else round(tokens * price / 1e6, 4))
    return {"steps": add, "from_step": run["progress"]["step"], "to_step": run["progress"]["step"] + add, "tokens": tokens,
            "cost_usd": cost, "free": bool(run.get("free")), "warning": None if cost is not None else "No price on record for this model."}


def continue_run(st: lab.Store, run_id: str, body: dict, by: dict) -> dict:
    """Train a finished run further from its saved training state (weights and
    optimizer), in the same run record so the curve and checkpoints carry on.
    Agents follow the start_run policy: a free run while the owner lets agents
    start free runs; anything else is the owner's."""
    run = st.read(f"runs/{run_id}.json")
    if not run:
        raise lab.LabError("No such run.", 404)
    if by.get("kind") != "owner" and not (run.get("free") and settings(st)["agent_runs"] == "auto_free"):
        raise lab.LabError("Only the owner can continue this run (it is paid, or the owner asked to approve agent runs).", 403)
    if run.get("status") not in ("completed", "stopped"):
        raise lab.LabError("Only a finished or stopped run can continue.", 409)
    if not (run.get("resume") or {}).get("path"):
        raise lab.LabError("This run has no saved training state to continue from (it finished before Fireworks Lab kept one). Start a new run instead.", 409)
    add = lab.continuation_steps(run, body.get("epochs"), body.get("steps"))
    est = continue_estimate(st, run, add)
    if body.get("dry_run"):
        return est
    approval = None
    if not est["free"]:
        approval = {**check_paid(est | {"warning": est["warning"]}, body.get("confirm_paid")), "by": by, "recorded_at": lab.now()}
    check_free_slot(st, {"free": run.get("free"), "model": run["base_model"], "model_name": run.get("model_name") or run["base_model"]}, exclude=run_id)

    def apply(current):
        if current.get("status") not in ("completed", "stopped"):
            raise lab.LabError("The run changed meanwhile; reload it.", 409)
        start, end = current["progress"]["step"], current["progress"]["step"] + add
        current.setdefault("segments", []).append({
            "from_step": start, "to_step": end, "resume_path": current["resume"]["path"], "by": by, "at": lab.now(),
            "estimate": est, "approval": approval, "previous_fw": current.get("fw"),
        })
        current["fw"] = {}
        current["status"] = "resuming"
        current["finished_at"] = None
        current["error"] = None
        current["stop_after_save"] = False
        current.pop("auto_stopped", None)  # a continuation decides afresh (its event and audit entry stay)
        current["progress"]["total_steps"] = end
        current["estimate"]["total_steps"] = end
        current["estimate"]["eval_steps"] = lab.extend_eval_steps(current["estimate"].get("eval_steps"), start, end, current["params"]["eval_every"])
        runner.event(current, f"Continue training requested by {lab.actor_label(by).lower()}: {add} more step{'s' if add != 1 else ''} (to step {end}), from the state saved at step {start}.")
        return current
    run = st.update(f"runs/{run_id}.json", apply)
    st.update(f"runs/{run_id}.control.json", lambda c: {k: v for k, v in (c or {}).items() if k not in ("stop", "by", "at")}, {})
    st.append_audit({"action": "run_continued", "by": by, "run_id": run_id, "steps": add, "from_step": est["from_step"], "to_step": est["to_step"],
                     "free": est["free"], "estimate_usd": est["cost_usd"], "approval": approval, "outcome": "queued"})
    return run_summary(run)


def rename_run(st: lab.Store, run_id: str, body: dict, by: dict) -> dict:
    if not st.read(f"runs/{run_id}.json"):
        raise lab.LabError("No such run.", 404)
    label = str(body.get("label") or "").strip()[:80]
    if not label:
        raise lab.LabError("Give the run a name.")
    st.update(f"runs/{run_id}.control.json", lambda c: (c or {}) | {"label": label}, {})
    st.append_audit({"action": "run_renamed", "by": by, "run_id": run_id, "label": label, "outcome": "renamed"})
    return {"id": run_id, "label": label}


def stop_run(st: lab.Store, run_id: str, by: dict) -> dict:
    run = st.read(f"runs/{run_id}.json")
    if not run:
        raise lab.LabError("No such run.", 404)
    if run["status"] not in lab.ACTIVE_RUN_STATES:
        return {"id": run_id, "status": run["status"], "note": "The run is not active."}
    st.update(f"runs/{run_id}.control.json", lambda c: (c or {}) | {"stop": True, "by": by, "at": lab.now()}, {})
    st.append_audit({"action": "run_stop_requested", "by": by, "run_id": run_id, "outcome": "requested"})
    return {"id": run_id, "status": run["status"], "note": "Stopping. The runner finishes the step in flight, saves what was trained, and ends the session."}


# ---------------------------------------------------------------- publishing

def publish(st: lab.Store, body: dict, by: dict) -> dict:
    run = st.read(f"runs/{body.get('run_id')}.json")
    if not run:
        raise lab.LabError("No such run.", 404)
    named = lab.checkpoint_list(run)
    if body.get("step") is not None:
        chosen = next((c for c in named if c["step"] == body["step"]), None)
        if not chosen:
            raise lab.LabError(f"No saved checkpoint at step {body['step']}. Saved steps: {[c['step'] for c in named] or 'none'}.", 409)
    else:
        chosen = (run.get("checkpoint") or {}) if (run.get("checkpoint") or {}).get("name") else (named[-1] if named else None)
    if run["status"] not in ("completed", "stopped", "failed") or not chosen:
        raise lab.LabError("Only a finished run with a saved adapter can be published.", 409)
    if not run.get("servable"):
        raise lab.LabError(f"Fireworks does not serve adapters of {run.get('model_name') or run['base_model']} per token, so this model cannot be used in Möbius. It stays saved in your Fireworks account.", 409)
    label_now = with_control(st, run)["label"]
    model_id = str(body.get("model_id") or lab.slugify(label_now) + "-" + (f"s{chosen['step']}-" if body.get("step") is not None else "") + run["id"][-4:]).lower()
    if not lab.valid_model_id(model_id):
        raise lab.LabError("Model id: 1-63 lowercase letters, digits and hyphens, starting and ending with a letter or digit.")
    account = run.get("account") or require_account(st)
    full = f"accounts/{account}/models/{model_id}"
    for other in records(st, "publishes"):
        if other["model"] == full and other["status"] not in ("unpublished", "failed"):
            raise lab.LabError(f"{model_id} is already published.", 409)
    label = (str(body.get("label") or "").strip() or f"{run['label']} (tuned)")[:100]
    pub_id = lab.new_id("pub")
    # Publishing the report's recommended version also scores it (runner.start_auto_score), unless score: false.
    recommended = lab.best_saved_version(run)
    auto_score = bool(recommended) and recommended.get("step") == chosen.get("step") and body.get("score") is not False
    pub = {"id": pub_id, "run_id": run["id"], "model": full, "label": label, "base_model": run["base_model"],
           "checkpoint": chosen["name"], "step": chosen.get("step"), "account": account, "status": "queued", "by": by, "created_at": lab.now(), "events": [],
           "auto_score": auto_score}
    runner.event(pub, f"Publish requested by {lab.actor_label(by).lower()}.")
    with st.lock():
        st.write(f"publishes/{pub_id}.json", pub)
    st.append_audit({"action": "publish_requested", "by": by, "publish_id": pub_id, "run_id": run["id"], "model": full, "label": label,
                     "step": chosen.get("step"), "auto_score": auto_score, "outcome": "queued"})
    return publish_view(pub) | {"note": "Publishing runs in the background: create the model, load it on Fireworks serverless, add it to the picker. Usually 1-3 minutes."}


def unpublish(st: lab.Store, body: dict, by: dict) -> dict:
    pub_id = body.get("publish_id")
    if not pub_id:
        model = body.get("model")
        pub = next((p for p in records(st, "publishes") if model and (p["model"] == model or p["model"].endswith("/" + str(model))) and p["status"] != "unpublished"), None)
        pub_id = pub and pub["id"]
    pub = st.read(f"publishes/{pub_id}.json") if pub_id else None
    if not pub:
        raise lab.LabError("No such published model.", 404)
    st.update(f"publishes/{pub_id}.control.json", lambda c: (c or {}) | {"unpublish": True, "by": by, "at": lab.now()}, {})
    st.append_audit({"action": "unpublish_requested", "by": by, "publish_id": pub_id, "model": pub["model"], "outcome": "requested"})
    return publish_view(pub) | {"note": "Unloading in the background and removing it from the picker (within a minute or two)."}


# ---------------------------------------------------------------- inference

def resolve_model(st: lab.Store, body: dict) -> tuple[str, str]:
    model = str(body.get("model") or "")
    run_id = body.get("run_id")
    if run_id:
        run = st.read(f"runs/{run_id}.json")
        if not run:
            raise lab.LabError("No such run.", 404)
        if model in ("", "tuned"):
            pub = next((p for p in records(st, "publishes") if p.get("run_id") == run_id and p["status"] == "published"), None)
            if not pub:
                raise lab.LabError("This run's model is not published yet; publish it first, or use model 'base'.", 409)
            return pub["model"], pub["label"]
        if model == "base":
            return run["base_model"], run.get("model_name") or run["base_model"]
    if not model:
        raise lab.LabError("Give model (a Fireworks model id) or run_id with model 'base' or 'tuned'.")
    return model, model


def infer(st: lab.Store, body: dict) -> dict:
    model, label = resolve_model(st, body)
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise lab.LabError("messages must be a non-empty list of {role, content}.")
    try:
        answer = fw().chat(model, messages, max_tokens=int(body.get("max_tokens") or 400), temperature=float(body.get("temperature") or 0), timeout=120)
    except FireworksError as exc:
        raise explain(exc)
    return {"model": model, "label": label} | answer


def compare(st: lab.Store, body: dict) -> dict:
    """Base vs tuned answers on a few held-out prompts, inside the 15 s request limit."""
    run = st.read(f"runs/{body.get('run_id')}.json")
    if not run:
        raise lab.LabError("No such run.", 404)
    sides = [s for s in ("base", "tuned") if s in (body.get("sides") or ("base", "tuned"))]
    if not sides:
        raise lab.LabError("sides must include base and/or tuned.")
    tuned = resolve_model(st, {"run_id": run["id"], "model": "tuned"})[0] if "tuned" in sides else None
    ds = st.read(f"datasets/{run['dataset_id']}.json") or {}
    examples = (ds.get("eval") or ds.get("train") or [])[:3]
    if body.get("prompt"):
        examples = [[{"role": "user", "content": str(body["prompt"])[:2000]}, {"role": "assistant", "content": ""}]]
    client = fw()
    jobs = {}
    pool = ThreadPoolExecutor(max_workers=6)
    for i, conversation in enumerate(examples):
        for which, model in (("base", run["base_model"]), ("tuned", tuned)):
            if which in sides:
                jobs[(i, which)] = pool.submit(client.chat, model, conversation[:-1], 300, 0.0, 11)
    wait_futures(list(jobs.values()), timeout=12.5)
    rows = []
    for i, conversation in enumerate(examples):
        row = {"prompt": conversation[-2]["content"], "expected": conversation[-1]["content"]}
        for which in sides:
            future = jobs[(i, which)]
            if not future.done():
                row[which] = {"text": "", "note": "Still answering when the time limit hit."}
            elif future.exception():
                exc = future.exception()
                row[which] = {"text": "", "note": exc.message if isinstance(exc, FireworksError) else "Failed."}
            else:
                row[which] = future.result()
        rows.append(row)
    pool.shutdown(wait=False, cancel_futures=True)
    return {"run_id": run["id"], "tuned_model": tuned, "base_model": run["base_model"], "rows": rows}


# ---------------------------------------------------------------- agent tools

METHODS = [
    {"id": "sft", "launchable": True, "use_when": "You have example conversations that end with the answer you want.",
     "you_need": "At least 10 examples (50+ is better); a few held out to check the result.",
     "data_spec": "{messages:[...ending with assistant]}, {conversations:[{from,value}]}, {prompt, completion}, {question, answer}, {instruction, input, output}",
     "parameters": {k: {"default": lab.DEFAULT_PARAMS[k], "min": lo, "max": hi} for k, (lo, hi) in lab.PARAM_LIMITS.items()}
     | {"schedule": {"default": "linear", "choices": ["linear", "constant"]},
        "auto_stop": {"default": True, "choices": [True, False], "means": "stop once held-out loss stops improving and keep the best saved version"}}},
    {"id": "rl", "launchable": False, "reason": "Not offered yet: it needs token-level sampling and decoding through the training API. Use best-of-N answers from chat completions, then SFT on the best."},
]


def tool_status(st, args, by):
    conn = connection(st)
    try:
        conn["account"] = runner.account_id(st, fw(), refresh=True)
        conn["fireworks_reachable"] = True
    except FireworksError as exc:
        conn["fireworks_reachable"] = False
        conn["problem"] = explain(exc).message
    runs = records(st, "runs")
    prefs = settings(st)
    return {"connection": conn,
            "active_runs": [run_summary(r) for r in runs if r.get("status") in lab.ACTIVE_RUN_STATES],
            "waiting_for_owner": [plan_view(r) for r in runs if r.get("status") == "planned"],
            "datasets": [{k: d.get(k) for k in ("id", "name", "counts", "sha256", "version", "parent_id", "check")} for d in dataset_list(st)][:20],
            "published": [publish_view(p) for p in records(st, "publishes") if p["status"] != "unpublished"],
            "settings": prefs,
            "policy": ("start_run on a free-tier base starts at once (the owner lets agents start free runs). " if prefs["agent_runs"] == "auto_free"
                       else "start_run creates a plan the owner starts or rejects in Fireworks Lab (the owner asked to approve every agent run). ")
                      + "A paid run always becomes a plan that waits for the owner; owner_approval is shown to them but does not start it."}


def plan_view(run: dict) -> dict:
    plan = run.get("plan") or {}
    return {"run_id": run["id"], "label": run.get("label"), "status": run.get("status"), "base_model": run.get("base_model"),
            "proposed_at": plan.get("proposed_at"), "why": plan.get("why"), "decision": plan.get("decision")}


def tool_list_models(st, args, by):
    try:
        cat = runner.catalog(st, fw(), refresh=bool(args.get("refresh")))
    except FireworksError as exc:
        cat = runner.catalog(st, None)
        if not cat["models"]:
            raise explain(exc)
    return {"models": cat["models"], "free_tier": sorted(lab.FREE_TIER_MODELS), "prices_as_of": lab.PRICES_AS_OF, "methods": METHODS,
            "note": "free: trains at no cost (one run per model at a time). servable_after_tuning: the tuned model can be published to the Möbius model picker; others are training-only."}


def tool_upload_dataset(st, args, by):
    body = {k: args.get(k) for k in ("name", "rows", "eval_fraction") if args.get(k) is not None}
    if args.get("starter"):
        body["starter"] = True
    if args.get("dataset_id"):
        return doctor.tool_doctor(st, args, by)
    summary = create_dataset(st, body, by, path=args.get("path"))
    return summary | {"data_check": doctor.tool_check(st, get_dataset(st, summary["id"]))}


def tool_estimate_run(st, args, by):
    return estimate(st, args)


def tool_start_run(st, args, by):
    return start_run(st, args, by, args.get("owner_approval"))


PLAN_STATUS_WORDS = {
    "planned": "Waiting for the owner to start or reject this plan in Fireworks Lab.",
    "rejected": "The owner rejected this plan; it will not run.",
}


def tool_run_status(st, args, by):
    if args.get("run_id"):
        run = get_run(st, args["run_id"])
        run["metrics"] = run["metrics"][-20:]
        run["events"] = run["events"][-15:]
        decision = (run.get("plan") or {}).get("decision") or {}
        if run.get("plan"):
            run["plan_status"] = run["status"] if run["status"] in lab.PLAN_STATES else decision.get("status", "started")
            run["plan_summary"] = PLAN_STATUS_WORDS.get(run["status"]) or (
                "Started" + (" by the owner" if decision.get("status") == "started" else " automatically (free run, owner allows it)")
                + (f" with the owner's changes: {changes_text(decision['changes'])}." if decision.get("changes") else "."))
        return run
    return {"runs": [run_summary(r) for r in records(st, "runs")][:20]}


def tool_stop_run(st, args, by):
    return stop_run(st, str(args.get("run_id") or ""), by)


def tool_publish_model(st, args, by):
    if args.get("action") == "unpublish":
        return unpublish(st, args, by)
    return publish(st, args, by)


def tool_usecase_act(st, args, by):
    action = args.get("action")
    names = {"generate": "usecase_generate", "review": "usecase_review", "export": "usecase_export"}
    if action not in names:
        raise lab.LabError("action must be generate, review or export.")
    return usecases_api.TOOLS[names[action]](st, args, by, create_dataset)


def tool_infer(st, args, by):
    return infer(st, args)


TOOLS = {
    "status": tool_status, "list_models": tool_list_models, "upload_dataset": tool_upload_dataset,
    "estimate_run": tool_estimate_run, "start_run": tool_start_run, "run_status": tool_run_status,
    "stop_run": tool_stop_run, "publish_model": tool_publish_model, "infer": tool_infer,
    **evals.TOOLS,
    "usecase_create": lambda st, args, by: usecases_api.TOOLS["usecase_create"](st, args, by, create_dataset),
    "usecase_status": lambda st, args, by: usecases_api.TOOLS["usecase_status"](st, args, by, create_dataset),
    "usecase_act": tool_usecase_act,
}
AUDITED_TOOLS = {"infer"}


# ---------------------------------------------------------------- routing

def route(req: dict):
    st = store()
    method = str(req.get("method") or "GET").upper()
    parts = [p for p in str(req.get("path") or "").strip("/").split("/") if p]
    body = req.get("body") if isinstance(req.get("body"), dict) else {}
    query = req.get("query") or {}
    if parts[:1] == ["tools"] and len(parts) == 2:
        if parts[1] not in TOOLS:
            raise lab.LabError("Unknown tool.", 404)
        by = lab.describe_actor("tool", req.get("actor"), body.get("call"))
        args = body.get("arguments") if isinstance(body.get("arguments"), dict) else {}
        if parts[1] in AUDITED_TOOLS:
            st.append_audit({"action": f"tool_{parts[1]}", "by": by, "model": args.get("model"), "run_id": args.get("run_id"), "outcome": "called"})
        return TOOLS[parts[1]](st, args, by)
    by = lab.describe_actor("http", req.get("actor"), None)
    out = doctor.route(st, method, parts, body, query, by)
    if out is not NotImplemented:
        return out
    out = evals.route(st, method, parts, body, query, by)
    if out is not NotImplemented:
        return out
    if parts[:1] == ["usecases"]:
        return usecases_api.route(st, method, parts[1:], body, query, by, create_dataset)
    if method == "GET" and parts == ["state"]:
        return state(st)
    if method == "POST" and parts == ["connection"]:
        return check_connection(st, body, by)
    if method == "GET" and parts == ["fireworks", "sessions"]:
        return fireworks_sessions(st)
    if method == "POST" and parts == ["fireworks", "sessions", "end"]:
        return end_fireworks_session(st, body, by)
    if method == "GET" and parts == ["fireworks", "loaded"]:
        return loaded_adapters(st)
    if method == "POST" and parts == ["fireworks", "unload"]:
        return unload_adapter(st, body, by)
    if method == "POST" and parts == ["datasets", "validate"]:
        return validate_rows(body)
    if method == "POST" and parts == ["datasets"]:
        return create_dataset(st, body, by)
    if method == "GET" and len(parts) == 2 and parts[0] == "datasets":
        ds = get_dataset(st, parts[1])
        return lab.dataset_summary(ds) | {"train": ds["train"][:20], "eval": ds["eval"][:20]}
    if method == "POST" and parts == ["estimate"]:
        return estimate(st, body)
    if method == "POST" and parts == ["runs"]:
        return start_run(st, body, by, body.get("confirm_paid"))
    if method == "GET" and len(parts) == 2 and parts[0] == "runs":
        return get_run(st, parts[1])
    if method == "POST" and len(parts) == 3 and parts[0] == "runs" and parts[2] == "stop":
        return stop_run(st, parts[1], by)
    if method == "POST" and len(parts) == 3 and parts[0] == "runs" and parts[2] == "rename":
        return rename_run(st, parts[1], body, by)
    if method == "POST" and len(parts) == 3 and parts[0] == "runs" and parts[2] == "continue":
        return continue_run(st, parts[1], body, by)
    if method == "POST" and len(parts) == 4 and parts[0] == "runs" and parts[2] == "plan" and parts[3] in ("start", "reject"):
        return (start_plan if parts[3] == "start" else reject_plan)(st, parts[1], body, by)
    if method == "GET" and parts == ["settings"]:
        return settings(st)
    if method == "POST" and parts == ["settings"]:
        return update_settings(st, body, by)
    if method == "POST" and parts == ["publish"]:
        return publish(st, body, by)
    if method == "POST" and parts == ["unpublish"]:
        return unpublish(st, body, by)
    if method == "POST" and parts == ["compare"]:
        return compare(st, body)
    if method == "GET" and parts == ["audit"]:
        return {"audit": st.audit(int(query.get("limit", 300)) if str(query.get("limit", "")).isdigit() else 300)}
    raise lab.LabError("Not found.", 404)


def main(req: dict) -> dict:
    if not isinstance(req, dict) or req.get("schema") != 1:
        return {"status": 400, "body": {"error": "Invalid service request."}}
    try:
        return {"status": 200, "body": route(req)}
    except lab.LabError as exc:
        return {"status": exc.status, "body": {"error": exc.message, "detail": exc.message}}


if __name__ == "__main__":
    try:
        response = main(json.load(sys.stdin))
    except Exception as exc:  # never leak request data or tracebacks to the caller
        print(type(exc).__name__, file=sys.stderr)
        response = {"status": 500, "body": {"error": "Fireworks Lab hit an unexpected error."}, "diagnostics": {"error_type": type(exc).__name__}}
    print(json.dumps(response), flush=True)
    # compare() may leave a timed-out inference thread behind; the answer is
    # already written, so do not let it hold the process past the deadline.
    os._exit(0)
