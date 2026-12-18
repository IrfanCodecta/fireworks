"""Fireworks Lab domain core: datasets, datums, plans, estimates and storage.

No network here. The Fireworks transport lives in fw_client.py, the training
state machine in runner.py; both build on these pure helpers so they can be
tested without an account.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import random
import re
import time
import uuid
from pathlib import Path

FREE_TIER_MODELS = {
    # Fireworks "Free Serverless Training": one active run per model per account.
    "accounts/fireworks/models/glm-5p3-flash",
    "accounts/fireworks/models/inkling-2-small",
}

# USD per 1M tokens, from docs.fireworks.ai/fine-tuning/training-api/serverless
# (prices as of 2026-12-14). Fireworks has no pricing API; the model list itself
# is fetched live, this table only prices it.
PRICES_AS_OF = "2026-12-14"
TRAIN_PRICES = {
    "accounts/fireworks/models/muse-spark-open-nvfp4": {"prefill": 6.19, "sample": 15.48, "train": 18.58},
    "accounts/fireworks/models/deepseek-v4p1-flash-1017": {"prefill": 0.60, "sample": 3.60, "train": 4.98},
    "accounts/fireworks/models/nvidia-nemotron-3p5-super-vl-120b-a12b-bf16": {"prefill": 0.57, "sample": 1.44, "train": 2.32},
    "accounts/fireworks/models/glm-5p3-flash": {"prefill": 2.96, "sample": 7.41, "train": 8.89},
    "accounts/fireworks/models/glm-5p3": {"prefill": 4.86, "sample": 12.15, "train": 14.58},
    "accounts/fireworks/models/qwen3p6-35b-a3b": {"prefill": 0.45, "sample": 1.335, "train": 2.14},
    "accounts/fireworks/models/qwen3p8-27b": {"prefill": 1.86, "sample": 5.595, "train": 4.103},
    "accounts/fireworks/models/kimi-k3p1-pro": {"prefill": 2.40, "sample": 12.00, "train": 25.00},
    "accounts/fireworks/models/kimi-k3": {"prefill": 10.87, "sample": 27.11, "train": 32.55},
    "accounts/fireworks/models/muse-glimmer-30b": {"prefill": 1.96, "sample": 4.88, "train": 5.86},
    "accounts/fireworks/models/inkling-2-small": {"prefill": 0.30, "sample": 1.00, "train": 1.50},
}
MAX_SERVABLE_RANK = 64
MAX_EVAL_ROWS = 50
MAX_ROWS = 5000
ACTIVE_RUN_STATES = {"queued", "preparing", "starting", "resuming", "training", "saving", "stopping"}
DONE_RUN_STATES = {"completed", "stopped", "failed"}
# A plan is a run record an agent proposed and the owner has not started yet.
# The runner never touches these; only the owner's Start turns one into "queued".
PLAN_STATES = {"planned", "rejected"}

# Owner settings (settings.json). agent_runs decides what happens when an agent
# asks for a free-tier run; paid runs always wait for the owner either way.
AGENT_RUN_POLICIES = ("auto_free", "always_ask")
DEFAULT_SETTINGS = {"agent_runs": "auto_free", "auto_score_max_usd": 0.50}
# The owner's spending cap for the small eval that scores a newly published
# recommended version (runner.start_auto_score), in USD.
AUTO_SCORE_CAP_LIMITS = (0.05, 5.0)
# What the owner may change on a plan before starting it (besides label,
# base_model and eval_fraction).
PLAN_PARAM_KEYS = ("epochs", "learning_rate", "lora_rank", "batch_size", "max_seq_len", "checkpoint_every", "auto_stop")
DEFAULT_PARAMS = {
    "epochs": 3, "learning_rate": 1e-4, "lora_rank": 16, "batch_size": 8,
    "max_seq_len": 4096, "eval_every": 5, "schedule": "linear", "checkpoint_every": 0,
    # Stop once held-out loss stops improving and keep the best version
    # (auto_stop_check). Runs created before this setting existed lack it: off.
    "auto_stop": True,
}
PARAM_LIMITS = {
    "epochs": (1, 20), "learning_rate": (1e-6, 1e-2), "lora_rank": (1, 128),
    "batch_size": (1, 128), "max_seq_len": (128, 65536), "eval_every": (1, 1000), "checkpoint_every": (0, 1000),
}


class LabError(Exception):
    """A request the lab refuses, with a plain-language reason for the person or agent."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def now() -> float:
    return round(time.time(), 3)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------- storage

class Store:
    """App storage directory (owner-private). One lock serializes every
    read-modify-write between the service, tool calls and the runner job; no
    network call ever happens while it is held."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def lock(self):
        with open(self.root / ".lab.lock", "a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def path(self, rel: str) -> Path:
        target = (self.root / rel).resolve()
        if self.root.resolve() not in target.parents:
            raise LabError("Invalid storage path.")
        return target

    def read(self, rel: str, default=None):
        try:
            return json.loads(self.path(rel).read_text("utf-8"))
        except FileNotFoundError:
            return default
        except json.JSONDecodeError:
            return default

    def write(self, rel: str, value) -> None:
        target = self.path(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), "utf-8")
        os.replace(tmp, target)

    def update(self, rel: str, fn, default=None):
        """Re-read under the lock, apply fn(value) -> value, write. Returns the new value."""
        with self.lock():
            value = self.read(rel, default)
            value = fn(value)
            self.write(rel, value)
            return value

    def list(self, prefix: str) -> list[str]:
        folder = self.path(prefix)
        if not folder.is_dir():
            return []
        return sorted(p.name for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))

    def append_audit(self, entry: dict) -> None:
        line = json.dumps({"t": now(), **entry}, ensure_ascii=False, separators=(",", ":"))
        with self.lock():
            with open(self.path("audit.jsonl"), "a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def audit(self, limit: int = 300) -> list[dict]:
        try:
            lines = self.path("audit.jsonl").read_text("utf-8").splitlines()
        except FileNotFoundError:
            return []
        out = []
        for line in lines[-limit:]:
            with contextlib.suppress(json.JSONDecodeError):
                out.append(json.loads(line))
        return out[::-1]


# ---------------------------------------------------------------- who did it

def describe_actor(source: str, actor: dict | None, call: dict | None) -> dict:
    """Audit identity of a request: the owner on the app screen, or an agent
    tool call with the chat it came from."""
    actor = actor or {}
    if source == "tool":
        call = call or {}
        return {
            "kind": "agent",
            "chat_id": call.get("chat_id"),
            "chat_run_id": call.get("run_id"),
            "provider": call.get("provider"),
            "helper": bool(actor.get("delegated")),
        }
    if actor.get("via_agent_chat") or actor.get("delegated"):
        return {"kind": "agent", "chat_id": actor.get("via_agent_chat"), "helper": bool(actor.get("delegated"))}
    return {"kind": "owner"}


def actor_label(by: dict | None) -> str:
    if not by or by.get("kind") == "owner":
        return "You, on the app screen"
    return "A helper agent" if by.get("helper") else "An agent"


# ---------------------------------------------------------------- datasets

def _message_list(value) -> list[dict] | None:
    if not isinstance(value, list) or not value:
        return None
    out = []
    for item in value:
        if not isinstance(item, dict):
            return None
        role, content = item.get("role"), item.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            return None
        out.append({"role": role, "content": content})
    return out


# Single-turn shapes beyond prompt/completion: (prompt field, answer field).
PAIR_SHAPES = (("prompt", "completion"), ("prompt", "response"), ("question", "answer"),
               ("instruction", "response"), ("query", "response"), ("input", "output"))
SHAREGPT_ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
                  "system": "system", "chatgpt": "assistant", "bing": "assistant", "bard": "assistant"}


def normalize_row(row) -> list[dict]:
    """One training example -> chat messages ending with the assistant answer.

    Accepts {messages}, ShareGPT {conversations: [{from, value}]}, Alpaca
    {instruction, input, output}, and single-turn pairs (PAIR_SHAPES).
    Raises ValueError with a plain reason."""
    if not isinstance(row, dict):
        raise ValueError("each line must be a JSON object")
    if "messages" in row:
        messages = _message_list(row["messages"])
        if messages is None:
            raise ValueError("messages must be a list of {role, content} with roles system, user or assistant")
    elif "conversations" in row:
        turns = row["conversations"]
        if not isinstance(turns, list) or not turns or not all(
                isinstance(t, dict) and SHAREGPT_ROLES.get(str(t.get("from", "")).lower()) and isinstance(t.get("value"), str) for t in turns):
            raise ValueError("conversations must be a list of {from: human|gpt|system, value: text}")
        messages = [{"role": SHAREGPT_ROLES[str(t["from"]).lower()], "content": t["value"]} for t in turns]
    elif "instruction" in row and "output" in row:
        instruction, extra, output = row.get("instruction"), row.get("input", ""), row.get("output")
        if not isinstance(instruction, str) or not isinstance(output, str) or not isinstance(extra, str):
            raise ValueError("instruction, input and output must be text")
        content = instruction if not extra.strip() else f"{instruction}\n\n{extra}"
        messages = [{"role": "user", "content": content}, {"role": "assistant", "content": output}]
    else:
        shape = next(((q, a) for q, a in PAIR_SHAPES if q in row and a in row), None)
        if shape is None:
            raise ValueError("use {messages}, {conversations}, {prompt, completion}, {question, answer} or {instruction, input, output}")
        prompt, answer = row[shape[0]], row[shape[1]]
        if not isinstance(prompt, str) or not isinstance(answer, str):
            raise ValueError(f"{shape[0]} and {shape[1]} must both be text")
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    if messages[-1]["role"] != "assistant":
        raise ValueError("the last message must be the assistant's answer")
    if not messages[-1]["content"].strip():
        raise ValueError("the assistant's answer is empty")
    if not any(m["role"] == "user" and m["content"].strip() for m in messages[:-1]):
        raise ValueError("there is no user message before the answer")
    return messages


def parse_rows(text: str | None = None, rows: list | None = None) -> tuple[list[list[dict]], list[dict]]:
    """Validate JSONL text or a list of rows. Returns (conversations, errors);
    errors carry the 1-based line number and a plain reason."""
    items: list[tuple[int, object]] = []
    errors: list[dict] = []
    if rows is not None:
        items = list(enumerate(rows, start=1))
    elif text is not None:
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                items.append((number, json.loads(line)))
            except json.JSONDecodeError as exc:
                errors.append({"line": number, "error": f"not valid JSON ({exc.msg})"})
    good = []
    for number, row in items:
        try:
            good.append(normalize_row(row))
        except ValueError as exc:
            errors.append({"line": number, "error": str(exc)})
    if len(good) > MAX_ROWS:
        raise LabError(f"A dataset can hold at most {MAX_ROWS} examples; this one has {len(good)}.")
    return good, errors


def approx_tokens(messages: list[dict]) -> int:
    """Rough count before the model's own tokenizer runs (about 3.6 characters
    per token plus per-message overhead). Exact counts replace it once a run
    prepares the data."""
    return sum(8 + math.ceil(len(m["content"]) / 3.6) for m in messages)


def split_eval(conversations: list, eval_fraction: float, seed: str) -> tuple[list, list]:
    """Deterministic held-out split: eval_fraction of rows, at most MAX_EVAL_ROWS,
    and always at least one training row."""
    n = len(conversations)
    k = min(MAX_EVAL_ROWS, int(round(n * max(0.0, min(0.5, eval_fraction)))))
    if n - k < 1:
        k = max(0, n - 1)
    order = list(range(n))
    random.Random(seed).shuffle(order)
    eval_idx = set(order[:k])
    train = [c for i, c in enumerate(conversations) if i not in eval_idx]
    held = [c for i, c in enumerate(conversations) if i in eval_idx]
    return train, held


def prompt_key(conversation: list[dict]) -> str:
    """Everything before the answer, so the same question is never in both splits."""
    return json.dumps(conversation[:-1], ensure_ascii=False, sort_keys=True).strip().lower()


def drop_duplicate_prompts(conversations: list, held: list) -> tuple[list, int]:
    seen = {prompt_key(c) for c in held}
    kept = []
    for c in conversations:
        key = prompt_key(c)
        if key not in seen:
            seen.add(key)
            kept.append(c)
    return kept, len(conversations) - len(kept)


def dataset_hash(train: list, held: list) -> str:
    blob = json.dumps({"train": train, "eval": held}, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_dataset(name: str, conversations: list, errors: list, eval_fraction: float, by: dict, source: str, held: list | None = None) -> dict:
    if not conversations:
        raise LabError("No valid examples. Fix the rows listed in the errors and try again.")
    dataset_id = new_id("ds")
    conversations, dropped = drop_duplicate_prompts(conversations, held or [])
    if dropped:
        errors = errors + [{"line": None, "error": f"{dropped} example(s) repeated a prompt already in the data and were dropped"}]
    if held is None:
        if len(conversations) < 2:
            raise LabError("Add at least 2 examples (one to train on, one to check against).")
        train, held = split_eval(conversations, eval_fraction, dataset_id)
    else:
        train = conversations
    return {
        "id": dataset_id,
        "name": (name or "Untitled dataset").strip()[:80],
        "created_at": now(),
        "by": by,
        "source": source,
        "eval_fraction": eval_fraction,
        "train": train,
        "eval": held,
        "counts": {"train": len(train), "eval": len(held), "rejected": len(errors)},
        "approx_tokens": {"train": sum(approx_tokens(c) for c in train), "eval": sum(approx_tokens(c) for c in held)},
        "errors": errors[:200],
        "sha256": dataset_hash(train, held),
    }


def dataset_summary(ds: dict) -> dict:
    return {k: ds.get(k) for k in ("id", "name", "created_at", "by", "source", "counts", "approx_tokens", "sha256", "eval_fraction")} | {
        "preview": [c[-2:] for c in ds.get("train", [])[:3]],
        "errors": ds.get("errors", [])[:50],
    }


# ---------------------------------------------------------------- datums

def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    limit = min(len(a), len(b))
    while n < limit and a[n] == b[n]:
        n += 1
    return n


def tail_length(probe_a: list[int], probe_b: list[int]) -> int:
    """How many tokens a rendered conversation carries after the point where a
    trailing dummy user message's content starts. Two renders that differ only
    in that dummy content agree up to exactly that point."""
    split = common_prefix(probe_a, probe_b)
    if split == len(probe_a):
        raise ValueError("dummy renders are identical; cannot find the turn boundary")
    return len(probe_a) - split


def answer_span(prompt_ids: list[int], followed_ids: list[int], tail: int) -> dict:
    """Tokens and loss weights for one example.

    prompt_ids:   render(messages[:-1]) with the generation prompt.
    followed_ids: render(messages + [dummy user turn]): the answer as a closed
                  turn, the next turn's header, the dummy content, the closing
                  generation prompt.
    tail:         tail_length() of the dummy content onwards for this model.

    The trained span is everything after the prompt up to the dummy content, so
    it ends with the model's own end-of-turn token(s). Training only up to the
    answer text (or on a render of a trailing assistant message, which some
    templates follow with a fresh generation prompt) teaches the model never to
    stop."""
    end = len(followed_ids) - tail
    if end <= 0:
        raise ValueError("render is shorter than the dummy tail")
    tokens = followed_ids[:end]
    start = common_prefix(prompt_ids, tokens)
    if start >= end:
        raise ValueError("the answer rendered to no tokens")
    return {"tokens": tokens, "start": start}


def to_datum(example: dict) -> dict:
    """Tinker cross-entropy datum for one prepared example {tokens, start}."""
    tokens, start = example["tokens"], example["start"]
    n = len(tokens) - 1
    weights = [0.0 if i + 1 < start else 1.0 for i in range(n)]
    return {
        "model_input": {"chunks": [{"type": "encoded_text", "tokens": tokens[:-1]}]},
        "loss_fn_inputs": {
            "target_tokens": {"data": tokens[1:], "dtype": "int64", "shape": [n]},
            "weights": {"data": weights, "dtype": "float32", "shape": [n]},
        },
    }


def weighted_tokens(example: dict) -> int:
    return len(example["tokens"]) - example["start"]


# ---------------------------------------------------------------- plans, schedule, cost

def clean_params(raw: dict | None, servable: bool) -> dict:
    params = dict(DEFAULT_PARAMS)
    for key, value in (raw or {}).items():
        if key not in DEFAULT_PARAMS:
            raise LabError(f"Unknown setting '{key}'. Settings: {', '.join(DEFAULT_PARAMS)}.")
        params[key] = value
    for key, (low, high) in PARAM_LIMITS.items():
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LabError(f"'{key}' must be a number.")
        if key != "learning_rate":
            if float(value) != int(value):
                raise LabError(f"'{key}' must be a whole number.")
            value = int(value)
        if not low <= value <= high:
            raise LabError(f"'{key}' must be between {low:g} and {high:g}.")
        params[key] = value
    if not isinstance(params["auto_stop"], bool):
        raise LabError("'auto_stop' must be true or false.")
    if params["schedule"] not in ("linear", "constant"):
        raise LabError("'schedule' must be 'linear' or 'constant'.")
    if servable and params["lora_rank"] > MAX_SERVABLE_RANK:
        raise LabError(f"LoRA rank must be {MAX_SERVABLE_RANK} or lower for a model you want to use in Möbius.")
    return params


def plan_steps(n_train: int, params: dict) -> dict:
    per_epoch = max(1, math.ceil(n_train / params["batch_size"]))
    total = per_epoch * params["epochs"]
    evals = [s for s in range(0, total, params["eval_every"])] + [total]
    return {"steps_per_epoch": per_epoch, "total_steps": total, "eval_steps": sorted(set(evals))}


def learning_rate_at(step: int, total: int, params: dict) -> float:
    base = float(params["learning_rate"])
    if params.get("schedule") == "constant" or total <= 1:
        return base
    return base * max(0.0, 1.0 - step / total)


def batch_indices(n_train: int, step: int, params: dict, seed: str) -> list[int]:
    """Example indices for one optimizer step: each epoch is a fresh seeded
    shuffle, so a restarted runner picks the same batch for the same step."""
    per_epoch = max(1, math.ceil(n_train / params["batch_size"]))
    epoch, within = divmod(step, per_epoch)
    order = list(range(n_train))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    size = params["batch_size"]
    return order[within * size:(within + 1) * size]


def price_for(model: str) -> dict | None:
    return TRAIN_PRICES.get(model)


def estimate_run(model: str, n_train: int, n_eval: int, train_tokens: int, eval_tokens: int, params: dict, exact: bool) -> dict:
    """Tokens and USD before a run starts. Free-tier models train for $0;
    paid models bill every token passed through training (and, here counted at
    the same rate to stay on the safe side, the held-out checks)."""
    plan = plan_steps(n_train, params)
    # Every epoch visits each training example exactly once (batch_indices).
    trained = train_tokens * params["epochs"]
    evaluated = eval_tokens * (len(plan["eval_steps"]) if n_eval else 0)
    free = model in FREE_TIER_MODELS
    price = price_for(model)
    if free:
        cost = 0.0
    elif price:
        cost = (trained + evaluated) * price["train"] / 1_000_000
    else:
        cost = None
    return {
        "model": model,
        "free": free,
        "tokens_exact": exact,
        "train_tokens_per_epoch": train_tokens,
        "eval_tokens_per_check": eval_tokens,
        "tokens_trained": trained,
        "tokens_evaluated": evaluated,
        "cost_usd": None if cost is None else round(cost, 4),
        "price_per_million": price["train"] if price else None,
        "prices_as_of": PRICES_AS_OF,
        **plan,
    }


def resplit(dataset: dict, eval_fraction: float) -> tuple[list, list]:
    """The dataset's rows split again with another held-out share (all rows
    pooled, then the usual deterministic split seeded by the dataset id)."""
    return split_eval(list(dataset.get("train") or []) + list(dataset.get("eval") or []), eval_fraction, dataset["id"])


def plan_changes(before: dict, after: dict) -> dict:
    """{field: {from, to}} for every plan field the owner changed."""
    out = {}
    for key in ("label", "base_model", "eval_fraction"):
        if before.get(key) != after.get(key):
            out[key] = {"from": before.get(key), "to": after.get(key)}
    for key, value in (after.get("params") or {}).items():
        old = (before.get("params") or {}).get(key)
        if old != value:
            out[key] = {"from": old, "to": value}
    return out


def checkpoint_list(run: dict) -> list[dict]:
    """Every saved, publishable adapter of a run, oldest first, each with the
    held-out loss measured at (or last before) its step and the best one marked.
    Runs saved before intermediate checkpoints existed carry only `checkpoint`."""
    saved = [dict(c) for c in run.get("checkpoints") or [] if c.get("name")]
    final = run.get("checkpoint") or {}
    if final.get("name") and not any(c["name"] == final["name"] for c in saved):
        saved.append({"step": final.get("step"), "name": final["name"], "saved_at": final.get("saved_at")})
    evals = sorted((e for e in run.get("evals") or [] if e.get("loss") is not None), key=lambda e: e["step"])
    for c in saved:
        prior = [e for e in evals if e["step"] <= (c.get("step") or 0)]
        c["eval_loss"] = prior[-1]["loss"] if prior else None
        c["eval_step"] = prior[-1]["step"] if prior else None
        c["best"] = False
    saved.sort(key=lambda c: c.get("step") or 0)
    scored = [c for c in saved if c["eval_loss"] is not None]
    if scored:
        min(scored, key=lambda c: (c["eval_loss"], -(c.get("step") or 0)))["best"] = True
    return saved


# ---------------------------------------------------------------- training health

# Relative thresholds, so a loss of 0.5 and one of 2.5 are judged alike.
HEALTH_NOISE = 0.005      # held-out differences under 0.5% are noise: prefer the earlier version
HEALTH_RISE = 0.02        # held-out 2% above its best is getting worse
HEALTH_PATIENCE = 3       # held-out checks since the best without a real gain = stopped improving
HEALTH_MIN_EVALS = 3      # held-out checks (step 0 included) before any verdict
TRAIN_FELL = 0.10         # training loss 10% lower than at the plateau = memorizing
TRAIN_FLAT = 0.95         # training loss above 95% of where it began = not learning
TRAIN_ROSE = 1.25         # training loss 25% above where it began = unstable
HELD_OUT_GAIN = 0.02      # held-out under 2% better than untrained = not learning


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def eval_loss_at(run: dict, step: int) -> float | None:
    """Held-out loss measured at `step`, or last before it."""
    prior = [e for e in run.get("evals") or [] if e.get("loss") is not None and e["step"] <= step]
    return max(prior, key=lambda e: e["step"])["loss"] if prior else None


def best_saved_version(run: dict, named: bool = True) -> dict | None:
    """The saved version to publish: the lowest held-out loss, but the earliest
    one within noise of it (less training, same quality). named=False also
    counts saves whose Fireworks name is not resolved yet (the runner's view)."""
    if named:
        scored = [c for c in checkpoint_list(run) if _finite(c.get("eval_loss"))]
    else:
        scored = [dict(c, eval_loss=eval_loss_at(run, c.get("step") or 0)) for c in run.get("checkpoints") or [] if c.get("path")]
        scored = [c for c in scored if _finite(c["eval_loss"])]
    if not scored:
        return None
    low = min(c["eval_loss"] for c in scored)
    return min((c for c in scored if c["eval_loss"] <= low * (1 + HEALTH_NOISE)), key=lambda c: c.get("step") or 0)


def is_new_best(run: dict, step: int) -> bool:
    """Whether the held-out check at `step` is lower than every saved version,
    so auto-stop saves this version before training on. Any new low is saved
    (the lowest version always exists); which one to publish is still chosen
    with noise in mind (best_saved_version)."""
    loss = next((e["loss"] for e in run.get("evals") or [] if e["step"] == step), None)
    if not _finite(loss):
        return False
    saved = [eval_loss_at(run, c.get("step") or 0) for c in run.get("checkpoints") or [] if c.get("path")]
    saved = [v for v in saved if _finite(v)]
    return not saved or loss < min(saved)


def auto_stop_check(run: dict) -> dict | None:
    """Stop now? Only with the run's auto_stop on, once the curves say it
    stopped improving (stalled or memorizing: HEALTH_PATIENCE held-out checks
    without a real gain), never before max(3 checks' worth of steps, a fifth of
    the run), never on a continuation before it had HEALTH_PATIENCE checks of its
    own, and only when a better earlier version is saved to keep."""
    params = run.get("params") or {}
    progress = run.get("progress") or {}
    step, total = progress.get("step", 0), progress.get("total_steps", 0)
    if not params.get("auto_stop") or run.get("auto_stopped") or step >= total:
        return None
    if step < max(3 * int(params.get("eval_every") or 1), total // 5):
        return None
    since = ((run.get("segments") or [{}])[-1]).get("from_step", 0)
    if sum(1 for e in run.get("evals") or [] if e["step"] > since and e.get("loss") is not None) < HEALTH_PATIENCE:
        return None
    c = curve_pattern(run.get("metrics") or [], run.get("evals") or [])
    if c["pattern"] not in ("stalled", "memorizing"):
        return None
    kept = best_saved_version(run, named=False)
    if not kept or kept.get("step") is None or kept["step"] >= step:
        return None
    return {"at_step": step, "best_step": kept["step"], "plateau_step": c["plateau_step"], "pattern": c["pattern"], "planned_steps": total}


def curve_pattern(metrics: list[dict], evals: list[dict]) -> dict:
    """What the loss curves say, without the run's status: warming_up,
    learning, stalled, memorizing, not_learning or unstable, with the numbers
    behind it. Per-batch training loss is noisy (one batch of short answers
    can read 0.05 next to 2.0), so it is compared as rolling medians."""
    train = [(m["step"], m["loss"]) for m in metrics or [] if m.get("loss") is not None]
    held = sorted(((e["step"], e["loss"]) for e in evals or [] if e.get("loss") is not None), key=lambda e: e[0])
    window = max(5, min(15, len(train) // 6))
    if any(not _finite(loss) for _, loss in train[-window:] + held[-2:]):
        return {"pattern": "unstable", "reason": "invalid"}
    losses = [loss for _, loss in train]
    out = {"steps": train[-1][0] if train else 0}
    enough_train = len(losses) >= 2 * window
    if losses:
        out["train_start"] = _median(losses[:window])
        out["train_now"] = _median(losses[-window:])
    if enough_train:
        spikes = sum(1 for loss in losses[-window:] if loss > 2 * out["train_start"])
        if out["train_now"] > out["train_start"] * TRAIN_ROSE or spikes >= 2:
            return out | {"pattern": "unstable", "reason": "rising" if out["train_now"] > out["train_start"] * TRAIN_ROSE else "spikes"}
    flat_train = enough_train and out["train_now"] >= out["train_start"] * TRAIN_FLAT
    if len(held) < HEALTH_MIN_EVALS:
        if flat_train and len(losses) >= 20:
            return out | {"pattern": "not_learning"}
        return out | {"pattern": "warming_up", "checks": len(held)}
    first, last = held[0][1], held[-1][1]
    low = min(loss for _, loss in held)
    plateau = next(i for i, (_, loss) in enumerate(held) if loss <= low * (1 + HEALTH_NOISE))
    since = [loss for _, loss in held[plateau:]]
    out |= {"held_first": first, "held_now": last, "held_best": low, "plateau_step": held[plateau][0],
            "held_range": [min(since), max(since)]}
    if 1 - low / first < HELD_OUT_GAIN and (flat_train or not enough_train) and out["steps"] >= 10:
        return out | {"pattern": "not_learning"}
    checks_since = len(held) - 1 - plateau
    rising = last > low * (1 + HEALTH_RISE)
    if checks_since < HEALTH_PATIENCE and not (checks_since >= 2 and rising):
        return out | {"pattern": "learning"}
    before = [loss for step, loss in train if step <= out["plateau_step"]][-window:]
    at_plateau = _median(before) if len(before) >= 3 else out.get("train_start")
    out["train_at_plateau"] = at_plateau
    memorizing = at_plateau is not None and out["train_now"] <= at_plateau * (1 - TRAIN_FELL)
    return out | {"pattern": "memorizing" if memorizing else "stalled", "rising": rising}


def training_health(run: dict) -> dict | None:
    """One plain verdict on how training is going, with one suggested action
    tied to a saved version that exists: {state, pattern, tone, line,
    suggestion, action ('stop' | 'publish' | None), best_step, plateau_step,
    as_of_step}. None for plans and failed runs (their page says why)."""
    status = run.get("status")
    if status in PLAN_STATES or status == "failed" or status is None:
        return None
    c = curve_pattern(run.get("metrics") or [], run.get("evals") or [])
    pattern = c["pattern"]
    finished = status in ("completed", "stopped")
    active = status in ACTIVE_RUN_STATES
    best = best_saved_version(run)
    best_step = best.get("step") if best else None
    plateau = c.get("plateau_step")
    lr = float((run.get("params") or {}).get("learning_rate") or 0)
    out = {"pattern": pattern, "best_step": best_step, "plateau_step": plateau, "as_of_step": c.get("steps", 0), "action": None}
    if best and plateau is not None and best_step is not None and pattern in ("stalled", "memorizing"):
        # Only a later version was saved: say so instead of pretending it is the best point.
        missed = best["eval_loss"] > c["held_best"] * (1 + HEALTH_RISE)
    else:
        missed = False
    publish_tip = (f"Publish the version saved at step {best_step}." if best_step is not None else "")
    if missed:
        publish_tip = (f"The closest saved version is step {best_step} (held-out {_fmt(best['eval_loss'])} against {_fmt(c['held_best'])} at step {plateau}). "
                       f"Next time train about {plateau} steps or save versions more often.")
    held_span = (f"{_fmt(c['held_range'][0])}–{_fmt(c['held_range'][1])}" if c.get("held_range") and _fmt(c["held_range"][0]) != _fmt(c["held_range"][1])
                 else _fmt(c["held_range"][0]) if c.get("held_range") else "")

    if pattern == "unstable":
        why = "the loss became invalid (not a number)" if c.get("reason") == "invalid" else (
            f"training loss is jumping up ({_fmt(c['train_start'])} → {_fmt(c['train_now'])})")
        lower = f" (learning rate {lr:g} → {lr / 2:g})" if lr else ""
        line = f"Unstable: {why}."
        suggestion = f"Train again with a lower learning speed{lower}."
        if active:
            out["action"] = "stop"
            suggestion = "Stop it and " + suggestion[0].lower() + suggestion[1:]
        tone = "bad"
    elif pattern == "not_learning":
        higher = f" (learning rate {lr:g} → {lr * 2:g})" if lr else ""
        trend = (f"training loss is flat ({_fmt(c['train_start'])} → {_fmt(c['train_now'])})" if "train_now" in c else "the loss is flat")
        line = f"Not learning: {trend} after {c['steps']} steps."
        suggestion = f"Try a higher learning speed{higher}, or check that the answers in the data are consistent."
        tone = "bad"
    elif pattern == "warming_up":
        line = "Too early to tell: a verdict comes after a few held-out checks."
        suggestion = "Nothing to do yet."
        tone = "wait"
    elif pattern == "learning":
        line = f"Learning well: held-out loss {_fmt(c['held_first'])} → {_fmt(c['held_now'])} and still improving."
        suggestion = "Let it keep going."
        tone = "ok"
    else:
        after = (f"now memorizing: training loss keeps falling ({_fmt(c['train_at_plateau'])} → {_fmt(c['train_now'])}) while held-out loss stays around {held_span}"
                 if pattern == "memorizing" else f"held-out loss has stayed around {held_span} since")
        line = f"Stopped improving at about step {plateau}, {after}."
        if active:
            out["action"] = "stop"
            suggestion = ("More training won't help it on new questions. Stop now; " if pattern == "memorizing" else "More training is unlikely to help. You can stop now; ") + (
                publish_tip[0].lower() + publish_tip[1:] if publish_tip else "publish the version it saves.")
        else:
            suggestion = publish_tip or "Publish the final version."
        tone = "attention"

    if finished:
        word = "Finished" if status == "completed" else f"Stopped at step {(run.get('progress') or {}).get('step')}"
        if pattern == "learning" and plateau is not None and plateau < c["steps"] and c["held_now"] > c["held_best"]:
            line = f"{word}. Held-out loss fell {_fmt(c['held_first'])} → {_fmt(c['held_best'])} and was levelling off by step {plateau}."
            suggestion = f"Publish step {best_step}." if best_step is not None else "Publish the final version."
            tone = "ok"
        elif pattern == "learning":
            line = f"{word} while still improving: held-out loss {_fmt(c['held_first'])} → {_fmt(c['held_now'])}."
            suggestion = (f"Publish step {best_step}, or continue training: it was still getting better." if best_step is not None
                          else "Continue training: it was still getting better.")
            tone = "ok"
        elif pattern in ("stalled", "memorizing"):
            then = (f"after that it memorized (training {_fmt(c['train_at_plateau'])} → {_fmt(c['train_now'])}, held-out around {held_span})"
                    if pattern == "memorizing" else f"after that it stayed around {held_span}")
            line = f"{word}. Held-out loss was best around step {plateau}; {then}."
        elif pattern == "warming_up":
            line = f"{word}. Too few held-out checks to judge the curve."
            suggestion = f"Publish step {best_step} if its answers look right." if best_step is not None else "Look at its answers before publishing."
            tone = "ok"
        else:
            line = f"{word}, but " + line[0].lower() + line[1:]
        out["action"] = "publish" if best_step is not None and pattern not in ("not_learning", "unstable") else None
    auto = run.get("auto_stopped") if finished else None
    if auto and pattern in ("stalled", "memorizing"):
        line = (f"Held-out loss stopped improving after step {plateau}"
                + (f" while training loss kept falling ({_fmt(c['train_at_plateau'])} → {_fmt(c['train_now'])}), so it was starting to memorize"
                   if pattern == "memorizing" else "")
                + f". Training stopped at step {auto['at_step']} of {auto['planned_steps']} and kept the best version.")
        suggestion = publish_tip or suggestion
    headline = {
        "learning": "Learned well", "warming_up": "Too short to judge", "not_learning": "Didn't learn", "unstable": "Unstable",
        "stalled": f"Stopped improving at step {plateau}", "memorizing": f"Stopped improving at step {plateau}, then memorized",
    }[pattern]
    if auto and pattern in ("stalled", "memorizing"):
        headline = f"Stopped automatically at step {auto['at_step']}, best was step {best_step if best_step is not None else auto['best_step']}"
    out |= {"state": "finished" if finished else pattern, "tone": tone, "headline": headline, "line": line, "suggestion": suggestion}
    return out


def held_out_rows(prepared: dict) -> list[int]:
    """Dataset held-out row index of each prepared held-out example, in order
    (rows too long for the run were skipped while preparing)."""
    skipped = {s["row"] for s in prepared.get("skipped", []) if s.get("split") == "eval"}
    total = len(prepared.get("eval") or []) + len(skipped)
    return [row for row in range(total) if row not in skipped]


def continuation_steps(run: dict, epochs: int | None, steps: int | None) -> int:
    per_epoch = (run.get("estimate") or {}).get("steps_per_epoch") or 1
    if steps is not None and epochs is not None:
        raise LabError("Give either steps or epochs, not both.")
    if epochs is not None:
        if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 10:
            raise LabError("epochs must be a whole number from 1 to 10.")
        return per_epoch * epochs
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1000:
        raise LabError("steps must be a whole number from 1 to 1000.")
    return steps


def extend_eval_steps(eval_steps: list[int], start: int, end: int, every: int) -> list[int]:
    """Held-out checks for a continuation: every `every` steps after `start`, and at the end."""
    added = list(range(start + every, end, max(1, every))) + [end]
    return sorted(set(eval_steps or []) | set(added))


def slugify(text: str, limit: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:limit].strip("-") or "model"


def valid_model_id(model_id: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", model_id or ""))
