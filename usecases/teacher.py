"""The teacher model on Fireworks: prompts, parsing, prices and estimates.

Training rows are written by an open-weight model served by Fireworks (GLM 5.3
or GLM 5.3 Flash), never by Claude, Codex/OpenAI or another closed provider:
their terms forbid using outputs to train competing models. TEACHERS is the
allow-list; a job cannot name any other model.
"""
from __future__ import annotations

import json
import math
import re

from . import catalog

# USD per 1M tokens, Fireworks serverless standard tier (fireworks.ai/pricing, 2026-12-14).
# Reasoning tokens bill as output. GLM 5.3 is thinking-only: reasoning_effort
# "low" keeps the hidden reasoning to a few dozen tokens per call.
PRICES_AS_OF = "2026-12-14"
TEACHERS = {
    "accounts/fireworks/models/glm-5p3-flash": {"label": "GLM 5.3 Flash", "input": 0.15, "output": 0.50},
    "accounts/fireworks/models/glm-5p3": {"label": "GLM 5.3", "input": 1.40, "output": 4.40},
}
DEFAULT_TEACHER = "accounts/fireworks/models/glm-5p3-flash"
CHARS_PER_TOKEN = 3.6
TEACHER_SYSTEM_TOKENS = 420     # rendered teacher instructions without the chunk
REASONING_ALLOWANCE = 160       # low-effort thinking tokens per call, generous
VERIFY_BATCH = 8
VERIFY_TOKENS_PER_ROW = 70

TEACHER_RULES = """You write training data for a small assistant that will be fine-tuned to do one job.
Return ONLY a JSON object: {"items": [ ... ]}. Each item is {"messages": [...], "evidence": "..."}:
- "messages": the conversation, alternating {"role": "user", "content": ...} and {"role": "assistant", "content": ...}, starting with the user and ending with the assistant. No system message.
- "evidence": for answers based on the SOURCE, one short sentence copied word for word from the SOURCE that supports the answer; otherwise "".
The assistant you are writing for follows this system prompt:
<<<{system_prompt}>>>
Write the assistant turns exactly as that assistant should answer: plain text (or the JSON the job requires), no markdown headings, no mention of a "source", "document" or "context", never inventing facts.
The users are real people: vary their wording, typos, length and what they already know. Do not number the questions or repeat the same opening.
Assistant answers get straight to the point: never open with filler such as "Great question!", "Happy to help!" or "Sure!"."""


def approx_tokens(text: str) -> int:
    return math.ceil(len(text or "") / CHARS_PER_TOKEN)


def teacher_messages(system_prompt: str, instruction: str, source: str | None, topics: list[str], style_examples: list[str]) -> list[dict]:
    parts = [instruction]
    if source:
        parts.append(f"SOURCE:\n<<<\n{source}\n>>>")
    elif topics:
        parts.append("Topics the knowledge base covers (for contrast; do not answer from these):\n- " + "\n- ".join(topics[:40]))
    if style_examples:
        parts.append("Real conversations showing the tone people use (copy the tone, not the facts):\n" + "\n---\n".join(style_examples[:3]))
    return [
        {"role": "system", "content": catalog.fill(TEACHER_RULES, {"system_prompt": system_prompt})},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_items(text: str) -> list[dict]:
    """Teacher JSON -> [{messages, evidence}] keeping only well-formed
    conversations (user first, alternating, assistant last, non-empty)."""
    body = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body)
    try:
        data = json.loads(body)
    except ValueError:
        start, end = body.find("{"), body.rfind("}")
        try:
            data = json.loads(body[start:end + 1]) if start >= 0 < end else None
        except ValueError:
            data = None
    items = data.get("items") if isinstance(data, dict) else data if isinstance(data, list) else None
    out = []
    for item in items or []:
        if not isinstance(item, dict) or not isinstance(item.get("messages"), list):
            continue
        convo = []
        for m in item["messages"]:
            if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
                convo = []
                break
            content = m.get("content")
            if isinstance(content, (dict, list)):  # a JSON answer returned as an object
                content = json.dumps(content, ensure_ascii=False)
            if not isinstance(content, str) or not content.strip():
                convo = []
                break
            convo.append({"role": m["role"], "content": content.strip()})
        if not convo or convo[0]["role"] != "user" or convo[-1]["role"] != "assistant":
            continue
        if any(a["role"] == b["role"] for a, b in zip(convo, convo[1:])):
            continue
        evidence = item.get("evidence") if isinstance(item.get("evidence"), str) else ""
        out.append({"messages": convo, "evidence": evidence.strip()})
    return out


# ---------------------------------------------------------------- verification (teacher as judge)

VERIFY_RULES = """You check training data for a company assistant against its SOURCE. For each numbered ANSWER, check every factual claim: names, job titles, who did what, numbers, dates, places, links and processes. A claim is supported only if the SOURCE states it for that same person or thing; mixing up people, roles or attributions is unsupported. Greetings, offers to help, saying it doesn't know, and pointing people to {contact} are always fine.
Return ONLY JSON: {"results": [{"id": <number>, "supported": true|false, "problem": "<the unsupported claim, or empty>"}]}."""


def verify_messages(source: str, answers: list[tuple[int, str, str]], contact: str = "") -> list[dict]:
    """answers: (number, question, answer)."""
    listing = "\n\n".join(f"ANSWER {n}\nQuestion: {q[:600]}\nAnswer: {a[:1500]}" for n, q, a in answers)
    return [
        {"role": "system", "content": catalog.fill(VERIFY_RULES, {"contact": contact or "the organisation's contact"})},
        {"role": "user", "content": f"SOURCE:\n<<<\n{source}\n>>>\n\n{listing}"},
    ]


def parse_verdicts(text: str) -> dict[int, dict]:
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        data = json.loads(body)
    except ValueError:
        return {}
    out = {}
    for r in (data.get("results") if isinstance(data, dict) else None) or []:
        if isinstance(r, dict) and isinstance(r.get("id"), int) and isinstance(r.get("supported"), bool):
            out[r["id"]] = {"supported": r["supported"], "problem": str(r.get("problem") or "")[:300]}
    return out


# ---------------------------------------------------------------- budgets and cost

def call_budget(kind: str, n: int, source_chars: int, extra_chars: int) -> dict:
    """Expected and worst-case tokens of one generation call. max_tokens is
    what the call may produce at most, so prompt + max_tokens bounds its cost."""
    per_item = catalog.kinds()[kind]["tokens_per_item"]
    prompt = TEACHER_SYSTEM_TOKENS + math.ceil((source_chars + extra_chars) / CHARS_PER_TOKEN)
    expected_out = per_item * n + REASONING_ALLOWANCE
    max_out = math.ceil(per_item * n * 1.8) + 2 * REASONING_ALLOWANCE + 200
    return {"prompt": prompt, "expected_completion": expected_out, "max_tokens": max_out}


def verify_budget(n_rows: int, source_chars: int) -> dict:
    prompt = 180 + math.ceil(source_chars / CHARS_PER_TOKEN) + n_rows * 220
    return {"prompt": prompt, "expected_completion": n_rows * VERIFY_TOKENS_PER_ROW + REASONING_ALLOWANCE,
            "max_tokens": n_rows * VERIFY_TOKENS_PER_ROW * 2 + 2 * REASONING_ALLOWANCE + 100}


def cost_usd(teacher: str, prompt_tokens: int, completion_tokens: int) -> float:
    price = TEACHERS[teacher]
    return round((prompt_tokens * price["input"] + completion_tokens * price["output"]) / 1_000_000, 6)


def estimate(teacher: str, calls: list[dict]) -> dict:
    """Sum of call budgets -> expected and worst-case tokens and USD."""
    prompt = sum(c["prompt"] for c in calls)
    expected = sum(c["expected_completion"] for c in calls)
    worst = sum(c["max_tokens"] for c in calls)
    return {
        "teacher": teacher,
        "calls": len(calls),
        "prompt_tokens": prompt,
        "completion_tokens": expected,
        "total_tokens": prompt + expected,
        "cost_usd": round(cost_usd(teacher, prompt, expected), 4),
        "worst_case_tokens": prompt + worst,
        "worst_case_cost_usd": round(cost_usd(teacher, prompt, worst), 4),
        "prices_as_of": PRICES_AS_OF,
        "price_per_million": {k: TEACHERS[teacher][k] for k in ("input", "output")},
    }
