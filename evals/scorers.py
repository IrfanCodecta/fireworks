"""Automatic scorers. Pure functions, no network.

Every scorer returns a float in [0, 1] (or None when it does not apply to the
example), so the report can average and compare base vs tuned the same way for
all of them.
"""
from __future__ import annotations

import json
import re
import string
import unicodedata
from collections import Counter

# Turn markers that mean the model kept writing past its own answer: the next
# chat turn's header, a reopened think block, or a plain-text role prefix.
RUN_ON = re.compile(
    r"<\|(?:user|assistant|system|observation|im_start|im_end|end_message|endoftext|eot_id|start_header_id|end_of_turn)\|>"
    r"|</?think>"
    r"|(?:^|\n)\s*(?:User|Human|Assistant|USER|ASSISTANT|HUMAN)\s*:",
)
_PUNCT = str.maketrans("", "", string.punctuation + "“”‘’«»—–…")
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text: str) -> str:
    """Case-folded, accent-normalized, punctuation-free, single-spaced text."""
    text = unicodedata.normalize("NFKC", text or "").casefold().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def tokens(text: str) -> list[str]:
    return normalize(text).split()


# ---------------------------------------------------------------- matchers

def exact(answer: str, reference: str) -> float:
    return 1.0 if normalize(answer) == normalize(reference) else 0.0


def contains(answer: str, needles: list[str] | str) -> float:
    """Fraction of required phrases present in the answer (normalized)."""
    needles = [needles] if isinstance(needles, str) else list(needles or [])
    needles = [n for n in needles if normalize(n)]
    if not needles:
        return None
    hay = f" {normalize(answer)} "
    return sum(1 for n in needles if f" {normalize(n)} " in hay) / len(needles)


def regex(answer: str, pattern: str) -> float:
    try:
        return 1.0 if re.search(pattern, answer or "", re.S) else 0.0
    except re.error:
        return None


def extract_json(text: str):
    """The first JSON object or array in text, also inside ``` fences. None if none parses."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    for candidate in candidates:
        candidate = candidate.strip()
        try:
            return json.loads(candidate)
        except ValueError:
            pass
        decoder = json.JSONDecoder()
        for match in re.finditer(r"[\[{]", candidate):
            try:
                value, _ = decoder.raw_decode(candidate[match.start():])
                return value
            except ValueError:
                continue
    return None


def _field(value, path: str):
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return _MISSING
    return value


_MISSING = object()


def _same(a, b) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return normalize(a) == normalize(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
    return a == b


def json_fields(answer: str, reference: str, fields: list[str] | None = None) -> float | None:
    """Fraction of fields (dotted paths) whose values match the reference JSON.
    Without fields, every top-level key of the reference object counts. 0 when
    the answer is not JSON at all; None when the reference is not JSON."""
    ref = extract_json(reference)
    if ref is None:
        return None
    got = extract_json(answer)
    if fields is None:
        fields = list(ref) if isinstance(ref, dict) else []
    if not fields:
        return 1.0 if got == ref else 0.0
    if got is None:
        return 0.0
    hits = 0
    for path in fields:
        want, have = _field(ref, path), _field(got, path)
        if want is not _MISSING and have is not _MISSING and _same(have, want):
            hits += 1
    return hits / len(fields)


def token_f1(answer: str, reference: str) -> float:
    """SQuAD-style token overlap F1 between answer and reference."""
    a, r = tokens(answer), tokens(reference)
    if not a or not r:
        return 1.0 if a == r else 0.0
    common = sum((Counter(a) & Counter(r)).values())
    if not common:
        return 0.0
    precision, recall = common / len(a), common / len(r)
    return 2 * precision * recall / (precision + recall)


def rouge_l(answer: str, reference: str) -> float:
    """ROUGE-L F1 (longest common token subsequence)."""
    a, r = tokens(answer), tokens(reference)
    if not a or not r:
        return 1.0 if a == r else 0.0
    prev = [0] * (len(r) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(r, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.0
    precision, recall = lcs / len(a), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------- stopping

def stop_check(answer: dict, reference: str = "") -> dict:
    """Did the model end its turn cleanly?

    answer: {text, finish_reason, usage} from one chat completion.
    Returns {ok, kind, detail}; kind is one of
      ok         stopped by itself after an answer
      run_on     kept writing into another turn (turn marker in the text) -
                 the known failure when training misses the end-of-turn token
      truncated  hit max_tokens mid-answer (maybe a run-on that the cap hid)
      no_answer  produced no visible answer (usually: the token budget went to thinking)
    """
    text = answer.get("text") or ""
    finish = answer.get("finish_reason")
    marker = RUN_ON.search(text)
    if marker:
        return {"ok": False, "kind": "run_on", "detail": f"kept writing past its answer ({marker.group(0).strip()!r} at character {marker.start()})"}
    if not text.strip():
        reasoning = ((answer.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
        why = "the whole token budget went to thinking" if finish == "length" and reasoning else "the answer was empty"
        return {"ok": False, "kind": "no_answer", "detail": why}
    if finish == "length":
        ref_len = len(tokens(reference))
        long = ref_len and len(tokens(text)) > 3 * ref_len + 20
        detail = "hit the token cap and was still writing" + (f" ({len(tokens(text))} words vs {ref_len} in the reference)" if long else "")
        return {"ok": False, "kind": "truncated", "detail": detail}
    return {"ok": True, "kind": "ok", "detail": ""}


# ---------------------------------------------------------------- registry

SCORERS = {
    "exact": "Exact match (normalized)",
    "contains": "Contains the required phrases",
    "regex": "Matches the pattern",
    "json_fields": "JSON fields match the reference",
    "token_f1": "Word overlap with the reference (F1)",
    "rouge_l": "Phrase overlap with the reference (ROUGE-L)",
    "stops": "Stops after its answer",
}


def score_answer(answer: dict, reference: str, names: list[str], expect: dict | None = None) -> dict:
    """Run the named scorers on one answer. expect carries per-example or
    rubric settings: contains (list), regex (pattern), json_fields (paths).
    A scorer without the setting it needs is skipped (None)."""
    expect = expect or {}
    text = answer.get("text") or ""
    out = {}
    for name in names:
        if name == "exact":
            out[name] = exact(text, reference) if reference else None
        elif name == "contains":
            out[name] = contains(text, expect["contains"]) if expect.get("contains") else None
        elif name == "regex":
            out[name] = regex(text, expect["regex"]) if expect.get("regex") else None
        elif name == "json_fields":
            out[name] = json_fields(text, reference, expect.get("json_fields")) if reference else None
        elif name == "token_f1":
            out[name] = token_f1(text, reference) if reference else None
        elif name == "rouge_l":
            out[name] = rouge_l(text, reference) if reference else None
        elif name == "stops":
            out[name] = 1.0 if stop_check(answer, reference)["ok"] else 0.0
    return out
