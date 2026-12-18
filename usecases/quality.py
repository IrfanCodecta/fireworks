"""Row-level quality checks, deduplication and the train / held-out split.

Every check returns flags: {code, detail}. A flagged row is not dropped; it
waits for a person ("review these N rows") who accepts, edits or rejects it.
Codes the UI can group by are listed in FLAG_LABELS.
"""
from __future__ import annotations

import json
import random
import re

FLAG_LABELS = {
    "ungrounded": "Answer not supported by the source",
    "unsupported_number": "Number, date or amount not in the source",
    "judge_unsupported": "Teacher check: claim not in the source",
    "missing_fallback": "Doesn't point to the contact when it can't answer",
    "invalid_json": "Output is not valid JSON",
    "schema_mismatch": "JSON fields don't match the form",
    "unknown_route": "Routes to a destination that doesn't exist",
    "too_long": "Too long",
    "too_short": "Too short",
    "duplicate": "Near-duplicate of another row",
    "eval_leak": "Held-out row nearly repeats a training row",
    "personal_data": "Personal data was found and masked; check the wording",
    "owner_example": "Your own example; check it once",
}

STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him himself
his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our ours
ourselves out over own same she should so some such than that the their theirs them themselves then there these they this
those through to too under until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves yes okay sure please thanks thank hello hi happy help glad let know like great well really
able need want find information question questions answer something anything things thing much many sorry however
there's that's it's i'm you're we're don't can't won't
""".split())
# Words a helpful redirect adds that no source states ("email the press team").
SERVICE_WORDS = set("""
email contact reach team details information write enquiries enquiry inquiries press arrange interviews interview
welcome feel free directly right person people best point direction forward message share available published site
website page sorry afraid unable assist happy further specific questions""".split())
GROUNDED_MIN_SUPPORT = 0.6
LOOSE_MIN_SUPPORT = 0.45
FALLBACK_HINTS = ("contact", "reach out", "get in touch", "email", "write to", "ask the team", "a member of", "a person", "a human", "our team")


# ---------------------------------------------------------------- text helpers

def content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9'’-]*[a-z0-9]|[a-z0-9]", (text or "").lower())
    return {w for w in words if len(w) >= 4 and w not in STOPWORDS and not w.isdigit()}


def numbers(text: str) -> set[str]:
    """Numbers that state facts: amounts, years, percentages, counts of 2+ digits.
    Normalized so '$11M', '11 million' and '11' meet on '11'."""
    found = set()
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", text or ""):
        value = raw.replace(",", "").rstrip(".")
        if len(value.replace(".", "")) >= 2:
            found.add(value.rstrip("0").rstrip(".") if "." in value else value)
    return found


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _shingles(text: str, n: int = 3) -> set[str]:
    words = _norm(text).split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def ask_features(text: str) -> tuple[set, set]:
    return _shingles(text), content_words(text)


def similarity(fa: tuple[set, set], fb: tuple[set, set]) -> float:
    """How nearly two user asks repeat each other: the larger of word-3-gram
    overlap (same phrasing) and key-word containment (same request reworded,
    or one ask contained in a longer one). Containment needs 4+ key words so
    short generic asks don't all match."""
    sim = jaccard(fa[0], fb[0])
    wa, wb = fa[1], fb[1]
    if min(len(wa), len(wb)) >= 4:
        sim = max(sim, len(wa & wb) / min(len(wa), len(wb)))
    return sim


def ask_similarity(a: str, b: str) -> float:
    return similarity(ask_features(a), ask_features(b))


def assistant_text(messages: list[dict]) -> str:
    return "\n".join(m["content"] for m in messages if m["role"] == "assistant")


def user_text(messages: list[dict]) -> str:
    return "\n".join(m["content"] for m in messages if m["role"] == "user")


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


# ---------------------------------------------------------------- checks

def check_grounded(answer: str, source: str, evidence: str, allowed: str, min_support: float = GROUNDED_MIN_SUPPORT) -> list[dict]:
    """Is the answer supported by its source chunk?

    Three cheap signals, all against the source plus `allowed` (the question,
    the brief and the system prompt, which the answer may legitimately echo):
    - support: share of the answer's content words found there;
    - numbers: every number in the answer must appear there (invented figures
      are the most harmful hallucination for a company bot);
    - evidence: the quote the teacher cited must really be in the source.
    """
    flags = []
    pool_words = content_words(source) | content_words(allowed) | SERVICE_WORDS
    words = content_words(answer)
    if words:
        support = len(words & pool_words) / len(words)
        if support < min_support:
            missing = sorted(words - pool_words)[:8]
            flags.append({"code": "ungrounded", "detail": f"only {support:.0%} of the answer's key words are in the source (not found: {', '.join(missing)})"})
    stray = numbers(answer) - numbers(source) - numbers(allowed)
    if stray:
        flags.append({"code": "unsupported_number", "detail": "not in the source: " + ", ".join(sorted(stray)[:6])})
    if evidence and evidence.strip():
        quote = _shingles(evidence)
        if quote and len(quote & _shingles(source)) / len(quote) < 0.6:
            flags.append({"code": "ungrounded", "detail": "the quoted evidence is not in the source"})
    return _merge(flags)


def check_fallback(answer: str, contact: str, allowed: str) -> list[dict]:
    """An 'I don't know' or refusal row: must point to a human contact and add no facts."""
    flags = []
    low = (answer or "").lower()
    contact_bits = {c.strip().lower() for c in re.split(r"[,;\n]| or ", contact or "") if c.strip()}
    if not any(bit and bit in low for bit in contact_bits) and not any(h in low for h in FALLBACK_HINTS):
        flags.append({"code": "missing_fallback", "detail": f"should point to {contact or 'the contact'}"})
    stray = numbers(answer) - numbers(allowed) - numbers(contact)
    if stray:
        flags.append({"code": "unsupported_number", "detail": "states numbers the bot can't know: " + ", ".join(sorted(stray)[:6])})
    return flags


def parse_json_answer(text: str):
    body = (text or "").strip()
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body)
    try:
        value = json.loads(body)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def check_json_schema(answer: str, fields: list[str]) -> list[dict]:
    value = parse_json_answer(answer)
    if value is None:
        return [{"code": "invalid_json", "detail": "the answer must be one JSON object"}]
    if set(value) != set(fields):
        extra, missing = sorted(set(value) - set(fields)), sorted(set(fields) - set(value))
        detail = "; ".join(x for x in (f"extra: {', '.join(extra)}" if extra else "", f"missing: {', '.join(missing)}" if missing else "") if x)
        return [{"code": "schema_mismatch", "detail": detail}]
    return []


def check_route(answer: str, routes: list[str], source: str, allowed: str) -> list[dict]:
    value = parse_json_answer(answer)
    if value is None:
        return [{"code": "invalid_json", "detail": "the answer must be one JSON object"}]
    flags = []
    if set(value) != {"route", "reason", "reply"}:
        flags.append({"code": "schema_mismatch", "detail": "expected exactly route, reason, reply"})
    if value.get("route") not in routes:
        flags.append({"code": "unknown_route", "detail": f"'{value.get('route')}' is not one of {', '.join(routes)}"})
    reply = value.get("reply") if isinstance(value.get("reply"), str) else ""
    stray = numbers(reply) - numbers(source) - numbers(allowed)
    if stray:
        flags.append({"code": "unsupported_number", "detail": "reply states: " + ", ".join(sorted(stray)[:6])})
    return flags


def check_length(messages: list[dict], max_answer_words: int, max_turns: int) -> list[dict]:
    flags = []
    turns = sum(1 for m in messages if m["role"] == "user")
    longest = max((word_count(m["content"]) for m in messages if m["role"] == "assistant"), default=0)
    shortest = min((word_count(m["content"]) for m in messages if m["role"] == "assistant"), default=0)
    if longest > max_answer_words * 1.5:
        flags.append({"code": "too_long", "detail": f"an answer has {longest} words (limit about {max_answer_words})"})
    if turns > max_turns:
        flags.append({"code": "too_long", "detail": f"{turns} user turns (limit {max_turns})"})
    if shortest < 2:
        flags.append({"code": "too_short", "detail": "an answer is under 2 words"})
    return _merge(flags)


def _merge(flags: list[dict]) -> list[dict]:
    """One flag per code, details joined, so the review list stays readable."""
    out: dict[str, dict] = {}
    for f in flags:
        if f["code"] in out:
            out[f["code"]]["detail"] += "; " + f["detail"]
        else:
            out[f["code"]] = dict(f)
    return list(out.values())


def check_row(row: dict, check: str, source: str, ctx: dict) -> list[dict]:
    """All checks for one generated row. ctx: brief, system_prompt, recipe,
    contact, schema_fields, routes."""
    convo = [m for m in row["messages"] if m["role"] != "system"]
    answer = assistant_text(convo)
    allowed = " ".join([user_text(convo), ctx.get("system_prompt", ""), ctx.get("brief_text", "")])
    flags = check_length(convo, ctx["max_answer_words"], ctx["max_turns"])
    if check == "grounded":
        flags += check_grounded(answer, source, row["metadata"].get("evidence", ""), allowed)
    elif check == "grounded_loose":
        flags += check_grounded(answer, source, "", allowed, LOOSE_MIN_SUPPORT)
    elif check == "fallback":
        flags += check_fallback(answer, ctx.get("contact", ""), allowed)
    elif check == "json_schema":
        flags += check_json_schema(convo[-1]["content"], ctx.get("schema_fields", []))
    elif check == "route":
        flags += check_route(convo[-1]["content"], ctx.get("routes", []), source, allowed)
    return _merge(flags)


# ---------------------------------------------------------------- dedupe and split

def find_duplicates(rows: list[dict], threshold: float = 0.8) -> dict[str, str]:
    """{row id: id of the earlier row it nearly repeats}, comparing what the
    user asks (ask_similarity, or exact normalized text for short asks).
    Rows marked rejected are ignored."""
    seen: list[tuple[str, str, tuple]] = []
    dupes = {}
    for row in rows:
        if row.get("status") == "rejected":
            continue
        ask = user_text(row["messages"])
        norm, feats = _norm(ask), ask_features(ask)
        for other_id, other_norm, other_feats in seen:
            if norm == other_norm or similarity(feats, other_feats) >= threshold:
                dupes[row["id"]] = other_id
                break
        else:
            seen.append((row["id"], norm, feats))
    return dupes


def split_rows(rows: list[dict], n_eval: int, split_by: str, seed: str) -> dict[str, str]:
    """{row id: 'train' | 'eval'}. Held-out rows are chosen from clean
    (unflagged) rows only, spread over kinds in proportion; with split_by
    'source' every row from a held-out chunk is held out, so the evaluation
    never sees text the model trained on. Deterministic for a seed."""
    rng = random.Random(seed)
    live = [r for r in rows if r.get("status") != "rejected"]
    feats = {r["id"]: ask_features(user_text(r["messages"])) for r in live}

    def stands_alone(r):
        """A held-out ask must not resemble any other row (it would leak)."""
        return all(o["id"] == r["id"] or similarity(feats[r["id"]], feats[o["id"]]) < LEAK_THRESHOLD for o in live)

    clean = [r for r in live if not r.get("flags")]
    candidates = {r["id"] for r in clean if stands_alone(r)}
    group = (lambda r: r["metadata"].get("chunk_id") or r["id"]) if split_by == "source" else (lambda r: r["id"])  # noqa: E731
    by_kind: dict[str, list[str]] = {}
    for r in clean:
        g = group(r)
        if r["id"] in candidates and g not in by_kind.setdefault(r["kind"], []):
            by_kind[r["kind"]].append(g)
    for groups in by_kind.values():
        rng.shuffle(groups)
    total_clean = len(clean) or 1
    held: set[str] = set()
    taken = 0
    # Proportional quota per kind (at least one when the kind has rows), then fill.
    kinds = sorted(by_kind, key=lambda k: -len(by_kind[k]))
    quotas = {k: max(1, round(n_eval * sum(1 for r in clean if r["kind"] == k) / total_clean)) for k in kinds}
    group_sizes = {}
    for r in clean:
        group_sizes[group(r)] = group_sizes.get(group(r), 0) + 1
    for k in kinds:
        for g in by_kind[k]:
            if taken >= n_eval or quotas[k] <= 0:
                break
            if g in held:
                continue
            held.add(g)
            taken += group_sizes[g]
            quotas[k] -= group_sizes[g]
    out = {}
    for r in rows:
        out[r["id"]] = "eval" if (group(r) in held and r["id"] in candidates) else "train"
    # A train row from a held-out chunk would leak it: under split_by source it stays out of training.
    if split_by == "source":
        for r in rows:
            if group(r) in held and out[r["id"]] == "train":
                out[r["id"]] = "excluded"
    return out


LEAK_THRESHOLD = 0.7


def find_eval_leaks(rows: list[dict], threshold: float = LEAK_THRESHOLD) -> dict[str, str]:
    """{eval row id: train row id} where a held-out question nearly repeats a
    training one, so the evaluation would reward memorising it."""
    train = [(r["id"], ask_features(user_text(r["messages"]))) for r in rows if r.get("split") == "train" and r.get("status") != "rejected"]
    leaks = {}
    for r in rows:
        if r.get("split") != "eval" or r.get("status") == "rejected":
            continue
        feats = ask_features(user_text(r["messages"]))
        for tid, tfeats in train:
            if similarity(feats, tfeats) >= threshold:
                leaks[r["id"]] = tid
                break
    return leaks
