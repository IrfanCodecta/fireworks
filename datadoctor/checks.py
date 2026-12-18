"""Deterministic dataset checks and the row selection behind each fix.

No network and no storage here. analyze() does the expensive part once per
dataset content (the result is cached by sha256); report() turns an analysis
into plain findings for given run settings (the "too long" check depends on
the longest-example setting); fix_rows() returns the rows a fix keeps.

Prompt similarity reuses the use-case pipeline's measures (usecases.quality):
short asks compare by word 3-grams and key-word containment, long prompts
(code diffs, documents) by word 3-grams only, because two different long
prompts from one project share most of their vocabulary.
"""
from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict

import lab
from usecases import quality

CHECKS_VERSION = 4
DUPLICATE = 0.8            # same question (usecases.quality.find_duplicates)
LEAK = quality.LEAK_THRESHOLD  # a held-out question this close to a training one leaks
SAME_ANSWER = 0.5          # answers below this similarity say materially different things
SHORT_ASK_WORDS = 60       # asks up to this many key words also compare by containment
OUTLIER_SHARE = 0.08       # more "outliers" than this is a second kind of answer, not an outlier
REPEATED_SHARE = 0.4       # one answer text on this share of rows dominates the set (its fix keeps a third)
LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
SNIPPET = 280

SEVERITY_ORDER = {"block": 0, "warn": 1, "info": 2}


# ---------------------------------------------------------------- text features

def ask_text(conversation: list[dict]) -> str:
    """Everything the user says before the answer (system prompts excluded)."""
    return quality.user_text(conversation[:-1])


def answer_text(conversation: list[dict]) -> str:
    return conversation[-1]["content"]


def norm(text: str) -> str:
    return quality._norm(text)


def snippet(text: str, limit: int = SNIPPET) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


class Features:
    """Per-row ask features, computed once: normalized text, word 3-grams,
    key words, and whether the ask is short enough for containment."""

    def __init__(self, text: str):
        self.norm = norm(text)
        self.shingles, self.words = quality.ask_features(text)
        self.short = len(self.words) <= SHORT_ASK_WORDS

    def similarity(self, other: "Features") -> float:
        if self.norm == other.norm:
            return 1.0
        if self.short and other.short:
            return quality.similarity((self.shingles, self.words), (other.shingles, other.words))
        return quality.jaccard(self.shingles, other.shingles)


def answer_similarity(a: str, b: str) -> float:
    if norm(a) == norm(b):
        return 1.0
    return quality.similarity(quality.ask_features(a), quality.ask_features(b))


class TokenIndex:
    """Inverted index of one side's token sets, for prefix filtering."""

    def __init__(self, sets: dict[int, set]):
        postings: dict[str, list[int]] = defaultdict(list)
        for i, tokens in sets.items():
            for token in tokens:
                postings[token].append(i)
        self.postings = dict(postings)
        self.df = {token: len(rows) for token, rows in self.postings.items()}

    def candidates(self, probe: dict[int, set], threshold: float) -> set[tuple[int, int]]:
        """Pairs (p, i) whose overlap / smaller size can reach `threshold`
        (Jaccard >= t implies it too). If none of p's rarest
        len(p) - ceil(t·len(p)) + 1 tokens is in i, the overlap is below
        t·len(p); so this finds every pair where p is the smaller set, and
        callers probe both ways when the sides differ. Any token order is
        correct; rarest-first only keeps the postings short."""
        df = self.df
        out = set()
        for p, tokens in probe.items():
            if not tokens:
                continue
            prefix = max(1, len(tokens) - math.ceil(threshold * len(tokens)) + 1)
            ordered = sorted(tokens, key=lambda t: df.get(t, 0))
            for token in ordered[:prefix]:
                for i in self.postings.get(token, ()):
                    if i != p:
                        out.add((p, i))
        return out


def similar_pairs(feats_a: dict[int, Features], feats_b: dict[int, Features], threshold: float,
                  indexes: dict | None = None) -> dict[tuple[int, int], float]:
    """{(a, b): similarity} for every pair at or above threshold. With the
    same dict on both sides it is a self-join and each pair appears once
    as (smaller index, larger index). `indexes` caches token indexes between
    calls on the same feature dicts (building one is the slow part)."""
    self_join = feats_a is feats_b
    indexes = {} if indexes is None else indexes

    def index(feats, attr, sets):
        key = (id(feats), attr)
        if key not in indexes:
            indexes[key] = TokenIndex(sets)
        return indexes[key]
    candidates: set[tuple[int, int]] = set()
    for attr, keep in (("shingles", lambda f: True), ("words", lambda f: f.short and len(f.words) >= 4)):
        # Short asks also match by key-word containment (4+ words, as in quality.similarity).
        side_a = {k: getattr(f, attr) for k, f in feats_a.items() if keep(f)}
        side_b = side_a if self_join else {k: getattr(f, attr) for k, f in feats_b.items() if keep(f)}
        candidates |= index(feats_b, attr, side_b).candidates(side_a, threshold)
        if not self_join:
            candidates |= {(a, b) for b, a in index(feats_a, attr, side_a).candidates(side_b, threshold)}
    # Identical normalized text (even with no 3-grams) is always a pair.
    by_norm: dict[str, list[int]] = {}
    for k, f in feats_b.items():
        by_norm.setdefault(f.norm, []).append(k)
    for k, f in feats_a.items():
        candidates |= {(k, other) for other in by_norm.get(f.norm, ()) if not (self_join and other == k)}
    out = {}
    for a, b in candidates:
        if self_join:
            a, b = min(a, b), max(a, b)
            if a == b or (a, b) in out:
                continue
        sim = feats_a[a].similarity(feats_b[b])
        if sim >= threshold:
            out[(a, b)] = round(sim, 3)
    return out


def _groups(pairs) -> list[list[int]]:
    parent: dict[int, int] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for x in parent:
        groups.setdefault(find(x), []).append(x)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


# ---------------------------------------------------------------- analysis (cached)

def broken_reason(conversation: list[dict]) -> str | None:
    if not re.search(r"\w", answer_text(conversation)):
        return "the answer has no words"
    if not re.search(r"\w", ask_text(conversation)):
        return "the question has no words"
    return None


def _coverage(train: list[list[dict]]) -> dict | None:
    """Groups of training rows by a shared first-line field ("Repository:
    x") or, failing that, by the first three words of the ask. Reported only
    when the data really has that structure (most rows sit in groups of 5+)
    and a few groups are thin."""
    n = len(train)
    if n < 20:
        return None
    firsts = [(ask_text(c).strip().splitlines() or [""])[0].strip() for c in train]
    fields = [re.match(r"^([A-Za-z][A-Za-z _-]{1,30}):\s*(\S.{0,80})$", line) for line in firsts]
    names = [m.group(1).strip().lower() for m in fields if m]
    field = None
    if names:
        top = max(set(names), key=names.count)
        if names.count(top) >= 0.6 * n:
            field = top
    keys = []
    for line, m, c in zip(firsts, fields, train):
        if field and m and m.group(1).strip().lower() == field:
            keys.append(m.group(2).strip())
        elif field:
            keys.append(None)
        else:
            words = norm(ask_text(c)).split()[:3]
            keys.append(" ".join(words) if len(words) == 3 else None)
    groups: dict[str, list[int]] = {}
    for i, key in enumerate(keys):
        if key:
            groups.setdefault(key, []).append(i)
    big = sum(len(rows) for rows in groups.values() if len(rows) >= 5)
    if len(groups) < 3 or big < 0.7 * n:
        return None
    thin_at = max(2, math.floor(0.02 * n))
    thin = [{"key": key, "rows": rows} for key, rows in sorted(groups.items(), key=lambda kv: (len(kv[1]), kv[0])) if len(rows) <= thin_at]
    if not thin:
        return None
    label = field.capitalize() if field else None
    return {"field": label, "groups": len(groups), "thin_at": thin_at, "thin": thin[:30],
            "largest": max(len(rows) for rows in groups.values())}


def analyze(ds: dict) -> dict:
    """Everything content-dependent, computed once per dataset version."""
    train, held = ds.get("train") or [], ds.get("eval") or []
    out = {"version": CHECKS_VERSION, "sha256": ds.get("sha256"), "n_train": len(train), "n_eval": len(held),
           "tokens": {"train": [lab.approx_tokens(c) for c in train], "eval": [lab.approx_tokens(c) for c in held]},
           "skipped_at_upload": (ds.get("counts") or {}).get("rejected", 0)}
    out["broken"] = [{"split": split, "i": i, "reason": reason}
                     for split, rows in (("train", train), ("eval", held))
                     for i, c in enumerate(rows) if (reason := broken_reason(c))]
    broken_train = {b["i"] for b in out["broken"] if b["split"] == "train"}

    feats = {i: Features(ask_text(c)) for i, c in enumerate(train) if i not in broken_train}
    indexes: dict = {}
    pairs = similar_pairs(feats, feats, DUPLICATE, indexes)
    dups, contradictions = [], []
    exact = 0
    for group in _groups(pairs):
        answers = [answer_text(train[i]) for i in group]
        same = all(answer_similarity(answers[0], other) >= SAME_ANSWER for other in answers[1:])
        same = same and all(answer_similarity(a, b) >= SAME_ANSWER for k, a in enumerate(answers) for b in answers[k + 1:])
        if same:
            dups.append(group)
            exact += sum(1 for i in group[1:] if feats[i].norm == feats[group[0]].norm)
        else:
            contradictions.append(group)
    out["duplicates"] = dups
    out["duplicates_exact"] = exact
    out["contradictions"] = contradictions

    eval_feats = {i: Features(ask_text(c)) for i, c in enumerate(held)}
    leaks: dict[int, dict] = {}
    for (e, t), sim in sorted(similar_pairs(eval_feats, feats, LEAK, indexes).items()):
        if e not in leaks or sim > leaks[e]["similarity"]:
            leaks[e] = {"eval": e, "train": t, "similarity": sim}
    out["leaks"] = [leaks[e] for e in sorted(leaks)]

    counts: dict[str, list[int]] = {}
    for i, c in enumerate(train):
        counts.setdefault(norm(answer_text(c)), []).append(i)
    top = max(counts.values(), key=len, default=[])
    out["repeated_answer"] = None
    if len(top) >= 10 and len(top) >= REPEATED_SHARE * len(train):
        out["repeated_answer"] = {"text": answer_text(train[top[0]]), "rows": top}

    # Lengths are judged among the other answers: a dominant stock answer
    # ("No issues found.") would make every real answer look "very long".
    words = [quality.word_count(answer_text(c)) for c in train]
    stock = set(top) if out["repeated_answer"] else set()
    pool = [w for i, w in enumerate(words) if i not in stock]
    out["outliers"] = {"long": [], "short": [], "typical": None, "words": words}
    if len(pool) >= 8:
        q1, q2, q3 = statistics.quantiles(pool, n=4, method="inclusive")
        long_at = max(4 * q3, q3 + 40)
        short_at = q1 / 4 if q1 >= 8 else 0
        longs = [i for i, w in enumerate(words) if i not in stock and w > long_at]
        shorts = [i for i, w in enumerate(words) if i not in stock and w < short_at]
        cap = max(1, math.floor(OUTLIER_SHARE * len(pool)))
        out["outliers"] |= {"long": longs if len(longs) <= cap else [], "short": shorts if len(shorts) <= cap else [],
                            "typical": [round(q1), round(q2), round(q3)]}
    out["coverage"] = _coverage(train)
    return out


# ---------------------------------------------------------------- report (cheap, per settings)

def needed_length(tokens: int) -> int | None:
    """The smallest standard longest-example setting that fits `tokens`
    with a margin for the estimate."""
    return next((n for n in LENGTHS if n >= tokens * 1.1), None)


def _row(ds: dict, split: str, i: int) -> dict:
    c = (ds.get(split) or [])[i]
    return {"split": split, "i": i, "prompt": snippet(ask_text(c)), "answer": snippet(answer_text(c))}


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def size_advice(n_train: int, history: list[dict] | None = None) -> dict:
    """One line on whether the set is big enough, using a past run on this
    data when there is one (history: [{label, plateau_step, steps_per_epoch,
    pattern}])."""
    past = next((h for h in history or [] if h.get("pattern") in ("memorizing", "stalled") and h.get("plateau_step")), None)
    if past:
        passes = past["plateau_step"] / max(1, past.get("steps_per_epoch") or 1)
        what = "then memorized" if past["pattern"] == "memorizing" else "then stopped improving"
        line = (f"{plural(n_train, 'example')}: a past run on this data learned what it could by step {past['plateau_step']} "
                f"(about {passes:.1f} {'pass' if round(passes, 1) == 1 else 'passes'}), {what}. ")
        line += ("Train for 1 pass, or grow the set toward 500+ examples." if n_train < 500
                 else "Train for fewer passes next time, or publish the version saved around that step.")
        return {"line": line, "tone": "attention", "from_run": past.get("label")}
    if n_train < 30:
        return {"line": f"{plural(n_train, 'example')}: enough for a quick test of style or format, not for real skill. Expect it to memorize after 1–2 passes.", "tone": "attention"}
    if n_train < 500:
        return {"line": f"{plural(n_train, 'example')}: likely to learn the style in about 1 pass and memorize after that. Consider 500+ examples, or 1–2 passes.", "tone": "attention"}
    if n_train < 2000:
        return {"line": f"{plural(n_train, 'example')}: a good size for style and format. 2–3 passes is usually right.", "tone": "ok"}
    return {"line": f"{plural(n_train, 'example')}: plenty. 1–2 passes is usually enough.", "tone": "ok"}


def report(ds: dict, analysis: dict, max_seq_len: int | None = None, training_context: int | None = None,
           history: list[dict] | None = None, examples: bool = True) -> dict:
    """Plain findings, worst first: {ok, blocking, headline, findings[{code,
    severity, label, title, line, rows, fixes[{id, label, kind, value?}],
    examples}], size}. Severity: block (the run can't start), warn, info."""
    findings = []
    max_len = int(max_seq_len or lab.DEFAULT_PARAMS["max_seq_len"])
    n = analysis["n_train"]

    def add(code, severity, label, title, line, rows, fixes=(), sample=()):
        findings.append({"code": code, "severity": severity, "label": label, "title": title, "line": line, "rows": rows,
                         "fixes": list(fixes), "examples": list(sample)[:6] if examples else []})

    if n == 0:
        add("empty", "block", "no training rows", "No training rows", "This dataset has nothing to train on. Add examples and upload it again.", 0)
    broken = analysis["broken"]
    if broken:
        add("broken", "block", plural(len(broken), "broken row"), "Empty or broken rows",
            f"{plural(len(broken), 'row')} {'has' if len(broken) == 1 else 'have'} an empty question or answer (only spaces or symbols). Training on {'it' if len(broken) == 1 else 'them'} teaches nothing useful.",
            len(broken), [{"id": "drop_broken", "label": f"Remove {plural(len(broken), 'broken row')}"}],
            [_row(ds, b["split"], b["i"]) | {"note": b["reason"]} for b in broken])
    leaks = analysis["leaks"]
    if leaks:
        add("leakage", "block", plural(len(leaks), "leaked check", "leaked checks"), "Held-out questions also in training",
            f"{plural(len(leaks), 'held-out question')} {'is' if len(leaks) == 1 else 'are'} (nearly) the same as a training question, so the held-out curve would reward memorizing instead of learning.",
            len(leaks), [{"id": "drop_leaks", "label": f"Remove {'it' if len(leaks) == 1 else 'them'} from the held-out set"}],
            [{"held_out": _row(ds, "eval", lk["eval"]), "training": _row(ds, "train", lk["train"]), "similarity": lk["similarity"]} for lk in leaks])

    tokens = analysis["tokens"]
    over = [("train", i, t) for i, t in enumerate(tokens["train"]) if t > max_len] + [("eval", i, t) for i, t in enumerate(tokens["eval"]) if t > max_len]
    if over:
        longest = max(t for _, _, t in over)
        need = needed_length(longest)
        fits = need is not None and (not training_context or need <= training_context)
        fixes = []
        if fits:
            fixes.append({"id": "raise_max_len", "label": f"Raise Longest example to {need:,}", "kind": "setting", "value": need})
        else:
            fixes.append({"id": "drop_too_long", "label": f"Remove the {plural(len(over), 'too-long row')}"})
        n_over_train = sum(1 for s, _, _ in over if s == "train")
        severity = "block" if n - n_over_train < 1 else "warn"
        limit_words = (f"the model can train on ({training_context:,} tokens)" if not fits and training_context else f"the Longest example setting ({max_len:,} tokens)")
        add("too_long", severity, plural(len(over), "row") + " too long", "Rows longer than the limit",
            f"{plural(len(over), 'row')} {'is' if len(over) == 1 else 'are'} longer than {limit_words} and would be skipped during training; "
            f"the longest is about {longest:,} tokens.",
            len(over), fixes, [_row(ds, s, i) | {"note": f"about {t:,} tokens"} for s, i, t in sorted(over, key=lambda x: -x[2])])

    contradictions = analysis["contradictions"]
    if contradictions:
        rows = sum(len(g) for g in contradictions)
        add("contradiction", "warn", plural(len(contradictions), "contradiction"), "Same question, different answers",
            f"{plural(len(contradictions), 'question')} appear{'s' if len(contradictions) == 1 else ''} more than once with materially different answers ({plural(rows, 'row')}). The model can't tell which answer you want, so it learns neither well. Keep one answer for each.",
            rows, [{"id": "keep_longer", "label": "Keep the longer answer of each"}, {"id": "keep_later", "label": "Keep the later one in your file"}],
            [{"rows": [_row(ds, "train", i) for i in group]} for group in contradictions])

    dups = analysis["duplicates"]
    if dups:
        extra = sum(len(g) - 1 for g in dups)
        exact = analysis.get("duplicates_exact", 0)
        kind = ("all exact copies" if exact == extra else "all near-identical rewordings" if exact == 0 else f"{exact} exact, {extra - exact} reworded")
        add("duplicate", "warn", plural(extra, "duplicate"), "Duplicate examples",
            f"{plural(extra, 'row')} repeat{'s' if extra == 1 else ''} another example with the same answer ({kind}). Repeats weigh those examples extra and speed up memorizing.",
            extra, [{"id": "drop_duplicates", "label": f"Remove {plural(extra, 'duplicate')}"}],
            [{"rows": [_row(ds, "train", i) for i in group]} for group in dups])

    outliers = analysis["outliers"]
    longs, shorts = outliers.get("long") or [], outliers.get("short") or []
    if longs or shorts:
        typical = outliers.get("typical") or [0, 0, 0]
        words = outliers.get("words") or []
        parts = []
        if longs:
            parts.append(f"{plural(len(longs), 'answer')} far longer than the rest (up to {max(words[i] for i in longs):,} words)")
        if shorts:
            parts.append(f"{plural(len(shorts), 'answer')} far shorter (as few as {min(words[i] for i in shorts)} words)")
        label = " · ".join(x for x in ([plural(len(longs), 'very long answer')] if longs else []) + ([plural(len(shorts), 'very short answer')] if shorts else []))
        add("length_outlier", "warn", label, "Answers of unusual length",
            f"{' and '.join(parts).capitalize()}; most answers are {typical[0]}–{typical[2]} words. The model copies answer length, so a few extremes pull it off course.",
            len(longs) + len(shorts), [{"id": "drop_outliers", "label": f"Remove {'them' if len(longs) + len(shorts) > 1 else 'it'}"}],
            [_row(ds, "train", i) | {"note": f"{words[i]:,} words"} for i in longs + shorts])

    repeated = analysis.get("repeated_answer")
    if repeated:
        count = len(repeated["rows"])
        keep = keep_for_a_third(n, count)
        add("repeated_answer", "warn", f"{count} identical answers", "One answer dominates",
            f"{count} of {n} answers ({count / max(1, n):.0%}) are exactly “{snippet(repeated['text'], 80)}”, so the model may learn to give that answer by default.",
            count, ([{"id": "thin_repeated", "label": f"Keep {keep} of them (a third of the set)"}] if keep < count else []),
            [_row(ds, "train", i) for i in repeated["rows"][:3]])

    cov = analysis.get("coverage")
    if cov:
        thin_rows = sum(len(g["rows"]) for g in cov["thin"])
        what = f"“{cov['field']}” groups" if cov["field"] else "kinds of question (grouped by how they start)"
        names = ", ".join(f"{g['key']} ({len(g['rows'])})" for g in cov["thin"][:4])
        add("thin_coverage", "info", plural(len(cov["thin"]), "thin group"), "Thin coverage",
            f"{len(cov['thin'])} of {cov['groups']} {what} {'has' if len(cov['thin']) == 1 else 'have'} {cov['thin_at']} or fewer examples each ({plural(thin_rows, 'row')} in all), for example {names}. "
            f"The model sees too little of {'it' if len(cov['thin']) == 1 else 'them'} to learn {'its' if len(cov['thin']) == 1 else 'their'} patterns.",
            thin_rows, [{"id": "grow", "label": "Write more examples like these", "kind": "grow"}],
            [_row(ds, "train", g["rows"][0]) | {"note": f"{g['key']}: {plural(len(g['rows']), 'example')}"} for g in cov["thin"]])

    if analysis.get("skipped_at_upload"):
        k = analysis["skipped_at_upload"]
        add("skipped", "info", plural(k, "skipped line"), "Lines skipped at upload",
            f"{plural(k, 'line')} of the uploaded file {'was' if k == 1 else 'were'} not valid and {'is' if k == 1 else 'are'} not in this dataset.", k)

    findings.sort(key=lambda f: SEVERITY_ORDER[f["severity"]])
    issues = [f for f in findings if f["severity"] != "info"]
    blocking = any(f["severity"] == "block" for f in findings)
    if issues:
        headline = f"{plural(len(issues), 'issue')}: " + " · ".join(f["label"] for f in issues)
    else:
        headline = "No problems found"
    return {"ok": not issues, "blocking": blocking, "headline": headline, "findings": findings,
            "size": size_advice(n, history), "max_seq_len": max_len, "counts": {"train": n, "eval": analysis["n_eval"]}}


# ---------------------------------------------------------------- fixes (pure)

def keep_for_a_third(n: int, count: int) -> int:
    """How many of `count` identical answers to keep so they are at most a
    third of what remains (k <= (n - count) / 2), at least one."""
    return min(count, max(1, (n - count) // 2))


FIXES = {
    "drop_duplicates": "Removed duplicates",
    "keep_longer": "Kept the longer answer of each contradiction",
    "keep_later": "Kept the later answer of each contradiction",
    "drop_outliers": "Removed answers of unusual length",
    "drop_too_long": "Removed rows longer than the limit",
    "drop_broken": "Removed empty or broken rows",
    "drop_leaks": "Removed held-out questions that were also in training",
    "thin_repeated": "Kept a third of the identical answers",
}


def fix_rows(ds: dict, analysis: dict, fix: str, max_seq_len: int | None = None) -> tuple[list, list, dict]:
    """(train, eval, change) after one fix. change: {fix, text, removed:
    {train: [indices], eval: [indices]}}. Raises LabError when the fix has
    nothing to do."""
    if fix not in FIXES:
        raise lab.LabError(f"Unknown fix '{fix}'. Fixes: {', '.join(FIXES)}.")
    train, held = list(ds.get("train") or []), list(ds.get("eval") or [])
    drop_train: set[int] = set()
    drop_eval: set[int] = set()
    if fix == "drop_duplicates":
        drop_train = {i for g in analysis["duplicates"] for i in g[1:]}
    elif fix in ("keep_longer", "keep_later"):
        for group in analysis["contradictions"]:
            keep = group[-1] if fix == "keep_later" else max(group, key=lambda i: (len(answer_text(train[i])), i))
            drop_train |= {i for i in group if i != keep}
    elif fix == "drop_outliers":
        drop_train = set(analysis["outliers"].get("long") or []) | set(analysis["outliers"].get("short") or [])
    elif fix == "drop_too_long":
        limit = int(max_seq_len or lab.DEFAULT_PARAMS["max_seq_len"])
        drop_train = {i for i, t in enumerate(analysis["tokens"]["train"]) if t > limit}
        drop_eval = {i for i, t in enumerate(analysis["tokens"]["eval"]) if t > limit}
    elif fix == "drop_broken":
        drop_train = {b["i"] for b in analysis["broken"] if b["split"] == "train"}
        drop_eval = {b["i"] for b in analysis["broken"] if b["split"] == "eval"}
    elif fix == "drop_leaks":
        drop_eval = {lk["eval"] for lk in analysis["leaks"]}
    elif fix == "thin_repeated":
        rows = (analysis.get("repeated_answer") or {}).get("rows") or []
        keep_n = keep_for_a_third(len(train), len(rows))
        if len(rows) > keep_n:
            step = len(rows) / keep_n
            kept = {rows[int(k * step)] for k in range(keep_n)}
            drop_train = set(rows) - kept
    if not drop_train and not drop_eval:
        raise lab.LabError("Nothing to fix: this check found no rows for that fix.", 409)
    new_train = [c for i, c in enumerate(train) if i not in drop_train]
    new_eval = [c for i, c in enumerate(held) if i not in drop_eval]
    if not new_train:
        raise lab.LabError("That fix would remove every training row.", 409)
    removed = len(drop_train) + len(drop_eval)
    change = {"fix": fix, "text": f"{FIXES[fix]} ({plural(removed, 'row')})",
              "removed": {"train": sorted(drop_train), "eval": sorted(drop_eval)}}
    return new_train, new_eval, change
