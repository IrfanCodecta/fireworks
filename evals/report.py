"""Turn an eval record's finished items into the report the UI and agents show.

Pure: it reads the items (answers, judge verdicts) and recomputes everything,
so a partial eval (stopped, capped, out of credit) reports exactly what it has.
"""
from __future__ import annotations

import math
import statistics

from . import judge as judge_mod
from . import scorers

SIDES = ("base", "tuned")
TIE_MARGIN = 0.01
SMALL_SAMPLE = 20
WORST_COUNT = 5
BEST_COUNT = 3
PREVIEW_CHARS = 1500

LEVEL_TEXT = {
    "better": "Tuned model is better",
    "probably_better": "Tuned model is probably better",
    "no_difference": "No clear difference between tuned and base",
    "probably_worse": "Tuned model is probably worse",
    "worse": "Tuned model is worse",
    "insufficient": "Not enough finished examples to tell",
}


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial (sign) test p-value; ties are left out."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def verdict_level(wins: int, ties: int, losses: int) -> tuple[str, float]:
    n = wins + ties + losses
    p = sign_test(wins, losses)
    if n < 3:
        return "insufficient", p
    if wins == losses:
        return "no_difference", p
    up = wins > losses
    if p < 0.05:
        return ("better" if up else "worse"), p
    if p < 0.3:
        return ("probably_better" if up else "probably_worse"), p
    return "no_difference", p


def _usable(answer: dict | None) -> bool:
    """An answer the model actually produced (an API error is not the model's fault)."""
    return bool(answer) and "error" not in answer


def item_view(item: dict, rubric: dict) -> dict:
    """Scores, stop checks and the outcome for one example."""
    reference = item.get("reference") or ""
    expect = {**(rubric.get("expect") or {}), **(item.get("expect") or {})}
    view = {"index": item["index"], "auto": {}, "stops": {}, "judge": None, "outcome": None, "basis": None}
    for side in SIDES:
        answer = item.get(side)
        if _usable(answer):
            view["auto"][side] = scorers.score_answer(answer, reference, rubric["automatic"], expect)
            view["stops"][side] = scorers.stop_check(answer, reference)
    if len(view["auto"]) < 2:
        return view
    if rubric["primary"] == "judge":
        combined = judge_mod.combine({o: v for o, v in (item.get("judge") or {}).items() if isinstance(v, dict) and "winner" in v})
        view["judge"] = combined
        if combined:
            view["outcome"], view["basis"] = combined["outcome"], "judge"
    else:
        name = rubric["primary"]
        b, t = view["auto"]["base"].get(name), view["auto"]["tuned"].get(name)
        if b is not None and t is not None:
            view["outcome"] = "win" if t > b + TIE_MARGIN else "loss" if b > t + TIE_MARGIN else "tie"
            view["basis"] = name
    return view


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def _delta(base, tuned):
    return None if base is None or tuned is None else round(tuned - base, 4)


def _percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 3)


def _preview(answer: dict | None, stop: dict | None) -> dict:
    answer = answer or {}
    text = answer.get("text") or ""
    return {"text": text[:PREVIEW_CHARS], "cut": len(text) > PREVIEW_CHARS, "finish_reason": answer.get("finish_reason"),
            "error": answer.get("error"), "stop": stop, "latency_s": answer.get("latency_s")}


def _severity(view: dict, rubric: dict) -> float:
    """How much worse the tuned answer is (larger = worse) for ranking."""
    score = 0.0
    if view["judge"] and view["judge"]["scores"]:
        b = judge_mod.weighted(view["judge"]["scores"], rubric, "base")
        t = judge_mod.weighted(view["judge"]["scores"], rubric, "tuned")
        if b is not None and t is not None:
            score += b - t
    primary = rubric["primary"] if rubric["primary"] != "judge" else next((s for s in rubric["automatic"] if s != "stops"), None)
    if primary:
        b, t = view["auto"].get("base", {}).get(primary), view["auto"].get("tuned", {}).get(primary)
        if b is not None and t is not None:
            score += b - t
    if view["stops"].get("tuned") and not view["stops"]["tuned"]["ok"]:
        score += 1.0
    if view["outcome"] == "loss":
        score += 10
    return score


def example_row(item: dict, view: dict) -> dict:
    prompt = item.get("prompt") or []
    user = next((m["content"] for m in reversed(prompt) if m["role"] == "user"), "")
    return {
        "index": item["index"],
        "prompt": user[:PREVIEW_CHARS],
        "system": next((m["content"][:400] for m in prompt if m["role"] == "system"), None),
        "reference": (item.get("reference") or "")[:PREVIEW_CHARS],
        "base": _preview(item.get("base"), view["stops"].get("base")),
        "tuned": _preview(item.get("tuned"), view["stops"].get("tuned")),
        "outcome": view["outcome"],
        "basis": view["basis"],
        "auto": view["auto"],
        "judge": None if not view["judge"] else {k: view["judge"][k] for k in ("scores", "reasons", "inconsistent", "single_order", "per_order")},
    }


def build(record: dict, rubric: dict) -> dict:
    items = [i for i in record.get("items", []) if _usable(i.get("base")) or _usable(i.get("tuned"))]
    views = [item_view(i, rubric) for i in items]
    by_index = {i["index"]: i for i in items}
    decided = [v for v in views if v["outcome"]]
    wins = sum(v["outcome"] == "win" for v in decided)
    ties = sum(v["outcome"] == "tie" for v in decided)
    losses = sum(v["outcome"] == "loss" for v in decided)
    level, p = verdict_level(wins, ties, losses)

    criteria = []
    if rubric["primary"] == "judge" or rubric.get("judge"):
        for c in rubric["criteria"]:
            b = _mean([v["judge"]["scores"].get(c["id"], {}).get("base") for v in views if v["judge"]])
            t = _mean([v["judge"]["scores"].get(c["id"], {}).get("tuned") for v in views if v["judge"]])
            if b is not None or t is not None:
                criteria.append({"id": c["id"], "name": c["name"], "weight": c.get("weight", 1), "base": b, "tuned": t, "delta": _delta(b, t), "scale": list(judge_mod.SCALE)})
    automatic = []
    for name in rubric["automatic"]:
        b = _mean([v["auto"].get("base", {}).get(name) for v in views])
        t = _mean([v["auto"].get("tuned", {}).get(name) for v in views])
        if b is not None or t is not None:
            automatic.append({"id": name, "name": scorers.SCORERS[name], "base": b, "tuned": t, "delta": _delta(b, t), "primary": name == rubric["primary"]})

    stops, latency, usage = {}, {}, {}
    for side in SIDES:
        checks = [v["stops"][side] for v in views if side in v["stops"]]
        stops[side] = {"n": len(checks), "ok": sum(c["ok"] for c in checks)} | {
            kind: sum(c["kind"] == kind for c in checks) for kind in ("run_on", "truncated", "no_answer")}
        answers = [by_index[v["index"]][side] for v in views if _usable(by_index[v["index"]].get(side))]
        times = [a.get("latency_s") for a in answers if a.get("latency_s") is not None]
        latency[side] = {"mean_s": round(statistics.mean(times), 3) if times else None, "p50_s": _percentile(times, 0.5), "p90_s": _percentile(times, 0.9)}
        u = [a.get("usage") or {} for a in answers]
        usage[side] = {
            "prompt_tokens": sum(x.get("prompt_tokens") or 0 for x in u),
            "completion_tokens": sum(x.get("completion_tokens") or 0 for x in u),
            "reasoning_tokens": sum(((x.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) for x in u),
            "mean_completion_tokens": round(statistics.mean([x.get("completion_tokens") or 0 for x in u]), 1) if u else None,
        }
    errors = {side: sum(1 for i in record.get("items", []) if (i.get(side) or {}).get("error")) for side in SIDES}
    judged = [v["judge"] for v in views if v["judge"]]
    pairwise = None
    if rubric["primary"] == "judge":
        pairwise = {
            "judge_model": record.get("config", {}).get("judge_model"),
            "judged": len(judged),
            "inconsistent": sum(j["inconsistent"] for j in judged),
            "single_order": sum(j["single_order"] for j in judged),
            "judge_errors": sum(1 for i in items for v in (i.get("judge") or {}).values() if isinstance(v, dict) and v.get("error")),
        }

    ranked = sorted((v for v in views if v["outcome"]), key=lambda v: _severity(v, rubric), reverse=True)
    worst = [example_row(by_index[v["index"]], v) for v in ranked if v["outcome"] == "loss" or (v["stops"].get("tuned") and not v["stops"]["tuned"]["ok"])][:WORST_COUNT]
    best = [example_row(by_index[v["index"]], v) for v in reversed(ranked) if v["outcome"] == "win"][:BEST_COUNT]

    decided_n = wins + ties + losses
    verdict = {
        "level": level,
        "p_value": round(p, 4),
        "wins": wins, "ties": ties, "losses": losses, "n": decided_n,
        "win_rate": round(wins / decided_n, 4) if decided_n else None,
        "basis": "judge" if rubric["primary"] == "judge" else rubric["primary"],
        "warnings": warnings(record, stops, pairwise, decided_n, errors),
    }
    verdict["ship_ready"] = level in ("better", "probably_better") and not any(w["kind"] in ("tuned_run_on", "tuned_no_answer") for w in verdict["warnings"])
    verdict["line"] = verdict_line(verdict, record, rubric)
    return {
        "verdict": verdict,
        "criteria": criteria,
        "automatic": automatic,
        "pairwise": pairwise,
        "stops": stops,
        "latency": latency,
        "usage": usage,
        "errors": errors,
        "worst": worst,
        "best": best,
        "examples": [example_row(by_index[v["index"]], v) for v in views],
    }


def warnings(record: dict, stops: dict, pairwise: dict | None, n: int, errors: dict) -> list[dict]:
    out = []
    t, b = stops["tuned"], stops["base"]
    if t["run_on"]:
        out.append({"kind": "tuned_run_on", "text": f"The tuned model kept writing past its answer on {t['run_on']} of {t['n']} prompts. Its training data likely missed the end-of-turn token; retrain before using it."})
    if t["no_answer"]:
        out.append({"kind": "tuned_no_answer", "text": f"The tuned model gave no answer on {t['no_answer']} of {t['n']} prompts."})
    if b["no_answer"]:
        out.append({"kind": "base_no_answer", "text": f"The base model gave no answer on {b['no_answer']} of {b['n']} prompts (usually it spent the token cap thinking). Raise max_tokens for a fair comparison."})
    for side in ("base", "tuned"):
        if stops[side]["truncated"] > max(1, 0.2 * stops[side]["n"]):
            out.append({"kind": f"{side}_truncated", "text": f"The {side} model hit the {record.get('config', {}).get('max_tokens')}-token cap on {stops[side]['truncated']} of {stops[side]['n']} prompts; scores for those are of cut-off answers."})
    if pairwise and pairwise["judged"] and pairwise["inconsistent"] > 0.25 * pairwise["judged"]:
        out.append({"kind": "judge_inconsistent", "text": f"The judge changed its pick when the answers were swapped on {pairwise['inconsistent']} of {pairwise['judged']} prompts; those count as ties."})
    if errors["base"] or errors["tuned"]:
        out.append({"kind": "errors", "text": f"Fireworks failed to answer {errors['base']} base and {errors['tuned']} tuned prompts; they are left out."})
    if 0 < n < SMALL_SAMPLE:
        out.append({"kind": "small_sample", "text": f"Only {n} examples were compared; treat the verdict as a hint (aim for 20 or more held-out examples)."})
    if record.get("status") in ("capped", "stopped", "out_of_credit", "failed"):
        total = len(record.get("items", []))
        out.append({"kind": "partial", "text": f"The eval ended early ({record['status'].replace('_', ' ')}); this report covers {n} of {total} examples."})
    return out


def verdict_line(verdict: dict, record: dict, rubric: dict) -> str:
    head = LEVEL_TEXT[verdict["level"]]
    if verdict["level"] == "insufficient":
        return f"{head} ({verdict['n']} compared)."
    if verdict["basis"] == "judge":
        judge = (record.get("config", {}).get("judge_model") or "").rsplit("/", 1)[-1]
        how = f"judge {judge}, both answer orders"
    else:
        how = scorers.SCORERS.get(verdict["basis"], verdict["basis"]).lower()
    line = f"{head}: won {verdict['wins']}, tied {verdict['ties']}, lost {verdict['losses']} of {verdict['n']} held-out prompts ({how})."
    if any(w["kind"] == "tuned_run_on" for w in verdict["warnings"]):
        line += " But it does not stop after its answers."
    elif verdict["n"] < SMALL_SAMPLE:
        line += " Small sample."
    return line
