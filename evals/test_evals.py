"""Focused tests for the eval harness: scorers, judge position swapping,
aggregation and verdict, and the runner's cap, credit and resume behaviour.

Run from the app folder: python3 -m pytest -q evals/test_evals.py
                    (or python3 evals/test_evals.py)
"""
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("APP_ID", "1001")
os.environ.setdefault("APP_TOKEN", "test-token")

import lab  # noqa: E402
from fw_client import FireworksError  # noqa: E402
from evals import harness, judge, report, scorers  # noqa: E402

BASE = "accounts/fireworks/models/glm-5p3-flash"
TUNED = "accounts/acct/models/tuned-1"


class ScorerTests(unittest.TestCase):
    def test_exact_ignores_case_punctuation_and_articles(self):
        self.assertEqual(scorers.exact("The Refund, approved!", "refund approved"), 1.0)
        self.assertEqual(scorers.exact("refund denied", "refund approved"), 0.0)

    def test_contains_scores_fraction_of_required_phrases(self):
        self.assertAlmostEqual(scorers.contains("Call support within 30 days.", ["30 days", "receipt"]), 0.5)
        self.assertIsNone(scorers.contains("x", []))

    def test_regex_and_bad_pattern(self):
        self.assertEqual(scorers.regex("Order #A123 shipped", r"#A\d{3}"), 1.0)
        self.assertIsNone(scorers.regex("x", "("))

    def test_json_fields_reads_fenced_json_and_counts_matching_fields(self):
        answer = 'Here you go:\n```json\n{"intent": "Refund", "amount": 20.0, "extra": 1}\n```'
        self.assertEqual(scorers.json_fields(answer, '{"intent": "refund", "amount": 20}'), 1.0)
        self.assertEqual(scorers.json_fields('{"intent": "refund", "amount": 25}', '{"intent": "refund", "amount": 20}'), 0.5)
        self.assertEqual(scorers.json_fields("not json", '{"a": 1}'), 0.0)
        self.assertIsNone(scorers.json_fields("{}", "plain reference"))
        self.assertEqual(scorers.json_fields('{"a": {"b": 2}}', '{"a": {"b": 2}, "c": 1}', ["a.b"]), 1.0)

    def test_token_f1_and_rouge(self):
        self.assertEqual(scorers.token_f1("the cat sat", "cat sat"), 1.0)
        self.assertAlmostEqual(scorers.token_f1("cat sat down", "cat sat"), 0.8)
        self.assertEqual(scorers.token_f1("dog", "cat"), 0.0)
        self.assertEqual(scorers.rouge_l("a b c d", "a b c d"), 1.0)
        self.assertLess(scorers.rouge_l("d c b a", "a b c d"), 0.5)

    def test_stop_check_catches_the_run_on_failure(self):
        run_on = {"text": "Möbius is a workspace.<|assistant|><think>more", "finish_reason": "length"}
        self.assertEqual(scorers.stop_check(run_on)["kind"], "run_on")
        self.assertEqual(scorers.stop_check({"text": "Sure.\nUser: and then?", "finish_reason": "stop"})["kind"], "run_on")
        self.assertEqual(scorers.stop_check({"text": "Fine.", "finish_reason": "stop"})["kind"], "ok")
        self.assertEqual(scorers.stop_check({"text": "long " * 50, "finish_reason": "length"}, "short")["kind"], "truncated")
        thinking = {"text": "", "finish_reason": "length", "usage": {"completion_tokens_details": {"reasoning_tokens": 120}}}
        verdict = scorers.stop_check(thinking)
        self.assertEqual(verdict["kind"], "no_answer")
        self.assertIn("thinking", verdict["detail"])

    def test_score_answer_skips_scorers_without_settings(self):
        out = scorers.score_answer({"text": "yes", "finish_reason": "stop"}, "yes", ["exact", "regex", "stops"])
        self.assertEqual(out, {"exact": 1.0, "regex": None, "stops": 1.0})


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.rubric = judge.load_rubric("general")

    def verdict(self, winner, a=4, b=2):
        return {"winner": winner, "scores": {"correctness": {"A": a, "B": b}}, "reason": winner}

    def test_parse_verdict_clamps_and_reads_fenced_json(self):
        text = '```json\n{"scores": {"correctness": {"A": 9, "B": "2"}}, "winner": "a", "reason": "r"}\n```'
        v = judge.parse_verdict(text, self.rubric)
        self.assertEqual(v["winner"], "A")
        self.assertEqual(v["scores"]["correctness"], {"A": 5, "B": 2})

    def test_parse_verdict_derives_winner_from_scores(self):
        v = judge.parse_verdict('{"scores": {"correctness": {"A": 2, "B": 5}}}', self.rubric)
        self.assertEqual(v["winner"], "B")
        with self.assertRaises(ValueError):
            judge.parse_verdict("I prefer A", self.rubric)

    def test_swapped_orders_map_back_to_base_and_tuned(self):
        # Order 1 shows base as A, order 2 shows tuned as A. Tuned wins both times.
        combined = judge.combine({"base_first": self.verdict("B", a=2, b=5), "tuned_first": self.verdict("A", a=4, b=1)})
        self.assertEqual(combined["outcome"], "win")
        self.assertFalse(combined["inconsistent"])
        self.assertEqual(combined["scores"]["correctness"], {"base": 1.5, "tuned": 4.5})

    def test_position_biased_judge_counts_as_inconsistent_tie(self):
        combined = judge.combine({"base_first": self.verdict("A"), "tuned_first": self.verdict("A")})
        self.assertEqual(combined["outcome"], "tie")
        self.assertTrue(combined["inconsistent"])

    def test_tie_plus_lean_counts_for_the_lean_and_single_order_is_marked(self):
        self.assertEqual(judge.combine({"base_first": self.verdict("tie"), "tuned_first": self.verdict("B")})["outcome"], "loss")
        single = judge.combine({"tuned_first": self.verdict("A")})
        self.assertEqual(single["outcome"], "win")
        self.assertTrue(single["single_order"])

    def test_judge_prompt_puts_answers_in_the_requested_order(self):
        a, b = judge.order_answers("tuned_first", "BASE", "TUNED")
        messages = judge.judge_messages(self.rubric, [{"role": "user", "content": "q"}], "ref", a, b)
        body = messages[1]["content"]
        self.assertLess(body.index("TUNED"), body.index("BASE"))
        self.assertIn("<reference>", body)

    def test_blocked_and_non_fireworks_judges_are_refused(self):
        for bad in ("accounts/fireworks/models/gpt-oss-120b", "claude-opus", "accounts/x/models/codex-mini"):
            with self.assertRaises(judge.RubricError):
                judge.check_judge_model(bad)
        self.assertEqual(judge.check_judge_model(None), judge.DEFAULT_JUDGE)

    def test_rubric_overrides_are_validated(self):
        r = judge.load_rubric("support-bot", {"policy": "Refunds within 30 days only."})
        self.assertIn("30 days", r["policy"])
        with self.assertRaises(judge.RubricError):
            judge.load_rubric("general", {"automatic": ["bleu"]})
        with self.assertRaises(judge.RubricError):
            judge.load_rubric("general", {"secret": 1})
        self.assertFalse(judge.load_rubric("classification")["judge"])


def item(index, base_text, tuned_text, reference="the answer", judge_verdicts=None, base_finish="stop", tuned_finish="stop"):
    out = {"index": index, "prompt": [{"role": "user", "content": f"q{index}"}], "reference": reference, "expect": {},
           "base": {"text": base_text, "finish_reason": base_finish, "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "latency_s": 1.0},
           "tuned": {"text": tuned_text, "finish_reason": tuned_finish, "usage": {"prompt_tokens": 10, "completion_tokens": 4}, "latency_s": 0.5}}
    if judge_verdicts is not None:
        out["judge"] = judge_verdicts
    return out


def both(winner_side):
    """Verdicts for both orders in which the judge consistently prefers winner_side."""
    def v(order):
        a_is = "base" if order == "base_first" else "tuned"
        if winner_side == "tie":
            w = "tie"
        else:
            w = "A" if a_is == winner_side else "B"
        a_score, b_score = (5, 2) if w == "A" else (2, 5) if w == "B" else (3, 3)
        return {"winner": w, "scores": {"correctness": {"A": a_score, "B": b_score}}, "reason": "x"}
    return {o: v(o) for o in judge.ORDERS}


class ReportTests(unittest.TestCase):
    def test_sign_test(self):
        self.assertAlmostEqual(report.sign_test(8, 0), 2 / 256)
        self.assertEqual(report.sign_test(3, 3), 1.0)
        self.assertEqual(report.verdict_level(8, 0, 0)[0], "better")
        self.assertEqual(report.verdict_level(5, 1, 2)[0], "no_difference")
        self.assertEqual(report.verdict_level(6, 0, 1)[0], "probably_better")
        self.assertEqual(report.verdict_level(1, 0, 0)[0], "insufficient")
        self.assertEqual(report.verdict_level(0, 1, 7)[0], "worse")

    def test_judge_report_counts_outcomes_and_maps_criteria(self):
        rubric = judge.load_rubric("general")
        items = [item(i, "b", "t", judge_verdicts=both("tuned")) for i in range(7)] + [item(7, "b", "t", judge_verdicts=both("base"))]
        rep = report.build({"items": items, "config": {"judge_model": "accounts/fireworks/models/glm-5p3", "max_tokens": 200}}, rubric)
        v = rep["verdict"]
        self.assertEqual((v["wins"], v["ties"], v["losses"]), (7, 0, 1))
        self.assertEqual(v["level"], "probably_better")
        self.assertTrue(v["ship_ready"])
        correctness = next(c for c in rep["criteria"] if c["id"] == "correctness")
        self.assertAlmostEqual(correctness["tuned"], (7 * 5 + 2) / 8)
        self.assertEqual(rep["worst"][0]["index"], 7)
        self.assertIn("glm-5p3", v["line"])

    def test_run_on_tuned_model_is_flagged_and_not_ship_ready(self):
        rubric = judge.load_rubric("general")
        items = [item(i, "b", "t<|user|>next", judge_verdicts=both("tuned"), tuned_finish="length") for i in range(8)]
        rep = report.build({"items": items, "config": {"judge_model": "j", "max_tokens": 200}}, rubric)
        self.assertEqual(rep["stops"]["tuned"]["run_on"], 8)
        self.assertFalse(rep["verdict"]["ship_ready"])
        self.assertIn("does not stop", rep["verdict"]["line"])
        self.assertEqual(len(rep["worst"]), 5)

    def test_automatic_primary_decides_without_a_judge(self):
        rubric = judge.load_rubric("classification")
        items = [item(i, "spam", "ham", reference="ham") for i in range(4)] + [item(4, "ham", "ham", reference="ham")]
        rep = report.build({"items": items, "config": {}}, rubric)
        self.assertEqual((rep["verdict"]["wins"], rep["verdict"]["ties"]), (4, 1))
        self.assertIsNone(rep["pairwise"])

    def test_api_errors_are_left_out_not_counted_against_a_model(self):
        rubric = judge.load_rubric("classification")
        broken = item(0, "ham", "x", reference="ham")
        broken["tuned"] = {"error": "busy"}
        rep = report.build({"items": [broken], "config": {}}, rubric)
        self.assertEqual(rep["verdict"]["n"], 0)
        self.assertEqual(rep["errors"]["tuned"], 1)


# ---------------------------------------------------------------- harness and runner

class FakeFireworks:
    """Base answers 'meh', tuned answers 'GOOD <reference>'. The judge prefers
    whichever answer contains GOOD. raise_on maps a call number to an error."""

    def __init__(self, raise_on=None, judge_bias=None):
        self.calls = []
        self.raise_on = raise_on or {}
        self.judge_bias = judge_bias

    def chat(self, model, messages, max_tokens=300, temperature=0.0, timeout=60, **extra):
        self.calls.append((model, json.dumps(messages)[:80], extra))
        n = len(self.calls)
        if n in self.raise_on:
            raise self.raise_on[n]
        usage = {"prompt_tokens": 100, "completion_tokens": 20}
        if messages[0]["role"] == "system" and messages[0]["content"] == judge.JUDGE_SYSTEM:
            body = messages[1]["content"]
            a = re.search(r"<answer_a>\n(.*?)\n</answer_a>", body, re.S).group(1)
            winner = self.judge_bias or ("A" if "GOOD" in a else "B")
            scores = {"correctness": {"A": 5 if winner == "A" else 2, "B": 2 if winner == "A" else 5}}
            return {"text": json.dumps({"scores": scores, "winner": winner, "reason": "GOOD one is right"}), "finish_reason": "stop", "usage": usage}
        question = messages[-1]["content"]
        if model == TUNED:
            return {"text": f"GOOD answer to {question}", "finish_reason": "stop", "usage": usage}
        return {"text": "meh", "finish_reason": "stop", "usage": usage}


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.st = lab.Store(self.tmp.name)
        train = [[{"role": "user", "content": f"train {i}"}, {"role": "assistant", "content": f"a{i}"}] for i in range(6)]
        held = [[{"role": "user", "content": f"held {i}"}, {"role": "assistant", "content": f"answer {i}"}] for i in range(4)]
        held.append([{"role": "user", "content": "Train 0"}, {"role": "assistant", "content": "a0"}])  # leaked duplicate
        self.st.write("datasets/ds_1.json", {"id": "ds_1", "name": "d", "train": train, "eval": held, "sha256": "abc"})
        self.st.write("runs/run_1.json", {"id": "run_1", "base_model": BASE, "dataset_id": "ds_1", "status": "completed"})
        self.st.write("publishes/pub_1.json", {"id": "pub_1", "run_id": "run_1", "model": TUNED, "status": "published", "created_at": 1})
        self.owner = {"kind": "owner"}

    def tearDown(self):
        self.tmp.cleanup()

    def start(self, **body):
        return harness.start_eval(self.st, {"run_id": "run_1", "max_tokens": 64, "judge_max_tokens": 300, **body}, self.owner)

    def runner(self, fake):
        return harness.EvalRunner(self.st, client_factory=lambda: fake)

    def test_resolve_uses_held_out_split_and_drops_leaked_prompts(self):
        config, items, leak = harness.resolve(self.st, {"run_id": "run_1"})
        self.assertEqual(config["tuned_model"], TUNED)
        self.assertEqual(len(items), 4)
        self.assertEqual(leak["dropped"], 1)
        self.assertTrue(all("held" in i["prompt"][0]["content"] for i in items))

    def test_unpublished_run_and_same_models_are_refused(self):
        self.st.write("publishes/pub_1.json", {"id": "pub_1", "run_id": "run_1", "model": TUNED, "status": "unpublished"})
        with self.assertRaises(lab.LabError):
            harness.resolve(self.st, {"run_id": "run_1"})
        with self.assertRaises(lab.LabError):
            harness.resolve(self.st, {"dataset_id": "ds_1", "base_model": BASE, "tuned_model": BASE})

    def test_estimate_counts_four_calls_per_example_with_judge(self):
        out = harness.estimate_eval(self.st, {"run_id": "run_1", "max_tokens": 64})
        self.assertEqual(out["estimate"]["calls"], 16)
        self.assertGreater(out["estimate"]["worst"]["cost_usd"], out["estimate"]["likely"]["cost_usd"])

    def test_agent_needs_owner_approval_above_its_limit(self):
        agent = {"kind": "agent", "chat_id": "c"}
        with self.assertRaises(lab.LabError) as ctx:
            harness.start_eval(self.st, {"run_id": "run_1", "max_tokens": 4096, "max_examples": 100, "max_cost_usd": 50}, agent)
        self.assertEqual(ctx.exception.status, 403)
        small = harness.start_eval(self.st, {"run_id": "run_1", "max_tokens": 32, "max_cost_usd": 0.2}, agent)
        self.assertEqual(small["status"], "queued")

    def test_cap_below_likely_cost_is_refused(self):
        with self.assertRaises(lab.LabError):
            self.start(max_cost_usd=0.000001)

    def test_full_run_judges_both_orders_and_reports_tuned_better(self):
        started = self.start()
        fake = FakeFireworks()
        self.runner(fake).tick(budget=30)
        status = harness.eval_status(self.st, started["id"])
        self.assertEqual(status["status"], "completed")
        self.assertEqual(len(fake.calls), 16)
        self.assertTrue(all(c[2] == {"reasoning_effort": "low"} for c in fake.calls))
        v = status["report"]["verdict"]
        self.assertEqual((v["wins"], v["losses"]), (4, 0))
        self.assertEqual(status["report"]["pairwise"]["inconsistent"], 0)
        self.assertGreater(status["spend"]["cost_usd"], 0)
        self.assertTrue(status["final"])
        audit = [a["action"] for a in self.st.audit()]
        self.assertIn("eval_finished", audit)

    def test_position_biased_judge_yields_ties_not_wins(self):
        started = self.start()
        self.runner(FakeFireworks(judge_bias="A")).tick(budget=30)
        rep = harness.eval_status(self.st, started["id"])["report"]
        self.assertEqual(rep["verdict"]["ties"], 4)
        self.assertEqual(rep["pairwise"]["inconsistent"], 4)

    def test_resume_after_interruption_never_repeats_a_paid_call(self):
        started = self.start()
        first = FakeFireworks()
        r = self.runner(first)
        r.advance(started["id"], deadline=1e18)  # queued -> generating
        r.advance(started["id"], deadline=1e18)  # one batch of 4 answers
        self.assertEqual(len(first.calls), 4)
        second = FakeFireworks()  # a new tick process after a restart
        self.runner(second).tick(budget=30)
        self.assertEqual(len(first.calls) + len(second.calls), 16)
        self.assertEqual(harness.eval_status(self.st, started["id"])["status"], "completed")

    def test_spending_cap_stops_with_partial_report(self):
        started = self.start()
        # Room for about six answer calls at their worst case, not the judging.
        record = self.st.read(f"evals/{started['id']}.json")
        one = harness.EvalRunner(self.st).worst_cost(record, (0, "base"))
        record["max_cost_usd"] = 6.5 * one
        self.st.write(f"evals/{started['id']}.json", record)
        fake = FakeFireworks()
        self.runner(fake).tick(budget=30)
        status = harness.eval_status(self.st, started["id"])
        self.assertEqual(status["status"], "capped")
        self.assertLessEqual(status["spend"]["cost_usd"], status["max_cost_usd"])
        self.assertTrue(any(w["kind"] == "partial" for w in status["report"]["verdict"]["warnings"]))

    def test_out_of_credit_keeps_partial_results(self):
        started = self.start()
        fake = FakeFireworks(raise_on={6: FireworksError("rejected", "Insufficient balance", 402)})
        self.runner(fake).tick(budget=30)
        status = harness.eval_status(self.st, started["id"])
        self.assertEqual(status["status"], "out_of_credit")
        self.assertEqual(status["progress"]["generated"], 7)
        self.assertIn("402", status["events"][-1]["text"])

    def test_busy_retries_later_and_unserved_tuned_model_fails_plainly(self):
        started = self.start()
        fake = FakeFireworks(raise_on={2: FireworksError("busy", "503", 503)})
        r = self.runner(fake)
        r.advance(started["id"], 1e18)
        r.advance(started["id"], 1e18)
        record = self.st.read(f"evals/{started['id']}.json")
        self.assertIsNotNone(record["retry_at"])
        self.assertEqual(sum(1 for i in record["items"] for s in ("base", "tuned") if s in i), 3)

        other = self.start()
        gone = FakeFireworks(raise_on={i: FireworksError("gone", "Model not found", 404) for i in range(1, 50)})
        self.runner(gone).tick(budget=30)
        failed = harness.eval_status(self.st, other["id"])
        self.assertEqual(failed["status"], "failed")

    def test_stop_request_ends_the_eval(self):
        started = self.start()
        harness.stop_eval(self.st, started["id"], self.owner)
        self.runner(FakeFireworks()).tick(budget=5)
        self.assertEqual(harness.eval_status(self.st, started["id"])["status"], "stopped")

    def test_custom_rows_with_expectations(self):
        rows = [{"prompt": "Classify: refund please", "completion": '{"intent": "refund"}', "expect": {"json_fields": ["intent"]}}]
        config, items, _ = harness.resolve(self.st, {"dataset_id": "ds_1", "base_model": BASE, "tuned_model": TUNED, "rows": rows, "rubric": "structured-output"})
        self.assertEqual(items[0]["expect"], {"json_fields": ["intent"]})
        self.assertFalse(config["rubric"]["judge"])

    def test_routes_dispatch_and_ignore_other_paths(self):
        self.assertIs(harness.route(self.st, "GET", ["runs"], {}, {}, self.owner), NotImplemented)
        self.assertEqual(len(harness.route(self.st, "GET", ["evals", "rubrics"], {}, {}, self.owner)["rubrics"]), 5)
        started = harness.route(self.st, "POST", ["evals"], {"run_id": "run_1", "max_tokens": 64}, {}, self.owner)
        self.assertEqual(harness.route(self.st, "GET", ["evals"], {}, {}, self.owner)["evals"][0]["id"], started["id"])

    def test_eval_records_are_marked_not_for_training(self):
        started = self.start()
        self.assertTrue(self.st.read(f"evals/{started['id']}.json")["not_for_training"])


if __name__ == "__main__":
    unittest.main()
