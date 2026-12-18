"""Focused tests for the data doctor. Run from the app folder:
    python3 datadoctor/test_datadoctor.py
No network: the teacher is a fake."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

import lab  # noqa: E402
from datadoctor import api, checks, grow  # noqa: E402

OWNER = {"kind": "owner"}
AGENT = {"kind": "agent", "chat_id": "c1", "helper": False}
TOPICS = ("volcano", "glacier", "harbor", "orchid", "lantern", "meadow", "falcon", "copper", "willow", "summit",
          "ember", "maple", "violet", "river", "stone", "cloud", "apple", "badger", "canyon", "dolphin",
          "engine", "fossil", "garnet", "hammock", "iceberg", "jasmine", "kettle", "lagoon", "magnet", "nebula")


def row(q, a, system=None):
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}, {"role": "assistant", "content": a}]


def base_rows(n=30):
    pairs = zip(TOPICS[:n], TOPICS[::-1])
    return [row(f"What should I know about {t} and {u}?", f"In short: {t} pairs well with {u}, for reason {i}.") for i, (t, u) in enumerate(pairs)]


def dataset(train, held=(), name="Test set"):
    ds = lab.build_dataset(name, list(train), [], 0.1, OWNER, "rows", held=list(held))
    return ds


class Checks(unittest.TestCase):
    def find(self, report, code):
        return next((f for f in report["findings"] if f["code"] == code), None)

    def test_clean_set_has_no_issues_and_a_size_line(self):
        ds = dataset(base_rows(), [row("What is a pancake made of?", "In short: flour, eggs and milk.")])
        r = checks.report(ds, checks.analyze(ds))
        self.assertTrue(r["ok"], r["headline"])
        self.assertEqual(r["headline"], "No problems found")
        self.assertIn("30 examples", r["size"]["line"])

    def test_reworded_question_with_same_answer_is_a_duplicate_and_fix_keeps_the_first(self):
        rows = base_rows()
        rows.append(row("what should I know about volcano and nebula", "In short: volcano pairs well with nebula, for reason 0."))
        ds = dataset(rows)
        a = checks.analyze(ds)
        f = self.find(checks.report(ds, a), "duplicate")
        self.assertEqual(f["rows"], 1)
        train, held, change = checks.fix_rows(ds, a, "drop_duplicates")
        self.assertEqual(len(train), 30)
        self.assertEqual(change["removed"]["train"], [30])

    def test_same_question_different_answer_is_a_contradiction_resolved_by_keep_longer_or_later(self):
        rows = base_rows()
        rows.append(row("what should i know about glacier and magnet", "No."))
        ds = dataset(rows)
        a = checks.analyze(ds)
        self.assertEqual(a["contradictions"], [[1, 30]])
        self.assertIsNone(self.find(checks.report(ds, a), "duplicate"))
        longer, _, _ = checks.fix_rows(ds, a, "keep_longer")
        self.assertNotIn(rows[30], longer)
        later, _, _ = checks.fix_rows(ds, a, "keep_later")
        self.assertIn(rows[30], later)
        self.assertNotIn(rows[1], later)

    def test_heldout_question_near_a_training_one_blocks(self):
        held = [row("What should I know about harbor and lagoon, please?", "In short: yes.")]
        ds = dataset(base_rows(), held)
        a = checks.analyze(ds)
        r = checks.report(ds, a)
        self.assertTrue(r["blocking"])
        self.assertEqual(self.find(r, "leakage")["rows"], 1)
        _, new_eval, _ = checks.fix_rows(ds, a, "drop_leaks")
        self.assertEqual(new_eval, [])

    def test_answer_with_no_words_blocks(self):
        rows = base_rows()
        rows.append(row("What do you say to this", "..."))
        ds = dataset(rows)
        r = checks.report(ds, checks.analyze(ds))
        self.assertTrue(r["blocking"])
        self.assertEqual(self.find(r, "broken")["fixes"][0]["id"], "drop_broken")

    def test_one_very_long_answer_is_an_outlier_but_a_stock_answer_does_not_make_real_ones_outliers(self):
        rows = base_rows()
        rows.append(row("Describe the lighthouse in full", " ".join(["word"] * 400)))
        ds = dataset(rows)
        self.assertEqual(checks.analyze(ds)["outliers"]["long"], [30])
        # 20 stock "No issues found." answers + 20 real ~20-word answers: nothing is "very long".
        mixed = [row(f"Review change {t} {i}", "No issues found.") for i, t in enumerate(TOPICS[:20])]
        mixed += [row(f"Please look at patch {t} number {i}", " ".join([f"{t}{k}" for k in range(18 + i % 5)])) for i, t in enumerate(TOPICS[10:30])]
        ds2 = dataset(mixed)
        a2 = checks.analyze(ds2)
        self.assertEqual(a2["outliers"]["long"], [])
        f = self.find(checks.report(ds2, a2), "repeated_answer")
        self.assertEqual(f["rows"], 20)
        thinned, _, _ = checks.fix_rows(ds2, a2, "thin_repeated")
        kept = sum(1 for c in thinned if c[-1]["content"] == "No issues found.")
        self.assertEqual(kept, 10)
        self.assertLessEqual(kept / len(thinned), 1 / 3)
        again = checks.analyze(dataset([c for c in thinned]))
        self.assertIsNone(again["repeated_answer"], "after the fix the stock answer no longer dominates")

    def test_rows_over_the_length_setting_offer_a_setting_fix_then_vanish_when_raised(self):
        rows = base_rows()
        rows.append(row("Summarize: " + "lorem ipsum " * 2500, "In short: it repeats."))
        ds = dataset(rows)
        a = checks.analyze(ds)
        f = self.find(checks.report(ds, a, max_seq_len=4096), "too_long")
        self.assertEqual(f["fixes"][0], {"id": "raise_max_len", "label": "Raise Longest example to 16,384", "kind": "setting", "value": 16384})
        self.assertIsNone(self.find(checks.report(ds, a, max_seq_len=16384), "too_long"))
        tight = self.find(checks.report(ds, a, max_seq_len=4096, training_context=4096), "too_long")
        self.assertEqual(tight["fixes"][0]["id"], "drop_too_long")

    def test_thin_coverage_by_shared_first_line_field(self):
        rows = [row(f"Repository: big/main\nChange {t} {i}", f"Answer about {t} {i}") for i, t in enumerate(TOPICS)]
        rows += [row(f"Repository: small/{k}\nChange {k}", f"Answer {k}") for k in ("alpha", "beta", "gamma")]
        rows += [row(f"Repository: mid/x\nChange {t} {i} again", f"Mid answer {t}") for i, t in enumerate(TOPICS[:6])]
        ds = dataset(rows)
        f = self.find(checks.report(ds, checks.analyze(ds)), "thin_coverage")
        self.assertEqual(f["severity"], "info")
        self.assertEqual(f["rows"], 3)
        self.assertIn("“Repository” groups", f["line"])

    def test_past_run_memorizing_shapes_the_size_advice(self):
        line = checks.size_advice(246, [{"label": "r", "pattern": "memorizing", "plateau_step": 40, "steps_per_epoch": 62}])["line"]
        self.assertIn("by step 40 (about 0.6 passes), then memorized", line)

    def test_unknown_or_empty_fix_is_refused(self):
        ds = dataset(base_rows())
        a = checks.analyze(ds)
        with self.assertRaises(lab.LabError):
            checks.fix_rows(ds, a, "rm_rf")
        with self.assertRaises(lab.LabError):
            checks.fix_rows(ds, a, "drop_duplicates")


class Versions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.st = lab.Store(self.tmp.name)
        rows = base_rows() + [row("what should I know about volcano and nebula", "In short: volcano pairs well with nebula, for reason 0.")]
        self.ds = dataset(rows, [row("What is a pancake made of?", "In short: flour, eggs and milk.")], name="Notes")
        self.st.write(f"datasets/{self.ds['id']}.json", self.ds)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fix_saves_a_new_version_and_never_edits_the_original(self):
        before = json.dumps(self.st.read(f"datasets/{self.ds['id']}.json"), sort_keys=True)
        out = api.apply_fix(self.st, self.ds["id"], {"fix": "drop_duplicates"}, AGENT)
        new = self.st.read(f"datasets/{out['dataset']['id']}.json")
        self.assertEqual(json.dumps(self.st.read(f"datasets/{self.ds['id']}.json"), sort_keys=True), before)
        self.assertEqual((new["parent_id"], new["version"], new["name"]), (self.ds["id"], 2, "Notes · version 2"))
        self.assertEqual(new["counts"]["train"], 30)
        self.assertTrue(out["check"]["ok"])
        audit = self.st.audit()[0]
        self.assertEqual((audit["action"], audit["by"]["kind"], audit["parent_id"], audit["removed"]["train"]), ("dataset_fixed", "agent", self.ds["id"], 1))
        self.assertEqual(api.version_of(self.st, new["id"], self.ds["id"])["id"], new["id"])
        with self.assertRaises(lab.LabError):
            api.version_of(self.st, self.ds["id"], new["id"])

    def test_blocking_problem_refuses_a_run_until_fixed(self):
        leaky = dataset(base_rows(), [row("What should I know about harbor and lagoon, please?", "In short: yes.")])
        self.st.write(f"datasets/{leaky['id']}.json", leaky)
        with self.assertRaises(lab.LabError) as err:
            api.require_runnable(self.st, leaky["id"])
        self.assertIn("drop_leaks", err.exception.message)
        fixed = api.apply_fix(self.st, leaky["id"], {"fix": "drop_leaks"}, OWNER)["dataset"]["id"]
        api.require_runnable(self.st, fixed)

    def test_summaries_compute_a_bounded_number_per_call(self):
        other = dataset(base_rows(10), name="Other")
        self.st.write(f"datasets/{other['id']}.json", other)
        first = api.summaries(self.st, [self.ds, other], compute_budget=1)
        self.assertEqual(sum(v is None for v in first.values()), 1)
        second = api.summaries(self.st, [self.ds, other], compute_budget=1)
        self.assertTrue(all(second.values()))


class FakeTeacher:
    def __init__(self, fail=None):
        self.calls, self.fail = 0, fail

    def chat(self, model, messages, max_tokens, temperature, timeout, **extra):
        self.calls += 1
        if self.fail:
            raise self.fail
        n = int(messages[-1]["content"].split("Write ")[-1].split()[0])
        items = [{"messages": [{"role": "user", "content": f"Where can a {w} be found along the {w}-coast trail?"},
                               {"role": "assistant", "content": f"In short: the {w} is calm. Mail ann.lee@gmail.com"}]}
                 for w in ("penguin", "quartz", "rocket", "saffron", "tundra")[:n]]
        items.append({"messages": [{"role": "user", "content": "What should I know about volcano and nebula?"},
                                   {"role": "assistant", "content": "In short: copy."}]})
        return {"text": json.dumps({"items": items}), "usage": {"prompt_tokens": 900, "completion_tokens": 400}, "finish_reason": "stop"}


class Fw402(Exception):
    kind, status, message = "no_credits", 402, "Your Fireworks account is out of credits."


class Growth(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.st = lab.Store(self.tmp.name)
        self.ds = dataset(base_rows(), [row("What is a pancake made of?", "In short: flour, eggs and milk.")], name="Notes")
        self.st.write(f"datasets/{self.ds['id']}.json", self.ds)

    def tearDown(self):
        self.tmp.cleanup()

    def tick(self, client):
        clock = iter(range(0, 100000, 1))
        return grow.tick(self.st, budget_s=600, client=client, analysis_for=lambda ds: api.analysis_for(self.st, ds), clock=lambda: next(clock))

    def test_written_rows_wait_for_review_and_only_accepted_ones_reach_a_new_version(self):
        est = grow.estimate(self.ds, 5)
        self.assertEqual(est["calls"], 1)
        self.assertLess(est["worst_case_cost_usd"], 0.05)
        job = grow.start(self.st, self.ds, {"n": 5}, OWNER)
        self.tick(FakeTeacher())
        job = grow.load_job(self.st, job["id"])
        self.assertEqual(job["status"], "review")
        self.assertEqual(len(job["rows"]), 5)  # the 6th item exceeded the batch
        self.assertGreater(job["usage"]["cost_usd"], 0)
        first = job["rows"][0]
        self.assertIn("[email]", first["messages"][-1]["content"])
        self.assertEqual([f["code"] for f in first["flags"]], ["personal_data"])
        # Nothing reached a dataset yet.
        self.assertEqual(len([n for n in self.st.list("datasets")]), 1)
        with self.assertRaises(lab.LabError):
            grow.review(self.st, job["id"], {"actions": [{"action": "accept_clean"}]}, AGENT)
        grow.review(self.st, job["id"], {"actions": [{"row_id": first["id"], "action": "edit", "answer": "In short: the penguin is calm."},
                                                     {"row_id": job["rows"][1]["id"], "action": "reject"},
                                                     {"row_id": job["rows"][2]["id"], "action": "accept"}]}, OWNER)
        out = api.apply_growth(self.st, job["id"], OWNER)
        new = self.st.read(f"datasets/{out['dataset']['id']}.json")
        self.assertEqual(new["counts"]["train"], 32)
        self.assertEqual(new["eval"], self.ds["eval"])
        self.assertEqual(grow.load_job(self.st, job["id"])["status"], "applied")
        self.assertEqual(self.st.audit()[0]["action"], "dataset_grown")

    def test_agent_needs_owner_approval_above_the_allowance(self):
        old = grow.AGENT_ALLOWANCE_USD
        grow.AGENT_ALLOWANCE_USD = 0.0  # this tiny set costs cents, so pretend the allowance is spent
        try:
            with self.assertRaises(lab.LabError) as err:
                grow.start(self.st, self.ds, {"n": 5}, AGENT)
            self.assertEqual(err.exception.status, 403)
            job = grow.start(self.st, self.ds, {"n": 5, "owner_approval": {"approved": True, "owner_message": "Yes, write 5", "max_cost_usd": 0.05}}, AGENT)
            self.assertEqual(job["max_cost_usd"], min(0.05, job["max_cost_usd"]))
        finally:
            grow.AGENT_ALLOWANCE_USD = old

    def test_out_of_credit_stops_cleanly_without_rows(self):
        job = grow.start(self.st, self.ds, {"n": 5}, OWNER)
        self.tick(FakeTeacher(fail=Fw402()))
        job = grow.load_job(self.st, job["id"])
        self.assertEqual((job["status"], job["stopped_reason"]), ("stopped", "out_of_credit"))
        self.assertIn("402", job["status_detail"])

    def test_cost_cap_stops_before_a_call_that_could_exceed_it(self):
        job = grow.start(self.st, self.ds, {"n": 10, "max_cost_usd": 0.000001}, OWNER)
        fake = FakeTeacher()
        self.tick(fake)
        self.assertEqual(fake.calls, 0)
        self.assertEqual(grow.load_job(self.st, job["id"])["stopped_reason"], "cost_cap")

    def test_teacher_is_an_open_weight_model(self):
        self.assertIn(grow.TEACHER, grow.teacher.TEACHERS)
        self.assertNotRegex(grow.TEACHER, "claude|gpt|openai|anthropic")


class ServiceWiring(unittest.TestCase):
    """The service refuses blocked data, lets a plan start on a fixed version, and agents see findings."""
    FREE = "accounts/fireworks/models/glm-5p3-flash"

    def setUp(self):
        import os
        import service
        self.service = service
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["APP_STORAGE_DIR"] = self.tmp.name
        self.st = lab.Store(self.tmp.name)
        self.st.write("catalog.json", {"fetched_at": lab.now(), "models": [
            {"id": self.FREE, "name": "GLM 5.3 Flash", "servable_after_tuning": True, "training_context": 65536, "free": True}]})
        self._badge, service.report_badge = service.report_badge, lambda st: None
        rows = [{"messages": c} for c in base_rows()]
        held = [{"messages": row("What should I know about harbor and lagoon, please?", "In short: yes.")}]
        self.ds = service.create_dataset(self.st, {"rows": rows, "eval_rows": held, "name": "Leaky"}, OWNER)

    def tearDown(self):
        self.service.report_badge = self._badge
        self.tmp.cleanup()

    def test_upload_reports_findings_and_a_blocked_dataset_cannot_start_until_fixed(self):
        self.assertTrue(self.ds["check"]["blocking"])
        tool = self.service.tool_upload_dataset(self.st, {"dataset_id": self.ds["id"]}, AGENT)
        self.assertEqual(tool["data_check"]["findings"][0]["fixes"][0]["id"], "drop_leaks")
        with self.assertRaises(lab.LabError) as err:
            self.service.start_run(self.st, {"dataset_id": self.ds["id"], "base_model": self.FREE}, OWNER, None)
        self.assertEqual(err.exception.status, 409)
        self.service.update_settings(self.st, {"agent_runs": "always_ask"}, OWNER)
        with self.assertRaises(lab.LabError):
            self.service.start_run(self.st, {"dataset_id": self.ds["id"], "base_model": self.FREE}, AGENT, None)
        fixed = self.service.tool_upload_dataset(self.st, {"dataset_id": self.ds["id"], "fix": "drop_leaks"}, AGENT)
        self.assertTrue(fixed["data_check"]["ok"])
        listed = {d["id"]: d for d in self.service.state(self.st)["datasets"]}
        self.assertEqual(listed[fixed["dataset"]["id"]]["parent_id"], self.ds["id"])

    def test_owner_starts_an_agent_plan_on_a_fixed_version(self):
        clean = self.service.create_dataset(self.st, {"rows": [{"messages": c} for c in base_rows()], "name": "Clean"}, OWNER)
        self.service.update_settings(self.st, {"agent_runs": "always_ask"}, OWNER)
        plan = self.service.start_run(self.st, {"dataset_id": clean["id"], "base_model": self.FREE}, AGENT, None)
        dup = api.save_version(self.st, self.st.read(f"datasets/{clean['id']}.json"), base_rows()[:20], [], {"fix": "drop_duplicates", "text": "test"}, OWNER)
        with self.assertRaises(lab.LabError):
            self.service.start_plan(self.st, plan["id"], {"dataset_id": self.ds["id"]}, OWNER)
        out = self.service.start_plan(self.st, plan["id"], {"dataset_id": dup["id"]}, OWNER)
        self.assertEqual((out["status"], out["dataset_id"]), ("queued", dup["id"]))
        decision = self.st.read(f"runs/{plan['id']}.json")["plan"]["decision"]
        self.assertEqual(decision["changes"]["dataset"]["to"], dup["name"])


if __name__ == "__main__":
    unittest.main()
