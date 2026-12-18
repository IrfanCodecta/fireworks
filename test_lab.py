"""Focused tests: data -> datum (incl. the end-of-turn span), cost estimate,
and the runner's state machine surviving a restart mid-run.

Run: python3 -m pytest -q test_lab.py   (or python3 test_lab.py)
"""
import json
import os
import tempfile
import unittest

os.environ.setdefault("APP_ID", "1001")
os.environ.setdefault("APP_TOKEN", "test-token")

import lab  # noqa: E402
import runner  # noqa: E402
from fw_client import FireworksError  # noqa: E402

# GLM 5.3 Flash token ids observed on Fireworks (raw_output.prompt_token_ids)
USER, ASSISTANT, THINK, END_THINK = 154827, 154828, 154841, 154842


class GlmLikeTemplate:
    """Renders like Fireworks' GLM 5.3 Flash template: a trailing assistant
    message is followed by a fresh generation prompt, and the only end of an
    answer is the next <|user|> token."""

    def render(self, model, messages):
        ids = [154822, 154824]
        for m in messages:
            if m["role"] == "user":
                ids += [USER] + [ord(c) for c in m["content"]]
            elif m["role"] == "assistant":
                ids += [ASSISTANT, THINK, END_THINK] + [ord(c) for c in m["content"]]
            else:
                ids += [154826] + [ord(c) for c in m["content"]]
        return ids + [ASSISTANT, THINK]


class DatumTests(unittest.TestCase):
    def setUp(self):
        self.t = GlmLikeTemplate()
        self.tail = lab.tail_length(
            self.t.render("m", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}, {"role": "user", "content": runner.DUMMY_A}]),
            self.t.render("m", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}, {"role": "user", "content": runner.DUMMY_B}]))

    def example(self, messages):
        prompt = self.t.render("m", messages[:-1])
        followed = self.t.render("m", messages + [{"role": "user", "content": runner.DUMMY_A}])
        return lab.answer_span(prompt, followed, self.tail)

    def test_trained_span_ends_with_the_end_of_turn_token(self):
        messages = [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A."}]
        ex = self.example(messages)
        datum = lab.to_datum(ex)
        targets = datum["loss_fn_inputs"]["target_tokens"]["data"]
        weights = datum["loss_fn_inputs"]["weights"]["data"]
        self.assertEqual(targets[-1], USER, "the last trained token must be the end-of-turn token")
        self.assertEqual(weights[-1], 1.0)
        trained = [t for t, w in zip(targets, weights) if w]
        self.assertEqual(trained, [END_THINK, ord("A"), ord("."), USER])

    def test_prompt_tokens_carry_no_weight(self):
        messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A."}]
        ex = self.example(messages)
        datum = lab.to_datum(ex)
        n_prompt = len(self.t.render("m", messages[:-1]))
        self.assertTrue(all(w == 0.0 for w in datum["loss_fn_inputs"]["weights"]["data"][: n_prompt - 1]))
        self.assertEqual(len(datum["model_input"]["chunks"][0]["tokens"]), len(datum["loss_fn_inputs"]["target_tokens"]["data"]))

    def test_trailing_assistant_render_is_not_used_because_it_never_stops(self):
        # The spike's bug: render(messages) puts a new generation prompt after the
        # answer, so training on it teaches "<|assistant|><think>" instead of stopping.
        messages = [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A."}]
        trailing = self.t.render("m", messages)
        self.assertNotEqual(trailing[-2:], [USER])
        self.assertEqual(self.example(messages)["tokens"][-1], USER)


class DataTests(unittest.TestCase):
    def test_accepts_messages_prompt_completion_and_alpaca_rows(self):
        text = "\n".join(json.dumps(r) for r in [
            {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
            {"prompt": "p", "completion": "c"},
            {"instruction": "Do", "input": "this", "output": "done"},
        ])
        good, errors = lab.parse_rows(text=text)
        self.assertEqual(errors, [])
        self.assertEqual(good[2][0]["content"], "Do\n\nthis")

    def test_row_errors_name_the_line(self):
        text = '{"prompt": "p", "completion": "c"}\nnot json\n{"messages": [{"role": "user", "content": "x"}]}\n'
        good, errors = lab.parse_rows(text=text)
        self.assertEqual(len(good), 1)
        self.assertEqual([e["line"] for e in errors], [2, 3])
        self.assertIn("last message", errors[1]["error"])

    def test_sharegpt_and_question_answer_rows_are_accepted(self):
        good, errors = lab.parse_rows(rows=[
            {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]},
            {"question": "q", "answer": "a"}, {"instruction": "do", "response": "done"}, {"query": "x", "response": "y"},
        ])
        self.assertEqual(errors, [])
        self.assertEqual(good[0][-1], {"role": "assistant", "content": "hello"})

    def test_a_prompt_is_never_in_both_train_and_eval(self):
        rows = [[{"role": "user", "content": f"q{i % 5}"}, {"role": "assistant", "content": str(i)}] for i in range(20)]
        held = [[{"role": "user", "content": "q1"}, {"role": "assistant", "content": "x"}]]
        ds = lab.build_dataset("d", rows, [], 0.1, {"kind": "owner"}, "t", held=held)
        train_prompts = {lab.prompt_key(c) for c in ds["train"]}
        self.assertNotIn(lab.prompt_key(held[0]), train_prompts)
        self.assertEqual(len(ds["train"]), 4)

    def test_eval_split_is_capped_and_deterministic(self):
        rows = [[{"role": "user", "content": str(i)}, {"role": "assistant", "content": "x"}] for i in range(1000)]
        train, held = lab.split_eval(rows, 0.1, "seed")
        self.assertEqual(len(held), lab.MAX_EVAL_ROWS)
        self.assertEqual(lab.split_eval(rows, 0.1, "seed")[1], held)
        self.assertEqual(len(lab.split_eval(rows[:2], 0.5, "s")[0]), 1)


class EstimateTests(unittest.TestCase):
    def test_free_tier_model_costs_nothing(self):
        params = lab.clean_params({"epochs": 2}, servable=True)
        est = lab.estimate_run("accounts/fireworks/models/glm-5p3-flash", 20, 2, 10_000, 1_000, params, exact=True)
        self.assertEqual(est["cost_usd"], 0.0)
        self.assertTrue(est["free"])

    def test_paid_estimate_bills_every_trained_and_checked_token(self):
        params = lab.clean_params({"epochs": 3, "batch_size": 4, "eval_every": 5}, servable=False)
        est = lab.estimate_run("accounts/fireworks/models/qwen3p8-27b", 20, 2, 100_000, 2_000, params, exact=True)
        self.assertEqual(est["total_steps"], 15)
        self.assertEqual(est["eval_steps"], [0, 5, 10, 15])
        expected = (100_000 * 3 + 2_000 * 4) * 4.103 / 1e6
        self.assertAlmostEqual(est["cost_usd"], round(expected, 4))

    def test_rank_above_64_is_refused_for_servable_models(self):
        with self.assertRaises(lab.LabError):
            lab.clean_params({"lora_rank": 128}, servable=True)
        self.assertEqual(lab.clean_params({"lora_rank": 128}, servable=False)["lora_rank"], 128)


class FakeFireworks(GlmLikeTemplate):
    """In-memory Tinker wire: every future answers try_again once, then its result."""

    def __init__(self, world):
        self.w = world

    def account(self):
        return "acct"

    def create_session(self, tags):
        self.w["sessions"] += 1
        return f"ts-{self.w['sessions']}"

    def submit(self, op, body):
        """seq_ids are counted per LoRA model, as Fireworks does: a new
        session's model starts again at 1 and may not skip or repeat one."""
        if op != "create_model":
            seqs = self.w["seqs"].setdefault(body["model_id"], [])
            seq = body["seq_id"]
            assert seq not in seqs, f"seq {seq} submitted twice"
            assert seq == len(seqs) + 1, f"seq {seq} out of order"
            seqs.append(seq)
        self.w["n"] += 1
        rid = f"r{self.w['n']}"
        run_name = f"run-{body['session_id']}" if op == "create_model" else body["model_id"].split(":")[0]
        if op == "create_model":
            result = {"model_id": f"{run_name}:train:0"}
        elif op in ("forward_backward", "forward"):
            key = "forward_backward_input" if op == "forward_backward" else "forward_input"
            weight = sum(sum(d["loss_fn_inputs"]["weights"]["data"]) for d in body[key]["data"])
            result = {"metrics": {"loss:sum": weight * (2.0 if op == "forward" else 1.5)}}
        elif op == "save_weights_for_sampler":
            result = {"path": f"acct/{run_name}/{body['path']}"}
            self.w.setdefault("saves", []).append((run_name, body["path"]))
        elif op == "save_weights":
            result = {"path": f"acct/{run_name}/{body['path']}"}
        elif op == "load_weights":
            self.w.setdefault("loads", []).append((body["model_id"], body["seq_id"], body["path"], body["optimizer"]))
            result = {"path": body["path"]}
        else:
            result = {"metrics": {}}
        self.w["futures"][rid] = [None, result]
        self.w["ops"].append(op)
        return rid

    def poll(self, rid):
        queue = self.w["futures"][rid]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def heartbeat(self, sid):
        self.w["heartbeats"] += 1

    def checkpoints(self, account, sid):
        return [{"name": f"accounts/acct/trainingSessions/{sid}/checkpoints/{run_name}-{n}-0f0f0f0f", "promotable": True, "createTime": f"2026-{i:02d}"}
                for i, (run_name, n) in enumerate(self.w.get("saves", [])) if run_name == f"run-{sid}"]

    def end_session(self, account, sid):
        self.w["ended"].append(sid)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = lab.Store(self.tmp.name)
        self.world = {"sessions": 0, "n": 0, "seqs": {}, "futures": {}, "ops": [], "heartbeats": 0, "ended": []}
        self.t = [1000.0]
        rows = [[{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"answer {i}"}] for i in range(10)]
        ds = lab.build_dataset("d", rows, [], 0.2, {"kind": "owner"}, "test")
        self.store.write(f"datasets/{ds['id']}.json", ds)
        # These tests cover restart, stop, checkpoints and continuation; AutoStopTests covers auto_stop.
        params = lab.clean_params({"epochs": 2, "batch_size": 4, "eval_every": 2, "auto_stop": False}, servable=True)
        est = lab.estimate_run("accounts/fireworks/models/glm-5p3-flash", 8, 2, 100, 20, params, exact=False)
        self.run_id = "run_test"
        self.store.write(f"runs/{self.run_id}.json", {
            "id": self.run_id, "status": "queued", "base_model": "accounts/fireworks/models/glm-5p3-flash", "free": True,
            "dataset_id": ds["id"], "params": params, "estimate": est, "account": "acct",
            "progress": {"step": 0, "total_steps": est["total_steps"]}, "events": [], "metrics": [], "evals": [], "pending": [],
        })

    def tearDown(self):
        self.tmp.cleanup()

    def make_runner(self):
        clock = lambda: self.t[0]  # noqa: E731

        def sleep(seconds):
            self.t[0] += max(seconds, 0.5)
        return runner.Runner(self.store, client_factory=lambda free: FakeFireworks(self.world), clock=clock, sleep=sleep,
                             picker=lambda method, body=None: (404, {}))

    def run_record(self):
        return self.store.read(f"runs/{self.run_id}.json")

    def assert_seqs_contiguous(self):
        for model, seqs in self.world["seqs"].items():
            self.assertEqual(seqs, list(range(1, len(seqs) + 1)), model)

    def test_a_run_survives_a_restart_mid_training_and_completes(self):
        first = self.make_runner()
        for _ in range(9):  # part way: preparing, starting, a few steps submitted
            first.advance_run(self.run_id, deadline=self.t[0] + 60)
            self.t[0] += 1
        self.assertEqual(self.run_record()["status"], "training")
        # A server restart: a brand-new runner process picks up the saved state.
        second = self.make_runner()
        second.tick(budget=600)
        run = self.run_record()
        self.assertEqual(run["status"], "completed", run.get("error"))
        self.assertEqual(run["progress"]["step"], run["progress"]["total_steps"])
        self.assert_seqs_contiguous()
        self.assertEqual([m["step"] for m in run["metrics"]], list(range(1, run["progress"]["total_steps"] + 1)))
        self.assertEqual([e["step"] for e in run["evals"]], run["estimate"]["eval_steps"])
        self.assertAlmostEqual(run["metrics"][0]["loss"], 1.5)
        self.assertEqual(run["checkpoint"]["name"].rsplit("/", 1)[-1], "run-ts-1-final-0f0f0f0f")
        self.assertEqual(self.world["ended"], ["ts-1"], "the session is ended to free the free-tier slot")

    def test_stop_saves_what_was_trained(self):
        r = self.make_runner()
        while not self.run_record()["progress"]["step"]:
            r.advance_run(self.run_id, deadline=self.t[0] + 60)
            self.t[0] += 1
        self.store.write(f"runs/{self.run_id}.control.json", {"stop": True})
        r.tick(budget=600)
        run = self.run_record()
        self.assertEqual(run["status"], "stopped")
        self.assertIn("save_weights_for_sampler", self.world["ops"])
        self.assertLess(run["progress"]["step"], run["progress"]["total_steps"])
        self.assertTrue(run["checkpoint"]["name"])

    def test_intermediate_checkpoints_are_saved_and_named(self):
        run = self.run_record()
        run["params"]["checkpoint_every"] = 2
        self.store.write(f"runs/{self.run_id}.json", run)
        self.make_runner().tick(budget=900)
        run = self.run_record()
        self.assertEqual(run["status"], "completed", run.get("error"))
        self.assertEqual([c["step"] for c in run["checkpoints"]], [2, 4])
        self.assertTrue(all(c.get("name") for c in run["checkpoints"]))
        self.assert_seqs_contiguous()

    def test_a_finished_run_keeps_a_resumable_training_state(self):
        self.make_runner().tick(budget=600)
        run = self.run_record()
        self.assertEqual(run["status"], "completed", run.get("error"))
        self.assertEqual(run["resume"]["path"], f"acct/run-ts-1/st{run['progress']['step']}")
        self.assertIn("save_weights", self.world["ops"])

    def test_continue_training_resumes_in_a_new_session_with_fresh_contiguous_seq_ids(self):
        import service
        self.make_runner().tick(budget=600)
        first = self.run_record()
        old_total, old_resume = first["progress"]["step"], first["resume"]["path"]
        per_epoch = first["estimate"]["steps_per_epoch"]
        service.continue_run(self.store, self.run_id, {"epochs": 1}, {"kind": "owner"})
        self.assertEqual(self.run_record()["status"], "resuming")
        # Part way through the continuation the runner process is replaced.
        part = self.make_runner()
        for _ in range(6):
            part.advance_run(self.run_id, deadline=self.t[0] + 60)
            self.t[0] += 1
        self.make_runner().tick(budget=900)
        run = self.run_record()
        self.assertEqual(run["status"], "completed", run.get("error"))
        self.assertEqual(run["progress"]["step"], old_total + per_epoch)
        self.assert_seqs_contiguous()
        new_model = "run-ts-2:train:0"
        self.assertEqual(self.world["loads"], [(new_model, 1, old_resume, True)], "the saved state loads first, at seq 1 of the new model")
        self.assertEqual([m["step"] for m in run["metrics"]], list(range(1, old_total + per_epoch + 1)), "the curve carries on without gaps")
        self.assertEqual([c["step"] for c in service.lab.checkpoint_list(run)], [old_total, old_total + per_epoch])
        self.assertEqual(run["checkpoint"]["step"], old_total + per_epoch)
        self.assertEqual(run["resume"]["path"], f"acct/run-ts-2/st{old_total + per_epoch}")
        self.assertEqual(self.world["ended"], ["ts-1", "ts-2"])
        self.assertIn("run_continued", [a["action"] for a in self.store.audit()])

    def test_continue_needs_a_saved_training_state(self):
        import service
        run = self.run_record()
        run.update(status="completed", checkpoint={"name": "accounts/acct/x", "step": 4})
        self.store.write(f"runs/{self.run_id}.json", run)
        with self.assertRaises(lab.LabError) as refused:
            service.continue_run(self.store, self.run_id, {"steps": 2}, {"kind": "owner"})
        self.assertEqual(refused.exception.status, 409)

    def test_legacy_run_lists_its_final_adapter_as_a_checkpoint_with_held_out_loss(self):
        run = {"checkpoints": [], "checkpoint": {"name": "accounts/a/ck-final", "step": 12},
               "evals": [{"step": 0, "loss": 2.0}, {"step": 6, "loss": 0.59}, {"step": 12, "loss": 0.63}]}
        listed = lab.checkpoint_list(run)
        self.assertEqual([(c["step"], c["eval_loss"], c["best"]) for c in listed], [(12, 0.63, True)])
        run["checkpoints"] = [{"step": 6, "name": "accounts/a/ck-s6"}]
        self.assertEqual([(c["step"], c["best"]) for c in lab.checkpoint_list(run)], [(6, True), (12, False)])

    def test_locked_key_pauses_the_run(self):
        r = self.make_runner()

        class Locked(FakeFireworks):
            def render(self, model, messages):
                raise FireworksError("locked", "Your Fireworks key is locked. Unlock it in Settings › Keys.", 423)
        r.client_factory = lambda free: Locked(self.world)
        r.advance_run(self.run_id, deadline=self.t[0] + 60)
        r.advance_run(self.run_id, deadline=self.t[0] + 60)
        run = self.run_record()
        self.assertEqual(run["status"], "preparing")
        self.assertIn("locked", run["waiting"])

    def test_unapproved_sites_wait_instead_of_failing(self):
        r = self.make_runner()

        class Denied(FakeFireworks):
            def render(self, model, messages):
                raise FireworksError("denied", "sites not allowed", 403)
        r.client_factory = lambda free: Denied(self.world)
        r.advance_run(self.run_id, deadline=self.t[0] + 60)
        r.advance_run(self.run_id, deadline=self.t[0] + 60)
        run = self.run_record()
        self.assertEqual(run["status"], "preparing")
        self.assertIn("approve", run["waiting"])


class PolicyTests(unittest.TestCase):
    def setUp(self):
        import service
        self.service = service
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["APP_STORAGE_DIR"] = self.tmp.name
        self.store = lab.Store(self.tmp.name)
        self.store.write("catalog.json", {"fetched_at": lab.now(), "models": [
            {"id": "accounts/fireworks/models/glm-5p3-flash", "name": "GLM 5.3 Flash", "servable_after_tuning": True, "training_context": 65536, "free": True},
            {"id": "accounts/fireworks/models/qwen3p8-27b", "name": "Qwen 3.8 27B", "servable_after_tuning": False, "training_context": 65536, "free": False},
        ]})
        self.ds = service.create_dataset(self.store, {"starter": True}, {"kind": "owner"})
        self.agent = {"kind": "agent", "chat_id": "chat-1"}
        self._badge, service.report_badge = service.report_badge, lambda st: None  # no calls to the live server

    def tearDown(self):
        self.service.report_badge = self._badge
        self.tmp.cleanup()

    FREE = "accounts/fireworks/models/glm-5p3-flash"
    PAID = "accounts/fireworks/models/qwen3p8-27b"
    OWNER = {"kind": "owner"}

    def propose(self, **extra):
        self.service.update_settings(self.store, {"agent_runs": "always_ask"}, self.OWNER)
        return self.service.start_run(self.store, {"dataset_id": self.ds["id"], "base_model": self.FREE, "note": "Teach it short answers.", **extra}, self.agent, None)

    def test_agent_may_start_a_free_run_by_default_and_the_audit_names_its_chat(self):
        self.assertEqual(self.service.settings(self.store)["agent_runs"], "auto_free")
        run = self.service.start_run(self.store, {"dataset_id": self.ds["id"], "base_model": self.FREE}, self.agent, None)
        self.assertEqual(run["status"], "queued")
        self.assertEqual(run["plan"]["decision"]["status"], "auto_started")
        entry = self.store.audit()[0]
        self.assertEqual(entry["action"], "run_started")
        self.assertEqual(entry["by"]["chat_id"], "chat-1")
        self.assertEqual(entry["dataset_sha256"], self.ds["sha256"])

    def test_always_ask_setting_turns_a_free_agent_run_into_a_plan_the_runner_ignores(self):
        run = self.propose()
        self.assertEqual(run["status"], "planned")
        record = self.store.read(f"runs/{run['id']}.json")
        self.assertEqual(record["plan"]["proposed_by"]["chat_id"], "chat-1")
        self.assertEqual(record["plan"]["note"], "Teach it short answers.")
        self.assertEqual(record["plan"]["dataset"]["counts"]["train"], self.ds["counts"]["train"])
        self.assertEqual(len(record["plan"]["dataset"]["samples"]), 3)
        self.assertEqual(runner.Runner(self.store).active_runs(), [], "a plan never trains until the owner starts it")
        self.assertEqual(self.store.audit()[0]["action"], "plan_proposed")
        status = self.service.tool_run_status(self.store, {"run_id": run["id"]}, self.agent)
        self.assertEqual(status["plan_status"], "planned")

    def test_paid_agent_run_always_waits_for_the_owner_even_with_owner_approval(self):
        body = {"dataset_id": self.ds["id"], "base_model": self.PAID}
        for approval in (None, {"approved": True, "owner_message": "Yes, run it", "max_cost_usd": 5}):
            run = self.service.start_run(self.store, body, self.agent, approval)
            self.assertEqual(run["status"], "planned")
            self.assertEqual(run["plan"]["why"], "paid")
        self.assertEqual(run["plan"]["agent_says_owner_approved"]["owner_message"], "Yes, run it")
        self.assertNotIn("run_started", [a["action"] for a in self.store.audit()])
        with self.assertRaises(lab.LabError) as refused:
            self.service.start_plan(self.store, run["id"], {}, self.OWNER)
        self.assertEqual(refused.exception.status, 403, "the owner still sets a spending limit on the plan itself")
        started = self.service.start_plan(self.store, run["id"], {"confirm_paid": {"approved": True, "max_cost_usd": 50}}, self.OWNER)
        self.assertEqual(started["status"], "queued")
        self.assertEqual(self.store.read(f"runs/{run['id']}.json")["approval"]["by"], self.OWNER)

    def test_owner_edits_a_plan_and_starts_it_and_the_agent_sees_the_changes(self):
        run = self.propose()
        out = self.service.start_plan(self.store, run["id"], {
            "label": "Crisp answers", "eval_fraction": 0.2,
            "params": {"epochs": 2, "lora_rank": 8, "learning_rate": 2e-4, "batch_size": 4, "max_seq_len": 2048, "checkpoint_every": 3},
        }, self.OWNER)
        self.assertEqual(out["status"], "queued")
        record = self.store.read(f"runs/{run['id']}.json")
        changes = record["plan"]["decision"]["changes"]
        self.assertEqual(changes["epochs"], {"from": 3, "to": 2})
        self.assertEqual(changes["lora_rank"], {"from": 16, "to": 8})
        self.assertEqual(changes["label"]["to"], "Crisp answers")
        self.assertEqual(changes["eval_fraction"], {"from": 0.1, "to": 0.2})
        self.assertNotEqual(record["dataset_id"], self.ds["id"], "a new held-out share trains on a re-split copy")
        self.assertEqual(self.store.read(f"datasets/{self.ds['id']}.json")["sha256"], self.ds["sha256"], "the original dataset is untouched")
        self.assertEqual(record["progress"]["total_steps"], record["estimate"]["total_steps"])
        actions = [a["action"] for a in self.store.audit()]
        self.assertEqual(actions[:2], ["plan_started", "plan_edited"])
        self.assertEqual(self.store.audit()[0]["proposed_by"]["chat_id"], "chat-1")
        status = self.service.tool_run_status(self.store, {"run_id": run["id"]}, self.agent)
        self.assertEqual(status["plan_status"], "started")
        self.assertIn("epochs 3 → 2", status["plan_summary"])
        with self.assertRaises(lab.LabError):
            self.service.start_plan(self.store, run["id"], {}, self.OWNER)

    def test_only_the_owner_starts_rejects_or_changes_the_agent_setting(self):
        run = self.propose()
        for call in (lambda: self.service.start_plan(self.store, run["id"], {}, self.agent),
                     lambda: self.service.reject_plan(self.store, run["id"], {}, self.agent),
                     lambda: self.service.update_settings(self.store, {"agent_runs": "auto_free"}, self.agent)):
            with self.assertRaises(lab.LabError) as refused:
                call()
            self.assertEqual(refused.exception.status, 403)
        self.assertEqual(self.store.read(f"runs/{run['id']}.json")["status"], "planned")

    def test_a_rejected_plan_never_runs(self):
        run = self.propose()
        self.service.reject_plan(self.store, run["id"], {"reason": "Not now"}, self.OWNER)
        self.assertEqual(self.store.read(f"runs/{run['id']}.json")["status"], "rejected")
        self.assertEqual(self.store.audit()[0]["action"], "plan_rejected")
        with self.assertRaises(lab.LabError) as refused:
            self.service.start_plan(self.store, run["id"], {}, self.OWNER)
        self.assertEqual(refused.exception.status, 409)
        self.assertEqual(self.service.tool_run_status(self.store, {"run_id": run["id"]}, self.agent)["plan_status"], "rejected")

    def test_http_routes_tell_the_owner_from_an_agent_token(self):
        run = self.propose()
        agent_req = {"schema": 1, "method": "POST", "path": f"runs/{run['id']}/plan/start", "body": {}, "actor": {"via_agent_chat": "chat-9"}}
        refused = self.service.main(agent_req)
        self.assertEqual(refused["status"], 403)
        owner_req = agent_req | {"actor": {"scope": "app"}, "body": {"params": {"epochs": 1}}}
        started = self.service.main(owner_req)
        self.assertEqual(started["status"], 200, started)
        self.assertEqual(started["body"]["status"], "queued")
        self.assertEqual(self.store.audit()[1]["by"], {"kind": "owner"})

    def test_agents_continue_only_free_runs_and_only_while_free_runs_start_automatically(self):
        run = self.service.start_run(self.store, {"dataset_id": self.ds["id"], "base_model": self.FREE}, self.agent, None)
        self.store.update(f"runs/{run['id']}.json", lambda r: r | {"status": "completed", "resume": {"path": "acct/run/st4"}})
        self.assertEqual(self.service.continue_run(self.store, run["id"], {"steps": 2, "dry_run": True}, self.agent)["steps"], 2)
        self.service.update_settings(self.store, {"agent_runs": "always_ask"}, self.OWNER)
        with self.assertRaises(lab.LabError) as refused:
            self.service.continue_run(self.store, run["id"], {"steps": 2}, self.agent)
        self.assertEqual(refused.exception.status, 403)
        self.assertEqual(self.service.continue_run(self.store, run["id"], {"steps": 2}, self.OWNER)["status"], "resuming")

    def test_estimate_follows_a_changed_held_out_share(self):
        body = {"dataset_id": self.ds["id"], "base_model": self.FREE}
        default = self.service.estimate(self.store, body)
        more = self.service.estimate(self.store, body | {"eval_fraction": 0.3})
        total = self.ds["counts"]["train"] + self.ds["counts"]["eval"]
        self.assertEqual(more["dataset"]["counts"]["train"] + more["dataset"]["counts"]["eval"], total)
        self.assertGreater(more["dataset"]["counts"]["eval"], default["dataset"]["counts"]["eval"])


def curve(train, held, every=5):
    """metrics/evals in the stored shape: train[i] is the loss after step i+1,
    held[j] the held-out loss at step j*every."""
    return ([{"step": i + 1, "loss": v} for i, v in enumerate(train)],
            [{"step": j * every, "loss": v} for j, v in enumerate(held)])


def health_of(train, held, every=5, status="training", saved=(), lr=1e-4):
    metrics, evals = curve(train, held, every)
    checkpoints = [{"step": s, "name": f"ck-s{s}", "path": f"a/run/s{s}"} for s in saved]
    return lab.training_health({"status": status, "metrics": metrics, "evals": evals, "checkpoints": checkpoints,
                                "params": {"learning_rate": lr}, "progress": {"step": len(train)}})


def noisy(values, seed=1):
    """Per-batch scatter like a real run: most batches near the trend, a few
    batches of very short answers near zero."""
    import random
    rnd = random.Random(seed)
    return [round(v * rnd.uniform(0.75, 1.25) if i % 9 else 0.05, 4) for i, v in enumerate(values)]


class TrainingHealthTests(unittest.TestCase):
    def test_too_few_held_out_checks_is_warming_up(self):
        h = health_of(noisy([2.5 - 0.05 * i for i in range(6)]), [2.7, 2.2])
        self.assertEqual(h["state"], "warming_up")
        self.assertIsNone(h["action"])

    def test_held_out_still_falling_is_learning_well(self):
        h = health_of(noisy([2.5 * 0.97 ** i for i in range(30)]), [2.7, 2.3, 2.1, 1.95, 1.85, 1.78, 1.72])
        self.assertEqual(h["state"], "learning")
        self.assertIn("2.70 → 1.72", h["line"])
        self.assertEqual(h["tone"], "ok")

    def test_flat_held_out_with_falling_training_is_memorizing_and_names_the_saved_version(self):
        train = noisy([2.5 * 0.98 ** i for i in range(80)])
        held = [2.7, 2.2, 2.0, 1.9, 1.832, 1.835, 1.835, 1.84, 1.83, 1.85, 1.86, 1.87, 1.88, 1.87, 1.89, 1.9, 1.91]
        h = health_of(train, held, saved=(20, 40, 60))
        self.assertEqual(h["state"], "memorizing")
        self.assertEqual(h["plateau_step"], 20)
        self.assertEqual(h["best_step"], 20)
        self.assertEqual(h["action"], "stop")
        self.assertIn("step 20", h["suggestion"])

    def test_a_noise_sized_difference_prefers_the_earlier_saved_version(self):
        run = {"checkpoints": [{"step": 40, "name": "a"}, {"step": 80, "name": "b"}],
               "evals": [{"step": 40, "loss": 1.82655}, {"step": 80, "loss": 1.82455}]}
        self.assertEqual(lab.best_saved_version(run)["step"], 40, "0.002 apart is noise: the earlier version trained less")
        run["evals"][1]["loss"] = 1.70
        self.assertEqual(lab.best_saved_version(run)["step"], 80)

    def test_flat_held_out_with_flat_training_has_stopped_improving(self):
        train = noisy([1.2] * 60)
        held = [2.7, 1.6, 1.3, 1.21, 1.2, 1.205, 1.2, 1.21, 1.2, 1.2, 1.21, 1.2]
        h = health_of(train, held, saved=(20, 40))
        self.assertEqual(h["state"], "stalled")
        self.assertIn("Stopped improving at about step 20", h["line"])

    def test_flat_training_and_held_out_after_enough_steps_is_not_learning(self):
        h = health_of(noisy([2.4] * 40, seed=3), [2.5, 2.49, 2.5, 2.48, 2.5, 2.49, 2.5, 2.49, 2.5], lr=1e-5)
        self.assertEqual(h["state"], "not_learning")
        self.assertIn("higher learning speed", h["suggestion"])
        self.assertIn("1e-05 → 2e-05", h["suggestion"])

    def test_invalid_or_rising_loss_is_unstable_and_suggests_a_lower_learning_speed(self):
        h = health_of([2.0, 1.8, float("nan")], [2.7])
        self.assertEqual(h["state"], "unstable")
        self.assertIn("not a number", h["line"])
        rising = health_of(noisy([1.5 + 0.08 * i for i in range(40)]), [2.0, 1.9, 2.1, 2.4, 2.8, 3.2, 3.6, 4.0], lr=1e-3)
        self.assertEqual(rising["state"], "unstable")
        self.assertEqual(rising["action"], "stop")
        self.assertIn("lower learning speed", rising["suggestion"])

    def test_finished_run_names_the_version_to_publish(self):
        train = noisy([2.5 * 0.98 ** i for i in range(80)])
        held = [2.7, 2.2, 2.0, 1.9, 1.832, 1.835, 1.835, 1.84, 1.83, 1.85, 1.86, 1.87, 1.88, 1.87, 1.89, 1.9, 1.91]
        h = health_of(train, held, status="completed", saved=(20, 40, 60, 80))
        self.assertEqual(h["state"], "finished")
        self.assertEqual(h["pattern"], "memorizing")
        self.assertEqual((h["action"], h["best_step"]), ("publish", 20))
        self.assertEqual(h["suggestion"], "Publish the version saved at step 20.")

    def test_finished_run_whose_last_check_did_not_beat_its_best_is_levelling_off(self):
        h = health_of(noisy([2.4, 1.7, 1.2, 0.8, 0.6, 0.3, 0.29, 0.28]), [2.04, 0.86, 0.68, 0.548, 0.551], every=2, status="completed", saved=(2, 4, 6, 8))
        self.assertEqual((h["best_step"], h["action"]), (6, "publish"))
        self.assertIn("levelling off by step 6", h["line"])
        self.assertEqual(h["suggestion"], "Publish step 6.")

    def test_when_only_a_later_version_was_saved_the_verdict_says_so(self):
        h = health_of(noisy([0.9 * 0.7 ** i for i in range(12)]), [2.04, 0.62, 0.6, 0.615, 0.64], every=3, status="completed", saved=(12,))
        self.assertEqual(h["best_step"], 12)
        self.assertIn("Next time train about 6 steps", h["suggestion"])

    def test_plans_and_failed_runs_have_no_verdict(self):
        for status in ("planned", "rejected", "failed"):
            self.assertIsNone(health_of([2.0], [2.5], status=status))

    def test_memorizing_after_step_40_recommends_the_saved_step_40(self):
        metrics, evals = curve(noisy([2.8 * 0.98 ** i for i in range(125)]),
                               [2.8, 2.5, 2.4, 2.3, 2.2, 2.1, 2.0, 1.9] + [1.8 + i * 0.01 for i in range(18)])
        run = {"status": "completed", "metrics": metrics, "evals": evals,
               "checkpoints": [{"step": n, "name": f"ck-s{n}", "path": f"a/run/s{n}"} for n in range(20, 121, 20)]}
        upto = lambda rows, n: [r for r in rows if r["step"] <= n]  # noqa: E731
        live = run | {"status": "training", "metrics": upto(run["metrics"], 105), "evals": upto(run["evals"], 105),
                      "checkpoints": upto(run["checkpoints"], 100)}
        h = lab.training_health(live)
        self.assertEqual((h["state"], h["plateau_step"], h["best_step"], h["action"]), ("memorizing", 40, 40, "stop"))
        self.assertIn("Stopped improving at about step 40", h["line"])
        self.assertIn("publish the version saved at step 40", h["suggestion"])
        early = run | {"status": "training", "metrics": upto(run["metrics"], 30), "evals": upto(run["evals"], 30)}
        self.assertEqual(lab.training_health(early)["state"], "learning")
        done = lab.training_health(run)
        self.assertEqual((done["state"], done["pattern"], done["best_step"], done["action"]), ("finished", "memorizing", 40, "publish"))
        self.assertEqual(done["headline"], "Stopped improving at step 40, then memorized")


class ScriptedFireworks(FakeFireworks):
    """FakeFireworks whose training and held-out losses follow given curves:
    the n-th forward_backward reports train[n], the n-th forward held[n]."""

    def submit(self, op, body):
        rid = super().submit(op, body)
        if op in ("forward", "forward_backward"):
            key = "forward_input" if op == "forward" else "forward_backward_input"
            weight = sum(sum(d["loss_fn_inputs"]["weights"]["data"]) for d in body[key]["data"])
            curve = self.w["held"] if op == "forward" else self.w["train"]
            n = self.w.setdefault(op + "_n", 0)
            self.w[op + "_n"] = n + 1
            self.w["futures"][rid][1] = {"metrics": {"loss:sum": weight * curve[min(n, len(curve) - 1)]}}
        return rid


class AutoStopTests(unittest.TestCase):
    """auto_stop: stop once held-out loss stops improving, keeping the best version saved."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = lab.Store(self.tmp.name)
        self.t = [1000.0]

    def tearDown(self):
        self.tmp.cleanup()

    def start(self, n_train, n_eval, params, train, held):
        rows = [[{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}] for i in range(n_train)]
        held_rows = [[{"role": "user", "content": f"h{i}"}, {"role": "assistant", "content": f"b{i}"}] for i in range(n_eval)]
        ds = lab.build_dataset("d", rows, [], 0.1, {"kind": "owner"}, "t", held=held_rows)
        self.store.write(f"datasets/{ds['id']}.json", ds)
        params = lab.clean_params(params, servable=True)
        est = lab.estimate_run("accounts/fireworks/models/glm-5p3-flash", n_train, n_eval, 100, 20, params, exact=False)
        self.world = {"sessions": 0, "n": 0, "seqs": {}, "futures": {}, "ops": [], "heartbeats": 0, "ended": [], "train": train, "held": held}
        self.store.write("runs/run_a.json", {
            "id": "run_a", "status": "queued", "base_model": "accounts/fireworks/models/glm-5p3-flash", "free": True,
            "dataset_id": ds["id"], "params": params, "estimate": est, "account": "acct",
            "progress": {"step": 0, "total_steps": est["total_steps"]}, "events": [], "metrics": [], "evals": [], "pending": []})

        def sleep(seconds):
            self.t[0] += max(seconds, 0.5)
        r = runner.Runner(self.store, client_factory=lambda free: ScriptedFireworks(self.world), clock=lambda: self.t[0], sleep=sleep,
                          picker=lambda method, body=None: (404, {}))
        r.tick(budget=20000)
        return self.store.read("runs/run_a.json")

    def test_new_runs_stop_automatically_by_default(self):
        self.assertTrue(lab.clean_params({}, servable=True)["auto_stop"])
        with self.assertRaises(lab.LabError):
            lab.clean_params({"auto_stop": "yes"}, servable=True)

    def test_a_curve_that_flattens_stops_early_and_keeps_the_best_saved_version(self):
        held = [2.0, 1.4, 1.1, 0.9, 0.85, 0.86, 0.87, 0.88, 0.9, 0.92, 0.95]
        run = self.start(40, 4, {"epochs": 5, "batch_size": 4, "eval_every": 2}, [2.0 * 0.93 ** i for i in range(60)], held)
        self.assertEqual(run["status"], "stopped", run.get("error"))
        self.assertEqual(run["auto_stopped"]["best_step"], 8)
        self.assertEqual(run["progress"]["step"], 12, "two checks after step 8, both worse by more than 2%")
        steps = [c["step"] for c in lab.checkpoint_list(run)]
        self.assertIn(8, steps)
        self.assertEqual(lab.best_saved_version(run)["step"], 8)
        h = lab.training_health(run)
        self.assertEqual(h["headline"], "Stopped automatically at step 12, best was step 8")
        self.assertEqual(h["suggestion"], "Publish the version saved at step 8.")
        self.assertIn("run_auto_stopped", [a["action"] for a in self.store.audit()])
        seqs = self.world["seqs"]
        for model, used in seqs.items():
            self.assertEqual(used, list(range(1, len(used) + 1)), model)

    def test_a_curve_that_keeps_improving_trains_to_the_end(self):
        held = [2.0 * 0.9 ** i for i in range(30)]
        run = self.start(40, 4, {"epochs": 3, "batch_size": 4, "eval_every": 2}, [2.0 * 0.95 ** i for i in range(60)], held)
        self.assertEqual(run["status"], "completed", run.get("error"))
        self.assertNotIn("auto_stopped", run)

    def test_turned_off_it_never_stops_early(self):
        held = [2.0, 1.4, 1.1, 0.9, 0.85, 0.86, 0.87, 0.88, 0.9, 0.92, 0.95]
        run = self.start(40, 4, {"epochs": 5, "batch_size": 4, "eval_every": 2, "auto_stop": False}, [2.0 * 0.93 ** i for i in range(60)], held)
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["progress"]["step"], run["progress"]["total_steps"])

    def test_the_minimum_steps_guard_waits_for_a_fifth_of_the_run(self):
        run = {"params": {"auto_stop": True, "eval_every": 1}, "progress": {"step": 9, "total_steps": 100},
               "metrics": [{"step": i, "loss": 1.0} for i in range(1, 10)],
               "evals": [{"step": i, "loss": 1.0 if i else 2.0} for i in range(10)], "checkpoints": [{"step": 1, "path": "a/r/b1"}]}
        self.assertIsNone(lab.auto_stop_check(run))
        run["progress"]["step"] = 20
        run["evals"] += [{"step": i, "loss": 1.0} for i in range(10, 21)]
        self.assertEqual(lab.auto_stop_check(run)["best_step"], 1)

    def test_auto_stop_keeps_the_minimum_and_recommends_the_earlier_near_tie(self):
        train = [2.7 * 0.98 ** i for i in range(124)]
        held = [2.9, 2.6, 2.4, 2.2, 2.1, 2.0, 1.95, 1.807, 1.80] + [1.81] * 16
        run = self.start(248, 3, {"epochs": 2, "batch_size": 4, "eval_every": 5, "lora_rank": 16}, train, held)
        self.assertEqual(run["status"], "stopped", run.get("error"))
        self.assertIn(run["auto_stopped"]["at_step"], range(50, 61))
        kept = {c["step"]: c["eval_loss"] for c in lab.checkpoint_list(run)}
        self.assertIn(40, kept, "the lowest held-out version (1.80 at step 40) is saved")
        # Step 35 (1.807) is within noise (0.5%) of step 40, so the earlier one is recommended.
        self.assertEqual(lab.best_saved_version(run)["step"], 35)
        self.assertEqual(lab.training_health(run)["headline"], f"Stopped automatically at step {run['auto_stopped']['at_step']}, best was step 35")


class EndOfRunReportTests(unittest.TestCase):
    """One report per finished run, written by the runner job into
    runs/<id>.report.json: verdict, version to publish, and real answers to a
    few held-out questions from a published version of the run."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = lab.Store(self.tmp.name)
        held = [[{"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": f"Answer {i}."}] for i in range(5)]
        ds = lab.build_dataset("d", [[{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]], [], 0.1, {"kind": "owner"}, "t", held=held)
        self.store.write(f"datasets/{ds['id']}.json", ds)
        train = noisy([2.5 * 0.98 ** i for i in range(80)])
        evals = [2.7, 2.2, 2.0, 1.9, 1.832, 1.835, 1.835, 1.84, 1.83, 1.85, 1.86, 1.87, 1.88, 1.87, 1.89, 1.9, 1.91]
        metrics, held_out = curve(train, evals)
        self.run = {"id": "run_p", "status": "completed", "dataset_id": ds["id"], "free": True, "base_model": "accounts/fireworks/models/glm-5p3-flash",
                    "checkpoint": {"name": "ck-s80", "step": 80}, "checkpoints": [{"step": s, "name": f"ck-s{s}"} for s in (20, 40, 60, 80)],
                    "metrics": metrics, "evals": held_out, "events": [], "progress": {"step": 80}, "params": {"learning_rate": 1e-4}}
        self.store.write("runs/run_p.json", self.run)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def publish(self, step=20, status="published", auto_score=False):
        self.store.write("publishes/pub_p.json", {"id": "pub_p", "run_id": "run_p", "status": status, "step": step,
                                                  "model": "accounts/a/models/tuned-s20", "published_at": 1, "auto_score": auto_score})

    def test_publishing_the_recommended_version_asks_for_a_score_and_other_versions_do_not(self):
        import service
        self.run.update(servable=True, account="a", label="Tiny", checkpoints=[dict(c, path=f"a/run/s{c['step']}") for c in self.run["checkpoints"]])
        self.store.write("runs/run_p.json", self.run)
        rec = service.publish(self.store, {"run_id": "run_p", "step": 20, "model_id": "m-s20"}, {"kind": "owner"})
        other = service.publish(self.store, {"run_id": "run_p", "step": 60, "model_id": "m-s60"}, {"kind": "owner"})
        quiet = service.publish(self.store, {"run_id": "run_p", "step": 20, "model_id": "m-s20b", "score": False}, {"kind": "owner"})
        flags = {p: self.store.read(f"publishes/{p}.json")["auto_score"] for p in (rec["id"], other["id"], quiet["id"])}
        self.assertEqual(list(flags.values()), [True, False, False])

    def test_a_live_recommended_version_is_scored_once_with_a_small_capped_eval(self):
        import service
        r = self.runner()
        r.write_reports(deadline=1e9)
        self.publish(step=20, auto_score=True)
        r.write_reports(deadline=1e9)
        r.write_reports(deadline=1e9)
        evals_made = self.store.list("evals")
        self.assertEqual(len(evals_made), 1, "scored once")
        record = self.store.read(f"evals/{evals_made[0]}")
        self.assertEqual((record["config"]["tuned_model"], record["config"]["rubric_id"], len(record["items"]), record["max_cost_usd"]),
                         ("accounts/a/models/tuned-s20", "general", 5, 0.5), "all 5 held-out rows (at most 8)")
        self.assertEqual(record["by"], {"kind": "system"})
        view = service.report_view(self.store, self.store.read("runs/run_p.json"))
        self.assertEqual((view["score"]["status"], view["score"]["eval_id"], view["score"]["step"]), ("queued", record["id"], 20))
        self.store.update(f"evals/{evals_made[0]}", lambda e: e | {"status": "out_of_credit"})
        self.assertEqual(service.report_view(self.store, self.store.read("runs/run_p.json"))["score"]["status"], "out_of_credit")

    def test_the_owner_sets_the_score_cap_and_agents_cannot(self):
        import service
        self.assertEqual(service.settings(self.store)["auto_score_max_usd"], 0.5)
        self.assertEqual(service.update_settings(self.store, {"auto_score_max_usd": 1.25}, {"kind": "owner"})["auto_score_max_usd"], 1.25)
        for bad in (0.01, 9, "1"):
            with self.assertRaises(lab.LabError):
                service.update_settings(self.store, {"auto_score_max_usd": bad}, {"kind": "owner"})
        with self.assertRaises(lab.LabError) as refused:
            service.update_settings(self.store, {"auto_score_max_usd": 2}, {"kind": "agent"})
        self.assertEqual(refused.exception.status, 403)
        r = self.runner()
        r.write_reports(deadline=1e9)
        self.publish(step=20, auto_score=True)
        r.write_reports(deadline=1e9)
        self.assertEqual(self.store.read(f"evals/{self.store.list('evals')[0]}")["max_cost_usd"], 1.25)

    def test_older_publications_are_never_scored_behind_the_owners_back(self):
        r = self.runner()
        r.write_reports(deadline=1e9)
        self.publish(step=20, auto_score=False)
        r.write_reports(deadline=1e9)
        self.assertEqual(self.store.list("evals"), [])

    def test_review_style_data_is_scored_with_the_code_review_rubric(self):
        reviews = {"name": "PR reviews", "eval": [[{"role": "user", "content": "diff"}, {"role": "assistant", "content": "1. src/a.py:12: bug"}]]}
        self.assertEqual(runner.pick_rubric(reviews), "code-review")
        self.assertEqual(runner.pick_rubric({"name": "support", "eval": [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}]]}), "general")

    def runner(self, answer="</think>Because.<|user|>", error=None):
        test = self

        class Chat:
            def chat(self, model, messages, max_tokens, temperature, timeout):
                test.calls.append((model, messages[-1]["content"], max_tokens))
                if error:
                    raise error
                return {"text": answer, "finish_reason": "stop", "usage": {"completion_tokens": 5}}
        return runner.Runner(self.store, client_factory=lambda free: Chat(), clock=lambda: 5000.0)

    def report(self):
        return self.store.read("runs/run_p.report.json")

    def test_a_finished_run_gets_one_report_with_verdict_and_version_to_publish(self):
        r = self.runner()
        self.assertTrue(r.write_reports(deadline=1e9))
        report = self.report()
        self.assertEqual(report["verdict"]["headline"], "Stopped improving at step 20, then memorized")
        self.assertEqual(report["recommended"]["step"], 20)
        self.assertEqual(report["samples"]["status"], "after_publish", "nothing is published yet, so no answers")
        self.assertEqual([i["expected"] for i in report["samples"]["items"]], ["Answer 0.", "Answer 1.", "Answer 2."])
        self.assertFalse(r.write_reports(deadline=1e9), "written once")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.store.read("runs/run_p.json"), self.run, "the run record is never touched")

    def test_running_runs_get_no_report_and_the_page_says_it_is_on_its_way(self):
        import service
        self.store.update("runs/run_p.json", lambda r: r | {"status": "training"})
        self.runner().write_reports(deadline=1e9)
        self.assertIsNone(self.report())
        self.assertIsNone(service.report_view(self.store, self.store.read("runs/run_p.json")))
        self.store.update("runs/run_p.json", lambda r: r | {"status": "completed"})
        self.assertEqual(service.report_view(self.store, self.store.read("runs/run_p.json")), {"status": "preparing"})

    def test_publishing_the_recommended_version_fills_the_sample_answers(self):
        import service
        r = self.runner()
        r.write_reports(deadline=1e9)
        self.publish(step=20)
        r.write_reports(deadline=1e9)
        report = self.report()
        self.assertEqual(report["samples"]["status"], "ready")
        self.assertEqual([i["answer"] for i in report["samples"]["items"]], ["Because."] * 3)
        self.assertEqual([c[:2] for c in self.calls], [("accounts/a/models/tuned-s20", f"Question {i}?") for i in range(3)])
        self.assertEqual(self.calls[0][2], runner.SAMPLE_MAX_TOKENS)
        r.write_reports(deadline=1e9)
        self.assertEqual(len(self.calls), 3, "answers are written once")
        view = service.report_view(self.store, self.store.read("runs/run_p.json"))
        self.assertEqual((view["recommended"]["step"], view["samples"]["step"], view["samples"]["items"][0]["question"]), (20, 20, "Question 0?"))
        self.assertNotIn("messages", view["samples"]["items"][0])

    def test_no_credits_stops_the_answers_without_retrying_every_tick(self):
        self.publish()
        r = self.runner(error=FireworksError("no_credits", "Your Fireworks account is out of credits.", 402))
        r.write_reports(deadline=1e9)
        r.write_reports(deadline=1e9)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.report()["samples"]["status"], "blocked")
        self.assertIn("credits", self.report()["samples"]["blocked"])

    def test_a_failing_answer_is_tried_three_times_then_left(self):
        self.publish()
        r = self.runner(error=FireworksError("busy", "Fireworks answered 502.", 502))
        for _ in range(5):
            r.write_reports(deadline=1e9)
        self.assertEqual(len(self.calls), runner.SAMPLE_TRIES * runner.REPORT_QUESTIONS)
        self.assertEqual(self.report()["samples"]["status"], "ready")
        self.assertTrue(all(i["error"] for i in self.report()["samples"]["items"]))

    def test_continue_training_writes_a_new_report_for_the_new_end(self):
        r = self.runner()
        r.write_reports(deadline=1e9)
        self.store.update("runs/run_p.json", lambda run: run | {"progress": {"step": 84}})
        r.write_reports(deadline=1e9)
        self.assertEqual(self.report()["as_of_step"], 84)

    def test_an_unpublished_version_never_answers(self):
        self.publish(status="unpublished")
        self.runner().write_reports(deadline=1e9)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.report()["samples"]["status"], "after_publish")

if __name__ == "__main__":
    unittest.main()
