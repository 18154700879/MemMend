"""Offline end-to-end full-source v11 pipeline and immutable stage resume."""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from evaluation import harness
from evaluation import enterprise_abs_selection
from tests import test_enterprise_pilot_runner as base
from tests.test_enterprise_blind_runner import response
import run_enterprise_full_v11 as runner


class FullEnterpriseV11Test(unittest.TestCase):
    def setUp(self):
        self.network = self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.fixture = base.EnterprisePilotIntegrationTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.ids = ("bare", "protected", "vnine", "recovergood", "recoverbad", "recoverpartial", "same", "empty")
        self.explanation = "There is no stock choice called Description here"
        self.wrong = "There is no stock option on this form"
        self.source_answers = {"bare": "Description", "protected": "Yes", "vnine": "Old value", "same": "In Stock",
                               **{qid: "UNKNOWN" for qid in ("recovergood", "recoverbad", "recoverpartial", "empty")}}
        self.gold = {qid: "In Stock" for qid in self.ids}
        self.gold.update(bare=self.explanation, protected="Yes")
        self.configure_source()
        self.source = self.fixture.source
        self.output = self.fixture.root / "full_v11"
        self.calls = Counter()
        self.messages = {}
        self.stages = runner.make_stages()
        self.enterContext(patch.object(runner, "make_stages", return_value=self.stages))
        self.judges = {}
        for name, stage in self.stages.items():
            async def handler(request, name=name):
                return await self.reply(name, request)
            self.enterContext(patch.object(stage.engine, "create_async_client",
                side_effect=lambda *args, handler=handler, **kwargs: base.client_for(handler)))
            self.judges[name] = self.enterContext(patch.object(stage.engine, "score_prediction", wraps=harness.score_prediction))
        for name in ("build_memory", "build_prompt_row", "build_prompt_row_with_per_question_memory"):
            self.enterContext(patch.object(harness, name, side_effect=AssertionError("Retrieval forbidden")))

    def configure_source(self, *, no_unknown=False, invert_categories=False):
        self.fixture.prompts = [self.fixture.prompt(qid) for qid in self.ids]
        self.fixture.prompts[-1]["memory_context"] = []
        for index, prompt in enumerate(self.fixture.prompts):
            qid = prompt["question_id"]
            absolute = index % 2 == 0
            if invert_categories:
                absolute = not absolute
            prompt.update(answer_gold=self.gold[qid], category="static-abs" if absolute else "static",
                          is_abstention_problem=absolute)
        self.fixture.records = []
        for prompt in self.fixture.prompts:
            qid = prompt["question_id"]
            answer = self.source_answers[qid]
            if no_unknown and answer == "UNKNOWN":
                answer = "In Stock"
            row = base.record(prompt, answer, answer == self.gold[qid])
            row.update(response_raw="SOURCE_PREAMBLE_" + qid + " \\boxed{" + answer + "}",
                       is_unknown=answer == "UNKNOWN", category=prompt["category"],
                       is_abstention_problem=prompt["is_abstention_problem"])
            self.fixture.records.append(row)
        self.fixture.save_source()
        self.original_source = base.snapshot(self.fixture.source)

    async def reply(self, stage, request):
        body = json.loads(request.content)
        messages = body["messages"]
        serialized = json.dumps(messages)
        qid = re.search(r"CASE_ID=([a-z]+)", serialized).group(1)
        self.calls[stage, qid] += 1
        self.messages[stage, qid] = messages
        for forbidden in ("NESTED_GOLD_SENTINEL", '"answer_gold"', '"score_bool"', '"candidate_score"',
                          '"is_abstention_problem"', '"category"', "ANALYSIS_SENTINEL", "SOURCE_PREAMBLE_"):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(body["model"], "fixture_saved_reader")
        self.assertIs(body["stream"], True)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(body["max_tokens"], 32768 if stage == "v5" else 16384)
        if stage in {"v5", "v6", "recovery"}:
            if stage == "v5":
                answer = self.explanation if qid == "bare" else self.wrong if qid in {"protected", "vnine"} else "In Stock"
            elif stage == "v6":
                answer = "In Stock" if qid in {"vnine", "same"} else "Different fixed value"
            else:
                answer = "In Stock" if qid == "recovergood" else "Out of Stock"
            return response("UNSCORED_READER_PREAMBLE \\boxed{" + answer + "}",
                            done=not (stage == "recovery" and qid == "recoverpartial"))
        choices = json.loads(messages[1]["content"][-1]["text"].split("\n", 1)[1])
        if stage == "v9" and qid != "vnine":
            return response("TIE")
        answer = "In Stock" if stage == "v9" or qid.startswith("recover") else self.explanation if qid == "bare" else self.wrong
        label = next(label for label, value in choices.items() if value == answer)
        if stage == "v9":
            return response(label)
        return response("Choose the supported fixed answer. \\boxed{" + label + "}")

    def invoke(self, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return runner.run_full(self.source, self.output, expected_questions=len(self.ids), **kwargs)

    def path(self, stage):
        return self.output / runner.STAGE_DIRS[stage]

    @staticmethod
    def rows(path):
        return {row["question_id"]: row for row in (json.loads(line) for line in path.read_text().splitlines())}

    def assert_source_unchanged(self):
        self.assertEqual(base.snapshot(self.source), self.original_source)
        self.network.assert_not_called()

    def test_all_source_questions_flow_through_every_stage_and_final_priorities(self):
        metrics = self.invoke()
        self.assertFalse(set(self.ids) & set(enterprise_abs_selection.PILOT_QUESTION_IDS))
        rows = self.rows(self.output / "candidate_results.jsonl")
        predictions = self.rows(self.output / "predictions.jsonl")
        self.assertEqual(set(rows), set(self.ids))
        self.assertEqual(set(predictions), set(self.ids))
        for name in ("v5", "v6", "v9", "v10"):
            manifest = json.loads((self.path(name) / "pilot_manifest.json").read_text())
            self.assertEqual(manifest["identity"]["groups"], {"all_enterprise": list(self.ids)})
            self.assertEqual(set(manifest["identity"]["selected_inputs"]), set(self.ids))
            self.assertIn(runner.LAUNCHER, manifest["identity"]["method_sha256"])
        self.assertEqual(rows["bare"]["origin"], "v10_enrichment")
        self.assertEqual(rows["protected"]["origin"], "v9_retained")
        self.assertEqual(rows["vnine"]["outcome"], "regressed")
        self.assertEqual(rows["recovergood"]["origin"], "v11_recovery")
        self.assertEqual(rows["recoverbad"]["origin"], "v11_recovery")
        self.assertFalse(rows["recoverbad"]["candidate_score"])
        self.assertEqual(rows["recoverpartial"]["origin"], "v10_enrichment")
        self.assertEqual(rows["recoverpartial"]["recovery_status"], "review_failed")
        self.assertEqual(predictions["empty"]["answer"], "UNKNOWN")
        self.assertFalse(predictions["empty"]["score_bool"])
        self.assertEqual(metrics["cohorts"]["all_enterprise"]["count"], 8)
        self.assertEqual(metrics["cohorts"]["all_enterprise"]["final_correct"], 5)
        self.assertEqual(metrics["cohorts"]["all_enterprise"]["vs_v9"]["baseline_correct"], 3)
        self.assertEqual(metrics["cohorts"]["all_enterprise"]["vs_original"]["baseline_correct"], 2)
        self.assertEqual(metrics["unknown_recovery_selected"], 4)
        self.assertEqual(metrics["reader_requests_all_stages"], sum(self.calls.values()))
        self.assertEqual(set(metrics["stage_costs"]), set(runner.STAGE_DIRS))
        self.assertFalse(metrics["applied_to_source"])
        self.judges["v10"].assert_not_called()
        self.assertEqual(self.judges["recovery"].call_count, 1)
        for stage in runner.STAGE_DIRS:
            self.assertNotIn((stage, "empty"), self.calls)
        self.assert_source_unchanged()

    def test_completed_pipeline_resume_changes_no_stage_bytes_and_calls_no_models(self):
        first = self.invoke()
        before, calls = base.snapshot(self.output), self.calls.copy()
        judges = {name: judge.call_count for name, judge in self.judges.items()}
        self.assertEqual(self.invoke(), first)
        self.assertEqual(base.snapshot(self.output), before)
        self.assertEqual(self.calls, calls)
        self.assertEqual({name: judge.call_count for name, judge in self.judges.items()}, judges)
        self.assert_source_unchanged()

    def test_interrupted_later_stage_resume_does_not_regenerate_completed_inputs(self):
        engine = self.stages["v10"].engine
        with patch.object(engine, "_run_pilot", side_effect=RuntimeError("fixture interrupted before v10")):
            with self.assertRaisesRegex(RuntimeError, "fixture interrupted"):
                self.invoke()
        completed = {name: base.snapshot(self.path(name)) for name in ("v5", "v6", "v9")}
        calls = self.calls.copy()
        self.invoke()
        for name, content in completed.items():
            self.assertEqual(base.snapshot(self.path(name)), content)
            self.assertEqual({key: value for key, value in self.calls.items() if key[0] == name},
                             {key: value for key, value in calls.items() if key[0] == name})
        self.assertTrue(any(stage == "v10" for stage, _ in self.calls))
        self.assert_source_unchanged()

    def leave_orphan_v5(self):
        original = runner.atomic_write_json
        interrupted = False

        def interrupt_receipt(path, value):
            nonlocal interrupted
            if Path(path).name == "full_manifest.json" and "v5" in value.get("stages", {}) and not interrupted:
                interrupted = True
                raise RuntimeError("fixture died before stage receipt")
            return original(path, value)

        with patch.object(runner, "atomic_write_json", side_effect=interrupt_receipt):
            with self.assertRaisesRegex(RuntimeError, "before stage receipt"):
                self.invoke()
        self.assertEqual(json.loads((self.output / "full_manifest.json").read_text())["stages"], {})

    def test_completed_stage_without_pipeline_receipt_is_adopted_without_repeating_it(self):
        self.leave_orphan_v5()
        before, calls = base.snapshot(self.path("v5")), self.calls.copy()
        self.invoke()
        self.assertEqual(base.snapshot(self.path("v5")), before)
        self.assertEqual({key: value for key, value in self.calls.items() if key[0] == "v5"}, calls)
        self.assert_source_unchanged()

    def test_orphan_completed_stage_with_other_runtime_or_subset_is_rejected_before_requests(self):
        self.leave_orphan_v5()
        path = self.path("v5") / "pilot_manifest.json"
        original = path.read_bytes()
        calls = self.calls.copy()
        for change in ("runtime", "subset", "launcher"):
            value = json.loads(original)
            identity = value["identity"]
            if change == "runtime":
                identity["runtime_policy"]["concurrency"] += 1
            elif change == "subset":
                identity["groups"]["all_enterprise"].pop()
                identity["selected_inputs"].pop("empty")
            else:
                identity["launcher_sha256"] = "wrong"
            value["fingerprint"] = runner.payload_sha256(identity)
            path.write_text(json.dumps(value))
            try:
                with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, "Interrupted stage"):
                    self.invoke()
                self.assertEqual(self.calls, calls)
                self.assertFalse(self.path("v6").exists())
            finally:
                path.write_bytes(original)
        self.assert_source_unchanged()

    def test_stage_scoring_interruption_reuses_completed_reader_answers_on_resume(self):
        engine = self.stages["v6"].engine
        with patch.object(engine, "score_candidates", side_effect=RuntimeError("fixture scoring interrupted")):
            with self.assertRaisesRegex(RuntimeError, "fixture scoring interrupted"):
                self.invoke()
        v5_bytes = base.snapshot(self.path("v5"))
        calls = self.calls.copy()
        saved_reviews = base.snapshot(self.path("v6") / "review_checkpoints")
        self.assertNotEqual(json.loads((self.path("v6") / "pilot_manifest.json").read_text())["invocations"][-1]["outcome"], "complete")
        self.invoke()
        self.assertEqual(base.snapshot(self.path("v5")), v5_bytes)
        self.assertEqual(base.snapshot(self.path("v6") / "review_checkpoints"), saved_reviews)
        for name in ("v5", "v6"):
            self.assertEqual({key: value for key, value in self.calls.items() if key[0] == name},
                             {key: value for key, value in calls.items() if key[0] == name})
        self.assert_source_unchanged()

    def test_no_unknown_has_zero_recovery_requests_and_keeps_every_question(self):
        self.configure_source(no_unknown=True)
        metrics = self.invoke()
        self.assertEqual(metrics["unknown_recovery_selected"], 0)
        self.assertNotIn("recovery", metrics["stage_costs"])
        self.assertFalse(self.path("recovery").exists())
        self.assertFalse(any(stage == "recovery" for stage, _ in self.calls))
        self.judges["recovery"].assert_not_called()
        self.assertEqual(metrics["cohorts"]["all_enterprise"]["count"], len(self.ids))
        self.assert_source_unchanged()

    def test_abstention_categories_are_reporting_only_and_do_not_change_messages_or_routes(self):
        first = self.invoke()
        first_messages, first_calls = copy.deepcopy(self.messages), self.calls.copy()
        self.configure_source(invert_categories=True)
        self.output = self.fixture.root / "full_v11_other_categories"
        self.messages.clear()
        self.calls.clear()
        second = self.invoke()
        self.assertEqual(self.messages, first_messages)
        self.assertEqual(self.calls, first_calls)
        self.assertEqual(first["cohorts"]["all_enterprise"], second["cohorts"]["all_enterprise"])
        self.assertEqual(first["cohorts"]["all_abs"], second["cohorts"]["all_normal"])
        self.assertIn(("recovery", "recovergood"), self.calls)
        self.assert_source_unchanged()

    def test_dry_run_count_mismatch_and_output_overlap_do_not_call_models(self):
        plan = self.invoke(dry_run=True)
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["selected_questions"], len(self.ids))
        self.assertEqual(plan["model_requests"], 0)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(RuntimeError, "Expected 211"):
            runner.run_full(self.source, self.output, dry_run=True)
        with self.assertRaisesRegex(RuntimeError, "separate"):
            runner.run_full(self.source, self.source / "nested", expected_questions=len(self.ids))
        self.assertFalse(self.calls)
        for judge in self.judges.values():
            judge.assert_not_called()
        self.assert_source_unchanged()

    def test_changed_source_completed_stage_and_final_output_are_rejected_before_new_calls(self):
        self.invoke()
        before_calls = self.calls.copy()
        paths = (self.source / "run_args.json", self.path("v5") / "review_outputs.jsonl",
                 self.output / "predictions.jsonl")
        for path in paths:
            before = path.read_bytes()
            path.write_bytes(before + b"\n")
            try:
                with self.subTest(path=path), self.assertRaises(RuntimeError):
                    self.invoke()
                self.assertEqual(self.calls, before_calls)
            finally:
                path.write_bytes(before)
        self.assert_source_unchanged()


if __name__ == "__main__":
    unittest.main()
