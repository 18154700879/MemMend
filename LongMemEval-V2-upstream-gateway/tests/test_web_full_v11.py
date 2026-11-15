"""Offline full-source Web v11 pipeline, real SDK SSE, immutable score snapshots."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import hashlib
import inspect
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from evaluation import harness
from tests import test_enterprise_pilot_runner as sdk
from tests.test_enterprise_blind_runner import response
from tests.test_enterprise_full_v11_128k_c8 import ObservedAsyncio
from tests.test_review_web_evidence import record, web_prompt, write_source
import run_enterprise_full_v11_128k_c8 as enterprise


def frozen_state(stages):
    return {name: (stage.engine.METHOD, stage.engine.CONCURRENCY,
                   stage.engine.MAX_TOKENS, stage.engine.MAX_RESPONSE_BYTES,
                   stage.engine.REQUEST_TIMEOUT_SECONDS, stage.protocol.METHOD,
                   stage.protocol.INSTRUCTIONS, stage.protocol.CANDIDATE_ANSWER_VISIBLE)
            for name, stage in stages.items()}


# Snapshot before importing Web, so import-time changes to old protocols fail.
FROZEN_STAGES = enterprise.make_stages()
FROZEN_STATE = frozen_state(FROZEN_STAGES)
FROZEN_FILES = {name: hashlib.sha256((enterprise.ROOT / name).read_bytes()).hexdigest()
                for stage in FROZEN_STAGES.values() for name in stage.engine.METHOD_FILES}

import run_web_full_v11_128k_c8 as runner


WEB_URL = "http://localhost:9083/admin/catalog/product/"
IMAGE_URL = "data:image/png;base64,c2F2ZWQtd2ViLXNjcmVlbnNob3Q="


class FullWebV11Test(unittest.TestCase):
    def setUp(self):
        self.network = self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, self.output = self.root / "source_web", self.root / "full_web"
        self.ids = ("bare", "protected", "vnine", "recovergood", "recoverbad", "recoverpartial", "same", "empty")
        self.explanation = "There is no stock choice called Description here"
        self.wrong = "There is no stock option on this form"
        self.source_answers = {"bare": "Description", "protected": "Yes", "vnine": "OLD_VALUE_ONLY_SENTINEL",
            "same": "In Stock", **{qid: "UNKNOWN" for qid in ("recovergood", "recoverbad", "recoverpartial", "empty")}}
        self.gold = {qid: "In Stock" for qid in self.ids}
        self.gold.update(bare=self.explanation, protected="Yes")
        self.settings = {"domain": "web", "model": "fixture_saved_reader", "base_url": "https://gateway.test/v1",
            "evaluator_model": "fixture_judge", "evaluator_base_url": "https://gateway.test/v1",
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_completion_tokens": 20000,
            "reader_enable_thinking": True}
        self.configure_source()
        self.calls, self.messages, self.wire = Counter(), {}, []
        self.stages = runner.make_stages()
        self.enterContext(patch.object(runner.engine, "make_stages", return_value=self.stages))
        self.judges, self.probes = {}, {}
        for name, wrapper in self.stages.items():
            async def handler(request, name=name):
                return await self.reply(name, request)
            self.enterContext(patch.object(wrapper.engine, "create_async_client",
                side_effect=lambda *args, handler=handler, **kwargs: sdk.client_for(handler)))
            self.judges[name] = self.enterContext(patch.object(wrapper.engine, "score_prediction", wraps=harness.score_prediction))
            self.probes[name] = ObservedAsyncio()
            self.enterContext(patch.object(wrapper.engine, "asyncio", self.probes[name]))
        for name in ("build_memory", "build_prompt_row", "build_prompt_row_with_per_question_memory"):
            self.enterContext(patch.object(harness, name, side_effect=AssertionError("Retrieval forbidden")))

    @staticmethod
    def prompt(qid):
        row = web_prompt(qid)
        row["question_text"] += " CASE_ID=" + qid
        row["question_item"].update(question=row["question_text"], answer="NESTED_GOLD_SENTINEL")
        row["memory_context"].append({"type": "image", "value": "/fixture/saved_web.png"})
        content = row["messages"][1]["content"]
        content[-1]["text"] = "\n\n### Question to answer:\n" + row["question_text"]
        content.insert(-1, {"type": "image_url", "image_url": {"url": IMAGE_URL}})
        row["prompt_messages"] = copy.deepcopy(row["messages"])
        return row

    def configure_source(self, *, invert_categories=False):
        self.prompts = [self.prompt(qid) for qid in self.ids]
        self.prompts[-1]["memory_context"] = []
        for index, prompt in enumerate(self.prompts):
            absolute = (index % 2 == 0) != invert_categories
            prompt.update(answer_gold=self.gold[prompt["question_id"]],
                          category="static-abs" if absolute else "static", is_abstention_problem=absolute)
        self.records = []
        for prompt in self.prompts:
            qid = prompt["question_id"]
            answer = self.source_answers[qid]
            row = record(prompt, answer, answer == self.gold[qid])
            row.update(response_raw="SOURCE_PREAMBLE_" + qid + " \\boxed{" + answer + "}",
                       is_unknown=answer == "UNKNOWN", category=prompt["category"],
                       is_abstention_problem=prompt["is_abstention_problem"])
            self.records.append(row)
        self.save_source()

    def save_source(self):
        write_source(self.source, self.prompts, self.records)
        (self.source / "run_args.json").write_text(json.dumps(self.settings))
        self.original_source = sdk.snapshot(self.source)

    def invoke(self, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return runner.run_full(self.source, self.output, expected_questions=len(self.ids), **kwargs)

    def path(self, stage):
        return self.output / runner.STAGE_DIRS[stage]

    @staticmethod
    def rows(path):
        return {row["question_id"]: row for row in (json.loads(line) for line in path.read_text().splitlines())}

    def assert_source_unchanged(self):
        self.assertEqual(sdk.snapshot(self.source), self.original_source)
        self.network.assert_not_called()

    def assert_enterprise_unchanged(self):
        self.assertEqual(frozen_state(FROZEN_STAGES), FROZEN_STATE)
        self.assertEqual({name: hashlib.sha256((enterprise.ROOT / name).read_bytes()).hexdigest()
                          for name in FROZEN_FILES}, FROZEN_FILES)
        self.assertEqual(enterprise.engine.METHOD, "enterprise_full_saved_evidence_v11_v5_128k_c8")
        for name, wrapper in self.stages.items():
            self.assertIsNot(wrapper.engine, FROZEN_STAGES[name].engine)
            self.assertIsNot(wrapper.protocol, FROZEN_STAGES[name].protocol)

    async def reply(self, stage, request):
        body = json.loads(request.content)
        messages = body["messages"]
        serialized = json.dumps(messages)
        qid = re.search(r"CASE_ID=([a-z]+)", serialized).group(1)
        self.calls[stage, qid] += 1
        self.messages[stage, qid] = messages
        self.wire.append((stage, body))
        self.assertEqual(body["model"], "fixture_saved_reader")
        self.assertEqual(body["max_tokens"], 131072 if stage == "v5" else 16384)
        self.assertIs(body["stream"], True)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertIn(WEB_URL, serialized)
        self.assertIn(IMAGE_URL, serialized)
        self.assertNotIn("servicenow", serialized.lower())
        self.assertNotIn("service-now", serialized.lower())
        for forbidden in ("NESTED_GOLD_SENTINEL", '"answer_gold"', '"score_bool"', '"candidate_score"',
                          '"is_abstention_problem"', '"category"', "ANALYSIS_SENTINEL", "SOURCE_PREAMBLE_",
                          "ORIGINAL_SYSTEM_SENTINEL"):
            self.assertNotIn(forbidden, serialized)
        semaphore, = self.probes[stage].semaphores
        self.assertEqual(semaphore.limit, 8)
        self.assertTrue(semaphore.inside.get(), "Request bypassed the stage semaphore")
        self.assertEqual(self.stages[stage].engine.transport.MAX_BODY_BYTES,
                         (128 if stage == "v5" else 32) * 1024 * 1024)
        if stage in {"v5", "v6", "recovery"}:
            self.assertNotIn("OLD_VALUE_ONLY_SENTINEL", serialized)
            self.assertNotIn("ORIGINAL FINAL ANSWER", serialized)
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
        return response(label if stage == "v9" else "Choose the supported fixed answer. \\boxed{" + label + "}")

    def test_all_web_questions_complete_five_stages_with_fixed_priorities_and_real_sdk_contract(self):
        self.assertEqual(inspect.signature(runner.run_full).parameters["expected_questions"].default, 240)
        metrics = self.invoke()
        rows = self.rows(self.output / "candidate_results.jsonl")
        predictions = self.rows(self.output / "predictions.jsonl")
        self.assertEqual(set(rows), set(self.ids))
        self.assertEqual(set(predictions), set(self.ids))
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
        cohort = metrics["cohorts"]["all_web"]
        self.assertEqual(cohort["count"], len(self.ids))
        self.assertEqual(cohort["final_correct"], 5)
        self.assertEqual(cohort["vs_v9"]["baseline_correct"], 3)
        self.assertEqual(cohort["vs_original"]["baseline_correct"], 2)
        self.assertEqual(metrics["unknown_recovery_selected"], 4)
        self.assertEqual(metrics["reader_requests_all_stages"], sum(self.calls.values()))
        self.assertEqual({stage for stage, _ in self.wire}, set(runner.STAGE_DIRS))
        self.assertFalse(metrics["applied_to_source"])
        self.judges["v10"].assert_not_called()
        self.assertEqual(self.judges["recovery"].call_count, 1)
        for name, wrapper in self.stages.items():
            self.assertNotIn((name, "empty"), self.calls)
            manifest = json.loads((self.path(name) / "pilot_manifest.json").read_text())
            identity = manifest["identity"]
            self.assertEqual(runner.engine.payload_sha256(identity), manifest["fingerprint"])
            if name != "recovery":
                self.assertEqual(identity["groups"], {"all_web": list(self.ids)})
                self.assertEqual(set(identity["selected_inputs"]), set(self.ids))
            else:
                self.assertEqual(identity["groups"], {"observable_v9_unknown":
                    ["recovergood", "recoverbad", "recoverpartial", "empty"]})
            self.assertEqual(identity["settings"]["max_completion_tokens"], 131072 if name == "v5" else 16384)
            self.assertIs(identity["settings"]["reader_enable_thinking"], True)
            self.assertEqual(identity["runtime_policy"]["concurrency"], 8)
            self.assertEqual(identity["runtime_policy"]["request_timeout_seconds"], 450)
            self.assertEqual(identity["runtime_policy"]["response_body_limit_bytes"],
                             (128 if name == "v5" else 32) * 1024 * 1024)
            self.assertEqual(wrapper.engine.create_async_client.call_args.args[-1], 450)
            self.assertIn(runner.LAUNCHER, identity["method_sha256"])
        self.assert_source_unchanged()
        self.assert_enterprise_unchanged()

    def test_completed_resume_makes_no_reader_or_judge_calls_and_preserves_all_bytes(self):
        first = self.invoke()
        before, calls = sdk.snapshot(self.output), self.calls.copy()
        judges = {name: judge.call_count for name, judge in self.judges.items()}
        self.assertEqual(self.invoke(), first)
        self.assertEqual(sdk.snapshot(self.output), before)
        self.assertEqual(self.calls, calls)
        self.assertEqual({name: judge.call_count for name, judge in self.judges.items()}, judges)
        self.assert_source_unchanged()

    def test_later_stage_interruption_resumes_without_regenerating_completed_stages(self):
        with patch.object(self.stages["v10"].engine, "_run_pilot", side_effect=RuntimeError("fixture before v10")):
            with self.assertRaisesRegex(RuntimeError, "fixture before v10"):
                self.invoke()
        completed = {name: sdk.snapshot(self.path(name)) for name in ("v5", "v6", "v9")}
        calls = self.calls.copy()
        self.invoke()
        for name, content in completed.items():
            self.assertEqual(sdk.snapshot(self.path(name)), content)
            self.assertEqual({key: value for key, value in self.calls.items() if key[0] == name},
                             {key: value for key, value in calls.items() if key[0] == name})
        self.assertTrue(any(stage == "v10" for stage, _ in self.calls))
        self.assert_source_unchanged()

    def test_completed_stage_tampering_is_rejected_before_new_requests(self):
        self.invoke()
        path = self.path("v5") / "candidate_results.jsonl"
        path.write_text(path.read_text() + "\n")
        before, calls = sdk.snapshot(self.output), self.calls.copy()
        judges = {name: judge.call_count for name, judge in self.judges.items()}
        with self.assertRaisesRegex(RuntimeError, "changed"):
            self.invoke()
        self.assertEqual(sdk.snapshot(self.output), before)
        self.assertEqual(self.calls, calls)
        self.assertEqual({name: judge.call_count for name, judge in self.judges.items()}, judges)
        self.assert_source_unchanged()

    def test_web_entry_rejects_enterprise_domain_and_mixed_foreign_questions_before_requests(self):
        original_prompts, original_records = copy.deepcopy(self.prompts), copy.deepcopy(self.records)
        for mode in ("enterprise_domain", "foreign_question", "mixed_foreign_question"):
            with self.subTest(mode=mode):
                self.prompts, self.records = copy.deepcopy(original_prompts), copy.deepcopy(original_records)
                self.settings["domain"] = "enterprise" if mode == "enterprise_domain" else "web"
                if mode != "enterprise_domain":
                    positions = range(len(self.prompts)) if mode == "foreign_question" else (0,)
                    for index in positions:
                        qid = self.prompts[index]["question_id"]
                        self.prompts[index] = sdk.EnterprisePilotIntegrationTest.prompt(qid)
                        self.records[index] = record(self.prompts[index], "Out of Stock", False)
                self.save_source()
                with self.assertRaises(RuntimeError):
                    self.invoke(dry_run=True)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.calls)
                for judge in self.judges.values():
                    judge.assert_not_called()
                self.assert_source_unchanged()

    def test_blind_generators_ignore_original_answer_and_grade_metadata(self):
        prompt, source = copy.deepcopy(self.prompts[2]), copy.deepcopy(self.records[2])
        changed_prompt, changed_source = copy.deepcopy(prompt), copy.deepcopy(source)
        changed_prompt.update(answer_gold="GOLD_CHANGED_SENTINEL", category="CATEGORY_CHANGED_SENTINEL",
                              is_abstention_problem=not prompt["is_abstention_problem"])
        changed_prompt["question_item"]["answer"] = "NESTED_CHANGED_SENTINEL"
        changed_source.update(response_raw="OLD_CHANGED_SENTINEL \\boxed{DIFFERENT_BASELINE_SENTINEL}",
                              response_parsed_boxed="DIFFERENT_BASELINE_SENTINEL", score_bool=True, score=1.0)
        for name in ("v5", "v6", "recovery"):
            with self.subTest(stage=name), ExitStack() as stack:
                protocol = self.stages[name].protocol
                if name == "recovery":
                    stack.enter_context(patch.object(protocol, "REFERENCE_SHA256", "1" * 64))
                a = protocol.prepare_job(source, prompt)
                b = protocol.prepare_job(changed_source, changed_prompt)
                self.assertEqual(a["messages"], b["messages"])
                serialized = json.dumps(b["messages"])
                for sentinel in ("GOLD_CHANGED_SENTINEL", "CATEGORY_CHANGED_SENTINEL", "NESTED_CHANGED_SENTINEL",
                                 "OLD_CHANGED_SENTINEL", "DIFFERENT_BASELINE_SENTINEL"):
                    self.assertNotIn(sentinel, serialized)
        self.assertFalse(self.calls)
        self.assert_source_unchanged()

    def test_dry_run_selects_the_entire_source_without_creating_outputs_or_models(self):
        plan = self.invoke(dry_run=True)
        self.assertEqual(plan["model_requests"], 0)
        self.assertEqual(plan["selected_questions"], len(self.ids))
        self.assertFalse(self.output.exists())
        self.assertFalse(self.calls)
        for judge in self.judges.values():
            judge.assert_not_called()
        self.assert_source_unchanged()
        self.assert_enterprise_unchanged()


if __name__ == "__main__":
    unittest.main()
