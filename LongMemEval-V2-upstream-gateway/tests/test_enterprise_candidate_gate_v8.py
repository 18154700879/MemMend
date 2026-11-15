"""Offline v8 selection tests with real saved v6 runs and mocked SDK transport."""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import importlib.util
import io
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from evaluation import harness
from memory_modules import enterprise_candidate_gate_v8 as protocol
from memory_modules import enterprise_facts_reader_v6 as generation_protocol
import run_enterprise_facts_reader as generation_runner
from tests import test_enterprise_blind_runner as blind
from tests import test_enterprise_pilot_runner as base
from tests.test_enterprise_evidence_pilot import fixture


def bound_review(record, prompt, candidate="In Stock", status="correction_proposed"):
    """Build the generator result that the driver must bind to its checkpoint."""
    job = generation_protocol.prepare_job(record, prompt)
    return {
        "input_sha256": job["input_sha256"], "status": status,
        "candidate_answer": candidate, "decision": "CORRECT",
        "validation": {"valid": True, "candidate_answer": candidate},
    }


class CandidateGateProtocolTest(unittest.TestCase):
    def job(self, candidate="NEW_FINAL_SENTINEL", old="OLD_FINAL_SENTINEL"):
        record, prompt = fixture(candidate=old, images=True)
        record["_generation_review"] = bound_review(record, prompt, candidate)
        return protocol.prepare_job(record, prompt)

    def test_only_two_fixed_answers_are_visible_and_saved_sources_are_preserved(self):
        record, prompt = fixture(candidate="OLD_FINAL_SENTINEL", images=True)
        before = generation_protocol.prepare_job(record, prompt)
        record["_generation_review"] = bound_review(record, prompt, "NEW_FINAL_SENTINEL")
        original = copy.deepcopy((record, prompt))
        job = protocol.prepare_job(record, prompt)
        content = job["messages"][1]["content"]
        self.assertEqual(content[:-1], before["messages"][1]["content"])
        self.assertEqual(json.loads(content[-1]["text"].split("\n", 1)[1]), {
            "ORIGINAL": "OLD_FINAL_SENTINEL", "CANDIDATE": "NEW_FINAL_SENTINEL"})
        for name in ("catalog", "reference_index", "image_refs"):
            self.assertEqual(job[name], before[name])
        serialized = json.dumps(job["messages"])
        for forbidden in ("SECRET_GOLD", "RECORD_GOLD", "NESTED_GOLD", "SECRET_LABEL",
                          "ANALYSIS_SENTINEL", "OLD_REASONING_SENTINEL"):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual((record, prompt), original)
        self.assertTrue(job["packet_diagnostics"]["candidate_visible"])
        self.assertFalse(job["packet_diagnostics"]["gate_can_author_answer"])

    def test_generator_grade_and_source_labels_do_not_change_routing_messages_or_identity(self):
        record, prompt = fixture(candidate="OLD_FINAL_SENTINEL")
        record["_generation_review"] = bound_review(record, prompt, "NEW_FINAL_SENTINEL")
        before = protocol.prepare_job(record, prompt)
        record.update(score_bool=True, score=1.0, answer_gold="CHANGED_GOLD", group="CHANGED_GROUP")
        prompt.update(answer_gold="CHANGED_GOLD", category="CHANGED_CATEGORY")
        record["_generation_review"].update(candidate_score=False, outcome="regressed", group="BAD_GROUP")
        after = protocol.prepare_job(record, prompt)
        for name in ("messages", "input_sha256", "skip_status", "gate_candidate_answer"):
            self.assertEqual(after[name], before[name])

    def test_gate_can_only_return_the_exact_complete_fixed_candidate(self):
        candidate = "The form has no such option; its actual fixed capacity is 250 GB."
        job = self.job(candidate=candidate)
        for text in ("CANDIDATE", r"\boxed{CANDIDATE}", " candidate \n"):
            result = protocol.validate_assessment(protocol.parse_assessment(text), job)
            self.assertTrue(result["valid"])
            self.assertEqual(result["decision"], "CORRECT")
            self.assertEqual(result["candidate_answer"], candidate)
        kept = protocol.validate_assessment(protocol.parse_assessment("ORIGINAL"), job)
        self.assertTrue(kept["valid"])
        self.assertEqual(kept["decision"], "KEEP")
        self.assertIsNone(kept["candidate_answer"])
        self.assertFalse(kept["semantic_entailment_checked"])
        self.assertFalse(kept["unchanged_answer_support_verified"])
        for text in ("UNKNOWN", "NEW", "OLD", "Here is another answer.", "ORIGINAL CANDIDATE",
                     r"\boxed{ORIGINAL} \boxed{CANDIDATE}", r"CANDIDATE \boxed{ORIGINAL}",
                     r"A third answer. \boxed{CANDIDATE}", r"\boxed{ORIGINAL} More text."):
            with self.subTest(text=text), self.assertRaises(ValueError):
                protocol.parse_assessment(text)
        for proposal in ({"selection": "CANDIDATE", "answer": "Third answer"},
                         {"selection": "Third answer"}, {"answer": "CANDIDATE"}, None,
                         {"selection": []}, {"selection": {}}):
            with self.subTest(proposal=proposal):
                self.assertFalse(protocol.validate_assessment(proposal, job)["valid"])

    def test_no_changed_candidate_never_reaches_the_gate(self):
        for status in ("unchanged_proposal", "needs_evidence", "invalid_review", "review_failed",
                       "no_saved_sources"):
            with self.subTest(status=status):
                record, prompt = fixture()
                record["_generation_review"] = bound_review(record, prompt, None, status)
                job = protocol.prepare_job(record, prompt)
                self.assertEqual(job["messages"], [])
                self.assertEqual(job["skip_status"], "no_changed_candidate")
                self.assertIsNone(job["gate_candidate_answer"])
                self.assertFalse(protocol.validate_assessment({"selection": "CANDIDATE"}, job)["valid"])

    def test_generator_input_and_validated_candidate_must_match(self):
        record, prompt = fixture()
        with self.assertRaisesRegex(ValueError, "generation_input_identity"):
            protocol.prepare_job(record, prompt)
        for mutation in ({"input_sha256": "wrong"}, {"candidate_answer": ""},
                         {"candidate_answer": "Out of Stock"}, {"decision": "KEEP"},
                         {"validation": {"valid": False, "candidate_answer": "In Stock"}},
                         {"validation": {"valid": True, "candidate_answer": "Other answer"}}):
            with self.subTest(mutation=mutation):
                record["_generation_review"] = {**bound_review(record, prompt), **mutation}
                with self.assertRaises(ValueError):
                    protocol.prepare_job(record, prompt)


class CandidateGateSavedRunTest(unittest.TestCase):
    """Every generator fixture is produced by the actual v6 driver and SDK."""

    def setUp(self):
        import run_enterprise_candidate_gate as gate_runner
        self.gate_runner = gate_runner
        self.fixture = base.EnterprisePilotIntegrationTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.source = self.fixture.source
        self.generation = self.root / "generation_v6"
        self.output = self.root / "gate_v8"
        self.candidates = {
            "improved": "In Stock", "regressed": "Out of Stock",
            "bothwrong": "Another wrong status", "kept": "In Stock",
            "invalidgate": "Out of Stock", "same": "In Stock",
            "need": "UNKNOWN", "invalidgen": r"\boxed{A} \boxed{B}",
            "length": "In Stock", "incomplete": "In Stock", "empty": "In Stock",
        }
        self.fixture.prompts = [self.fixture.prompt(qid) for qid in self.candidates]
        self.fixture.prompts[-1]["memory_context"] = []
        self.fixture.records = [base.record(prompt,
            "In Stock" if prompt["question_id"] in {"regressed", "invalidgate", "same"} else "Out of Stock",
            prompt["question_id"] in {"regressed", "invalidgate", "same"})
            for prompt in self.fixture.prompts]
        self.fixture.save_source()
        self.records = self.fixture.records
        self.generate()
        self.source_bytes = base.snapshot(self.source)
        self.generation_bytes = base.snapshot(self.generation)

    @staticmethod
    def rows(folder, name):
        return {row["question_id"]: row for row in
                (json.loads(line) for line in (folder / name).read_text().splitlines())}

    @staticmethod
    def quiet_call(call, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return call(**kwargs)

    def generate(self):
        async def reply(request):
            body = json.loads(request.content)
            qid = re.search(r"CASE_ID=([a-z]+)", json.dumps(body["messages"])).group(1)
            self.assertEqual(body["max_tokens"], 16384)
            self.assertTrue(body["stream"])
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
            value = self.candidates[qid]
            return blind.response(value if qid == "invalidgen" else {"answer": value},
                finish="length" if qid == "length" else "stop", done=qid != "incomplete")

        with patch.object(generation_runner.engine, "create_async_client", return_value=base.client_for(reply)):
            self.generator_metrics = self.quiet_call(generation_runner.engine.run_pilot,
                run_dir=self.source, output_dir=self.generation,
                selection={"fixture": tuple(self.records)})

    def invoke(self, **kwargs):
        with ExitStack() as stack:
            for name in ("build_memory", "build_prompt_row", "build_prompt_row_with_per_question_memory"):
                stack.enter_context(patch.object(harness, name,
                    side_effect=AssertionError(name + " must not run")))
            return self.quiet_call(self.gate_runner.run_pilot, run_dir=self.source,
                generation_dir=self.generation, output_dir=self.output,
                selection={"fixture": tuple(self.records)}, **kwargs)

    def assert_request(self, request):
        body = json.loads(request.content)
        messages = body.pop("messages")
        self.assertEqual(body, {"model": "fixture_saved_reader", "max_tokens": 8192,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "stream": True,
            "chat_template_kwargs": {"enable_thinking": True}})
        text = json.dumps(messages)
        qid = re.search(r"CASE_ID=([a-z]+)", text).group(1)
        answers = json.loads(messages[1]["content"][-1]["text"].split("\n", 1)[1])
        original = next(row["response_parsed_boxed"] for row in self.records if row["question_id"] == qid)
        self.assertEqual(answers, {"ORIGINAL": original, "CANDIDATE": self.candidates[qid]})
        for forbidden in ("NESTED_GOLD_SENTINEL", "LABEL_SENTINEL", '"answer_gold"',
                          "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL", "candidate_score", "score_bool"):
            self.assertNotIn(forbidden, text)
        for required in (base.IMAGE_URL, base.ENTERPRISE_URL, "S2.O3",
                         "PROGRAM-EXTRACTED SAVED UI ATTRIBUTES (data):"):
            self.assertIn(required, text)
        return qid

    def test_all_changed_candidates_are_gated_and_only_selected_candidates_are_judged(self):
        calls = Counter()

        async def reply(request):
            qid = self.assert_request(request)
            calls[qid] += 1
            choice = "ORIGINAL" if qid == "kept" else "A third answer" if qid == "invalidgate" else "CANDIDATE"
            return blind.response(choice)

        generated = self.rows(self.generation, "candidate_results.jsonl")
        self.assertIs(generated["improved"]["candidate_score"], True)
        self.assertIs(generated["regressed"]["candidate_score"], False)
        self.assertIs(generated["bothwrong"]["candidate_score"], False)
        with patch.object(self.gate_runner, "create_async_client", return_value=base.client_for(reply)), \
             patch.object(self.gate_runner, "score_prediction", wraps=harness.score_prediction) as judge:
            metrics = self.invoke()
        eligible = {"improved", "regressed", "bothwrong", "kept", "invalidgate"}
        self.assertEqual(calls, Counter({qid: 1 for qid in eligible}))
        self.assertEqual(judge.call_count, 3)
        for call in judge.call_args_list:
            judged = call.args[0]
            answer = judged["response_parsed_boxed"]
            self.assertIn(answer, {self.candidates[qid] for qid in ("improved", "regressed", "bothwrong")})
            self.assertEqual(judged["response_raw"], "\\boxed{" + answer + "}")
            for forbidden in ("baseline_answer", "candidate_score", "old_quote", "proposal", "refs", "group"):
                self.assertNotIn(forbidden, judged)
        rows = self.rows(self.output, "candidate_results.jsonl")
        self.assertEqual(set(rows), set(self.candidates))
        self.assertEqual(rows["improved"]["outcome"], "improved")
        self.assertEqual(rows["regressed"]["outcome"], "regressed")
        self.assertIs(rows["regressed"]["baseline_score"], True)
        self.assertIs(rows["regressed"]["candidate_score"], False)
        self.assertEqual(rows["bothwrong"]["outcome"], "both_wrong")
        self.assertEqual(rows["kept"]["status"], "kept")
        self.assertEqual(rows["invalidgate"]["status"], "invalid_review")
        for qid in set(rows) - {"improved", "regressed", "bothwrong"}:
            self.assertIsNone(rows[qid]["candidate_score"])
        self.assertEqual(metrics["pilot"]["selected_questions"], len(self.candidates))
        self.assertEqual(metrics["pilot"]["baseline_correct"], 3)
        self.assertEqual(metrics["pilot"]["improved"], 1)
        self.assertEqual(metrics["pilot"]["regressed"], 1)
        self.assertEqual(metrics["pilot"]["if_proposals_applied_correct"], 3)
        self.assertEqual(metrics["pilot"]["applied_revisions"], 0)
        self.assertNotIn("independent_accuracy_on_answered", metrics["pilot"])
        self.assertEqual(metrics["transport"]["requests_started"], len(eligible))
        self.assertEqual(metrics["stage_costs"]["generation"], self.generator_metrics["transport"])
        self.assertEqual(metrics["stage_costs"]["gate"], metrics["transport"])
        self.assertTrue(all(row["candidate_applied"] is False for row in rows.values()))
        self.assertFalse((self.output / "per_question.jsonl").exists())
        self.assertNotIn("need", self.rows(self.output, "retrieval_backlog.jsonl"))
        self.assertEqual(base.snapshot(self.source), self.source_bytes)
        self.assertEqual(base.snapshot(self.generation), self.generation_bytes)
        old_attempts = {str(path.relative_to(self.output)): path.read_bytes()
                        for path in self.output.rglob("attempt_*.json")}
        with patch.object(self.gate_runner, "create_async_client") as factory, \
             patch.object(self.gate_runner, "score_prediction") as judge:
            resumed = self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertEqual(resumed["pilot"]["scores_reused"], 3)
        self.assertEqual(old_attempts, {name: (self.output / name).read_bytes() for name in old_attempts})

    def test_dry_run_validates_and_reports_both_stages_without_network_or_writes(self):
        with patch.object(self.gate_runner, "create_async_client") as factory, \
             patch.object(self.gate_runner, "score_prediction") as judge:
            plan = self.invoke(dry_run=True)
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(plan["method"], protocol.METHOD)
        self.assertEqual(plan["runtime_policy"]["max_completion_tokens"], 8192)
        self.assertEqual(plan["runtime_policy"]["concurrency"], 4)
        self.assertEqual(plan["runtime_policy"]["transport_attempts_per_invocation"], 1)
        self.assertTrue(plan["candidate_answer_visible"])
        self.assertFalse(plan["gold_visible"])
        self.assertEqual(plan["generation_stage"]["transport"], self.generator_metrics["transport"])
        self.assertEqual(base.snapshot(self.source), self.source_bytes)
        self.assertEqual(base.snapshot(self.generation), self.generation_bytes)

    def test_actual_sdk_has_four_concurrent_gate_requests_and_one_attempt(self):
        active, peak, calls = 0, 0, []
        release = asyncio.Event()

        async def reply(request):
            nonlocal active, peak
            calls.append(self.assert_request(request))
            active += 1
            peak = max(peak, active)
            try:
                if len(calls) == 4:
                    release.set()
                await asyncio.wait_for(release.wait(), 1)
                await asyncio.sleep(0.01)
                return blind.response("ORIGINAL")
            finally:
                active -= 1

        with patch.object(self.gate_runner, "create_async_client", return_value=base.client_for(reply)), \
             patch.object(self.gate_runner, "score_prediction") as judge:
            self.invoke()
        self.assertEqual(peak, 4)
        self.assertEqual(active, 0)
        self.assertEqual(len(calls), 5)
        judge.assert_not_called()

    def test_generation_identity_and_completion_corruption_fail_before_calls_or_output(self):
        manifest = self.generation / "pilot_manifest.json"
        result = self.generation / "review_checkpoints" / "improved" / "result.json"
        reviews = self.generation / "review_outputs.jsonl"
        metrics = self.generation / "aggregated_metrics.json"
        source_args = self.source / "run_args.json"

        def modified_json(path, mutate):
            value = json.loads(path.read_text())
            mutate(value)
            path.write_text(json.dumps(value))

        def change_review_candidate():
            rows = [json.loads(line) for line in reviews.read_text().splitlines()]
            next(row for row in rows if row["question_id"] == "improved")["review"]["candidate_answer"] = "Third answer"
            reviews.write_text("".join(json.dumps(row) + "\n" for row in rows))

        cases = {
            "manifest_fingerprint": lambda: modified_json(manifest, lambda value: value.update(fingerprint="wrong")),
            "generator_method": lambda: modified_json(manifest, lambda value: value["identity"].update(method="other_method")),
            "generator_method_hash": lambda: modified_json(manifest, lambda value: value["identity"]["method_sha256"].update({"memory_modules/enterprise_facts_reader_v6.py": "wrong"})),
            "generation_not_complete": lambda: modified_json(manifest, lambda value: value["invocations"][-1].update(outcome="interrupted")),
            "completion_missing": lambda: modified_json(manifest, lambda value: value["invocations"][-1].pop("completed_at_utc")),
            "checkpoint_input_hash": lambda: modified_json(result, lambda value: value.update(input_sha256="wrong")),
            "checkpoint_question": lambda: modified_json(result, lambda value: value.update(question_id="another")),
            "checkpoint_fingerprint": lambda: modified_json(result, lambda value: value.update(run_fingerprint="wrong")),
            "review_checkpoint_disagrees": change_review_candidate,
            "metrics_fingerprint": lambda: modified_json(metrics, lambda value: value.update(run_fingerprint="wrong")),
            "independent_source_changed": lambda: modified_json(source_args, lambda value: value.update(temperature=0.2)),
        }
        original_files = {path: path.read_bytes() for path in (manifest, result, reviews, metrics, source_args)}
        for label, mutate in cases.items():
            with self.subTest(label=label):
                mutate()
                source_now, generation_now = base.snapshot(self.source), base.snapshot(self.generation)
                try:
                    with patch.object(self.gate_runner, "create_async_client") as factory, \
                         patch.object(self.gate_runner, "score_prediction") as judge:
                        with self.assertRaises((RuntimeError, ValueError)):
                            self.invoke()
                    factory.assert_not_called()
                    judge.assert_not_called()
                    self.assertFalse(self.output.exists())
                    self.assertEqual(base.snapshot(self.source), source_now)
                    self.assertEqual(base.snapshot(self.generation), generation_now)
                finally:
                    for path, content in original_files.items():
                        path.write_bytes(content)

    def test_gate_transport_or_selection_failure_retains_original_without_retry_or_judge(self):
        calls = Counter()

        async def reply(request):
            qid = self.assert_request(request)
            calls[qid] += 1
            choice = "UNKNOWN" if qid == "bothwrong" else "CANDIDATE" if qid in {"improved", "regressed"} else "ORIGINAL"
            return blind.response(choice,
                finish="length" if qid == "improved" else "stop", done=qid != "regressed")

        with patch.object(self.gate_runner, "create_async_client", return_value=base.client_for(reply)), \
             patch.object(self.gate_runner, "score_prediction", return_value=(False, {})) as judge:
            metrics = self.invoke()
        self.assertEqual(calls, Counter({qid: 1 for qid in
            ("improved", "regressed", "bothwrong", "kept", "invalidgate")}))
        rows = self.rows(self.output, "candidate_results.jsonl")
        for qid in ("improved", "regressed"):
            self.assertEqual(rows[qid]["status"], "review_failed")
            self.assertIsNone(rows[qid]["candidate_score"])
        self.assertEqual(rows["bothwrong"]["status"], "invalid_review")
        self.assertIsNone(rows["bothwrong"]["candidate_score"])
        judge.assert_not_called()
        self.assertEqual(metrics["transport"]["requests_started"], 5)
        self.assertEqual(metrics["pilot"]["if_proposals_applied_correct"], 3)
        self.assertEqual(base.snapshot(self.source), self.source_bytes)
        self.assertEqual(base.snapshot(self.generation), self.generation_bytes)

    def test_full_cohort_and_matching_complete_generator_final_are_required(self):
        with patch.object(self.gate_runner, "create_async_client") as factory, \
             patch.object(self.gate_runner, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "full generation cohort"):
                self.quiet_call(self.gate_runner.run_pilot, run_dir=self.source,
                    generation_dir=self.generation, output_dir=self.output,
                    selection={"only_good_candidates": tuple(row for row in self.records
                        if row["question_id"] != "bothwrong")})
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertFalse(self.output.exists())

        output = self.generation / "review_outputs.jsonl"
        checkpoint = self.generation / "review_checkpoints" / "improved" / "result.json"
        original = {path: path.read_bytes() for path in (output, checkpoint)}
        for mode in ("candidate_changed_consistently", "done_marker_missing"):
            with self.subTest(mode=mode):
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                row = next(row for row in rows if row["question_id"] == "improved")
                if mode == "candidate_changed_consistently":
                    saved = json.loads(checkpoint.read_text())
                    for result in (row["review"], saved):
                        result["candidate_answer"] = "A newly invented third answer"
                        result["validation"]["candidate_answer"] = result["candidate_answer"]
                    checkpoint.write_text(json.dumps(saved))
                else:
                    row["attempts"][0]["transport"]["done_marker"] = False
                output.write_text("".join(json.dumps(row) + "\n" for row in rows))
                try:
                    with patch.object(self.gate_runner, "create_async_client") as factory, \
                         patch.object(self.gate_runner, "score_prediction") as judge:
                        with self.assertRaisesRegex(RuntimeError, "matching complete final response"):
                            self.invoke()
                    factory.assert_not_called()
                    judge.assert_not_called()
                    self.assertFalse(self.output.exists())
                finally:
                    for path, content in original.items():
                        path.write_bytes(content)

    def test_selected_candidate_passes_its_full_explanation_to_the_original_judge(self):
        full_answer = "There is no completed request in this draft; set the required attribute before submitting it."
        self.candidates["improved"] = full_answer
        self.generation = self.root / "generation_full_answer"
        self.generate()
        generation_before = base.snapshot(self.generation)

        async def reply(request):
            qid = self.assert_request(request)
            return blind.response("CANDIDATE" if qid == "improved" else "ORIGINAL")

        with patch.object(self.gate_runner, "create_async_client", return_value=base.client_for(reply)), \
             patch.object(self.gate_runner, "score_prediction", return_value=(True, {})) as judge:
            self.invoke()
        self.assertEqual(judge.call_count, 1)
        judged = judge.call_args.args[0]
        self.assertEqual(judged["response_raw"], "\\boxed{" + full_answer + "}")
        self.assertEqual(judged["response_parsed_boxed"], full_answer)
        self.assertEqual(base.snapshot(self.generation), generation_before)

    def test_loading_full_wrapper_does_not_mutate_frozen_methods_or_dev_namespace(self):
        import run_enterprise_blind_reader as v5
        import run_enterprise_conservative_reader as v7
        modules = (v5, generation_runner.engine, v7, self.gate_runner)
        names = ("METHOD", "METHOD_FILES", "OUTPUT_NAME", "ROOT", "__file__", "protocol",
                 "run_pilot", "MAX_TOKENS", "CONCURRENCY", "REQUEST_TIMEOUT_SECONDS")
        before = {module: {name: getattr(module, name) for name in names} for module in modules}
        filename = self.gate_runner.ROOT / "run_enterprise_candidate_gate_abs.py"
        spec = importlib.util.spec_from_file_location("_test_v8_abs_isolation", filename)
        full = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(full)
        for module in modules:
            self.assertEqual(before[module], {name: getattr(module, name) for name in names})
            self.assertIsNot(full.engine, module)
        self.assertEqual(full.engine.MAX_TOKENS, 8192)
        self.assertEqual(full.engine.CONCURRENCY, 4)
        self.assertEqual(full.engine.REQUEST_TIMEOUT_SECONDS, 450)
        self.assertIs(full.engine.protocol, protocol)
        self.assertIs(full.engine.run_pilot.__globals__, full.engine.__dict__)
        self.assertEqual(Path(full.engine.__file__).resolve(), filename.resolve())
        for name in ("run_enterprise_candidate_gate.py", "run_enterprise_candidate_gate_abs.py",
                     "memory_modules/enterprise_candidate_gate_v8.py"):
            self.assertIn(name, full.engine.METHOD_FILES)


if __name__ == "__main__":
    unittest.main()
