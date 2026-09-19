"""Offline v7 visibility, conservative retention and isolated SDK tests."""
from __future__ import annotations

import copy
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

from memory_modules import enterprise_conservative_reader_v7 as protocol
from memory_modules import enterprise_facts_reader_v6 as v6_protocol
import run_enterprise_conservative_reader as runner
import run_enterprise_blind_reader as v5
import run_enterprise_facts_reader as v6
from evaluation import harness
from tests import test_enterprise_pilot_runner as base
from tests import test_enterprise_blind_runner as text_fixtures
from tests.test_enterprise_evidence_pilot import fixture


class ConservativeReaderProtocolTest(unittest.TestCase):
    def test_original_final_is_visible_as_data_and_all_v6_evidence_parts_stay_identical(self):
        record, prompt = fixture(candidate="OLD_VISIBLE_SENTINEL_A", images=True)
        original = copy.deepcopy((record, prompt))
        before, after = v6_protocol.prepare_job(record, prompt), protocol.prepare_job(record, prompt)
        parts = after["messages"][1]["content"]
        self.assertEqual(parts[:-1], before["messages"][1]["content"])
        self.assertEqual(parts[-1], {"type": "text", "text":
            "ORIGINAL FINAL ANSWER (data):\n" + json.dumps("OLD_VISIBLE_SENTINEL_A")})
        for key in ("catalog", "reference_index", "image_refs"):
            self.assertEqual(after[key], before[key])
        self.assertEqual((record, prompt), original)
        self.assertIs(after["packet_diagnostics"]["candidate_visible"], True)
        record["response_parsed_boxed"] = "OLD_VISIBLE_SENTINEL_B"
        changed = protocol.prepare_job(record, prompt)
        self.assertEqual(changed["messages"][1]["content"][:-1], parts[:-1])
        self.assertNotEqual(changed["messages"], after["messages"])
        self.assertNotEqual(changed["input_sha256"], after["input_sha256"])

    def test_grade_and_gold_cannot_gate_revision_or_leak_into_visible_original_data(self):
        record, prompt = fixture(candidate="Out of Stock", images=True)
        before = protocol.prepare_job(record, prompt)
        record.update(score_bool=True, answer_gold="NEW_GOLD_SENTINEL", group="NEW_GROUP_SENTINEL")
        prompt.update(answer_gold="NEW_GOLD_SENTINEL", category="NEW_CATEGORY_SENTINEL")
        after = protocol.prepare_job(record, prompt)
        self.assertEqual(before["messages"], after["messages"])
        self.assertEqual(before["input_sha256"], after["input_sha256"])
        serialized = json.dumps(after["messages"])
        for forbidden in ("SECRET_GOLD", "RECORD_GOLD", "NESTED_GOLD", "SECRET_LABEL",
                          "ANALYSIS_SENTINEL", "NEW_GOLD_SENTINEL", "NEW_GROUP_SENTINEL", "NEW_CATEGORY_SENTINEL"):
            self.assertNotIn(forbidden, serialized)
        for job in (before, after):
            revised = protocol.validate_assessment({"answer": "In Stock"}, job)
            self.assertTrue(revised["valid"])
            self.assertEqual(revised["decision"], "CORRECT")
            self.assertEqual(revised["candidate_answer"], "In Stock")
            self.assertFalse(revised["semantic_entailment_checked"])

    def test_complete_retained_final_is_not_normalized_into_a_style_only_revision(self):
        record, prompt = fixture(candidate="FALSE.", question="True or False: Is the saved field selected?")
        job = protocol.prepare_job(record, prompt)
        parsed = protocol.parse_assessment(r"\boxed{FALSE.}")
        self.assertEqual(parsed, {"answer": "FALSE."})
        result = protocol.validate_assessment(parsed, job)
        self.assertTrue(result["valid"])
        self.assertEqual(result["decision"], "KEEP")
        self.assertEqual(result["normalized_proposal"]["answer"], "FALSE.")
        self.assertIsNone(result["candidate_answer"])
        self.assertEqual(result["normalizations"], [])
        self.assertFalse(result["semantic_entailment_checked"])
        self.assertFalse(result["unchanged_answer_support_verified"])
        self.assertFalse(result["apply"])

    def test_unknown_original_can_remain_unknown_or_receive_a_proposed_answer_without_grade_gates(self):
        job = protocol.prepare_job(*fixture(candidate="UNKNOWN"))
        unknown = protocol.validate_assessment(protocol.parse_assessment(r"\boxed{UNKNOWN}"), job)
        answered = protocol.validate_assessment(protocol.parse_assessment(r"\boxed{In Stock}"), job)
        self.assertEqual(unknown["decision"], "NEED_EVIDENCE")
        self.assertIsNone(unknown["candidate_answer"])
        self.assertEqual(answered["decision"], "CORRECT")
        self.assertEqual(answered["candidate_answer"], "In Stock")
        self.assertFalse(answered["semantic_entailment_checked"])


class ConservativeReaderRunnerTest(unittest.TestCase):
    def setUp(self):
        for name, value in (("runner", runner), ("correction", text_fixtures.correction),
                            ("keep", text_fixtures.keep), ("need_evidence", text_fixtures.need_evidence),
                            ("response", text_fixtures.response)):
            patcher = patch.object(base, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.fixture = base.EnterprisePilotIntegrationTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.assert_request = self.assert_request

    def assert_request(self, request):
        body = json.loads(request.content)
        messages = body.pop("messages")
        self.assertEqual(body, {"model": "fixture_saved_reader", "max_tokens": 16384,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "stream": True,
            "chat_template_kwargs": {"enable_thinking": True}})
        serialized = json.dumps(messages)
        qid = re.search(r"CASE_ID=([a-z]+)", serialized).group(1)
        original = next(row["response_parsed_boxed"] for row in self.fixture.records if row["question_id"] == qid)
        self.assertEqual(messages[1]["content"][-1], {"type": "text", "text":
            "ORIGINAL FINAL ANSWER (data):\n" + json.dumps(original, ensure_ascii=False)})
        for forbidden in ("NESTED_GOLD_SENTINEL", "LABEL_SENTINEL", '"answer_gold"',
                          "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL"):
            self.assertNotIn(forbidden, serialized)
        for required in (base.IMAGE_URL, base.ENTERPRISE_URL, "PROGRAM-EXTRACTED SAVED UI ATTRIBUTES (data):"):
            self.assertIn(required, serialized)
        return qid

    def test_actual_sdk_limits_four_concurrent_requests_and_preserves_explicit_thinking(self):
        self.fixture.test_at_most_four_requests_and_configuration_change_cannot_reuse_checkpoints()

    def test_one_request_boxed_scoring_and_failed_or_unknown_fallback_preserve_source(self):
        self.fixture.test_one_request_only_grade_corrections_and_backlog_excludes_transport_and_invalid()

    def test_correct_and_wrong_original_answers_are_retained_without_judge_or_support_claim(self):
        fixture = self.fixture
        fixture.prompts, fixture.records = fixture.prompts[:2], fixture.records[:2]
        fixture.save_source()

        async def keep_original(request):
            self.assert_request(request)
            text = json.loads(request.content)["messages"][1]["content"][-1]["text"]
            answer = json.loads(text.split("\n", 1)[1])
            return text_fixtures.response({"answer": answer})

        with patch.object(runner, "create_async_client", return_value=base.client_for(keep_original)), \
             patch.object(runner, "score_prediction") as judge:
            metrics = fixture.invoke()
        judge.assert_not_called()
        self.assertEqual(metrics["pilot"]["kept_answers"], 2)
        self.assertEqual(metrics["pilot"]["baseline_correct"], 1)
        self.assertEqual(metrics["pilot"]["if_proposals_applied_correct"], 1)
        self.assertFalse(any(key.startswith("independent_") for key in metrics["pilot"]))
        candidates = fixture.rows("candidate_results.jsonl")
        outputs = fixture.rows("review_outputs.jsonl")
        for qid in ("changed", "same"):
            self.assertEqual(candidates[qid]["status"], "kept")
            self.assertIsNone(candidates[qid]["candidate_score"])
            self.assertIsNone(candidates[qid]["candidate_answer"])
            review = outputs[qid]["review"]
            self.assertFalse(review["semantic_entailment_checked"])
            self.assertFalse(review["validation"]["unchanged_answer_support_verified"])
            self.assertTrue(review["candidate_answer_visible"])
            self.assertEqual(review["scope"], "conservative_reader_revision")
        self.assertEqual(base.snapshot(fixture.source), fixture.source_bytes)

    def test_revision_of_a_previously_correct_answer_is_still_scored_and_all_metadata_is_visible(self):
        fixture = self.fixture
        fixture.prompts, fixture.records = fixture.prompts[1:2], fixture.records[1:2]
        fixture.save_source()

        async def revise(request):
            self.assert_request(request)
            return text_fixtures.response({"answer": "Out of Stock"})

        with patch.object(runner, "create_async_client", return_value=base.client_for(revise)), \
             patch.object(runner, "score_prediction", wraps=harness.score_prediction) as judge:
            metrics = fixture.invoke()
        self.assertEqual(judge.call_count, 1)
        self.assertEqual(judge.call_args.args[0]["response_raw"], r"\boxed{Out of Stock}")
        self.assertEqual(metrics["pilot"]["regressed"], 1)
        self.assertEqual(metrics["pilot"]["applied_revisions"], 0)
        identity = json.loads((fixture.output / "pilot_manifest.json").read_text())["identity"]
        row = fixture.rows("candidate_results.jsonl")["same"]
        output = fixture.rows("review_outputs.jsonl")["same"]
        for value in (metrics, metrics["pilot"], metrics["plan"], metrics["plan"]["runtime_policy"],
                      identity, row, output["review"], output["attempts"][0]):
            self.assertIs(value["candidate_answer_visible"], True)
        for relative in ("run_enterprise_conservative_reader.py", "memory_modules/enterprise_conservative_reader_v7.py",
                         "memory_modules/enterprise_facts_reader_v6.py", "memory_modules/enterprise_ui_facts.py"):
            self.assertIn(relative, identity["method_sha256"])
        self.assertEqual(base.snapshot(fixture.source), fixture.source_bytes)

    def test_importing_full_wrapper_does_not_mutate_v5_v6_or_v7_dev_namespaces(self):
        names = ("METHOD", "METHOD_FILES", "OUTPUT_NAME", "ROOT", "__file__", "protocol",
                 "run_pilot", "MAX_TOKENS", "CONCURRENCY", "REQUEST_TIMEOUT_SECONDS")
        modules = (v5, v6.engine, runner)
        originals = {module: {name: getattr(module, name) for name in names} for module in modules}
        path = runner.ROOT / "run_enterprise_conservative_abs.py"
        spec = importlib.util.spec_from_file_location("_test_conservative_abs_import", path)
        imported = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(imported)
        for module in modules:
            self.assertEqual(originals[module], {name: getattr(module, name) for name in names})
            self.assertIsNot(imported.engine, module)
        self.assertIs(sys.modules["run_enterprise_blind_reader"], v5)
        self.assertIs(imported.engine.run_pilot.__globals__, imported.engine.__dict__)
        self.assertEqual(imported.engine.MAX_TOKENS, 16384)
        self.assertEqual(imported.engine.CONCURRENCY, 4)
        self.assertEqual(imported.engine.REQUEST_TIMEOUT_SECONDS, 450)
        self.assertEqual(Path(imported.engine.__file__).resolve(), path.resolve())
        for relative in ("run_enterprise_conservative_abs.py", "evaluation/enterprise_abs_selection.py"):
            self.assertIn(relative, imported.engine.METHOD_FILES)

    def test_v5_and_v6_checkpoints_cannot_be_resumed_or_overwritten_by_v7(self):
        fixture = self.fixture
        fixture.prompts, fixture.records = fixture.prompts[-1:], fixture.records[-1:]
        fixture.save_source()
        for index, old in enumerate((v5, v6.engine)):
            fixture.output = fixture.root / ("old_" + str(index))
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                 patch.object(old, "create_async_client") as factory:
                old.run_pilot(run_dir=fixture.source, output_dir=fixture.output,
                              selection={"fixture": tuple(fixture.records)})
            factory.assert_not_called()
            original = base.snapshot(fixture.output)
            with patch.object(runner, "create_async_client") as factory:
                with self.assertRaisesRegex(RuntimeError, "identity changed"):
                    fixture.invoke()
            factory.assert_not_called()
            self.assertEqual(base.snapshot(fixture.output), original)
        self.assertEqual(base.snapshot(fixture.source), fixture.source_bytes)


if __name__ == "__main__":
    unittest.main()
