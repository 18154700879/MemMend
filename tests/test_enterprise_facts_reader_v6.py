"""Focused offline checks for v6 facts injection and isolated SDK drivers."""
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

from memory_modules import enterprise_blind_reader_v5 as v5_protocol
from memory_modules import enterprise_facts_reader_v6 as protocol
import run_enterprise_blind_reader as v5
import run_enterprise_facts_reader as wrapper
from tests import test_enterprise_pilot_runner as base
from tests import test_enterprise_blind_runner as blind_fixtures
from tests.test_enterprise_evidence_pilot import fixture


class FactsReaderInputTest(unittest.TestCase):
    def test_facts_are_added_without_changing_existing_sources_images_or_bindings(self):
        record, prompt = fixture(images=True)
        original = copy.deepcopy((record, prompt))
        before, after = v5_protocol.prepare_job(record, prompt), protocol.prepare_job(record, prompt)
        content = after["messages"][1]["content"]
        self.assertTrue(content[0]["text"].startswith("PROGRAM-EXTRACTED SAVED UI ATTRIBUTES (data):\n"))
        self.assertIsInstance(json.loads(content[0]["text"].split("\n", 1)[1]), dict)
        self.assertEqual(content[1:], before["messages"][1]["content"])
        for key in ("catalog", "reference_index", "image_refs"):
            self.assertEqual(after[key], before[key])
        self.assertNotEqual(after["input_sha256"], before["input_sha256"])
        self.assertEqual((record, prompt), original)
        self.assertFalse(after["packet_diagnostics"]["candidate_visible"])
        self.assertTrue(after["packet_diagnostics"]["original_sources_preserved"])

    def test_old_answer_changes_only_comparison_identity_and_gold_never_enters_facts(self):
        record, prompt = fixture(candidate="OLD_FINAL_SENTINEL_A", images=True)
        before = protocol.prepare_job(record, prompt)
        record["response_parsed_boxed"] = "OLD_FINAL_SENTINEL_B"
        changed = protocol.prepare_job(record, prompt)
        self.assertEqual(before["messages"], changed["messages"])
        self.assertNotEqual(before["input_sha256"], changed["input_sha256"])
        serialized = json.dumps(changed["messages"])
        for forbidden in ("OLD_FINAL_SENTINEL", "SECRET_GOLD", "RECORD_GOLD", "NESTED_GOLD",
                          "SECRET_LABEL", "ANALYSIS_SENTINEL", "ORIGINAL FINAL ANSWER (data)"):
            self.assertNotIn(forbidden, serialized)
        record.update(score_bool=True, answer_gold="NEW_GOLD_SENTINEL", group="NEW_GROUP_SENTINEL")
        prompt.update(answer_gold="NEW_GOLD_SENTINEL", category="NEW_CATEGORY_SENTINEL")
        metadata_changed = protocol.prepare_job(record, prompt)
        self.assertEqual(metadata_changed["messages"], changed["messages"])
        self.assertEqual(metadata_changed["input_sha256"], changed["input_sha256"])

    def test_missing_saved_image_still_fails_closed_and_final_answer_contract_is_inherited(self):
        record, prompt = fixture(images=True)
        parts = prompt["messages"][1]["content"]
        parts.pop(next(i for i, part in enumerate(parts) if part["type"] == "image_url"))
        self.assertIsNotNone(protocol.prepare_job(record, prompt)["skip_status"])
        self.assertIs(protocol.parse_assessment, v5_protocol.parse_assessment)
        self.assertIs(protocol.validate_assessment, v5_protocol.validate_assessment)


class FactsReaderRunnerTest(unittest.TestCase):
    def setUp(self):
        for name, value in (("runner", wrapper.engine), ("correction", blind_fixtures.correction),
                            ("keep", blind_fixtures.keep), ("need_evidence", blind_fixtures.need_evidence),
                            ("response", blind_fixtures.response)):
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
        for forbidden in ("NESTED_GOLD_SENTINEL", "LABEL_SENTINEL", '"answer_gold"',
                          "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL", "ORIGINAL FINAL ANSWER (data)"):
            self.assertNotIn(forbidden, serialized)
        for required in (base.IMAGE_URL, base.ENTERPRISE_URL, "S2.O3", "In Stock",
                         "PROGRAM-EXTRACTED SAVED UI ATTRIBUTES (data):"):
            self.assertIn(required, serialized)
        return re.search(r"CASE_ID=([a-z]+)", serialized).group(1)

    def test_actual_sdk_limits_four_concurrent_requests_and_rejects_changed_configuration(self):
        self.fixture.test_at_most_four_requests_and_configuration_change_cannot_reuse_checkpoints()

    def test_actual_sdk_boxed_answer_scoring_and_resume_preserve_source_results(self):
        self.fixture.test_one_request_only_grade_corrections_and_backlog_excludes_transport_and_invalid()

    def test_actual_sdk_message_and_facts_are_identical_for_different_old_answers(self):
        fixture = self.fixture
        fixture.prompts, fixture.records = fixture.prompts[:1], fixture.records[:1]
        captured = []

        async def reply(request):
            self.assert_request(request)
            captured.append(json.loads(request.content))
            return blind_fixtures.response()

        for suffix in ("A", "B"):
            fixture.records[0]["response_parsed_boxed"] = "OLD_HIDDEN_SENTINEL_" + suffix
            fixture.save_source()
            fixture.output = fixture.root / ("facts_" + suffix)
            with patch.object(wrapper.engine, "create_async_client", return_value=base.client_for(reply)):
                fixture.invoke()
            self.assertNotIn("OLD_HIDDEN_SENTINEL", json.dumps(captured[-1]))
            self.assertEqual(base.snapshot(fixture.source), fixture.source_bytes)
        self.assertEqual(captured[0], captured[1])

    def test_dev_and_full_wrappers_keep_v5_namespace_and_method_unchanged(self):
        names = ("METHOD", "METHOD_FILES", "OUTPUT_NAME", "ROOT", "__file__", "protocol",
                 "run_pilot", "MAX_TOKENS", "CONCURRENCY", "REQUEST_TIMEOUT_SECONDS")
        before = {name: getattr(v5, name) for name in names}
        for filename in ("run_enterprise_facts_reader.py", "run_enterprise_facts_abs.py"):
            path = v5.ROOT / filename
            spec = importlib.util.spec_from_file_location("_v6_audit_" + path.stem, path)
            imported = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(imported)
            self.assertEqual(before, {name: getattr(v5, name) for name in names})
            self.assertIs(sys.modules["run_enterprise_blind_reader"], v5)
            self.assertIsNot(imported.engine, v5)
            self.assertIs(imported.engine.run_pilot.__globals__, imported.engine.__dict__)
            self.assertIs(imported.engine.protocol, protocol)
            self.assertEqual(imported.engine.MAX_TOKENS, 16384)
            self.assertEqual(imported.engine.CONCURRENCY, 4)
            self.assertEqual(imported.engine.REQUEST_TIMEOUT_SECONDS, 450)
            self.assertEqual(Path(imported.engine.__file__).resolve(), path.resolve())
            for relative in (filename, "memory_modules/enterprise_facts_reader_v6.py",
                             "memory_modules/enterprise_ui_facts.py"):
                self.assertIn(relative, imported.engine.METHOD_FILES)

    def test_v6_cannot_reuse_or_overwrite_v5_checkpoints(self):
        fixture = self.fixture
        fixture.prompts, fixture.records = fixture.prompts[-1:], fixture.records[-1:]
        fixture.save_source()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(v5, "create_async_client") as factory:
            v5.run_pilot(run_dir=fixture.source, output_dir=fixture.output,
                         selection={"fixture": tuple(fixture.records)})
        factory.assert_not_called()
        previous = base.snapshot(fixture.output)
        with patch.object(wrapper.engine, "create_async_client") as factory:
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                fixture.invoke()
        factory.assert_not_called()
        self.assertEqual(base.snapshot(fixture.output), previous)
        self.assertEqual(base.snapshot(fixture.source), fixture.source_bytes)


if __name__ == "__main__":
    unittest.main()
