"""Blind Reader integration over the real SDK and in-memory SSE transport."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

import httpx

import run_enterprise_blind_reader as runner
import run_enterprise_evidence_pilot as v1
from evaluation.prompt_checkpoints import payload_sha256
from tests import test_enterprise_pilot_runner as base


def correction():
    return {"answer": "In Stock"}


def keep():
    # The model does not know whether this agrees with the old answer.
    return {"answer": "In Stock"}


def need_evidence():
    return {"answer": "UNKNOWN"}


def response(proposal=None, *, finish="stop", done=True):
    """Emit final text, not the JSON contract of the frozen older drivers."""
    proposal = correction() if proposal is None else proposal
    if isinstance(proposal, str):
        text = proposal
    elif proposal.get("refs") == ["S2.O999"]:
        # The inherited invalid fixture used a forged citation. Blind answering
        # has no citation claim, so exercise ambiguous multiple final answers.
        text = r"\boxed{In Stock} \boxed{Out of Stock}"
    else:
        # Also supports the inherited task-only workflow fixture's final answer.
        text = "\\boxed{" + proposal["answer"] + "}"
    body = base.frame({"choices": [{"index": 0,
        "delta": {"reasoning_content": "PRIVATE_REASONING_SENTINEL"}, "finish_reason": None}]})
    body += base.frame({"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]})
    body += base.frame({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    body += base.frame({"choices": [], "usage": base.USAGE})
    if done:
        body += b"data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


class EnterpriseBlindRunnerIntegrationTest(base.EnterprisePilotIntegrationTest):
    """Keep the eight established deadline/concurrency/scoring/resume checks."""

    def setUp(self):
        for name, value in (("runner", runner), ("correction", correction), ("keep", keep),
                            ("need_evidence", need_evidence), ("response", response)):
            patcher = patch.object(base, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        super().setUp()

    def assert_request(self, request):
        body = json.loads(request.content)
        messages = body.pop("messages")
        self.assertEqual(body, {"model": "fixture_saved_reader", "max_tokens": 32768,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "stream": True,
            "chat_template_kwargs": {"enable_thinking": True}})
        serialized = json.dumps(messages)
        qid = re.search(r"CASE_ID=([a-z]+)", serialized).group(1)
        for forbidden in ("NESTED_GOLD_SENTINEL", "LABEL_SENTINEL", '"answer_gold"',
                          "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL",
                          "ORIGINAL FINAL ANSWER (data)"):
            self.assertNotIn(forbidden, serialized)
        for required in (base.IMAGE_URL, base.ENTERPRISE_URL, "S2.O3", "In Stock"):
            self.assertIn(required, serialized)
        return qid

    def test_actual_sdk_request_is_identical_when_only_the_old_answer_changes(self):
        self.prompts, self.records = self.prompts[:1], self.records[:1]
        captured = []

        async def reply(request):
            self.assert_request(request)
            captured.append(json.loads(request.content))
            return response()

        inputs = []
        for suffix in ("A", "B"):
            self.records[0]["response_parsed_boxed"] = "HIDDEN_OLD_FINAL_" + suffix
            self.save_source()
            self.output = self.root / ("blind_" + suffix)
            with patch.object(runner, "create_async_client", return_value=base.client_for(reply)):
                self.invoke()
            event = json.loads(next(self.output.rglob("attempt_*.json")).read_text())
            inputs.append(event["input_sha256"])
            self.assertEqual(event["expected_request_json_sha256"], payload_sha256(captured[-1]))
            self.assertNotIn("HIDDEN_OLD_FINAL_", json.dumps(captured[-1]))
            self.assertEqual(base.snapshot(self.source), self.source_bytes)
        self.assertEqual(captured[0], captured[1])
        self.assertNotEqual(inputs[0], inputs[1])

    def test_complete_boxed_explanation_alone_is_sent_to_the_existing_judge(self):
        self.prompts, self.records = self.prompts[:1], self.records[:1]
        self.save_source()
        answer = "The record is an empty draft; no completed onboarding workflow is shown."

        async def reply(request):
            self.assert_request(request)
            return response("DISCARDED_PREFIX_SENTINEL \\boxed{" + answer + "}")

        with patch.object(runner, "create_async_client", return_value=base.client_for(reply)), \
             patch.object(runner, "score_prediction", return_value=(True, {})) as judge:
            metrics = self.invoke()
        self.assertEqual(judge.call_count, 1)
        request = judge.call_args.args[0]
        self.assertEqual(request["response_raw"], "\\boxed{" + answer + "}")
        self.assertEqual(request["response_parsed_boxed"], answer)
        self.assertNotIn("DISCARDED_PREFIX_SENTINEL", json.dumps(request))
        for field in ("old_quote", "baseline_answer", "proposal", "condition", "refs"):
            self.assertNotIn(field, request)
        review = self.rows("review_outputs.jsonl")["changed"]["review"]
        self.assertFalse(review["semantic_entailment_checked"])
        self.assertFalse(review["candidate_answer_visible"])
        self.assertFalse(review["candidate_applied"])
        self.assertFalse(review["validation"]["claim_references_checked"])
        self.assertEqual(metrics["pilot"]["applied_revisions"], 0)
        self.assertEqual(base.snapshot(self.source), self.source_bytes)

    def test_plan_and_resume_identity_disclose_blindness_and_no_citation_claim(self):
        self.prompts, self.records = self.prompts[-1:], self.records[-1:]
        self.save_source()
        with patch.object(runner, "create_async_client") as factory, \
             patch.object(runner, "score_prediction") as judge:
            plan = self.invoke(dry_run=True)
            self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        identity = json.loads((self.output / "pilot_manifest.json").read_text())["identity"]
        for container in (plan, identity):
            self.assertIs(container["candidate_answer_visible"], False)
            self.assertEqual(container["provenance_policy"], "program_owned_packet_provenance")
            self.assertEqual(container["citation_policy"], "no_model_citation_claim")
            self.assertEqual(container["runtime_policy"]["scope"], "blind_reader_answering")
            self.assertEqual(container["runtime_policy"]["transport_attempts_per_invocation"], 1)
        self.assertEqual(plan["runtime_policy"]["request_timeout_seconds"], 450)
        self.assertEqual(plan["runtime_policy"]["max_completion_tokens"], 32768)
        for relative in ("run_enterprise_blind_reader.py", "memory_modules/enterprise_blind_reader_v5.py"):
            self.assertIn(relative, identity["method_sha256"])

    def test_blind_driver_cannot_reuse_or_overwrite_frozen_v1_checkpoints(self):
        self.prompts, self.records = self.prompts[-1:], self.records[-1:]
        self.save_source()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(v1, "create_async_client") as factory:
            v1.run_pilot(run_dir=self.source, output_dir=self.output,
                         selection={"fixture": tuple(self.records)})
        factory.assert_not_called()
        before = base.snapshot(self.output)
        with patch.object(runner, "create_async_client") as factory, \
             patch.object(runner, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertEqual(base.snapshot(self.output), before)
        self.assertEqual(base.snapshot(self.source), self.source_bytes)

    def test_loading_abs_wrapper_does_not_mutate_the_blind_or_frozen_v1_driver(self):
        names = ("METHOD", "METHOD_FILES", "OUTPUT_NAME", "ROOT", "__file__", "protocol",
                 "run_pilot", "MAX_TOKENS", "CONCURRENCY", "REQUEST_TIMEOUT_SECONDS")
        before = {module: {name: getattr(module, name) for name in names} for module in (v1, runner)}
        path = runner.ROOT / "run_enterprise_blind_abs.py"
        spec = importlib.util.spec_from_file_location("_test_blind_abs_import", path)
        wrapper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrapper)
        for module in (v1, runner):
            self.assertEqual(before[module], {name: getattr(module, name) for name in names})
            self.assertIsNot(wrapper.engine, module)
        self.assertIs(sys.modules["run_enterprise_evidence_pilot"], v1)
        self.assertIs(sys.modules["run_enterprise_blind_reader"], runner)
        self.assertIs(wrapper.engine.run_pilot.__globals__, wrapper.engine.__dict__)
        self.assertIs(wrapper.engine.protocol, runner.protocol)
        self.assertEqual(wrapper.engine.MAX_TOKENS, 32768)
        self.assertEqual(wrapper.engine.CONCURRENCY, 4)
        self.assertEqual(wrapper.engine.REQUEST_TIMEOUT_SECONDS, 450)
        self.assertEqual(Path(wrapper.engine.__file__).resolve(), path.resolve())
        for relative in ("run_enterprise_blind_abs.py", "evaluation/enterprise_abs_selection.py"):
            self.assertIn(relative, wrapper.engine.METHOD_FILES)


class BlindReaderMetricsTest(unittest.TestCase):
    def test_independent_answering_does_not_inherit_correct_baselines_for_unanswered_cases(self):
        specs = (
            ("improved", False, True, "correction_proposed", "improved"),
            ("regressed", True, False, "correction_proposed", "regressed"),
            ("same_good", True, None, "unchanged_proposal", "unchanged_proposal"),
            ("same_bad", False, None, "unchanged_proposal", "unchanged_proposal"),
            ("unknown", True, None, "needs_evidence", "not_proposed"),
            ("failed", True, None, "review_failed", "not_proposed"),
            ("invalid", True, None, "invalid_review", "not_proposed"),
            ("skip", True, None, "no_saved_sources", "not_proposed"),
        )
        rows = [{"question_id": qid, "baseline_score": baseline,
                 "candidate_score": candidate, "status": status, "outcome": outcome}
                for qid, baseline, candidate, status, outcome in specs]
        result = runner.summarize_rows(rows)
        self.assertEqual(result["selected_questions"], 8)
        self.assertEqual(result["baseline_correct"], 6)
        self.assertEqual(result["if_proposals_applied_correct"], 6)
        self.assertEqual(result["if_proposals_applied_accuracy"], 0.75)
        self.assertEqual(result["independent_answered"], 4)
        self.assertEqual(result["independent_correct"], 2)
        self.assertEqual(result["independent_accuracy_on_answered"], 0.5)
        self.assertEqual(result["independent_full_set_accuracy_unanswered_zero"], 0.25)
        unanswered = runner.summarize_rows(rows[4:])
        self.assertEqual(unanswered["baseline_correct"], 4)
        self.assertEqual(unanswered["independent_answered"], 0)
        self.assertEqual(unanswered["independent_correct"], 0)
        self.assertIsNone(unanswered["independent_accuracy_on_answered"])
        self.assertEqual(unanswered["independent_full_set_accuracy_unanswered_zero"], 0.0)
        empty = runner.summarize_rows([])
        self.assertIsNone(empty["independent_accuracy_on_answered"])
        self.assertIsNone(empty["independent_full_set_accuracy_unanswered_zero"])


if __name__ == "__main__":
    unittest.main()
