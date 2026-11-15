"""V4 cohort launcher integration using the real SDK over an in-memory SSE mock."""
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

import run_enterprise_abs_review as wrapper
import run_enterprise_evidence_pilot as v1
from tests import test_enterprise_pilot_runner as base


runner = wrapper.engine
_fixture_response = base.response


def correction():
    return {"scope": "matched", "verdict": "ANSWER_ERROR",
            "finding": "The saved selected stock status is In Stock, not the original Out of Stock.",
            "refs": ["S2"], "answer": "In Stock"}


def keep():
    return {"scope": "matched", "verdict": "SUPPORTED",
            "finding": "The selected stock status matches the old final answer.",
            "refs": ["S2"], "answer": None}


def need_evidence():
    return {"scope": "missing", "verdict": "EVIDENCE_GAP",
            "finding": "The state after the requested operation is missing.",
            "refs": ["S2"], "answer": None}


def response(proposal=None, *, finish="stop", done=True):
    proposal = correction() if proposal is None else proposal
    if "decision" in proposal:
        # The inherited task-only test embeds its legacy fixture directly.
        if proposal["decision"] != "CORRECT":
            raise AssertionError("Unexpected legacy fixture")
        proposal = {"scope": "matched", "verdict": "ANSWER_ERROR",
                    "finding": proposal["reason"], "refs": proposal["refs"],
                    "answer": proposal["answer"]}
    return _fixture_response(proposal, finish=finish, done=done)


class EnterpriseAbsRunnerIntegrationTest(base.EnterprisePilotIntegrationTest):
    """Inherit the frozen eight transport, deadline, scoring and resume checks."""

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
                          "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL"):
            self.assertNotIn(forbidden, serialized)
        for required in (base.IMAGE_URL, base.ENTERPRISE_URL, "S2.O3", "In Stock",
                         "PROGRAM-OWNED WHOLE-SOURCE REFERENCE INVENTORY"):
            self.assertIn(required, serialized)
        return qid

    def _empty_only(self):
        self.prompts, self.records = self.prompts[-1:], self.records[-1:]
        self.save_source()

    def _run_v1(self, output):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(v1, "create_async_client") as factory, \
             patch.object(v1, "score_prediction") as judge:
            metrics = v1.run_pilot(run_dir=self.source, output_dir=output,
                                  selection={"fixture": tuple(self.records)})
        factory.assert_not_called()
        judge.assert_not_called()
        return metrics

    def test_loading_wrapper_preserves_v1_namespace_and_fingerprint(self):
        self._empty_only()
        baseline_output = self.root / "v1_baseline"
        before = self._run_v1(baseline_output)
        manifest_before = json.loads((baseline_output / "pilot_manifest.json").read_text())
        namespace = {name: getattr(v1, name) for name in (
            "METHOD", "METHOD_FILES", "OUTPUT_NAME", "ROOT", "__file__", "protocol", "run_pilot",
            "bootstrap", "CONCURRENCY", "MAX_TOKENS", "REQUEST_TIMEOUT_SECONDS")}
        wrapper_path = Path(wrapper.__file__).resolve()
        spec = importlib.util.spec_from_file_location("_enterprise_abs_import_audit", wrapper_path)
        imported = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(imported)
        self.assertIs(sys.modules["run_enterprise_evidence_pilot"], v1)
        self.assertIsNot(imported.engine, v1)
        self.assertIs(v1.run_pilot.__globals__, v1.__dict__)
        self.assertIs(imported.engine.run_pilot.__globals__, imported.engine.__dict__)
        self.assertEqual(namespace, {name: getattr(v1, name) for name in namespace})
        self.assertNotEqual(imported.engine.METHOD, v1.METHOD)
        self.assertNotEqual(imported.engine.OUTPUT_NAME, v1.OUTPUT_NAME)
        self.assertIsNot(imported.engine.protocol, v1.protocol)
        self.assertEqual(Path(imported.engine.__file__).resolve(), wrapper_path)
        self.assertEqual(imported.engine.MAX_TOKENS, 32768)
        self.assertEqual(imported.engine.CONCURRENCY, 4)
        self.assertEqual(imported.engine.REQUEST_TIMEOUT_SECONDS, 450)
        after = self._run_v1(baseline_output)
        manifest_after = json.loads((baseline_output / "pilot_manifest.json").read_text())
        self.assertEqual(before["run_fingerprint"], after["run_fingerprint"])
        self.assertEqual(manifest_before["identity"], manifest_after["identity"])
        self.assertEqual(base.snapshot(self.source), self.source_bytes)

    def test_protocol_launcher_selection_and_source_hashes_protect_resume_identity(self):
        self._empty_only()
        with patch.object(runner, "create_async_client") as factory:
            self.invoke()
        factory.assert_not_called()
        manifest = json.loads((self.output / "pilot_manifest.json").read_text())
        identity = manifest["identity"]
        method_files = ("run_enterprise_evidence_pilot.py", "run_enterprise_abs_review.py",
                        "evaluation/enterprise_abs_selection.py", "memory_modules/enterprise_evidence_review_v4.py")
        self.assertTrue(set(method_files).issubset(identity["method_sha256"]))
        self.assertEqual(identity["method"], runner.protocol.METHOD)
        self.assertEqual(identity["launcher_sha256"], runner.file_sha256(Path(wrapper.__file__)))
        self.assertEqual(identity["candidate_application"], "disabled")
        self.assertEqual(identity["runtime_policy"]["max_completion_tokens"], 32768)
        self.assertEqual(identity["runtime_policy"]["concurrency"], 4)
        self.assertEqual(identity["runtime_policy"]["request_timeout_seconds"], 450)
        original_hash = runner.file_sha256
        targets = [runner.ROOT / relative for relative in method_files]
        targets += [self.source / "per_question.jsonl", self.source / "prompt_rows.jsonl", self.source / "run_args.json"]
        for target in targets:
            target = target.resolve()

            def changed_hash(path, *, target=target):
                return "f" * 64 if Path(path).resolve() == target else original_hash(path)

            with self.subTest(changed=target.name), \
                 patch.object(runner, "file_sha256", side_effect=changed_hash), \
                 patch.object(runner, "create_async_client") as factory:
                with self.assertRaisesRegex(RuntimeError, "identity changed"):
                    self.invoke()
            factory.assert_not_called()
        self.assertEqual(base.snapshot(self.source), self.source_bytes)

    def test_v4_cannot_resume_or_overwrite_v1_results(self):
        self._empty_only()
        self._run_v1(self.output)
        before = base.snapshot(self.output)
        with patch.object(runner, "create_async_client") as factory, \
             patch.object(runner, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertEqual(base.snapshot(self.output), before)
        self.assertEqual(base.snapshot(self.source), self.source_bytes)

    def test_missing_scope_suppresses_complete_error_answer_before_scoring(self):
        self.prompts, self.records = self.prompts[:1], self.records[:1]
        self.save_source()
        calls = []

        async def mismatched(request):
            calls.append(self.assert_request(request))
            return response({**correction(), "scope": "missing", "verdict": "PREMISE_ERROR"})

        with patch.object(runner, "create_async_client", return_value=base.client_for(mismatched)), \
             patch.object(runner, "score_prediction") as judge:
            metrics = self.invoke()
        judge.assert_not_called()
        self.assertEqual(calls, ["changed"])
        self.assertEqual(metrics["pilot"]["proposed_corrections"], 0)
        self.assertEqual(metrics["pilot"]["scored_candidates"], 0)
        self.assertEqual(metrics["pilot"]["applied_revisions"], 0)
        candidate = self.rows("candidate_results.jsonl")["changed"]
        self.assertIsNone(candidate["candidate_score"])
        self.assertFalse(candidate["candidate_applied"])
        review = self.rows("review_outputs.jsonl")["changed"]["review"]
        self.assertEqual(review["status"], "needs_evidence")
        self.assertEqual(review["proposal"]["verdict"], "PREMISE_ERROR")
        self.assertEqual(review["proposal"]["answer"], "In Stock")
        self.assertIsNone(review["candidate_answer"])
        self.assertIn("scope_overrode_verdict", review["validation"]["normalizations"])
        self.assertIn("scope_suppressed_candidate_answer", review["validation"]["normalizations"])
        self.assertEqual(set(self.rows("retrieval_backlog.jsonl")), {"changed"})
        self.assertEqual(base.snapshot(self.source), self.source_bytes)
        self.assertFalse((self.output / "per_question.jsonl").exists())

    def test_outer_metadata_mismatch_stops_before_selection_or_engine(self):
        with patch.object(wrapper.selection, "validate_source_metadata",
                          side_effect=RuntimeError("fixture metadata mismatch")) as metadata, \
             patch.object(wrapper.selection, "select_questions") as select, \
             patch.object(runner, "run_pilot") as engine_call, \
             patch.object(wrapper, "build_cohort_report") as report:
            with self.assertRaisesRegex(RuntimeError, "metadata mismatch"):
                wrapper.run_review(run_dir=self.source, output_dir=self.output, dry_run=True)
        metadata.assert_called_once()
        self.assertEqual(metadata.call_args.args, (self.records, self.prompts))
        select.assert_not_called()
        engine_call.assert_not_called()
        report.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(base.snapshot(self.source), self.source_bytes)

    def test_outer_dry_run_validates_full_inputs_then_passes_explicit_cohort(self):
        events = []
        groups = {"fixture": tuple(self.records)}
        metadata_value = {"source_questions": len(self.records), "validated": True}

        def validate(records, prompts):
            self.assertEqual(records, self.records)
            self.assertEqual(prompts, self.prompts)
            events.append("validated")
            return metadata_value

        def select(records):
            self.assertEqual(events, ["validated"])
            self.assertEqual(records, self.records)
            events.append("selected")
            return groups

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(wrapper.selection, "validate_source_metadata", side_effect=validate), \
             patch.object(wrapper.selection, "select_questions", side_effect=select), \
             patch.object(runner, "select_questions", side_effect=AssertionError("legacy selection must not run")), \
             patch.object(runner, "run_pilot", wraps=runner.run_pilot) as engine_call, \
             patch.object(runner, "create_async_client") as factory, \
             patch.object(runner, "score_prediction") as judge, \
             patch.object(wrapper, "build_cohort_report") as report:
            plan = wrapper.run_review(run_dir=self.source, output_dir=self.output, dry_run=True)
        engine_call.assert_called_once_with(run_dir=self.source, output_dir=self.output,
                                            dry_run=True, selection=groups)
        factory.assert_not_called()
        judge.assert_not_called()
        report.assert_not_called()
        self.assertEqual(events, ["validated", "selected"])
        self.assertEqual(plan["source_metadata_validation"], metadata_value)
        self.assertEqual(plan["selected_questions"], len(self.records))
        self.assertFalse(self.output.exists())
        self.assertEqual(base.snapshot(self.source), self.source_bytes)

    def test_outer_detects_source_change_during_selection_before_requesting(self):
        def changed_selection(records):
            with (self.source / "prompt_rows.jsonl").open("a") as stream:
                stream.write("\n")
            return {"fixture": tuple(records)}

        with patch.object(wrapper.selection, "validate_source_metadata", return_value={}), \
             patch.object(wrapper.selection, "select_questions", side_effect=changed_selection), \
             patch.object(runner, "run_pilot") as engine_call:
            with self.assertRaisesRegex(RuntimeError, "Source changed during cohort selection"):
                wrapper.run_review(run_dir=self.source, output_dir=self.output, dry_run=True)
        engine_call.assert_not_called()
        self.assertFalse(self.output.exists())


class EnterpriseCohortSummaryTest(unittest.TestCase):
    def test_denominators_include_retained_baselines_and_separate_scored_candidates(self):
        specs = (
            ("improved", False, True, "correction_proposed"),
            ("regressed", True, False, "correction_proposed"),
            ("kept", True, None, "kept"),
            ("gap", False, None, "needs_evidence"),
            ("failed", True, None, "review_failed"),
            ("invalid", False, None, "invalid_review"),
            ("skipped", False, None, "no_saved_sources"),
            ("unchanged", False, None, "unchanged_proposal"),
        )
        rows, reviews = [], {}
        for qid, before, candidate, status in specs:
            rows.append({"question_id": qid, "baseline_score": before,
                         "candidate_score": candidate, "status": status, "outcome": qid})
            value = {"status": status}
            if status not in {"review_failed", "no_saved_sources"}:
                value["validation"] = {"valid": status != "invalid_review",
                    "errors": ["unknown_citation_reference"] if status == "invalid_review" else [],
                    "normalizations": ["scope_overrode_verdict"] if qid == "gap" else []}
                value["proposal"] = {"scope": "missing" if qid == "gap" else "matched"}
            reviews[qid] = value
        summary = wrapper.cohort_summary(rows, reviews)
        self.assertEqual(summary["selected_questions"], 8)
        self.assertEqual(summary["baseline_correct"], 3)
        self.assertEqual(summary["baseline_accuracy"], 3 / 8)
        self.assertEqual(summary["if_proposals_applied_correct"], 3)
        self.assertEqual(summary["if_proposals_applied_accuracy"], 3 / 8)
        self.assertEqual(summary["scored_candidates"], 2)
        self.assertEqual(summary["candidate_accuracy"], 1 / 2)
        self.assertEqual(summary["baseline_retained_questions"], 6)
        self.assertEqual(summary["valid_assessments"], 5)
        self.assertEqual(summary["valid_assessment_rate"], 5 / 8)
        self.assertEqual(summary["kept_assessments"], 2)
        self.assertEqual(summary["missing_evidence_assessments"], 1)
        self.assertEqual(summary["transport_failed_questions"], 1)
        self.assertEqual(summary["invalid_assessments"], 1)
        self.assertEqual(summary["preflight_skipped_questions"], 1)
        self.assertEqual(summary["wrong_baseline_corrected"], 1)
        self.assertEqual(summary["correct_baseline_damaged"], 1)
        self.assertEqual(summary["correct_baseline_damage_rate"], 1 / 3)
        self.assertEqual(summary["scope_suppressed_corrections"], 1)
        self.assertEqual(summary["applied_revisions"], 0)
        self.assertTrue(summary["counterfactual_only"])

    def test_empty_cohort_does_not_fabricate_accuracy_or_damage_rates(self):
        summary = wrapper.cohort_summary([], {})
        self.assertEqual(summary["selected_questions"], 0)
        for field in ("valid_assessment_rate", "candidate_accuracy", "correct_baseline_damage_rate",
                      "baseline_accuracy", "if_proposals_applied_accuracy"):
            self.assertIsNone(summary[field])


if __name__ == "__main__":
    unittest.main()
