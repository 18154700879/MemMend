from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from evaluation import review_reader as v2
from evaluation.prompt_checkpoints import file_sha256
from evaluation.review_reader_conditions_v2 import ReviewPolicy, prepare_jobs, review
from tests.condition_review_v2_fixtures import proposal
from tests.review_fixtures import QUESTION, event, prompt, record, write_source
from tests.test_reader_review import fake_client


def same40_fixture():
    """Synthetic 211/154/40/38 coverage, explicitly not the real evaluation set."""
    prompts = [prompt(f"fixture_{i}", f"Context {i}. " + QUESTION) for i in range(154)]
    for i in range(154, 211):
        row = prompt(f"fixture_{i}", f"Give the title for entry {i}.")
        row["question_image"] = None
        prompts.append(row)
    records = [record(p) for p in prompts]
    selected, routed = v2.prepare_jobs(records, prompts, selection="auto", sample_size=40, sample_seed="20260914")
    for qid in list(selected)[:2]:
        row = next(row for row in prompts if row["question_id"] == qid)
        row["memory_context"] = []
        row["messages"][1]["content"] = row["messages"][1]["content"][-2:]
        row["prompt_messages"] = copy.deepcopy(row["messages"])
    return [record(p) for p in prompts], prompts


class ConditionV2RunTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.destination = self.root / "source", self.root / "reviewed"
        self.prompts = [prompt("q1"), prompt("q2")]
        self.records = [record(row) for row in self.prompts]
        write_source(self.source, self.prompts, self.records)

    def run_review(self, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return review(run_dir=self.source, output_dir=self.destination, selection="all", **kwargs)

    def single(self, *, correct=False):
        self.prompts = self.prompts[:1]
        self.records = [record(self.prompts[0], "B" if correct else "A", correct)]
        write_source(self.source, self.prompts, self.records)

    def rows(self):
        return [json.loads(line) for line in (self.destination / "per_question.jsonl").read_text().splitlines()]

    def test_dry_run_preserves_runtime_and_makes_no_requests_or_writes(self):
        with patch("evaluation.review_reader_conditions_v2.create_async_client") as client:
            plan = self.run_review(dry_run=True)
        client.assert_not_called()
        self.assertFalse(self.destination.exists())
        self.assertEqual(plan["max_completion_tokens"], 20000)
        self.assertEqual(plan["runtime_policy"]["concurrency"], 8)
        self.assertTrue(plan["keep_requires_condition_evidence"])
        self.assertFalse(plan["supplemental_top10_retrieval"])

    def test_same_v2_sample_and_inputs_exclude_labels_ids_and_gold(self):
        records, prompts = same40_fixture()
        before = copy.deepcopy((records, prompts))
        options = dict(selection="auto", sample_size=40, sample_seed="20260914")
        old, routed_old = v2.prepare_jobs(records, prompts, **options)
        new, routed_new = prepare_jobs(records, prompts, **options)
        self.assertEqual((routed_old, routed_new, len(new)), (154, 154, 40))
        self.assertEqual(sum(j["skip_status"] is None for j in new.values()), 38)
        self.assertEqual(set(old), set(new))
        self.assertEqual((records, prompts), before)
        for row in records + prompts:
            row["question_id"] += "-abs"
            row.update(answer_gold="DO_NOT_SEND_GOLD", score_bool=True, category="DO_NOT_SEND_CATEGORY",
                       question_type="DO_NOT_SEND_TYPE", is_abstention_problem=True)
            if "question_item" in row:
                row["question_item"]["answer"] = "DO_NOT_SEND_GOLD"
        changed, changed_routed = prepare_jobs(records, prompts, **options)
        self.assertEqual(changed_routed, routed_new)
        self.assertEqual(set(changed), {qid + "-abs" for qid in new})
        for qid, job in new.items():
            self.assertEqual(job["messages"], changed[qid + "-abs"]["messages"])
            self.assertEqual(job["input_sha256"], changed[qid + "-abs"]["input_sha256"])

    def test_supported_keep_does_not_apply_answer_field_or_regrade(self):
        self.single(correct=True)
        value = proposal("KEEP")
        value["answer"] = "A"
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(value))) as call, \
             patch("evaluation.review_reader_conditions_v2.score_prediction") as scorer:
            stats = self.run_review()["answer_review"]
        self.assertEqual(call.await_count, 1)
        scorer.assert_not_called()
        self.assertEqual(self.rows()[0]["response_raw"], self.records[0]["response_raw"])
        self.assertEqual(stats["statuses"], {"kept_supported": 1})
        self.assertEqual(stats["keep_ignored_field_counts"], {"answer": 1})

    def test_invalid_keep_gets_repair_and_unresolved_retains_original(self):
        self.single()
        values = [{"decision": "KEEP", "reason": "Unsupported KEEP."}, proposal("UNRESOLVED")]
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(v) for v in values])) as call, \
             patch("evaluation.review_reader_conditions_v2.score_prediction") as scorer:
            stats = self.run_review()["answer_review"]
        self.assertEqual(call.await_count, 2)
        scorer.assert_not_called()
        self.assertEqual(stats["statuses"], {"retained_unresolved": 1})
        self.assertEqual(stats["unresolved_facet_question_counts"], {"answer": 1})
        self.assertEqual(stats["selected_sample"]["net_correct_change"], 0)
        self.assertEqual(self.rows()[0]["response_raw"], self.records[0]["response_raw"])

    def test_revision_scoring_is_isolated_and_does_not_revert_regressions(self):
        self.records[1] = record(self.prompts[1], "B", True)
        write_source(self.source, self.prompts, self.records)
        original = {p.name: p.read_bytes() for p in self.source.iterdir()}
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(proposal()), event(proposal(answer="A"))])), \
             patch("evaluation.review_reader_conditions_v2.score_prediction", side_effect=[(True, "fixture", False), (False, "fixture", False)]) as scorer:
            stats = self.run_review(policy=ReviewPolicy(concurrency=1))["answer_review"]
        self.assertEqual((stats["improved"], stats["regressed"], stats["net_correct_change"]), (1, 1, 0))
        self.assertEqual(stats["selected_original_correct_retention"]["retention_rate"], 0.0)
        self.assertEqual(stats["selected_by_revision_kind"]["direct"]["regressed"], 1)
        self.assertEqual([row["response_raw"] for row in self.rows()], ["\\boxed{B}", "\\boxed{A}"])
        self.assertEqual(original, {p.name: p.read_bytes() for p in self.source.iterdir()})
        for call in scorer.call_args_list:
            judged = call.args[0]
            self.assertNotIn("answer_review", judged)
            self.assertNotIn("original_response_raw", judged)
            self.assertNotIn("scope", judged)
            self.assertNotIn("checks", judged)

    def test_lookup_and_repair_share_two_round_budget(self):
        self.single()
        invalid = proposal()
        invalid["checks"][1]["refs"] = ["S3.O99999"]
        for i, values in enumerate(((proposal("NEED_EVIDENCE"), invalid), (invalid, proposal("NEED_EVIDENCE")))):
            self.destination = self.root / f"budget_{i}"
            with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
                 patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(v) for v in values])) as call:
                stats = self.run_review()["answer_review"]
            self.assertEqual(call.await_count, 2)
            self.assertEqual(stats["local_lookup_questions"], 1)
            self.assertEqual(stats["applied_revisions"], 0)
            self.assertEqual(self.rows()[0]["response_raw"], self.records[0]["response_raw"])
            self.assertEqual(stats["statuses"], {"invalid_review" if i == 0 else "retained_unresolved": 1})

    def test_repair_and_lookup_survive_timeout_and_only_round_two_resumes(self):
        self.single()
        initial = proposal("KEEP")
        initial["checks"][1]["refs"] = ["S3.O99999"]
        calls = 0
        async def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return event(initial)
            await asyncio.Future()
        client = fake_client()
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=client), \
             patch("evaluation.review_reader.request_review", side_effect=interrupted):
            stats = self.run_review(policy=ReviewPolicy(question_timeout_seconds=0.1))["answer_review"]
        self.assertEqual(stats["statuses"], {"review_failed": 1})
        client.close.assert_awaited_once()
        lookup_path = self.destination / "review_checkpoints/q1/lookup.json"
        lookup = lookup_path.read_bytes()
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal()))) as call, \
             patch("evaluation.review_reader_conditions_v2.lookup_evidence") as lookup_call:
            stats = self.run_review(resume=True)["answer_review"]
        self.assertEqual(call.await_count, 1)
        lookup_call.assert_not_called()
        self.assertEqual(lookup_path.read_bytes(), lookup)
        self.assertEqual(stats["requests_started"], 3)
        self.assertEqual(stats["attempts_without_usage"], 1)
        self.assertEqual(stats["revisions_after_validation_repair"], 1)
        self.assertEqual(stats["local_lookup_returned_text_questions"], 1)
        self.assertEqual(stats["local_lookup_followed_by_supported_decision_questions"], 1)
        self.assertIn("original_saved_memory_only", call.call_args.args[2][-1]["content"])

    def test_transport_failure_is_resumable_and_completed_reviews_are_retained(self):
        self.single()
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(None, "invalid_json_response", True, False))) as call:
            stats = self.run_review()["answer_review"]
        self.assertEqual(call.await_count, 2)
        self.assertEqual(stats["retryable_questions"], 1)
        self.assertEqual(self.rows()[0]["response_raw"], self.records[0]["response_raw"])
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal()))) as call:
            self.run_review(resume=True)
        self.assertEqual(call.await_count, 1)
        with patch("evaluation.review_reader_conditions_v2.create_async_client") as client, \
             patch("evaluation.review_reader_conditions_v2.score_prediction") as scorer:
            stats = self.run_review(resume=True, policy=ReviewPolicy(concurrency=4))["answer_review"]
        client.assert_not_called()
        scorer.assert_not_called()
        self.assertEqual(stats["scores_reused"], 1)
        with self.assertRaisesRegex(RuntimeError, "identity changed"):
            self.run_review(resume=True, max_completion_tokens=1000)

    def test_scoring_interrupt_resumes_without_repeating_model_calls(self):
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal()))), \
             patch("evaluation.review_reader_conditions_v2.score_prediction", side_effect=[(True, "fixture", False), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                self.run_review()
        with patch("evaluation.review_reader_conditions_v2.create_async_client") as client, \
             patch("evaluation.review_reader_conditions_v2.score_prediction", return_value=(True, "fixture", False)) as scorer:
            stats = self.run_review(resume=True)["answer_review"]
        client.assert_not_called()
        self.assertEqual(scorer.call_count, 1)
        self.assertEqual(stats["scores_reused"], 1)

    def test_format_equivalence_is_separate_and_needs_no_model_or_source(self):
        question = "How many controls are there? Answer in English."
        row = prompt(question=question)
        row["memory_context"] = []
        write_source(self.source, [row], [record(row, "3")])
        with patch("evaluation.review_reader_conditions_v2.create_async_client") as client, \
             patch("evaluation.review_reader_conditions_v2.score_prediction", return_value=(True, "fixture", False)):
            stats = self.run_review()["answer_review"]
        client.assert_not_called()
        self.assertEqual(stats["revision_kinds"], {"format_only": 1})
        self.assertEqual(stats["requests_started"], 0)
        self.assertEqual(stats["usable_source_questions"], 0)
        self.assertEqual(stats["preflight_skips"], {})
        self.assertEqual(self.rows()[0]["response_raw"], "\\boxed{three}")

    def test_comparison_counts_incremental_gain_and_is_not_review_input(self):
        previous_dir = self.root / "prior"
        previous_dir.mkdir()
        previous = [record(self.prompts[0], "B", True), record(self.prompts[1], "A", False)]
        previous[0]["answer_review"] = {"status": "revised"}
        previous[1]["answer_review"] = {"status": "kept"}
        (previous_dir / "per_question.jsonl").write_text("".join(json.dumps(r) + "\n" for r in previous))
        manifest = {"fingerprint": "fixture_previous_v2", "identity": {"source_files": {
            "per_question.jsonl": file_sha256(self.source / "per_question.jsonl")}, "selected_inputs": {"q1": "old", "q2": "old"}}}
        (previous_dir / "answer_review_manifest.json").write_text(json.dumps(manifest))
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal()))) as call:
            stats = self.run_review(compare_review_dir=previous_dir)["answer_review"]
        self.assertEqual(stats["selected_sample"]["net_correct_change"], 2)
        self.assertEqual(stats["comparison_to_previous_review"]["selected_sample"]["net_correct_change"], 1)
        self.assertEqual(stats["comparison_to_previous_review"]["previous_wrong_keep_corrected_ids"], ["q2"])
        for args in call.call_args_list:
            self.assertNotIn("fixture_previous_v2", json.dumps(args.args[2]))
        manifest["identity"]["selected_inputs"].pop("q2")
        (previous_dir / "answer_review_manifest.json").write_text(json.dumps(manifest))
        self.destination = self.root / "full_again"
        with patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal()))):
            compared = self.run_review(compare_review_dir=previous_dir)["answer_review"]["comparison_to_previous_review"]
        self.assertEqual(compared["common_reviewed_ids"], ["q1"])
        self.assertEqual(compared["previous_reviewed_subset"]["count"], 1)
        self.assertEqual(compared["previous_reviewed_subset"]["net_correct_change"], 0)
        self.assertEqual(compared["full_set"]["count"], 2)
        manifest["identity"]["source_files"]["per_question.jsonl"] = "different baseline"
        (previous_dir / "answer_review_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(RuntimeError, "different baseline"):
            self.run_review(compare_review_dir=previous_dir, dry_run=True)


if __name__ == "__main__":
    unittest.main()
