from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import AsyncOpenAI

from evaluation.replay_reader import reader_args
from evaluation.review_reader import (ReviewPolicy, ReviewStore, generate_reviews, prepare_jobs, request_review, review)
from tests.review_fixtures import event, need_evidence, prompt, record, revise, write_source


KEEP = {"decision": "KEEP", "reason": "The original answer remains supported."}


def fake_client():
    client = MagicMock()
    client.with_options.return_value = client
    client.close = AsyncMock()
    return client


class ReviewRunTest(unittest.TestCase):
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

    def rows(self):
        return [json.loads(line) for line in (self.destination / "per_question.jsonl").read_text().splitlines()]

    def test_dry_run_makes_no_requests_or_output_and_preserves_reader_parameters(self):
        with patch("evaluation.review_reader.create_async_client") as client:
            plan = self.run_review(dry_run=True)
        client.assert_not_called()
        self.assertFalse(self.destination.exists())
        self.assertEqual(plan["max_completion_tokens"], 20000)
        self.assertEqual(plan["runtime_policy"]["concurrency"], 8)

    def test_revision_is_applied_without_using_grade_to_revert_regressions(self):
        self.records[1] = record(self.prompts[1], "B", True)
        write_source(self.source, self.prompts, self.records)
        original_bytes = {p.name: p.read_bytes() for p in self.source.iterdir()}
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(revise("B")), event(revise("A"))])):
            metrics = self.run_review()
        stats = metrics["answer_review"]
        self.assertEqual((stats["improved"], stats["regressed"], stats["net_correct_change"]), (1, 1, 0))
        self.assertEqual([row["response_raw"] for row in self.rows()], ["\\boxed{B}", "\\boxed{A}"])
        self.assertEqual(original_bytes, {p.name: p.read_bytes() for p in self.source.iterdir()})
        self.assertEqual(metrics["tokens"]["baseline_reader"]["total_tokens"], 24)
        self.assertEqual(metrics["tokens"]["reviewer_known"]["total_tokens"], 240)

    def test_failure_and_invalid_review_preserve_original_answers_and_charge_known_usage(self):
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[
                 event(None, "request_timeout", True, False), event("invalid model JSON"), event("still invalid")])):
            metrics = self.run_review(policy=ReviewPolicy(transport_attempts=1))
        self.assertEqual([row["response_raw"] for row in self.rows()], [row["response_raw"] for row in self.records])
        self.assertEqual(metrics["answer_review"]["retryable_questions"], 1)
        self.assertEqual(metrics["answer_review"]["attempts_without_usage"], 1)
        self.assertEqual(metrics["tokens"]["reviewer_known"]["total_tokens"], 240)
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(KEEP))) as call:
            resumed = self.run_review(resume=True)
        self.assertEqual(call.await_count, 1)  # No retry for a completed invalid semantic decision.
        self.assertEqual(resumed["answer_review"]["requests_started"], 4)

    def test_keep_answer_and_bad_citations_are_ignored_without_changing_the_candidate(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        proposal = revise("B")
        proposal["decision"] = "KEEP"
        proposal["checks"][0]["evidence"][0]["quote"] = "Invented quote that is not validated for KEEP"
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal))) as call, \
             patch("evaluation.review_reader.score_prediction") as scorer:
            metrics = self.run_review()
        self.assertEqual(call.await_count, 1)
        scorer.assert_not_called()
        self.assertEqual(self.rows()[0]["response_raw"], self.records[0]["response_raw"])
        stats = metrics["answer_review"]
        self.assertEqual(stats["keep_metadata_ignored_questions"], 1)
        self.assertEqual(stats["keep_ignored_field_counts"]["answer"], 1)
        self.assertEqual(stats["applied_revisions"], 0)
        self.assertEqual(stats["selected_sample"]["net_correct_change"], 0)

    def test_non_json_and_unescaped_quotes_get_one_protocol_repair_without_regrading_keep(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        for index, raw in enumerate(("The selected value is B. \\boxed{B}",
                                    '{"decision":"KEEP","reason":"Set state to "Done"."}')):
            with self.subTest(index=index):
                self.destination = self.root / f"reviewed_{index}"
                with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
                     patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(raw), event(KEEP)])) as call, \
                     patch("evaluation.review_reader.score_prediction") as scorer:
                    metrics = self.run_review()
                scorer.assert_not_called()
                self.assertEqual(call.await_count, 2)
                feedback = json.loads(call.call_args.args[2][-1]["content"].split("\n", 1)[1])
                self.assertEqual(feedback["validation_feedback"]["errors"], ["invalid_review_json"])
                self.assertIsNone(feedback["saved_evidence"])
                self.assertEqual(self.rows()[0]["response_raw"], self.records[0]["response_raw"])
                stats = metrics["answer_review"]
                self.assertEqual(stats["validation_repairs_resolved"], 1)
                self.assertEqual(stats["keeps_after_validation_repair"], 1)
                self.assertEqual(stats["revisions_after_validation_repair"], 0)
                self.assertEqual(stats["requests_started"], 2)

    def test_invalid_field_feedback_reuses_saved_evidence_and_can_support_a_real_revision(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        proposal = revise()
        proposal["checks"][0]["evidence"][0].update(field="page_titles", quote='["Developer Laptop (Mac)"]')
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(proposal), event(revise())])) as call:
            metrics = self.run_review()
        self.assertEqual(call.await_count, 2)
        feedback = json.loads(call.call_args.args[2][-1]["content"].split("\n", 1)[1])
        self.assertEqual(feedback["followup_kind"], "validation_repair")
        self.assertIn("invalid_citation_field", feedback["validation_feedback"]["errors"])
        self.assertNotIn("unknown_citation_source", feedback["validation_feedback"]["errors"])
        self.assertNotIn("answer", feedback["validation_feedback"])
        self.assertEqual(feedback["saved_evidence"]["scope"], "original_saved_memory_only")
        self.assertEqual(len(feedback["saved_evidence"]["results"]), 1)
        self.assertIn("option '500GB', selected=True", feedback["saved_evidence"]["results"][0]["text"])
        self.assertEqual(self.rows()[0]["response_raw"], "\\boxed{B}")
        stats = metrics["answer_review"]
        self.assertEqual(stats["validation_repairs_resolved"], 1)
        self.assertEqual(stats["revisions_after_validation_repair"], 1)
        self.assertEqual(stats["terminal_validation_error_question_counts"], {})
        self.assertEqual(stats["improved"], 1)  # Synthetic fixture score, not a benchmark claim.

    def test_missing_answer_remains_rejected_after_one_repair_and_is_never_invented(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        proposal = revise()
        proposal.pop("answer")
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal))) as call, \
             patch("evaluation.review_reader.score_prediction") as scorer:
            metrics = self.run_review()
        self.assertEqual(call.await_count, 2)
        scorer.assert_not_called()
        self.assertEqual(self.rows()[0]["response_raw"], self.records[0]["response_raw"])
        stats = metrics["answer_review"]
        self.assertEqual(stats["statuses"], {"invalid_review": 1})
        self.assertEqual(stats["validation_error_round_counts"]["invalid_answer_fields"], 2)
        self.assertEqual(stats["terminal_validation_error_question_counts"]["invalid_answer_fields"], 1)
        self.assertEqual(stats["local_lookup_questions"], 1)
        self.assertEqual(stats["rejected_revision_questions"], 1)

    def test_resume_reuses_reviews_and_grades_and_allows_a_runtime_concurrency_change(self):
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(revise()), event(KEEP)])):
            self.run_review(policy=ReviewPolicy(concurrency=1))
        with patch("evaluation.review_reader.create_async_client") as client, \
             patch("evaluation.review_reader.score_prediction") as scorer:
            metrics = self.run_review(resume=True, policy=ReviewPolicy(concurrency=8))
        client.assert_not_called()
        scorer.assert_not_called()
        self.assertEqual(metrics["answer_review"]["scores_reused"], 1)
        self.assertEqual(metrics["answer_review"]["requests_started"], 2)
        manifest = json.loads((self.destination / "answer_review_manifest.json").read_text())
        self.assertEqual([inv["runtime_policy"]["concurrency"] for inv in manifest["invocations"]], [1, 8])
        with self.assertRaisesRegex(RuntimeError, "identity changed"):
            self.run_review(resume=True, max_completion_tokens=1000)

    def test_scoring_interrupt_resumes_without_another_reviewer_request(self):
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(revise()), event(revise())])), \
             patch("evaluation.review_reader.score_prediction", side_effect=[(True, "fixture", False), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                self.run_review()
        self.assertTrue((self.destination / "review_outputs.jsonl").is_file())
        self.assertEqual(len(list((self.destination / "score_checkpoints").glob("*.json"))), 1)
        with patch("evaluation.review_reader.create_async_client") as client, \
             patch("evaluation.review_reader.score_prediction", return_value=(True, "fixture", False)) as scorer:
            metrics = self.run_review(resume=True)
        client.assert_not_called()
        self.assertEqual(scorer.call_count, 1)
        self.assertEqual(metrics["answer_review"]["scores_reused"], 1)
        judge_input = scorer.call_args.args[0]
        self.assertNotIn("answer_review", judge_input)
        self.assertNotIn("original_response_raw", judge_input)
        self.assertEqual(judge_input["response_raw"], "\\boxed{B}")

    def test_whole_question_timeout_saves_round_one_and_resume_only_runs_round_two(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        calls = 0
        async def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return event(need_evidence())
            await asyncio.Future()
        client = fake_client()
        with patch("evaluation.review_reader.create_async_client", return_value=client), \
             patch("evaluation.review_reader.request_review", side_effect=interrupted):
            metrics = self.run_review(policy=ReviewPolicy(question_timeout_seconds=0.08))
        self.assertEqual(metrics["answer_review"]["statuses"], {"review_failed": 1})
        self.assertEqual(self.rows()[0]["response_raw"], self.records[0]["response_raw"])
        client.close.assert_awaited_once()
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(revise()))) as call:
            metrics = self.run_review(resume=True)
        self.assertEqual(call.await_count, 1)
        self.assertEqual(metrics["answer_review"]["requests_started"], 3)
        self.assertEqual(metrics["answer_review"]["attempts_without_usage"], 1)
        messages = call.call_args.args[2]
        self.assertEqual(messages[-2]["role"], "assistant")
        self.assertIn("original_saved_memory_only", messages[-1]["content"])

    def test_repair_timeout_preserves_feedback_and_resume_only_retries_round_two(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        proposal = revise()
        proposal["checks"][0]["evidence"][0]["field"] = "page_titles"
        calls = 0
        async def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return event(proposal)
            await asyncio.Future()
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", side_effect=interrupted):
            stats = self.run_review(policy=ReviewPolicy(question_timeout_seconds=0.08))["answer_review"]
        self.assertEqual(stats["statuses"], {"review_failed": 1})
        self.assertEqual(stats["validation_error_question_counts"]["invalid_citation_field"], 1)
        saved = json.loads((self.destination / "review_checkpoints/q1/result.json").read_text())
        self.assertEqual(saved["followup_kind"], "validation_repair")
        self.assertEqual(len(saved["rounds"]), 1)
        lookup = (self.destination / "review_checkpoints/q1/lookup.json").read_bytes()
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(revise()))) as call, \
             patch("evaluation.review_reader.lookup_saved_evidence") as lookup_call:
            stats = self.run_review(resume=True)["answer_review"]
        self.assertEqual(call.await_count, 1)
        lookup_call.assert_not_called()
        self.assertEqual((self.destination / "review_checkpoints/q1/lookup.json").read_bytes(), lookup)
        self.assertEqual(stats["requests_started"], 3)
        self.assertEqual(stats["attempts_without_usage"], 1)
        self.assertEqual(stats["revisions_after_validation_repair"], 1)

    def test_second_evidence_request_is_terminal_and_does_not_start_a_third_round(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(need_evidence()), event(need_evidence())])) as call:
            metrics = self.run_review()
        self.assertEqual(call.await_count, 2)
        self.assertEqual(metrics["answer_review"]["statuses"], {"evidence_unresolved": 1})
        with patch("evaluation.review_reader.create_async_client") as client:
            self.run_review(resume=True)
        client.assert_not_called()

    def test_lookup_and_validation_repair_share_the_same_two_round_budget(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        for index, proposals in enumerate(((need_evidence(), "invalid JSON"), ("invalid JSON", need_evidence()))):
            with self.subTest(index=index):
                self.destination = self.root / f"reviewed_{index}"
                with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
                     patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[event(p) for p in proposals])) as call:
                    stats = self.run_review()["answer_review"]
                self.assertEqual(call.await_count, 2)
                self.assertEqual(stats["applied_revisions"], 0)
                self.assertEqual(stats["statuses"], {"invalid_review" if index == 0 else "evidence_unresolved": 1})
                self.assertEqual(self.rows()[0]["response_raw"], self.records[0]["response_raw"])

    def test_transport_retries_and_repair_allow_at_most_four_requests_per_invocation(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        events = [event(None, "request_timeout", True, False), event("invalid JSON"),
                  event(None, "request_timeout", True, False), event(KEEP)]
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=events)) as call, \
             patch("evaluation.review_reader.asyncio.sleep", new=AsyncMock()):
            stats = self.run_review()["answer_review"]
        self.assertEqual(call.await_count, 4)
        self.assertEqual(stats["requests_started"], 4)
        self.assertEqual(stats["attempts_without_usage"], 2)
        self.assertEqual(stats["validation_repairs_resolved"], 1)
        self.assertEqual(stats["request_statuses"], {"request_timeout": 2, "ok": 2})

    def test_changed_protocol_cannot_resume_old_decisions(self):
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(KEEP))):
            self.run_review()
        with patch("evaluation.review_reader.VERSION", 1000), \
             patch("evaluation.review_reader.create_async_client") as client:
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                self.run_review(resume=True)
        client.assert_not_called()

    def test_empty_http_is_counted_from_body_metadata_not_missing_usage(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        empty = event(None, "invalid_json_response", True, False)
        empty["http"].update(response_bytes=0, body_shape="empty")
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(side_effect=[empty, event(KEEP, usage=False)])), \
             patch("evaluation.review_reader.asyncio.sleep", new=AsyncMock()):
            stats = self.run_review()["answer_review"]
        self.assertEqual(stats["http_200_empty_body_attempts"], 1)
        self.assertEqual(stats["questions_with_http_200_empty_body"], 1)
        self.assertEqual(stats["questions_with_response_after_empty_http"], 1)
        self.assertEqual(stats["attempts_without_usage"], 2)
        self.assertEqual(len(stats["http_200_empty_body_seconds_range"]), 2)

    def test_missing_sources_preserve_baseline_without_any_client(self):
        for row in self.prompts:
            row["memory_context"] = []
        write_source(self.source, self.prompts)
        with patch("evaluation.review_reader.create_async_client") as client:
            metrics = self.run_review()
        client.assert_not_called()
        self.assertEqual(metrics["answer_review"]["statuses"], {"no_saved_sources": 2})
        self.assertEqual(metrics["overall"]["count_all_questions"], 2)

    def test_http_client_error_is_not_automatically_retried_but_can_be_repaired_on_resume(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(None, "http_error", False, False))) as call:
            metrics = self.run_review()
        self.assertEqual(call.await_count, 1)
        self.assertEqual(metrics["answer_review"]["retryable_questions"], 1)
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(KEEP))) as call:
            self.run_review(resume=True)
        self.assertEqual(call.await_count, 1)

    def test_rejected_revision_is_counted_without_a_judge_call(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        proposal = revise()
        proposal["checks"][0]["evidence"][0]["quote"] = "fabricated evidence"
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal))), \
             patch("evaluation.review_reader.score_prediction") as scorer:
            metrics = self.run_review()
        scorer.assert_not_called()
        self.assertEqual(metrics["answer_review"]["questions_proposing_revision"], 1)
        self.assertEqual(metrics["answer_review"]["rejected_revision_questions"], 1)
        self.assertEqual(metrics["answer_review"]["applied_revisions"], 0)

    def test_sample_keeps_original_denominator_and_unselected_answers(self):
        prompts = [prompt(f"q{i}", question=f"Which storage option is selected in case {i}?\nA. 250GB\nB. 500GB") for i in range(3)]
        write_source(self.source, prompts)
        with patch("evaluation.review_reader.create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(revise()))) as call:
            metrics = self.run_review(sample_size=1)
        self.assertEqual(call.await_count, 1)
        self.assertEqual(metrics["overall"]["count_all_questions"], 3)
        self.assertEqual(metrics["overall"]["overall_full_set"], 1 / 3)
        self.assertEqual(sum("answer_review" not in row for row in self.rows()), 2)
        self.assertEqual(metrics["answer_review"]["selected_sample"]["count"], 1)
        self.assertEqual(metrics["answer_review"]["selected_sample"]["correct_after"], 1)
        self.assertEqual(metrics["answer_review"]["unselected"]["count"], 2)

    def test_checkpoint_write_failure_does_not_retry_a_paid_request(self):
        write_source(self.source, self.prompts[:1], self.records[:1])
        client = fake_client()
        with patch("evaluation.review_reader.create_async_client", return_value=client), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(KEEP))) as call, \
             patch("evaluation.review_reader.ReviewStore.save", side_effect=OSError("fixture disk error")):
            with self.assertRaises(OSError):
                self.run_review()
        self.assertEqual(call.await_count, 1)
        client.close.assert_awaited_once()

    def test_routing_and_sampling_do_not_depend_on_gold_category_ids_or_scores(self):
        jobs, routed = prepare_jobs(self.records, self.prompts, selection="auto", sample_size=1, sample_seed="frozen")
        prompts, records = copy.deepcopy(self.prompts), copy.deepcopy(self.records)
        for row in prompts + records:
            row.update(question_id=row["question_id"] + "-abs", category="SECRET", answer_gold="SECRET", score_bool=True)
        changed, changed_routed = prepare_jobs(records, prompts, selection="auto", sample_size=1, sample_seed="frozen")
        self.assertEqual(routed, changed_routed)
        self.assertEqual({job["sample_key"] for job in jobs.values()}, {job["sample_key"] for job in changed.values()})
        for qid, job in jobs.items():
            self.assertEqual(job["messages"], changed[qid + "-abs"]["messages"])
            self.assertEqual(job["input_sha256"], changed[qid + "-abs"]["input_sha256"])


class ReviewTransportTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.args = reader_args({"model": "fixture_reader", "base_url": "https://gateway.test/v1"})
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def client(self, handler):
        return AsyncOpenAI(api_key="fixture-secret-api-key", base_url="https://gateway.test/v1",
            max_retries=17, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def test_raw_http_diagnostics_survive_invalid_json_html_and_empty_responses(self):
        for body, content_type, shape in ((b"", "application/json", "empty"),
                (b"{fixture-secret-invalid-body", "application/json", "json_like"),
                (b"<html>fixture-secret-error</html>", "text/html", "html"),
                (b"data: fixture-secret-response", "text/event-stream", "sse")):
            client = self.client(lambda request: httpx.Response(200, content=body,
                headers={"Content-Type": content_type, "X-Request-ID": "fixture-secret-request-id"}))
            try:
                result = await request_review(client.with_options(max_retries=0), self.args, [], timeout_seconds=1)
            finally:
                await client.close()
            self.assertNotEqual(result["status"], "ok")
            self.assertEqual(result["http"]["body_shape"], shape)
            self.assertEqual(result["http"]["response_bytes"], len(body))
            self.assertIsNotNone(result["http"]["request_id_sha256"])
            self.assertNotIn("fixture-secret", json.dumps(result))

    async def test_empty_choices_keep_reported_usage_and_success_keeps_final_content(self):
        for choices, expected_status in (([], "empty_response"),
                ([{"index": 0, "message": {"role": "assistant", "content": json.dumps(KEEP)}, "finish_reason": "stop"}], "ok")):
            client = self.client(lambda request: httpx.Response(200, json={"id": "fixture", "object": "chat.completion",
                "model": "fixture_reader", "created": 0, "choices": choices,
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}))
            try:
                result = await request_review(client.with_options(max_retries=0), self.args, [], timeout_seconds=1)
            finally:
                await client.close()
            self.assertEqual(result["status"], expected_status)
            self.assertEqual(result["usage"]["total_tokens"], 10)

    async def test_rate_limit_uses_exactly_two_attempts_without_layered_sdk_retries(self):
        count = 0
        def handler(request):
            nonlocal count
            count += 1
            return httpx.Response(429, json={"error": {"message": "fixture-secret-error", "type": "rate_limit"}})
        client = self.client(handler)
        row = prompt()
        jobs, _ = prepare_jobs([record(row)], [row], selection="all", sample_size=None, sample_seed="fixed")
        log = io.StringIO()
        with patch("evaluation.review_reader.create_async_client", return_value=client), \
             patch("evaluation.review_reader.asyncio.sleep", new=AsyncMock()), redirect_stderr(log), redirect_stdout(log):
            outputs = await generate_reviews(self.args, jobs, ReviewPolicy(), ReviewStore(self.root, "test"))
        self.assertEqual(count, 2)
        self.assertEqual(outputs["q1"]["requests_started"], 2)
        self.assertFalse(outputs["q1"]["terminal"])
        self.assertTrue(client.is_closed())
        self.assertNotIn("fixture-secret", log.getvalue() + json.dumps(outputs))

    async def test_global_concurrency_limit_also_covers_followup_rounds(self):
        rows = [prompt(f"q{i}") for i in range(20)]
        jobs, _ = prepare_jobs([record(row) for row in rows], rows, selection="all", sample_size=None, sample_seed="fixed")
        active = maximum = first_rounds = 0
        async def response(client, args, messages, **kwargs):
            nonlocal active, maximum, first_rounds
            active += 1
            maximum = max(active, maximum)
            if messages[-2]["role"] == "assistant":
                proposal = KEEP
            else:
                first_rounds += 1
                proposal = need_evidence() if first_rounds % 2 else "invalid model JSON"
            try:
                await asyncio.sleep(0.005)
                return event(proposal)
            finally:
                active -= 1
        client = fake_client()
        with patch("evaluation.review_reader.create_async_client", return_value=client), \
             patch("evaluation.review_reader.request_review", side_effect=response), \
             redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            outputs = await generate_reviews(self.args, jobs, ReviewPolicy(), ReviewStore(self.root, "test"))
        self.assertEqual(maximum, 8)
        self.assertEqual(active, 0)
        self.assertEqual(sum(row["requests_started"] for row in outputs.values()), 40)
        self.assertEqual(sum(row["followup_kind"] == "validation_repair" for row in outputs.values()), 10)
        client.with_options.assert_called_once_with(max_retries=0)
        client.close.assert_awaited_once()

    async def test_cancellation_closes_client_and_saves_inflight_attempt(self):
        row = prompt()
        jobs, _ = prepare_jobs([record(row)], [row], selection="all", sample_size=None, sample_seed="fixed")
        started = asyncio.Event()
        async def blocked(*args, **kwargs):
            started.set()
            await asyncio.Future()
        client = fake_client()
        with patch("evaluation.review_reader.create_async_client", return_value=client), \
             patch("evaluation.review_reader.request_review", side_effect=blocked), \
             redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            task = asyncio.create_task(generate_reviews(self.args, jobs, ReviewPolicy(), ReviewStore(self.root, "test")))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        client.close.assert_awaited_once()
        attempts = ReviewStore(self.root, "test").attempts(jobs["q1"])
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()
