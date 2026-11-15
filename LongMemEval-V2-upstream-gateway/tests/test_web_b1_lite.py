"""Small Web review protocol and real SDK SSE, entirely offline."""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

import run_web_b1_lite as runner
from evaluation import harness
from evaluation import review_web_evidence as web
from tests.test_review_web_evidence import record, web_prompt, write_source


USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
IMAGE_URL = "data:image/png;base64,c2F2ZWQtc2NyZWVuc2hvdA=="


def assessment(answer="In Stock", refs=None):
    return {"decision": "ANSWER", "answer": answer, "refs": ["S2.O3"] if refs is None else refs}


def frame(value):
    return ("data: " + json.dumps(value) + "\n\n").encode()


def response(proposal=None, *, finish="stop", done=True, reasoning_only=False):
    text = json.dumps(assessment() if proposal is None else proposal)
    delta = ({"reasoning_content": "PRIVATE_REASONING_SENTINEL"} if reasoning_only
             else {"content": text})
    body = frame({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
    body += frame({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    body += frame({"choices": [], "usage": USAGE})
    if done:
        body += b"data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def client_for(handler):
    return AsyncOpenAI(api_key="fixture-key", base_url="https://gateway.test/v1", max_retries=0,
                       http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def snapshot(directory):
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in directory.rglob("*") if path.is_file()}


class LiteProtocolTest(unittest.TestCase):
    def setUp(self):
        prompt = web_prompt()
        jobs, _ = web.prepare_jobs([record(prompt, "Out of Stock", False)], [prompt],
                                  selection="all", sample_size=None, sample_seed="fixture")
        self.job = jobs["q1"]

    def validate(self, proposal, question=None):
        return runner.validate_assessment(proposal, self.job["catalog"],
                                          question or self.job["question"], self.job["reference_index"])

    def test_answer_needs_known_observation_references_and_valid_requested_format(self):
        valid = self.validate(assessment())
        self.assertTrue(valid["valid"])
        self.assertTrue(valid["provenance_only"])
        for proposal in (assessment(refs=[]), assessment(refs=["S2.O999"]),
                         assessment(refs=["S2.O3", "S2.O3"]), assessment(refs=[2]),
                         assessment(refs=["S1"]), assessment(answer=""),
                         assessment(answer="\\boxed{In Stock}"),
                         {**assessment(), "decision": "KEEP"}):
            with self.subTest(proposal=proposal):
                self.assertFalse(self.validate(proposal)["valid"])
        self.assertFalse(self.validate(assessment("three"), "The answer should be an integer.")["valid"])
        self.assertTrue(self.validate(assessment("3"), "The answer should be an integer.")["valid"])
        correction = {**assessment("The menu is closed, so no selected option is observed."),
                      "answer_kind": "premise_correction"}
        self.assertTrue(self.validate(correction)["valid"])

    def test_small_json_contract_rejects_ambiguous_or_malformed_protocol(self):
        for text in ('{"decision":"ANSWER","decision":"INSUFFICIENT","answer":"x","refs":["S2.O3"]}',
                     '{"decision":"INSUFFICIENT","reason":NaN}', "[]", "null",
                     'preface {"decision":"INSUFFICIENT"}'):
            with self.subTest(text=text):
                with self.assertRaises((ValueError, TypeError)):
                    runner.parse_assessment(text)
        insufficient = runner.parse_assessment('{"decision":"INSUFFICIENT","reason":"Menu not observed."}')
        self.assertTrue(self.validate(insufficient)["valid"])
        wrapped = "```json\n" + json.dumps(insufficient) + "\n```"
        self.assertEqual(runner.parse_assessment(wrapped), insufficient)
        self.assertFalse(self.validate({**assessment(), "reason": "x" * 1001})["valid"])
        self.assertFalse(self.validate({**assessment(), "checks": []})["valid"])


class LiteReviewIntegrationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, self.output = self.root / "source", self.root / "lite"
        self.prompts = [self.prompt(qid) for qid in
                        ("changed", "same", "insufficient", "invalid", "length", "incomplete")]
        self.records = [record(row, "Out of Stock" if row["question_id"] == "changed" else "In Stock",
                               row["question_id"] != "changed") for row in self.prompts]
        for row in self.records:
            row["response_raw"] = "OLD_ANSWER_SENTINEL " + row["response_raw"]
        write_source(self.source, self.prompts, self.records)
        self.settings = json.loads((self.source / "run_args.json").read_text())
        self.settings.update(model="fixture_saved_reader", reader_enable_thinking=True,
                             temperature=0.6, top_p=0.95, top_k=20)
        (self.source / "run_args.json").write_text(json.dumps(self.settings))
        self.source_bytes = snapshot(self.source)

    @staticmethod
    def prompt(qid):
        row = web_prompt(qid)
        row["question_text"] += " CASE_ID=" + qid
        row["question_item"].update(question=row["question_text"], answer="NESTED_GOLD_SENTINEL")
        row["category"] = "LABEL_SENTINEL"
        row["memory_context"].append({"type": "image", "value": "/fixture/saved.png"})
        content = row["messages"][1]["content"]
        content[-1]["text"] = "\n\n### Question to answer:\n" + row["question_text"]
        content.insert(-1, {"type": "image_url", "image_url": {"url": IMAGE_URL}})
        row["prompt_messages"] = copy.deepcopy(row["messages"])
        return row

    def invoke(self, **kwargs):
        with ExitStack() as stack:
            guards = [stack.enter_context(patch.object(module, name, side_effect=AssertionError(name + " must not run")))
                      for module, name in ((harness, "build_memory"), (harness, "build_prompt_row"),
                                           (harness, "build_prompt_row_with_per_question_memory"),
                                           (web, "lookup_evidence"), (web, "repair_targets"))]
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            value = runner.run_review(run_dir=self.source, output_dir=self.output, **kwargs)
            for guard in guards:
                guard.assert_not_called()
            return value

    def rows(self):
        return {row["question_id"]: row for row in
                (json.loads(line) for line in (self.output / "per_question.jsonl").read_text().splitlines())}

    def assert_request(self, request):
        body = json.loads(request.content)
        messages = body.pop("messages")
        self.assertEqual(body, {"model": "fixture_saved_reader", "max_tokens": 8192,
                                "temperature": 0.6, "top_p": 0.95, "top_k": 20, "stream": True})
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0], {"role": "system", "content": runner.INSTRUCTIONS})
        serialized = json.dumps(messages)
        qid = re.search(r"CASE_ID=([a-z]+)", serialized).group(1)
        for forbidden in ("NESTED_GOLD_SENTINEL", "LABEL_SENTINEL", "OLD_ANSWER_SENTINEL",
                          "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL",
                          "Answer independently under this evidence contract:", '"bindings"'):
            self.assertNotIn(forbidden, serialized)
        self.assertIn(IMAGE_URL, serialized)
        self.assertIn("In Stock", serialized)
        self.assertIn("S2.O3", serialized)
        return qid

    def test_one_round_failures_have_explicit_fallback_coverage_and_resume_only_failed_calls(self):
        calls = Counter()

        async def initial(request):
            qid = self.assert_request(request)
            calls[qid] += 1
            proposal = ({"decision": "INSUFFICIENT", "reason": "The needed state is not recorded."}
                        if qid == "insufficient" else assessment(refs=["S2.O999"] if qid == "invalid" else None))
            return response(proposal, finish="length" if qid == "length" else "stop", done=qid != "incomplete")

        with patch.object(web, "create_async_client", return_value=client_for(initial)) as factory, \
             patch.object(web, "score_prediction", wraps=web.score_prediction) as judge:
            metrics = self.invoke()
        self.assertEqual(factory.call_args.args[-1], 180)
        self.assertEqual(calls, Counter({row["question_id"]: 1 for row in self.prompts}))
        self.assertEqual(judge.call_count, 1)
        self.assertNotIn("OLD_ANSWER_SENTINEL", json.dumps(judge.call_args.args[0]))
        self.assertNotIn("refs", judge.call_args.args[0])
        stats = metrics["answer_review"]
        self.assertEqual(stats["applied_revisions"], 1)
        self.assertEqual(stats["statuses"], {"revised_cited": 1, "unchanged_cited": 1,
                         "retained_insufficient": 1, "invalid_review": 1, "review_failed": 2})
        self.assertEqual(stats["coverage"]["valid_answers"], 2)
        self.assertEqual(stats["coverage"]["coverage_all_questions"], 2 / 6)
        self.assertEqual(stats["coverage"]["original_answer_fallback_questions"], 4)
        self.assertEqual(stats["coverage"]["transport_failed_questions"], 2)
        self.assertEqual(metrics["overall"]["count_all_questions"], 6)
        self.assertEqual(metrics["overall"]["overall_full_set"], 1.0)
        rows = self.rows()
        self.assertEqual(rows["changed"]["response_parsed_boxed"], "In Stock")
        for record_row in self.records[1:]:
            self.assertEqual(rows[record_row["question_id"]]["response_raw"], record_row["response_raw"])
        checkpoints = self.output / "review_checkpoints"
        old_attempts = {str(path.relative_to(checkpoints)): path.read_bytes()
                        for path in checkpoints.glob("*/round_*/attempt_*.json")}
        self.assertEqual(len(old_attempts), 6)
        for name, content in old_attempts.items():
            event = json.loads(content)
            self.assertEqual(event["round"], 1)
            self.assertNotIn("PRIVATE_REASONING_SENTINEL", content.decode())
            if event["question_id"] in {"length", "incomplete"}:
                self.assertNotEqual(event["status"], "ok")
                self.assertEqual(event["response_raw"], "")
        recovered_calls = []

        async def recovered(request):
            recovered_calls.append(self.assert_request(request))
            return response()

        with patch.object(web, "create_async_client", return_value=client_for(recovered)), \
             patch.object(web, "score_prediction", wraps=web.score_prediction) as judge:
            recovered_metrics = self.invoke()
        self.assertCountEqual(recovered_calls, {"length", "incomplete"})
        judge.assert_not_called()
        self.assertEqual(recovered_metrics["answer_review"]["coverage"]["valid_answers"], 4)
        self.assertEqual(recovered_metrics["answer_review"]["coverage"]["original_answer_fallback_questions"], 2)
        self.assertEqual(old_attempts, {name: (checkpoints / name).read_bytes() for name in old_attempts})
        with patch.object(web, "create_async_client") as factory, patch.object(web, "score_prediction") as judge:
            self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertEqual(snapshot(self.source), self.source_bytes)

    def test_dry_run_is_write_free_and_retains_thinking_with_bounded_single_round(self):
        with patch.object(web, "create_async_client") as factory, patch.object(web, "score_prediction") as judge:
            plan = self.invoke(dry_run=True)
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(plan["max_completion_tokens"], 8192)
        self.assertEqual(plan["max_review_rounds"], 1)
        self.assertEqual(plan["max_validation_repair_rounds"], 0)
        self.assertEqual(plan["max_local_lookup_batches"], 0)
        self.assertEqual(plan["runtime_policy"]["concurrency"], 4)
        self.assertEqual(plan["runtime_policy"]["transport_attempts"], 1)
        self.assertEqual(snapshot(self.source), self.source_bytes)

    def test_concurrency_never_exceeds_four_and_identity_change_refuses_resume(self):
        active, peak, calls = 0, 0, []
        release = asyncio.Event()

        async def handler(request):
            nonlocal active, peak
            calls.append(self.assert_request(request))
            active += 1
            peak = max(peak, active)
            try:
                if len(calls) == 4:
                    await asyncio.sleep(0.03)
                    release.set()
                await asyncio.wait_for(release.wait(), 1)
                return response()
            finally:
                active -= 1

        with patch.object(web, "create_async_client", return_value=client_for(handler)):
            self.invoke()
        self.assertEqual(peak, 4)
        self.assertEqual(active, 0)
        self.assertCountEqual(calls, {row["question_id"] for row in self.prompts})
        with patch.object(runner, "MAX_TOKENS", 4096), patch.object(web, "create_async_client") as factory:
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                self.invoke()
        factory.assert_not_called()
        self.assertEqual(snapshot(self.source), self.source_bytes)

    def test_empty_sources_are_explicit_unreviewed_fallback_in_full_denominator(self):
        self.prompts = [self.prompts[0]]
        self.prompts[0]["memory_context"] = []
        self.records = [self.records[0]]
        self.records[0]["memory_context"] = []
        write_source(self.source, self.prompts, self.records)
        (self.source / "run_args.json").write_text(json.dumps(self.settings))
        with patch.object(web, "create_async_client") as factory, patch.object(web, "score_prediction") as judge:
            metrics = self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        stats = metrics["answer_review"]
        self.assertEqual(stats["statuses"], {"no_saved_sources": 1})
        self.assertEqual(stats["coverage"]["preflight_skipped_questions"], 1)
        self.assertEqual(stats["coverage"]["valid_answers"], 0)
        self.assertEqual(stats["coverage"]["original_answer_fallback_questions"], 1)
        self.assertEqual(metrics["overall"]["count_all_questions"], 1)
        self.assertEqual(metrics["overall"]["overall_full_set"], 0.0)
        self.assertEqual(self.rows()["changed"]["response_raw"], self.records[0]["response_raw"])

    def test_absolute_deadline_closes_partial_response_without_retry_or_revision(self):
        self.prompts, self.records = self.prompts[:1], self.records[:1]
        write_source(self.source, self.prompts, self.records)
        (self.source / "run_args.json").write_text(json.dumps(self.settings))
        calls = []

        class StalledBody(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield frame({"choices": [{"index": 0, "delta": {"content": json.dumps(assessment())},
                                           "finish_reason": None}]})
                await asyncio.Future()

            async def aclose(self):
                self.closed = True

        body = StalledBody()

        async def stalled(request):
            calls.append(self.assert_request(request))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

        with patch.object(runner, "REQUEST_TIMEOUT_SECONDS", 0.03), \
             patch.object(web, "create_async_client", return_value=client_for(stalled)), \
             patch.object(web, "score_prediction") as judge:
            metrics = self.invoke()
        self.assertEqual(calls, ["changed"])
        self.assertTrue(body.closed)
        judge.assert_not_called()
        self.assertEqual(metrics["answer_review"]["statuses"], {"review_failed": 1})
        self.assertEqual(metrics["answer_review"]["applied_revisions"], 0)
        self.assertEqual(self.rows()["changed"]["response_raw"], self.records[0]["response_raw"])

    def test_interrupt_saves_one_attempt_closes_stream_and_does_not_retry(self):
        from evaluation import probe_review_http as common
        from evaluation.review_reader import ReviewStore
        old_limit = common.MAX_BODY_BYTES
        calls = []

        async def scenario():
            reading = asyncio.Event()

            class WaitingBody(httpx.AsyncByteStream):
                closed = False

                async def __aiter__(self):
                    yield frame({"choices": [{"index": 0, "delta": {"reasoning_content": "PRIVATE_REASONING_SENTINEL"},
                                              "finish_reason": None}]})
                    reading.set()
                    await asyncio.Future()

                async def aclose(self):
                    self.closed = True

            body = WaitingBody()

            async def handler(request):
                calls.append(self.assert_request(request))
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

            args = web.reader_args(self.settings, concurrency=4, max_completion_tokens=8192)
            jobs = runner.prepare_jobs(self.records[:1], self.prompts[:1])
            store = ReviewStore(self.output / "review_checkpoints", "fixture-fingerprint")
            with patch.object(web, "create_async_client", return_value=client_for(handler)), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                task = asyncio.create_task(runner.generate_reviews(args, jobs, store))
                await asyncio.wait_for(reading.wait(), 1)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertTrue(body.closed)
            saved = store.attempts(jobs["changed"])
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0]["status"], "interrupted")
            self.assertEqual(saved[0]["response_raw"], "")
            self.assertNotIn("PRIVATE_REASONING_SENTINEL", json.dumps(saved))
            self.assertIsNone(store.result(jobs["changed"]))

        asyncio.run(scenario())
        self.assertEqual(calls, ["changed"])
        self.assertEqual(common.MAX_BODY_BYTES, old_limit)


if __name__ == "__main__":
    unittest.main()
