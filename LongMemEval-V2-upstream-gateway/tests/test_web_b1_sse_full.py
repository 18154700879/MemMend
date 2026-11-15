"""Full Web B1 repair/resume regressions over the real SDK and mocked SSE."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

import run_web_b1_sse_100k as runner
from evaluation import probe_review_http as common
from evaluation import review_reader as v2
from evaluation import review_web_evidence as web
from evaluation.replay_reader import reader_args
from tests.test_review_web_evidence import record, web_prompt, write_source


USAGE = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}


def supported_answer():
    fact = {"kind": "property", "ref": "S2.O3", "property": "value", "value": "In Stock"}
    scope = {"kind": "property", "ref": "S2.O2", "property": "name", "value": "Inventory panel"}
    return {
        "decision": "ANSWER", "answer": "In Stock", "answer_kind": "direct",
        "checks": [
            {"id": cid, "status": "supported", "refs": [binding["ref"]],
             "reason": "The recorded stock status is selected.", "bindings": [copy.deepcopy(binding)]}
            for cid, binding in (("scope", scope), ("premise", fact), ("answer", fact))
        ],
    }


def sse_frame(value):
    return ("data: " + json.dumps(value) + "\r\n\r\n").encode()


def sse_response(proposal, *, finish="stop"):
    text = json.dumps(proposal)
    split = len(text) // 2
    body = b": heartbeat\r\n\r\n"
    for delta in ({"reasoning_content": "PRIVATE_REASONING_SENTINEL"},
                  {"content": text[:split]}, {"content": text[split:]}):
        body += sse_frame({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
    body += sse_frame({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    body += sse_frame({"choices": [], "usage": USAGE})
    body += b"data: [DONE]\r\n\r\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def mock_client(handler):
    return AsyncOpenAI(
        api_key="fixture-secret", base_url="https://gateway.test/v1", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


class FullSseReviewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.output = self.root / "source", self.root / "sse_review"
        prompt = web_prompt()
        prompt["question_item"]["answer"] = "NESTED_GOLD_SENTINEL"
        prompt["category"] = "GOLD_LABEL_SENTINEL"
        original = record(prompt, "Out of Stock", False)
        original["response_raw"] = "OLD_ANSWER_SENTINEL \\boxed{Out of Stock}"
        self.prompts, self.records = [prompt], [original]
        write_source(self.source, self.prompts, self.records)
        self.source_bytes = {p.name: p.read_bytes() for p in self.source.iterdir()}

    def run_review(self, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return runner.run_review(run_dir=self.source, output_dir=self.output, **kwargs)

    def read_rows(self, name):
        return [json.loads(line) for line in (self.output / name).read_text().splitlines()]

    def assert_source_unchanged(self):
        self.assertEqual(self.source_bytes, {p.name: p.read_bytes() for p in self.source.iterdir()})

    def assert_reader_input_blind(self, messages):
        text = json.dumps(messages)
        for sentinel in ("OLD_ANSWER_SENTINEL", "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL",
                         "NESTED_GOLD_SENTINEL", "GOLD_LABEL_SENTINEL", "PRIVATE_REASONING_SENTINEL"):
            self.assertNotIn(sentinel, text)
        self.assertNotIn('"answer_gold"', text)

    def test_real_validation_repairs_then_original_grader_scores_and_resume_reuses(self):
        bad = supported_answer()
        bad["checks"][2]["bindings"][0]["value"] = "Out of Stock"
        proposals = iter((bad, supported_answer()))
        requests = []

        async def respond(request):
            requests.append(json.loads(request.content))
            return sse_response(next(proposals))

        original_method, original_files = web.METHOD, web.METHOD_FILES
        original_request, original_limit = v2.request_review, common.MAX_BODY_BYTES
        with patch.object(web, "create_async_client", return_value=mock_client(respond)) as factory, \
             patch.object(web, "validate_assessment", wraps=web.validate_assessment) as validate, \
             patch.object(web, "score_prediction", wraps=web.score_prediction) as score:
            metrics = self.run_review()
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(validate.call_count, 2)
        self.assertEqual(score.call_count, 1)
        self.assertEqual(len(requests), 2)
        for request in requests:
            self.assertIs(request["stream"], True)
            self.assertEqual(request["max_tokens"], 100000)
            self.assertNotIn("max_completion_tokens", request)
            self.assertEqual(request["model"], "userprofile_reader_2")
            self.assertEqual(request["temperature"], 0.6)
            self.assert_reader_input_blind(request["messages"])
        self.assertIn("validation_repair", requests[1]["messages"][-1]["content"])

        review = self.read_rows("review_outputs.jsonl")[0]
        self.assertEqual([r["validation"]["valid"] for r in review["review"]["rounds"]], [False, True])
        self.assertEqual([a["status"] for a in review["attempts"]], ["ok", "ok"])
        for event in review["attempts"]:
            self.assertIs(event["request_parameters"]["stream"], True)
            self.assertEqual(event["request_parameters"]["max_tokens"], 100000)
            self.assertTrue(event["transport"]["done_marker"])
        self.assertEqual(review["review"]["followup_kind"], "validation_repair")
        self.assertNotIn("PRIVATE_REASONING_SENTINEL", json.dumps(review))
        stats = metrics["answer_review"]
        self.assertEqual(stats["revisions_after_validation_repair"], 1)
        self.assertEqual(stats["applied_revisions"], 1)
        self.assertEqual((stats["original_correct"], stats["final_correct"], stats["net_correct_change"]), (0, 1, 1))
        self.assertEqual(stats["scores_new"], 1)
        self.assertEqual(metrics["tokens"]["reviewer_known"], {key: 2 * value for key, value in USAGE.items()})
        result = self.read_rows("per_question.jsonl")[0]
        self.assertTrue(result["score_bool"])
        self.assertEqual(result["response_parsed_boxed"], "In Stock")
        self.assertNotIn("answer_review", score.call_args.args[0])

        manifest = json.loads((self.output / "answer_review_manifest.json").read_text())
        identity = manifest["identity"]
        self.assertEqual(identity["condition_review_method"], "saved_web_evidence_review_b1_sse")
        self.assertIn("run_web_b1_sse_100k.py", identity["method_sha256"])
        self.assertIn("evaluation/probe_review_http.py", identity["method_sha256"])
        self.assertEqual(identity["settings"]["max_completion_tokens"], 100000)
        self.assertIs(identity["settings"]["review_request_stream"], True)
        self.assertEqual(identity["settings"]["review_response_body_limit_bytes"], 64 * 1024 * 1024)
        self.assertIs(stats["transport_policy"]["stream"], True)
        checkpoints = {str(p.relative_to(self.output)): p.read_bytes()
                       for directory in ("review_checkpoints", "score_checkpoints")
                       for p in (self.output / directory).rglob("*.json")}
        with patch.object(web, "create_async_client") as factory, \
             patch.object(web, "score_prediction") as score:
            resumed = self.run_review()["answer_review"]
        factory.assert_not_called()
        score.assert_not_called()
        self.assertEqual(resumed["scores_reused"], 1)
        self.assertEqual(resumed["scores_new"], 0)
        self.assertEqual(resumed["requests_started"], 2)
        self.assertEqual(checkpoints, {name: (self.output / name).read_bytes() for name in checkpoints})
        invocations = json.loads((self.output / "answer_review_manifest.json").read_text())["invocations"]
        self.assertEqual([entry["resume"] for entry in invocations], [False, True])
        self.assertEqual((web.METHOD, web.METHOD_FILES), (original_method, original_files))
        self.assertIs(v2.request_review, original_request)
        self.assertEqual(common.MAX_BODY_BYTES, original_limit)
        self.assert_source_unchanged()

    def test_length_finished_json_is_not_validated_or_scored_and_usage_is_saved(self):
        requests = []

        async def respond(request):
            requests.append(request)
            # Even syntactically valid JSON cannot turn a truncated generation
            # into a completed assessment.
            return sse_response(supported_answer(), finish="length")

        with patch.object(web, "create_async_client", return_value=mock_client(respond)), \
             patch.object(web, "validate_assessment") as validate, \
             patch.object(web, "score_prediction") as score:
            metrics = self.run_review()
        validate.assert_not_called()
        score.assert_not_called()
        self.assertEqual(len(requests), 1)
        review = self.read_rows("review_outputs.jsonl")[0]
        self.assertEqual(review["review"]["status"], "review_failed")
        self.assertEqual(len(review["attempts"]), 1)
        event = review["attempts"][0]
        self.assertNotEqual(event["status"], "ok")
        self.assertEqual(event["finish_reason"], "length")
        self.assertEqual(event["usage"], USAGE)
        self.assertEqual(event["http"]["content_type"], "text/event-stream")
        self.assertGreater(event["http"]["response_bytes"], 0)
        self.assertEqual(metrics["tokens"]["reviewer_known"], USAGE)
        self.assertEqual(metrics["answer_review"]["applied_revisions"], 0)
        result = self.read_rows("per_question.jsonl")[0]
        self.assertEqual(result["response_raw"], self.records[0]["response_raw"])
        self.assertFalse(result["score_bool"])
        self.assert_source_unchanged()

    def test_dry_run_reports_fixed_budget_and_restores_original_runtime(self):
        original = (web.METHOD, web.METHOD_FILES, v2.request_review, common.MAX_BODY_BYTES, web.reader_args)
        with patch.object(web, "create_async_client") as factory:
            plan = self.run_review(dry_run=True)
        factory.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(plan["method"], "saved_web_evidence_review_b1_sse")
        self.assertEqual(plan["max_completion_tokens"], 100000)
        self.assertEqual(plan["runtime_policy"]["concurrency"], 8)
        self.assertEqual(plan["runtime_policy"]["request_timeout_seconds"], 1200)
        self.assertEqual(plan["runtime_policy"]["question_timeout_seconds"], 5100)
        self.assertEqual((web.METHOD, web.METHOD_FILES, v2.request_review, common.MAX_BODY_BYTES, web.reader_args), original)
        self.assert_source_unchanged()


class SseCancellationTest(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_closes_stream_and_checkpoints_once_without_retry(self):
        reading = asyncio.Event()

        class WaitingBody(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield sse_frame({"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}]})
                reading.set()
                await asyncio.Future()

            async def aclose(self):
                self.closed = True

        body, requests = WaitingBody(), []

        async def respond(request):
            requests.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

        args = reader_args({"model": "fixture_reader", "base_url": "https://gateway.test/v1"},
                           max_completion_tokens=100000)
        job = {"question_id": "cancel", "input_sha256": "fixture-input"}
        messages = [{"role": "user", "content": "fixture"}]
        with tempfile.TemporaryDirectory() as temp:
            store = v2.ReviewStore(Path(temp), "fixture-run")
            client = mock_client(respond)
            try:
                with runner.sse_runtime():
                    task = asyncio.create_task(store.call_round(
                        job, 1, messages, client=client, args=args,
                        policy=v2.ReviewPolicy(request_timeout_seconds=5, transport_attempts=2),
                    ))
                    try:
                        await asyncio.wait_for(reading.wait(), 1)
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(task, 1)
                    finally:
                        if not task.done():
                            task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                self.assertEqual(len(requests), 1)
                attempts = store.attempts(job)
                self.assertEqual(len(attempts), 1)
                self.assertEqual(attempts[0]["status"], "interrupted")
                self.assertTrue(body.closed)
            finally:
                await client.close()


if __name__ == "__main__":
    unittest.main()
