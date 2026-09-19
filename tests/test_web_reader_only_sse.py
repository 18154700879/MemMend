"""Original-prompt Reader replay through real SDK SSE and local grading only."""
from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

import run_web_reader_only_sse as runner
from evaluation import harness
from evaluation import probe_review_http as common
from evaluation import replay_reader as replay
from evaluation import review_web_evidence as web
from tests.test_review_web_evidence import record, web_prompt, write_source


USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}


def frame(value):
    return ("data: " + json.dumps(value) + "\n\n").encode()


def response(*, finish="stop", done=True, reasoning_only=False):
    delta = ({"reasoning_content": "PRIVATE_REASONING_SENTINEL"} if reasoning_only
             else {"content": "New Reader answer. \\boxed{In Stock}"})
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


class OriginalReaderReplayTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, self.output = self.root / "source", self.root / "reader_only"
        self.prompts = [web_prompt(qid) for qid in ("ok", "length", "incomplete", "reasoning", "f23807ed")]
        for row in self.prompts:
            row["messages"][0]["content"] += " " + row["question_id"]
            row["question_item"]["answer"] = "NESTED_GOLD_SENTINEL"
            row["memory_context"].append({"type": "image", "value": "/fixture/saved.png"})
            row["messages"][1]["content"].insert(-1, {
                "type": "image_url", "image_url": {"url": "data:image/png;base64,SAVED_IMAGE_SENTINEL"}})
        long_row = self.prompts[-1]
        old_state = long_row["memory_context"][2]["value"]
        truncated_state = "State 0 (step 0)\n- URL: http://localhost:9083/admin/catalog/product/\n- Action: noop()\n"
        long_row["memory_context"][2]["value"] = truncated_state
        for part in long_row["messages"][1]["content"]:
            if part.get("text") == old_state:
                part["text"] = truncated_state
        long_row.update(memory_context_was_truncated=True, memory_context_token_count=176382,
                        memory_context_original_token_count=190000)
        for row in self.prompts:
            row["prompt_messages"] = copy.deepcopy(row["messages"])
        self.records = [record(row, "In Stock" if row["question_id"] != "ok" else "Out of Stock",
                               row["question_id"] != "ok") for row in self.prompts]
        for row in self.records:
            row["response_raw"] = "OLD_ANSWER_SENTINEL " + row["response_raw"]
        write_source(self.source, self.prompts, self.records)
        self.settings = json.loads((self.source / "run_args.json").read_text())
        self.settings.update(model="fixture_saved_reader", reader_enable_thinking=True,
                             max_completion_tokens=20000, temperature=0.6, top_p=0.9, top_k=20,
                             presence_penalty=0.2, repetition_penalty=1.05)
        (self.source / "run_args.json").write_text(json.dumps(self.settings))
        self.source_bytes = snapshot(self.source)
        self.expected_messages = {row["question_id"]: row["messages"] for row in self.prompts}
        self.enterContext(patch.object(runner, "RETRY_DELAY_SECONDS", 0))

    def invoke(self, **kwargs):
        with ExitStack() as stack:
            guards = [stack.enter_context(patch.object(module, name, side_effect=AssertionError(name + " must not run")))
                      for module, name in (
                          (harness, "build_prompt_row"), (harness, "build_prompt_row_with_per_question_memory"),
                          (harness, "build_memory"), (web, "prepare_jobs"), (web, "validate_assessment"))]
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            result = runner.run_reader_only(run_dir=self.source, output_dir=self.output, **kwargs)
            for guard in guards:
                guard.assert_not_called()
            return result

    def rows(self):
        return {row["question_id"]: row for row in replay.load_rows(self.output / "per_question.jsonl")}

    def assert_request(self, request):
        body = json.loads(request.content)
        qid = body["messages"][0]["content"].split()[-1]
        self.assertEqual(body["messages"], self.expected_messages[qid])
        self.assertEqual({key: value for key, value in body.items() if key != "messages"}, {
            "model": "fixture_saved_reader", "max_tokens": 20000, "stream": True,
            "temperature": 0.6, "top_p": 0.9, "top_k": 20, "presence_penalty": 0.2,
            "repetition_penalty": 1.05,
        })
        serialized = json.dumps(body)
        self.assertIn("ANALYSIS_SENTINEL", serialized)
        self.assertIn("SAVED_IMAGE_SENTINEL", serialized)
        for sentinel in ("NESTED_GOLD_SENTINEL", "OLD_ANSWER_SENTINEL", '"answer_gold"'):
            self.assertNotIn(sentinel, serialized)
        return qid

    def test_all_original_prompts_fail_closed_then_resume_reader_and_score_caches(self):
        original_runtime = replay.reader_args, replay.generate_all_reader_outputs, common.MAX_BODY_BYTES
        calls = Counter()

        async def initial(request):
            qid = self.assert_request(request)
            calls[qid] += 1
            return response(finish="length" if qid == "length" else "stop",
                            done=qid != "incomplete", reasoning_only=qid == "reasoning")

        with patch.object(harness, "create_async_client", return_value=client_for(initial)) as factory, \
             patch.object(replay, "score_prediction", wraps=replay.score_prediction) as judge:
            metrics = self.invoke()
        self.assertEqual(factory.call_args.args[-1], 600)
        self.assertEqual(calls, Counter(ok=1, length=1, incomplete=2, reasoning=1, f23807ed=1))
        self.assertEqual({call.args[0]["question_id"] for call in judge.call_args_list}, {"ok", "f23807ed"})
        self.assertEqual(metrics["overall"]["count_all_questions"], 5)
        self.assertEqual(metrics["overall"]["overall_full_set"], 2 / 5)
        self.assertEqual(metrics["reader_replay"]["selected_questions"], 5)
        self.assertEqual(metrics["reader_replay"]["selection"], "all")
        self.assertEqual(metrics["reader_replay"]["evidence_policy"], "original")
        self.assertEqual(metrics["reader_replay"]["changed_prompts"], 0)
        first_rows = self.rows()
        failed = {"length", "incomplete", "reasoning"}
        for qid in failed:
            self.assertEqual(first_rows[qid]["response_raw"], "")
            self.assertEqual(first_rows[qid]["response_parsed_boxed"], "")
            self.assertFalse(first_rows[qid]["score_bool"])
            self.assertEqual(first_rows[qid]["score"], 0.0)
            self.assertEqual(first_rows[qid]["reader_diagnostics"]["status"], "failed")
            self.assertEqual(first_rows[qid]["usage"], {key: value * calls[qid] for key, value in USAGE.items()})
        self.assertTrue(first_rows["f23807ed"]["memory_context_was_truncated"])
        self.assertEqual(first_rows["f23807ed"]["memory_context_token_count"], 176382)
        transport = self.output / "reader_transport_checkpoints"
        for path in transport.glob("*/round_1/attempt_*.json"):
            event = json.loads(path.read_text())
            if event["question_id"] in failed:
                self.assertEqual(event["response_raw"], "")
                self.assertNotEqual(event["status"], "ok")
            self.assertNotIn("PRIVATE_REASONING_SENTINEL", path.read_text())
        manifest_path = self.output / "reader_replay_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest["identity"]["settings"]["max_completion_tokens"], 20000)
        self.assertTrue(manifest["identity"]["settings"]["reader_enable_thinking"])
        old_readers, old_transport = snapshot(self.output / "reader_checkpoints"), snapshot(transport)
        old_scores = {qid: (self.output / "score_checkpoints" / f"{qid}.json").read_bytes()
                      for qid in ("ok", "f23807ed")}
        resumed_calls = []

        async def recovered(request):
            resumed_calls.append(self.assert_request(request))
            return response()

        with patch.object(harness, "create_async_client", return_value=client_for(recovered)), \
             patch.object(replay, "score_prediction", wraps=replay.score_prediction) as judge:
            completed = self.invoke()
        self.assertCountEqual(resumed_calls, failed)
        self.assertEqual({call.args[0]["question_id"] for call in judge.call_args_list}, failed)
        self.assertEqual(completed["overall"]["overall_full_set"], 1.0)
        self.assertEqual(completed["overall"]["count_all_questions"], 5)
        self.assertEqual(json.loads(manifest_path.read_text())["identity"], manifest["identity"])
        self.assertEqual(json.loads(manifest_path.read_text())["fingerprint"], manifest["fingerprint"])
        for directory, previous in ((self.output / "reader_checkpoints", old_readers), (transport, old_transport)):
            self.assertEqual(previous, {name: (directory / name).read_bytes() for name in previous})
        self.assertEqual(old_scores, {qid: (self.output / "score_checkpoints" / f"{qid}.json").read_bytes()
                                     for qid in old_scores})
        completed_checkpoints = {directory: snapshot(self.output / directory) for directory in
                                 ("reader_checkpoints", "reader_transport_checkpoints", "score_checkpoints")}
        with patch.object(harness, "create_async_client") as factory, patch.object(replay, "score_prediction") as judge:
            again = self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertEqual(again["overall"]["count_all_questions"], 5)
        self.assertEqual(completed_checkpoints, {name: snapshot(self.output / name) for name in completed_checkpoints})
        self.assertEqual(snapshot(self.source), self.source_bytes)
        self.assertEqual((replay.reader_args, replay.generate_all_reader_outputs, common.MAX_BODY_BYTES), original_runtime)

    def test_five_saved_prompts_have_at_most_four_active_requests(self):
        active, peak, calls = 0, 0, []
        release = asyncio.Event()

        async def respond(request):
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

        with patch.object(harness, "create_async_client", return_value=client_for(respond)):
            metrics = self.invoke()
        self.assertEqual(peak, 4)
        self.assertEqual(active, 0)
        self.assertCountEqual(calls, self.expected_messages)
        self.assertEqual(metrics["reader_replay"]["concurrency"], 4)
        self.assertEqual(snapshot(self.source), self.source_bytes)

    def test_dry_run_preserves_source_budget_and_rejects_disabled_thinking(self):
        with patch.object(harness, "create_async_client") as client, patch.object(replay, "score_prediction") as judge:
            plan = self.invoke(dry_run=True)
            self.assertEqual(plan["max_completion_tokens"], 20000)
            self.assertEqual(plan["reader_model"], "fixture_saved_reader")
            self.assertEqual(plan["selected_questions"], 5)
            self.assertEqual(plan["changed_prompts"], 0)
            self.assertFalse(self.output.exists())
            self.assertEqual(snapshot(self.source), self.source_bytes)
            self.settings["reader_enable_thinking"] = False
            (self.source / "run_args.json").write_text(json.dumps(self.settings))
            with self.assertRaisesRegex(RuntimeError, "thinking must be enabled"):
                self.invoke(dry_run=True)
        client.assert_not_called()
        judge.assert_not_called()
        self.assertFalse(self.output.exists())


class ReaderCancellationTest(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_saves_one_failed_transport_attempt_closes_and_never_retries(self):
        reading = asyncio.Event()

        class WaitingBody(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield frame({"choices": [], "usage": USAGE})
                yield frame({"choices": [{"index": 0, "delta": {"content": "partial \\boxed{In Stock}"},
                                            "finish_reason": None}]})
                reading.set()
                await asyncio.Future()

            async def aclose(self):
                self.closed = True

        body, requests, callbacks = WaitingBody(), [], []

        async def respond(request):
            requests.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / "reader_replay_manifest.json").write_text(json.dumps({"fingerprint": "fixture-run"}))
            args = replay.reader_args({"model": "fixture_saved_reader", "base_url": "https://gateway.test/v1",
                                       "max_completion_tokens": 20000, "reader_enable_thinking": True,
                                       "timeout_seconds": 5}, concurrency=4)
            client = client_for(respond)
            with patch.object(harness, "create_async_client", return_value=client), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                task = asyncio.create_task(runner.generate_reader_outputs(
                    args, [web_prompt("cancel")], output_dir=output_dir,
                    on_output=lambda qid, value: callbacks.append((qid, value)),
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
            self.assertEqual(callbacks, [])
            self.assertTrue(body.closed)
            self.assertTrue(client.is_closed())
            paths = list((output_dir / "reader_transport_checkpoints").glob("*/round_1/attempt_*.json"))
            self.assertEqual(len(paths), 1)
            attempt = json.loads(paths[0].read_text())
            self.assertEqual(attempt["status"], "interrupted")
            self.assertEqual(attempt["response_raw"], "")
            self.assertEqual(attempt["usage"], USAGE)


if __name__ == "__main__":
    unittest.main()
