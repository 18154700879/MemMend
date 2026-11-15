"""Fresh Reader uses mocked HTTP only; no dataset/model/credential access."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI

from evaluation import fresh_enterprise_reader as fresh
from evaluation import harness, probe_review_http


def args(root):
    return SimpleNamespace(
        domain="enterprise", model=fresh.MODEL, base_url="https://fixture.invalid/v1",
        reader_enable_thinking=True, reader_max_concurrent_requests=fresh.CONCURRENCY,
        max_completion_tokens=fresh.MAX_COMPLETION_TOKENS, timeout_seconds=fresh.REQUEST_TIMEOUT_SECONDS,
        output_dir=str(root), api_keys_env="FIXTURE_KEYS", api_key_env="FIXTURE_KEY", api_key_file=None,
        reasoning_effort=None, temperature=.6, top_p=.95, top_k=20,
        presence_penalty=None, repetition_penalty=None, resume_prompt_build=False,
    )


def row(qid="example"):
    return {"question_id": qid, "messages": [{"role": "user", "content": "fresh evidence"}],
            "answer_gold": "NEVER_SENT_GOLD", "score": 1, "is_abstention_problem": True,
            "response_raw": "NEVER_SENT_OLD_ANSWER"}


def event(delta=None, finish=None, usage=None):
    value = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    if usage is not None:
        value["usage"] = usage
    return ("data: " + json.dumps(value) + "\n\n").encode()


def body(text=r"\boxed{answer}", finish="stop"):
    return (event({"reasoning_content": "private reasoning"}) + event({"content": text})
            + event(finish=finish, usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14})
            + b"data: [DONE]\n\n")


class Stream(httpx.AsyncByteStream):
    def __init__(self, value, *, stall=False, started=None):
        self.value, self.stall, self.started, self.closed = value, stall, started, False

    async def __aiter__(self):
        if self.started:
            self.started.set()
        yield self.value
        if self.stall:
            await asyncio.Future()

    async def aclose(self):
        self.closed = True


class FreshReaderTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.options = args(self.root)
        self.calls = []
        self.created = []
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()

    def tearDown(self):
        self.temp.cleanup()

    def factory(self, handler):
        async def handle(request):
            self.calls.append(request)
            return await handler(request)

        def create(*unused):
            client = AsyncOpenAI(api_key="fixture-secret", base_url=self.options.base_url,
                max_retries=10, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
            self.created.append(client)
            return client
        return create

    async def invoke(self, handler, rows=None, callback=None):
        with patch.object(harness, "create_async_client", side_effect=self.factory(handler)), \
             patch.object(fresh, "load_credentials", return_value=["fixture-secret"]), \
             redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return await fresh.generate_all_reader_outputs(self.options, rows or [row()], on_output=callback)

    def artifact(self, name):
        return [json.loads(line) for line in (self.root / name).read_text().splitlines()]

    async def test_complete_sse_preserves_harness_shape_and_request_settings(self):
        async def handler(request):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())
        seen = []
        output = (await self.invoke(handler, callback=lambda qid, value: seen.append(qid)))["example"]
        self.assertEqual(output["response_parsed_boxed"], "answer")
        self.assertEqual(output["response_raw"], r"\boxed{answer}")
        self.assertEqual(output["usage"], {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14})
        self.assertEqual(output["reader_diagnostics"]["status"], "ok")
        self.assertEqual(seen, ["example"])
        self.assertTrue(self.created[0].is_closed())
        self.assertEqual(len(self.calls), 1)
        request = json.loads(self.calls[0].content)
        self.assertEqual(request["model"], "userprofile_reader_2")
        self.assertEqual(request["max_tokens"], 20000)
        self.assertTrue(request["stream"])
        self.assertEqual(request["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual((request["temperature"], request["top_p"], request["top_k"]), (.6, .95, 20))
        self.assertNotIn("NEVER_SENT", self.calls[0].content.decode())
        self.assertEqual(len(self.artifact("fresh_reader_outputs.jsonl")), 1)
        diagnostic = self.artifact("fresh_reader_transport.jsonl")[0]
        self.assertEqual(diagnostic["status"], "ok")
        self.assertNotIn("messages", diagnostic["request_parameters"])
        self.assertNotIn("fixture-secret", json.dumps(diagnostic) + self.stdout.getvalue())
        self.assertNotIn("private reasoning", json.dumps(output))

    async def test_incomplete_or_non_sse_fragments_never_become_answers(self):
        fixtures = [
            (body(finish="length"), "text/event-stream", "output_token_limit"),
            (event({"content": r"\boxed{wrong}"}, "stop"), "text/event-stream", "stream_incomplete"),
            (event({"reasoning_content": r"\boxed{wrong}"}, "stop") + b"data: [DONE]\n\n",
             "text/event-stream", "reasoning_only"),
            (b'data: {bad}\n\n' + body(), "text/event-stream", "invalid_response_payload"),
            (json.dumps({"choices": [{"message": {"content": "wrong"}, "finish_reason": "stop"}]}).encode(),
             "application/json", "stream_not_returned"),
        ]
        index = 0
        async def handler(request):
            nonlocal index
            value, mime, _ = fixtures[index]
            index += 1
            return httpx.Response(200, headers={"content-type": mime}, content=value)
        outputs = await self.invoke(handler, [row(str(i)) for i in range(len(fixtures))])
        for i, (_, _, status) in enumerate(fixtures):
            output = outputs[str(i)]
            self.assertEqual(output["response_raw"], "")
            self.assertEqual(output["response_parsed_boxed"], "")
            self.assertEqual(output["reader_diagnostics"]["status"], "failed")
            self.assertEqual(output["reader_diagnostics"]["transport_status"], status)
        self.assertEqual(len(self.calls), len(fixtures))

    async def test_http_error_does_not_retry_and_does_not_echo_error_message(self):
        async def handler(request):
            return httpx.Response(503, json={"error": {"message": "fixture-secret NEVER_SENT_GOLD overload"}})
        output = (await self.invoke(handler))["example"]
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(output["reader_diagnostics"]["transport_status"], "http_error")
        self.assertEqual(output["usage"]["completion_tokens"], 0)
        self.assertTrue(output["reader_diagnostics"]["usage_missing"])
        all_saved = "".join(p.read_text() for p in self.root.iterdir())
        self.assertNotIn("fixture-secret", all_saved + self.stdout.getvalue())
        self.assertNotIn("NEVER_SENT_GOLD", all_saved + self.stdout.getvalue())

    async def test_deadline_cuts_stalled_stream_without_retry(self):
        stream = Stream(event({"content": r"\boxed{partial}"}), stall=True)
        async def handler(request):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)
        with patch.object(fresh, "REQUEST_TIMEOUT_SECONDS", .025):
            self.options.timeout_seconds = .025
            started = time.monotonic()
            output = (await self.invoke(handler))["example"]
            self.assertLess(time.monotonic() - started, .5)
        self.assertEqual(output["reader_diagnostics"]["transport_status"], "client_timeout")
        self.assertEqual(output["response_raw"], "")
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(stream.closed)

    async def test_cancellation_is_logged_and_propagated(self):
        started = asyncio.Event()
        stream = Stream(event({"content": "partial"}), stall=True, started=started)
        async def handler(request):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)
        task = asyncio.create_task(self.invoke(handler))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.artifact("fresh_reader_transport.jsonl")[0]["status"], "interrupted")
        self.assertEqual(self.artifact("fresh_reader_outputs.jsonl"), [])
        self.assertTrue(stream.closed)
        self.assertTrue(self.created[0].is_closed())

    async def test_eight_simultaneous_requests_at_most_one_per_question(self):
        active, maximum = 0, 0
        async def handler(request):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            await asyncio.sleep(.01)
            active -= 1
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())
        outputs = await self.invoke(handler, [row(str(i)) for i in range(19)])
        self.assertEqual(maximum, 8)
        self.assertEqual(len(outputs), 19)
        self.assertEqual(len(self.calls), 19)

    async def test_fresh_only_refuses_existing_artifact_before_credentials_or_http(self):
        path = self.root / "fresh_reader_outputs.jsonl"
        path.write_text("old data\n")
        with patch.object(fresh, "load_credentials") as credentials:
            with self.assertRaisesRegex(RuntimeError, "refuses existing"):
                await fresh.generate_all_reader_outputs(self.options, [row()])
            credentials.assert_not_called()
        self.assertEqual(path.read_text(), "old data\n")

    async def test_nonmatching_runtime_and_duplicate_ids_fail_before_http(self):
        self.options.reader_max_concurrent_requests = 4
        with self.assertRaisesRegex(RuntimeError, "reader_max_concurrent_requests=8"):
            await fresh.generate_all_reader_outputs(self.options, [row()])
        self.options.reader_max_concurrent_requests = 8
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            await fresh.generate_all_reader_outputs(self.options, [row(), row()])

    def test_install_is_reversible_and_transport_global_state_is_isolated(self):
        previous = harness.generate_all_reader_outputs
        builder, byte_limit = probe_review_http.build_reader_request, probe_review_http.MAX_BODY_BYTES
        restore = fresh.install(harness)
        try:
            self.assertIs(harness.generate_all_reader_outputs, fresh.generate_all_reader_outputs)
            isolated = fresh._load_transport()
            self.assertIsNot(isolated, probe_review_http)
            self.assertIs(isolated.build_reader_request, fresh.explicit_thinking_request)
            self.assertEqual(isolated.MAX_BODY_BYTES, 32 * 1024 * 1024)
            self.assertIs(probe_review_http.build_reader_request, builder)
            self.assertEqual(probe_review_http.MAX_BODY_BYTES, byte_limit)
        finally:
            restore()
        self.assertIs(harness.generate_all_reader_outputs, previous)


if __name__ == "__main__":
    unittest.main()
