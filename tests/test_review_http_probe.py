"""Transport diagnosis against synthetic checkpoints and mocked HTTP only."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from openai import AsyncOpenAI

from evaluation import probe_review_http as probe
from evaluation.replay_reader import reader_args
from evaluation.review_reader_conditions_v2 import ReviewPolicy, review
from tests.review_fixtures import event, prompt, record, write_source
from tests.test_reader_review import fake_client


def args():
    return reader_args({"model": "userprofile_reader_2", "base_url": "https://gateway.test/v1",
                        "temperature": .6, "top_p": .9, "top_k": 20}, concurrency=1)


def completion(content="OK", finish="stop"):
    return {"choices": [{"index": 0, "message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}


def sse_event(delta=None, finish=None):
    value = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    return ("data: " + json.dumps(value, ensure_ascii=False) + "\r\n\r\n").encode()


def sse_body(text="OK"):
    return sse_event({"content": text}) + sse_event(finish="stop") + b"data: [DONE]\r\n\r\n"


class Body(httpx.AsyncByteStream):
    def __init__(self, chunks, *, stall=False):
        self.chunks, self.stall, self.closed = chunks, stall, False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.stall:
            await asyncio.Future()

    async def aclose(self):
        self.closed = True


class ParserTest(unittest.TestCase):
    def test_split_sse_utf8_crlf_reasoning_heartbeat_and_usage(self):
        stream = (b": heartbeat\r\n\r\n" + sse_event({"reasoning_content": "分析"})
                  + sse_event({"content": "答案"}) + sse_event(finish="stop")
                  + b'data: {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}}\r\n\r\n'
                  + b"data: [DONE]\r\n\r\n")
        parser = probe.ResponseStats(True)
        for index, byte in enumerate(stream):
            parser.feed(bytes([byte]), index / 1000)
        result = parser.finish(2)
        self.assertTrue(result["complete"])
        self.assertEqual("".join(parser.content), "答案")
        self.assertEqual("".join(parser.reasoning), "分析")
        self.assertEqual(result["usage"]["total_tokens"], 15)
        self.assertEqual(result["heartbeats"], 1)
        self.assertLess(result["first_reasoning_seconds"], result["first_content_seconds"])
        self.assertEqual(result["body_bytes"], len(stream))
        self.assertNotIn("答案", json.dumps(result, ensure_ascii=False))

    def test_empty_partial_length_reasoning_only_and_malformed_are_not_success(self):
        cases = [(b"", "empty_http_body"),
                 (sse_event({"content": "partial"}), "stream_incomplete"),
                 (sse_event({"content": "OK"}, "stop"), "stream_incomplete"),
                 (sse_event({"content": "partial"}, "length") + b"data: [DONE]\n\n", "output_token_limit"),
                 (sse_event({"reasoning": "thinking"}, "stop") + b"data: [DONE]\n\n", "reasoning_only"),
                 (sse_event(finish="stop") + b"data: [DONE]\n\n", "empty_model_content"),
                 (b"data: {bad}\n\n" + sse_body(), "invalid_response_payload"),
                 (b"data: [DONE]\n\n", "missing_or_unexpected_finish"),
                 (sse_event({"content": "partial"}, "stop") + b"data: [DONE]\n", "stream_incomplete")]
        for body, expected in cases:
            with self.subTest(expected=expected):
                parser = probe.ResponseStats(True)
                parser.feed(body, .5)
                result = parser.finish(1)
                self.assertEqual(result["status"], expected)
                self.assertFalse(result["complete"])

    def test_cr_only_delimiters_complete_at_eof(self):
        parser = probe.ResponseStats(True)
        parser.feed(sse_body().replace(b"\r\n", b"\r"), .1)
        self.assertTrue(parser.finish(.2)["complete"])

    def test_output_size_is_bounded(self):
        with patch.object(probe, "MAX_BODY_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "probe_response_size_limit"):
                probe.ResponseStats(True).feed(b"x" * 11, 0)


class HttpTest(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, response, *, streaming=False, timeout=1, secrets=()):
        calls = []
        async def handle(request):
            calls.append(request)
            return response
        client = AsyncOpenAI(api_key="fixture-reader-secret", base_url="https://gateway.test/v1", max_retries=0,
                             http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
        try:
            result, text = await probe.probe_one(client, args(), [{"role": "user", "content": "fixture"}],
                                                  streaming=streaming, timeout=timeout, secrets=secrets)
            self.assertEqual(len(calls), 1)
            return result, text
        finally:
            await client.close()

    async def test_http_200_zero_body_has_no_first_byte(self):
        result, text = await self.invoke(httpx.Response(200, headers={"content-type": "application/json"}, content=b""))
        self.assertEqual((result["http_status"], result["body_bytes"], result["status"]), (200, 0, "empty_http_body"))
        self.assertIsNone(result["first_body_byte_seconds"])
        self.assertIsNotNone(result["headers_seconds"])
        self.assertEqual(text, "")

    async def test_nonstream_complete_and_ids(self):
        result, text = await self.invoke(httpx.Response(200, json=completion(), headers={"x-request-id": "req-fixture-1"}))
        self.assertTrue(result["complete"])
        self.assertEqual(result["request_ids"], {"x-request-id": "req-fixture-1"})
        self.assertEqual(text, "OK")

    async def test_sse_done_closes_body_without_waiting_for_server_eof(self):
        body = Body([sse_body()], stall=True)
        result, text = await self.invoke(httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body), streaming=True)
        self.assertTrue(result["complete"])
        self.assertTrue(body.closed)
        self.assertEqual(text, "OK")

    async def test_json_instead_of_requested_sse_is_explicit(self):
        result, _ = await self.invoke(httpx.Response(200, json=completion()), streaming=True)
        self.assertFalse(result["complete"])
        self.assertEqual(result["status"], "stream_not_returned")
        self.assertEqual(result["finish_reason"], "stop")

    async def test_timeout_preserves_partial_sse_without_success(self):
        body = Body([sse_event({"content": "partial"})], stall=True)
        result, text = await self.invoke(httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body),
                                        streaming=True, timeout=.03)
        self.assertEqual(result["status"], "client_timeout")
        self.assertFalse(result["complete"])
        self.assertGreater(result["body_bytes"], 0)
        self.assertIsNotNone(result["first_content_seconds"])
        self.assertEqual(text, "partial")
        self.assertTrue(body.closed)

    async def test_cancel_preserves_partial_result_and_closes_stream(self):
        reading = asyncio.Event()
        class CancelBody(Body):
            async def __aiter__(self):
                yield sse_event({"content": "partial"})
                reading.set()
                await asyncio.Future()
        body = CancelBody([])
        task = asyncio.create_task(self.invoke(httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body), streaming=True))
        await asyncio.wait_for(reading.wait(), 1)
        task.cancel()
        result, text = await task
        self.assertEqual(result["status"], "interrupted")
        self.assertFalse(result["complete"])
        self.assertEqual(text, "partial")
        self.assertTrue(body.closed)

    async def test_http_error_keeps_categories_and_redacts_secrets(self):
        secret = "fixture-reader-secret"
        result, _ = await self.invoke(httpx.Response(503, json={"error": {
            "code": "backend_timeout", "type": secret, "message": "deadline exceeded " + secret}},
            headers={"x-request-id": secret, "x-trace-id": "trace-12", "content-type": "text/" + secret}), secrets=(secret,))
        self.assertEqual(result["status"], "http_error")
        self.assertEqual(result["upstream_error"]["code"], "backend_timeout")
        self.assertEqual(result["upstream_error"]["message_categories"], ["timeout_or_deadline"])
        self.assertEqual(result["content_type"], "other")
        self.assertNotIn(secret, json.dumps(result))
        self.assertNotIn("deadline exceeded", json.dumps(result))

    async def test_sse_error_keeps_sanitized_code(self):
        body = b'data: {"error": {"code": "context_length_exceeded", "message": "maximum context length"}}\n\n'
        result, _ = await self.invoke(httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body), streaming=True)
        self.assertEqual(result["status"], "upstream_error")
        self.assertEqual(result["upstream_error"]["message_categories"], ["context_or_request_limit"])


def failed_review(root):
    source, review_dir = root / "source", root / "reviewed"
    row = prompt("failed_q")
    row["answer_gold"] = row["question_item"]["answer"] = "DO_NOT_SEND_GOLD"
    write_source(source, [row], [record(row)])
    failure = event(None, "invalid_json_response", True, False)
    failure["http"].update(response_bytes=0, body_shape="empty")
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
         patch("evaluation.review_reader_conditions_v2.create_async_client", return_value=fake_client()), \
         patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=failure)):
        review(run_dir=source, output_dir=review_dir, selection="all", model="userprofile_reader_2",
               policy=ReviewPolicy(transport_attempts=1))
    return source, review_dir


def snapshot(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.review = failed_review(self.root)

    def test_exact_reconstruction_and_offline_inspection_preserve_files(self):
        before = snapshot(self.root)
        report, settings, job, reader_messages = probe.prepare_probe(self.review)
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual(report["question_id"], "failed_q")
        self.assertEqual(report["history"]["http_200_empty_attempts"], 1)
        self.assertTrue(report["input"]["checkpoint_messages_match"])
        self.assertNotEqual(job["messages"], reader_messages)
        self.assertNotIn("DO_NOT_SEND_GOLD", json.dumps(job["messages"]))
        self.assertNotIn("DO_NOT_SEND_GOLD", json.dumps(reader_messages))
        self.assertEqual(settings.model, "userprofile_reader_2")
        self.assertEqual(settings.max_completion_tokens, 20000)

    def test_changed_method_source_and_messages_are_rejected(self):
        with patch.object(probe, "file_sha256", return_value="different"):
            with self.assertRaisesRegex(RuntimeError, "Review implementation changed"):
                probe.prepare_probe(self.review)
        path = self.source / "run_args.json"
        old = path.read_bytes()
        path.write_bytes(old + b" ")
        with self.assertRaisesRegex(RuntimeError, "Original source files changed"):
            probe.prepare_probe(self.review)
        path.write_bytes(old)
        attempt = next((self.review / "review_checkpoints").glob("*/round_*/attempt_*.json"))
        value = json.loads(attempt.read_text())
        value["messages_sha256"] = "different"
        attempt.write_text(json.dumps(value))
        with self.assertRaisesRegex(RuntimeError, "messages differ"):
            probe.prepare_probe(self.review)

    def test_auto_selection_uses_unresolved_initial_transport_failures_only(self):
        events = [dict(question_id=qid, round=number, status=status,
                       http={"status": 200, "response_bytes": 0 if status != "ok" else 100})
                  for qid, number, status in [("recovered", 1, "invalid_json_response"), ("recovered", 1, "ok"),
                                               ("second_round", 2, "invalid_json_response"), ("failed", 1, "invalid_json_response")]]
        self.assertEqual(probe.choose_question(events, None), "failed")
        with self.assertRaisesRegex(RuntimeError, "no unresolved"):
            probe.choose_question(events, "recovered")

    def test_cli_offline_and_output_isolation_without_credentials(self):
        before = snapshot(self.root)
        destination = self.root / "probe"
        env = {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
               "KEYS_FILE": str(self.root / "missing.sh")}
        command = ["bash", str(probe.ROOT / "probe_review_http.sh"), str(self.review), "--output-dir", str(destination)]
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((destination / "report.json").read_text())
        self.assertFalse(report["live_requested"])
        self.assertEqual(report["probes"], [])
        self.assertEqual({k: v for k, v in snapshot(self.root).items() if not k.startswith("probe/")}, before)
        with patch.object(sys, "argv", ["probe", str(self.review), "--output-dir", str(self.source / "bad")]):
            with self.assertRaisesRegex(RuntimeError, "must be separate"):
                probe.main()
        self.assertFalse((self.source / "bad").exists())


class LiveSequenceTest(unittest.TestCase):
    def test_four_fixed_key_calls_only_stream_flag_differs_no_checkpoint_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, review_dir = failed_review(root)
            report, settings, job, reader_messages = probe.prepare_probe(review_dir)
            before = snapshot(root)
            requests, clients = [], []

            async def handle(request):
                requests.append(request)
                if len(requests) == 3:
                    return httpx.Response(200, headers={"content-type": "application/json"}, content=b"")
                if len(requests) == 4:
                    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body("{}"))
                return httpx.Response(200, json=completion())

            real_http = httpx.AsyncClient
            class MockClient(real_http):
                def __init__(self, **kwargs):
                    super().__init__(**kwargs, transport=httpx.MockTransport(handle))
                    clients.append(self)

            output = root / "report.json"
            with patch.object(probe.httpx, "AsyncClient", MockClient), \
                 patch.dict(os.environ, {"READER_API_KEYS": "fixture-key-one,fixture-key-two"}), \
                 redirect_stdout(io.StringIO()):
                asyncio.run(probe.run_live(report, settings, job, reader_messages, output, timeout=1, key_index=2))
            self.assertEqual(len(requests), 4)
            self.assertEqual({r.headers["authorization"] for r in requests}, {"Bearer fixture-key-two"})
            payloads = [json.loads(r.content) for r in requests]
            self.assertEqual(payloads[2], {k: v for k, v in payloads[3].items() if k != "stream"})
            self.assertTrue(payloads[3]["stream"])
            self.assertEqual(payloads[2]["messages"], job["messages"])
            self.assertEqual(payloads[1]["messages"], reader_messages)
            for payload in payloads:
                self.assertEqual(payload["model"], "userprofile_reader_2")
                self.assertEqual(payload["max_tokens"], 20000)
                self.assertNotIn("DO_NOT_SEND_GOLD", json.dumps(payload))
            saved = json.loads(output.read_text())
            for result, request in zip(saved["probes"], requests):
                self.assertEqual(result["wire_request"], {"body_bytes": len(request.content),
                    "body_sha256": hashlib.sha256(request.content).hexdigest()})
            self.assertEqual(saved["interpretation"]["finding"], "same_a2_input_completed_with_streaming_only")
            self.assertFalse(saved["probes"][-1]["review_validation"]["valid"])
            self.assertEqual(saved["applied_revisions"], 0)
            self.assertTrue(all(c.is_closed for c in clients))
            self.assertNotIn("fixture-key", output.read_text())
            self.assertNotIn("DO_NOT_SEND_GOLD", output.read_text())
            self.assertNotIn(job["candidate"], output.read_text())
            self.assertEqual({k: v for k, v in snapshot(root).items() if k != "report.json"}, before)

    def test_short_failure_stops_with_one_call_and_no_sdk_retries(self):
        report = {"probe_policy": {}, "probes": []}
        calls = []
        async def handle(request):
            calls.append(request)
            return httpx.Response(429, json={"error": {"code": "rate_limit", "message": "too many requests"}})
        real_http = httpx.AsyncClient
        class MockClient(real_http):
            def __init__(self, **kwargs):
                super().__init__(**kwargs, transport=httpx.MockTransport(handle))
        with tempfile.TemporaryDirectory() as tmp, patch.object(probe.httpx, "AsyncClient", MockClient), \
             patch.dict(os.environ, {"READER_API_KEYS": "fixture-key"}), redirect_stdout(io.StringIO()):
            asyncio.run(probe.run_live(report, args(), {"messages": []}, [], Path(tmp) / "report.json", timeout=1))
        self.assertEqual(len(calls), 1)
        self.assertEqual(report["interpretation"]["finding"], "short_control_failed")

    def test_progress_does_not_conclude_before_required_comparisons(self):
        short = dict(name="short_control", complete=True, status="complete")
        self.assertEqual(probe.interpretation([short])["finding"], "in_progress")
        failed = dict(name="a2_nonstream", complete=False, status="interrupted")
        self.assertEqual(probe.interpretation([short, failed])["finding"], "probe_interrupted")


class LauncherTest(unittest.TestCase):
    def test_help_does_not_load_credentials_even_with_live(self):
        env = {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath,
               "KEYS_FILE": "/intentionally/missing"}
        result = subprocess.run(["bash", str(probe.ROOT / "probe_review_http.sh"), "--live", "--help"],
                                env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--live", result.stdout)

    def test_live_launcher_preserves_reader_key_and_hides_bootstrap_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "probe_review_http.sh"
            shutil.copyfile(probe.ROOT / script.name, script)
            keys = root / "keys.sh"
            keys.write_text("OPENAI_API_KEYS='fixture-shared-secret'\nREADER_API_KEYS='fixture-reader-secret'\n"
                            "printf 'fixture-secret-output\\n'\n")
            binary = root / "bin/python3"
            binary.parent.mkdir()
            binary.write_text(f"#!{sys.executable}\n" + """import os, sys
assert os.environ['READER_API_KEYS'] == 'fixture-reader-secret'
assert sys.argv[1].endswith('/evaluation/probe_review_http.py')
assert sys.argv[2:] == ['review with spaces', '--live']
print('launcher checks passed')
""")
            binary.chmod(0o755)
            env = {"PATH": str(binary.parent) + os.pathsep + os.defpath, "KEYS_FILE": str(keys)}
            result = subprocess.run(["bash", "-x", str(script), "review with spaces", "--live"],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("fixture-", result.stdout + result.stderr)
            keys.write_text("printf 'fixture-secret-output\\n'\nreturn 1\n")
            failed = subprocess.run(["bash", "-x", str(script), "review", "--live"], env=env, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertNotIn("fixture-", failed.stdout + failed.stderr)


if __name__ == "__main__":
    unittest.main()
