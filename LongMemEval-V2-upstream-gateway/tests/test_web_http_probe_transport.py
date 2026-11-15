"""Transport probes use mock HTTP only; no Reader, Judge or real API calls."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
import requests

from evaluation import web_http_probe_transport as probe
from evaluation.prompt_checkpoints import payload_sha256


URL = "https://gateway.test/v1/chat/completions"
SECRET = "fixture-reader-secret"


def args():
    return SimpleNamespace(model="userprofile_reader_2", base_url="https://gateway.test/v1",
        timeout_seconds=180, max_completion_tokens=50, temperature=.6, top_p=.9,
        top_k=20, repetition_penalty=1.05, reasoning_effort=None, presence_penalty=None,
        reader_enable_thinking=False)


def completion(content="OK", *, finish="stop", reasoning=None):
    message = {"content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60}}


def sse(content="OK", *, finish="stop", done=True, reasoning=None):
    delta = {"content": content} if content is not None else {}
    if reasoning:
        delta["reasoning_content"] = reasoning
    value = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return ("data: " + json.dumps(value) + "\n\n" + ("data: [DONE]\n\n" if done else "")).encode()


class Response:
    def __init__(self, chunks, status=200, headers=None):
        self.chunks = chunks
        self.status_code = status
        self.headers = headers or {"content-type": "application/json"}
        self.request, self.closed, self.chunk_size = None, False, None

    def iter_content(self, chunk_size):
        self.chunk_size = chunk_size
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def close(self):
        self.closed = True


class RequestBodyTest(unittest.TestCase):
    def test_production_body_defaults_and_extra_fields_are_preserved(self):
        messages = [{"role": "user", "content": "Unicode 问题"}]
        original = copy.deepcopy(messages)
        body = probe.request_body(args(), messages)
        self.assertEqual(body["max_tokens"], 50)
        self.assertEqual(body["top_k"], 20)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("timeout", body)
        self.assertNotIn("extra_body", body)
        self.assertNotIn("stream", body)
        self.assertIs(probe.request_body(args(), messages, stream=False)["stream"], False)
        self.assertIs(probe.request_body(args(), messages, stream=True)["stream"], True)
        body["messages"][0]["content"] = "changed"
        self.assertEqual(messages, original)

    def test_extra_body_override_precedence_matches_sdk(self):
        with patch.object(probe.harness, "build_reader_request", return_value={
            "model": "base", "timeout": 180, "extra_body": {"model": "override", "timeout": 30, "stream": True}}):
            self.assertEqual(probe.request_body(None, [], stream=False), {"model": "override", "stream": False})

    def test_invalid_urls_and_timeouts_fail_before_http(self):
        with patch.object(probe.requests, "post") as post:
            for url in ("https://gateway.test/v1", "file:///chat/completions", URL + "?key=" + SECRET):
                with self.assertRaises(ValueError):
                    probe.requests_probe(url, SECRET, {}, timeout=1)
            for timeout in (0, -1, True, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    probe.requests_probe(URL, SECRET, {}, timeout=timeout)
            post.assert_not_called()


class RequestsTest(unittest.TestCase):
    def invoke(self, response, *, body=None, timeout=180, actual_url=None, actual_authorization=None):
        body = body or probe.request_body(args(), [{"role": "user", "content": "sensitive prompt"}], stream=False)
        before = copy.deepcopy(body)
        calls = []

        def post(url, **kwargs):
            calls.append((url, kwargs))
            response.request = requests.Request("POST", actual_url or url, json=kwargs["json"], headers=kwargs["headers"]).prepare()
            if actual_authorization is not None:
                response.request.headers["Authorization"] = actual_authorization
            return response

        with patch.object(probe.requests, "post", side_effect=post):
            result, text = probe.requests_probe(URL, SECRET, body, timeout=timeout)
        self.assertEqual(len(calls), 1)
        self.assertEqual(body, before)
        self.assertTrue(response.closed)
        self.assertEqual(response.chunk_size, 10240)
        self.assertEqual(calls[0][1]["timeout"], (min(15, timeout), timeout))
        self.assertIs(calls[0][1]["stream"], True)
        self.assertEqual(calls[0][1]["json"], body)
        self.assertEqual(calls[0][1]["headers"], {"Authorization": "Bearer " + SECRET})
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertNotIn("sensitive prompt", json.dumps(result))
        return result, text, response.request

    def test_complete_body_chunk_timing_and_actual_wire_fingerprints(self):
        raw = json.dumps(completion("private result")).encode()
        result, text, request = self.invoke(Response([raw[:10], b"", raw[10:]], headers={
            "content-type": "application/json; charset=utf-8", "x-request-id": "req-safe", "authorization": SECRET}))
        self.assertEqual(text, "private result")
        self.assertTrue(result["complete"])
        self.assertTrue(result["response_envelope_valid"])
        self.assertTrue(result["authorization_matches_selected_credential"])
        self.assertEqual(result["body_bytes"], len(raw))
        self.assertEqual(result["request_ids"], {"x-request-id": "req-safe"})
        self.assertIsNotNone(result["headers_seconds"])
        self.assertIsNotNone(result["first_delivered_chunk_seconds"])
        self.assertGreaterEqual(result["first_delivered_chunk_seconds"], result["headers_seconds"])
        self.assertEqual(result["wire_request"]["body_sha256"], hashlib.sha256(request.body).hexdigest())
        self.assertNotIn("private result", json.dumps(result))
        self.assertFalse(result["timeout_policy"]["hard_total_deadline"])

    def test_empty_http_200_is_not_a_valid_envelope(self):
        result, text, _ = self.invoke(Response([]))
        self.assertEqual(result["status"], "empty_http_body")
        self.assertEqual(result["body_bytes"], 0)
        self.assertFalse(result["response_envelope_valid"])
        self.assertIsNone(result["first_delivered_chunk_seconds"])
        self.assertEqual(text, "")

    def test_length_50_and_reasoning_only_are_valid_transport_not_complete_answers(self):
        for payload, expected in ((completion(None, finish="length", reasoning="private thought"), "output_token_limit"),
                                  (completion(None, reasoning="private thought"), "reasoning_only")):
            with self.subTest(expected=expected):
                result, text, _ = self.invoke(Response([json.dumps(payload).encode()]))
                self.assertTrue(result["response_envelope_valid"])
                self.assertFalse(result["complete"])
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["usage"]["completion_tokens"], 50)
                self.assertEqual(text, "")
                self.assertNotIn("private thought", json.dumps(result))

    def test_http_error_preserves_only_safe_metadata(self):
        result, _, _ = self.invoke(Response([json.dumps({"error": {"code": "backend_timeout", "type": SECRET,
            "message": "deadline exceeded " + SECRET}}).encode()], status=503,
            headers={"content-type": "application/json", "x-request-id": SECRET, "x-trace-id": "trace-safe"}))
        self.assertEqual(result["status"], "http_error")
        self.assertEqual(result["http_status"], 503)
        self.assertFalse(result["response_envelope_valid"])
        self.assertEqual(result["upstream_error"]["code"], "backend_timeout")
        self.assertEqual(result["request_ids"]["x-request-id"], None)

    def test_actual_redirect_url_is_sanitized(self):
        actual = "https://user:password@gateway.test/" + SECRET + "/chat/completions?key=" + SECRET
        result, _, _ = self.invoke(Response([json.dumps(completion()).encode()]), actual_url=actual)
        self.assertEqual(result["actual_request_url"], "https://gateway.test/[REDACTED]/chat/completions")
        self.assertNotIn("password", json.dumps(result))

    def test_partial_sse_and_complete_length_sse_are_distinct(self):
        body = probe.request_body(args(), [], stream=True)
        for raw, valid in ((sse("partial", done=False), False), (sse(None, finish="length", reasoning="thought"), True)):
            result, _, _ = self.invoke(Response([raw], headers={"content-type": "text/event-stream"}), body=body)
            self.assertEqual(result["response_envelope_valid"], valid)
            self.assertFalse(result["complete"])

    def test_requests_timeout_is_reported_without_exception_message(self):
        result, _, _ = self.invoke(Response([requests.ReadTimeout("request " + SECRET)]))
        self.assertEqual(result["status"], "client_timeout")
        self.assertFalse(result["response_envelope_valid"])

    def test_prepared_authorization_override_is_reported_without_header_content(self):
        result, _, _ = self.invoke(Response([json.dumps(completion()).encode()]), actual_authorization="Basic override-private-credential")
        self.assertFalse(result["authorization_matches_selected_credential"])
        self.assertNotIn("override-private-credential", json.dumps(result))

    def test_httpx_header_comparison_reports_only_selected_key_equality(self):
        for header, expected in (("Bearer " + SECRET, True), ("Bearer other-private-key", False)):
            result = {}
            probe._observe_wire(httpx.Request("POST", URL, json={}, headers={"Authorization": header}), result, (SECRET,))
            self.assertEqual(result["authorization_matches_selected_credential"], expected)
            self.assertNotIn("other-private-key", json.dumps(result))


class SDKTest(unittest.IsolatedAsyncioTestCase):
    async def invoke(self, response, *, body=None, timeout=1):
        body = body or probe.request_body(args(), [{"role": "user", "content": "Unicode 问题"}], stream=False)
        original = copy.deepcopy(body)
        calls, clients = [], []
        actual_class = httpx.AsyncClient

        async def handle(request):
            calls.append(request)
            if isinstance(response, Exception):
                raise response
            return response

        class MockClient(actual_class):
            def __init__(self, **kwargs):
                kwargs.update(transport=httpx.MockTransport(handle), trust_env=False)
                super().__init__(**kwargs)
                clients.append(self)

        with patch.object(probe.httpx, "AsyncClient", MockClient):
            result, text = await probe.sdk_raw_probe(URL, SECRET, body, timeout=timeout)
        self.assertEqual(body, original)
        self.assertEqual(len(calls), 1, result)
        self.assertTrue(all(client.is_closed for client in clients))
        self.assertEqual(json.loads(calls[0].content), body)
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertIsNone(result["first_delivered_chunk_seconds"])
        self.assertIsNone(result["first_body_byte_seconds"])
        self.assertFalse(result["first_chunk_observable"])
        return result, text, calls[0]

    async def test_sdk_body_matches_requests_semantics_including_old_sdk_extra_fields(self):
        body = probe.request_body(args(), [{"role": "user", "content": "Unicode 问题"}], stream=False)
        body.update(reasoning_effort="medium", max_completion_tokens=50)
        result, text, request = await self.invoke(httpx.Response(200, json=completion()), body=body)
        prepared = requests.Request("POST", URL, json=body).prepare()
        self.assertTrue(result["complete"], result)
        self.assertTrue(result["response_envelope_valid"])
        self.assertEqual(text, "OK")
        self.assertEqual(result["actual_request_url"], URL)
        self.assertTrue(result["authorization_matches_selected_credential"])
        self.assertEqual(result["wire_request"]["json_sha256"], probe._wire(prepared.body)["json_sha256"])
        self.assertEqual(result["wire_request"]["json_sha256"], payload_sha256(body))
        self.assertEqual(result["wire_request"]["body_sha256"], hashlib.sha256(request.content).hexdigest())
        self.assertEqual(result["effective_request_timeout"], {"connect": 1, "read": 1, "write": 1, "pool": 1})
        self.assertIsNotNone(result["headers_seconds"])
        self.assertIsNotNone(result["body_available_seconds"])

    async def test_omitted_stream_stays_omitted(self):
        body = probe.request_body(args(), [{"role": "user", "content": "Hello"}])
        result, _, request = await self.invoke(httpx.Response(200, json=completion()), body=body)
        self.assertNotIn("stream", json.loads(request.content))
        self.assertEqual(result["request_stream_field"], "omitted")

    async def test_empty_length_and_reasoning_only_are_distinguished(self):
        for raw, expected, valid in ((b"", "empty_http_body", False),
                (json.dumps(completion(None, finish="length", reasoning="private")).encode(), "output_token_limit", True),
                (json.dumps(completion(None, reasoning="private")).encode(), "reasoning_only", True)):
            result, text, _ = await self.invoke(httpx.Response(200, content=raw, headers={"content-type": "application/json"}))
            self.assertEqual(result["status"], expected)
            self.assertEqual(result["response_envelope_valid"], valid)
            self.assertFalse(result["complete"])
            self.assertEqual(text, "")

    async def test_http_errors_have_status_ids_and_error_category_without_sdk_retries(self):
        response = httpx.Response(503, json={"error": {"code": "overloaded", "type": SECRET,
            "message": "capacity exhausted " + SECRET}}, headers={"x-request-id": SECRET, "x-trace-id": "trace-safe"})
        result, _, _ = await self.invoke(response)
        self.assertEqual(result["status"], "http_error")
        self.assertEqual(result["http_status"], 503)
        self.assertEqual(result["upstream_error"]["code"], "overloaded")
        self.assertEqual(result["request_ids"]["x-trace-id"], "trace-safe")
        self.assertEqual(result["sdk_retries"], 0)
        self.assertFalse(result["response_envelope_valid"])

    async def test_sse_raw_is_buffered_and_requires_done_for_valid_envelope(self):
        body = probe.request_body(args(), [], stream=True)
        for done in (True, False):
            result, text, _ = await self.invoke(httpx.Response(200, content=sse(done=done),
                headers={"content-type": "text/event-stream"}), body=body)
            self.assertEqual(result["response_envelope_valid"], done)
            self.assertEqual(result["complete"], done)
            self.assertEqual(text, "OK")

    async def test_outer_timeout_bounds_buffered_read_and_preserves_headers(self):
        class Stalled(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"partial "
                await asyncio.Future()

        result, _, _ = await self.invoke(httpx.Response(200, stream=Stalled(), headers={"content-type": "application/json"}), timeout=.02)
        self.assertEqual(result["status"], "client_timeout")
        self.assertEqual(result["http_status"], 200)
        self.assertIsNotNone(result["headers_seconds"])
        self.assertFalse(result["response_envelope_valid"])
        self.assertEqual(result["timeout_policy"]["outer_asyncio_timeout_seconds"], .02)

    async def test_connection_timeout_has_no_retry_or_message_leak(self):
        result, _, _ = await self.invoke(httpx.ConnectTimeout("secret " + SECRET))
        self.assertEqual(result["status"], "client_timeout")
        self.assertIsNone(result["http_status"])


if __name__ == "__main__":
    unittest.main()
