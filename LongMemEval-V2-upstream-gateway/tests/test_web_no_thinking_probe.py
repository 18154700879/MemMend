"""Single no-thinking diagnostic variant; all HTTP uses MockTransport."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from evaluation import probe_web_evidence_http as probe
from evaluation.prompt_checkpoints import file_sha256, payload_sha256
from memory_modules.web_evidence_review import required_facets
from tests.test_probe_web_evidence_http import fixture, snapshot


VARIANT = "b1_sdk_sse_no_thinking"


class NoThinkingProbeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.reviewed = await asyncio.to_thread(fixture, self.root)
        self.report, self.args, self.job, self.reader_messages = probe.prepare_probe(self.reviewed)
        self.output = self.root / "report.json"

    async def run_variant(self, *, capture=False):
        content = json.dumps({"decision": "INSUFFICIENT", "checks": [
            {"id": cid, "status": "unresolved", "refs": [], "reason": "Missing saved evidence."}
            for cid in required_facets(self.job["question"])]})
        calls, clients = [], []
        actual_client = httpx.AsyncClient
        payload = {"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 80, "total_tokens": 180}}
        response_body = ("data: " + json.dumps(payload) + "\n\ndata: [DONE]\n\n").encode()

        async def handle(request):
            calls.append(request)
            return httpx.Response(200, content=response_body, headers={"content-type": "text/event-stream"})

        class MockClient(actual_client):
            def __init__(self, **kwargs):
                kwargs.update(transport=httpx.MockTransport(handle), trust_env=False)
                super().__init__(**kwargs)
                clients.append(self)

        with patch.object(probe.httpx, "AsyncClient", MockClient), \
             patch.object(probe, "load_credentials", return_value=["fixture-secret"]), \
             patch.object(probe, "requests_probe", side_effect=AssertionError("Unexpected requests probe")) as requests_call, \
             patch.object(probe, "sdk_raw_probe", new=AsyncMock(side_effect=AssertionError("Unexpected SDK raw probe"))) as raw_call, \
             redirect_stdout(io.StringIO()):
            await probe.run_live(self.report, self.args, self.job, self.reader_messages,
                                 self.output, timeout=180, only=VARIANT, save_b1_content=capture)
        requests_call.assert_not_called()
        raw_call.assert_not_awaited()
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(client.is_closed for client in clients))
        return calls[0], content

    async def test_exactly_one_sse_call_and_only_generation_change_disables_thinking(self):
        baseline = probe.request_body(self.args, self.job["messages"], stream=True)
        self.assertNotIn("chat_template_kwargs", baseline)
        request, _ = await self.run_variant()
        body = json.loads(request.content)
        expected = {**baseline, "chat_template_kwargs": {"enable_thinking": False}}
        self.assertEqual(body, expected)
        self.assertEqual(body["max_tokens"], 20000)
        self.assertIs(body["stream"], True)
        self.assertEqual(body["messages"], self.job["messages"])
        self.assertEqual(str(request.url), self.args.base_url.rstrip("/") + "/chat/completions")
        self.assertEqual(len(self.report["probes"]), 1)
        self.assertEqual(self.report["probes"][0]["name"], VARIANT)
        self.assertEqual(self.report["probe_policy"]["max_requests"], 1)
        intervention = self.report["diagnostic_intervention"]
        self.assertEqual(intervention["kind"], "disable_thinking")
        self.assertEqual(intervention["baseline_request_json_sha256"], payload_sha256(baseline))
        self.assertEqual(intervention["variant_request_json_sha256"], payload_sha256(body))
        self.assertIs(intervention["model_support_confirmed"], False)
        self.assertTrue(self.report["probes"][0]["wire_request_matches_expected_json"])

    async def test_final_content_capture_is_available_for_variant(self):
        _, expected_content = await self.run_variant(capture=True)
        row = self.report["probes"][0]
        capture = self.root / row["final_content_file"]
        value = json.loads(capture.read_text())
        self.assertEqual(capture.name, VARIANT + ".final_content.json")
        self.assertEqual(value["probe"], VARIANT)
        self.assertEqual(value["final_content"], expected_content)
        self.assertEqual(value["original_content_chars"], len(expected_content))
        self.assertTrue(value["transport_complete"])
        self.assertTrue(value["review_validation"]["valid"])
        self.assertEqual(row["final_content_file_sha256"], file_sha256(capture))
        self.assertNotIn("reasoning", value)
        self.assertNotIn("fixture-secret", self.output.read_text() + capture.read_text())

    async def test_original_args_inputs_manifest_and_b1_implementation_remain_unchanged(self):
        original_args = copy.deepcopy(vars(self.args))
        original_messages = copy.deepcopy(self.job["messages"])
        source_before, review_before = snapshot(self.source), snapshot(self.reviewed)
        code_before = {name: file_sha256(probe.ROOT / name) for name in probe.METHOD_FILES}
        await self.run_variant()
        self.assertEqual(vars(self.args), original_args)
        self.assertIs(self.args.reader_enable_thinking, True)
        self.assertEqual(self.job["messages"], original_messages)
        self.assertEqual(snapshot(self.source), source_before)
        self.assertEqual(snapshot(self.reviewed), review_before)
        self.assertEqual({name: file_sha256(probe.ROOT / name) for name in probe.METHOD_FILES}, code_before)
        self.assertEqual(self.report["applied_revisions"], 0)
        self.assertEqual(self.report["judge_calls"], 0)

    async def test_offline_cli_accepts_variant_without_credentials_or_api_calls(self):
        destination = self.root / "offline_variant"
        source_before, review_before = snapshot(self.source), snapshot(self.reviewed)
        argv = ["probe", str(self.reviewed), "--output-dir", str(destination),
                "--only", VARIANT, "--save-b1-content"]
        with patch.dict(os.environ, {}, clear=True), patch("sys.argv", argv), \
             patch.object(probe, "load_credentials") as credentials, \
             patch.object(probe, "run_live", new=AsyncMock()) as live, \
             patch.object(probe, "requests_probe") as requests_call, \
             patch.object(probe, "sdk_raw_probe", new=AsyncMock()) as raw_call, \
             patch.object(probe, "sse_probe", new=AsyncMock()) as sse_call, redirect_stdout(io.StringIO()):
            probe.main()
        credentials.assert_not_called()
        live.assert_not_awaited()
        requests_call.assert_not_called()
        raw_call.assert_not_awaited()
        sse_call.assert_not_awaited()
        report = json.loads((destination / "report.json").read_text())
        self.assertFalse(report["live_requested"])
        self.assertEqual(report["probe_policy"]["selection"], VARIANT)
        self.assertEqual(report["probe_policy"]["max_requests"], 1)
        self.assertEqual(report["probes"], [])
        self.assertTrue(report["source_and_manifest_unchanged"])
        self.assertFalse((destination / (VARIANT + ".final_content.json")).exists())
        self.assertEqual(snapshot(self.source), source_before)
        self.assertEqual(snapshot(self.reviewed), review_before)


if __name__ == "__main__":
    unittest.main()
