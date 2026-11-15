"""Frozen B1 reconstruction and bounded diagnostic sequencing; no real requests."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from evaluation import probe_web_evidence_http as probe
from evaluation import review_web_evidence as web
from tests.test_review_web_evidence import event, fake_client, record, web_prompt, write_source


def fixture(root):
    source, reviewed = root / "source", root / "reviewed"
    row = web_prompt("failure_q")
    row["answer_gold"] = row["question_item"]["answer"] = "NEVER_SEND_GOLD"
    write_source(source, [row], [record(row, "OLD_ANSWER_SENTINEL", False)])
    args_path = source / "run_args.json"
    args = json.loads(args_path.read_text())
    args.update(model="userprofile_reader_2", base_url=probe.DEMO_URL.removesuffix("/chat/completions"))
    args_path.write_text(json.dumps(args))
    failed = event(None, "invalid_json_response", True, False)
    failed["http"].update(response_bytes=0, body_shape="empty")
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
         patch.object(web, "create_async_client", return_value=fake_client()), \
         patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=failed)):
        web.review(run_dir=source, output_dir=reviewed, policy=web.ReviewPolicy(transport_attempts=1))
    return source, reviewed


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def reply(valid=True, complete=True, text="OK"):
    return {"status": "complete" if complete else "output_token_limit" if valid else "empty_http_body",
            "response_envelope_valid": valid, "complete": complete,
            "http_status": 200, "body_bytes": 120 if valid else 0, "elapsed_seconds": .01}, text


class InterpretationTest(unittest.TestCase):
    def probes(self):
        names = ["demo_requests", "demo_sdk", "saved_reader_requests", "b1_requests", "b1_sdk_raw", "b1_sdk_sse"]
        return [{"name": name, "complete": name != "b1_sdk_raw", "response_envelope_valid": name != "b1_sdk_raw",
                 "endpoint": probe.DEMO_URL, "actual_request_url": probe.DEMO_URL,
                 "wire_request_matches_expected_json": True, "authorization_matches_selected_credential": True,
                 "wire_request": {"json_sha256": "same_b1_input"}} for name in names]

    def test_actual_control_match_required_before_client_difference_finding(self):
        rows = self.probes()
        self.assertIn("same_b1_body_different_client_outcomes", probe.interpretation(rows)["findings"])
        rows[3]["authorization_matches_selected_credential"] = False
        result = probe.interpretation(rows)
        self.assertEqual(result["finding"], "comparison_not_controlled")
        self.assertNotIn("findings", result)

    def test_unknown_url_or_different_wire_body_cannot_certify_comparison(self):
        rows = self.probes()
        rows[3].pop("actual_request_url")
        self.assertEqual(probe.interpretation(rows)["finding"], "comparison_not_controlled")
        rows = self.probes()
        rows[4]["wire_request"]["json_sha256"] = "changed_input"
        self.assertEqual(probe.interpretation(rows)["finding"], "comparison_not_controlled")


class PrepareTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.reviewed = fixture(self.root)

    def test_reconstructs_exact_failed_input_without_writes_or_gold(self):
        before = snapshot(self.root)
        report, args, job, reader_messages = probe.prepare_probe(self.reviewed)
        self.assertEqual(before, snapshot(self.root))
        self.assertEqual(report["history"]["http_200_empty_attempts"], 1)
        self.assertTrue(report["input"]["checkpoint_messages_match"])
        self.assertTrue(report["saved_endpoint_matches_demo"])
        self.assertEqual(report["generation_settings"]["max_tokens"], 20000)
        self.assertNotIn("max_completion_tokens", report["generation_settings"])
        b1_text = json.dumps(job["messages"])
        for text in ("NEVER_SEND_GOLD", "OLD_ANSWER_SENTINEL", "ANALYSIS_SENTINEL"):
            self.assertNotIn(text, b1_text)
        self.assertIn("ANALYSIS_SENTINEL", json.dumps(reader_messages))
        self.assertNotIn("NEVER_SEND_GOLD", json.dumps(report))

    def test_rejects_changed_sources(self):
        path = self.source / "run_args.json"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(RuntimeError, "source file changed"):
            probe.prepare_probe(self.reviewed)

    def test_rejects_mismatched_checkpoint_messages(self):
        path = next((self.reviewed / "review_checkpoints").glob("*/round_1/attempt_*.json"))
        row = json.loads(path.read_text())
        row["messages_sha256"] = "not-the-saved-messages"
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(RuntimeError, "messages differ"):
            probe.prepare_probe(self.reviewed)

    def test_offline_cli_has_no_credential_or_live_calls_and_preserves_run(self):
        before = snapshot(self.reviewed)
        output = self.root / "diagnostic"
        argv = ["probe", str(self.reviewed), "--output-dir", str(output), "--without-proxy"]
        with patch("sys.argv", argv), patch.object(probe, "run_live", new=AsyncMock()) as live, \
             patch.object(probe, "load_credentials") as credentials, redirect_stdout(io.StringIO()):
            probe.main()
        live.assert_not_called()
        credentials.assert_not_called()
        self.assertEqual(before, snapshot(self.reviewed))
        report = json.loads((output / "report.json").read_text())
        self.assertEqual(report["probes"], [])
        self.assertTrue(report["source_and_manifest_unchanged"])

    def test_proxy_option_removes_only_proxy_vars_after_bootstrap(self):
        output = self.root / "diagnostic"
        seen = {}

        async def live(*args, **kwargs):
            seen.update({name: os.getenv(name) for name in probe.PROXY_VARIABLES})
            seen["READER_API_KEY"] = os.getenv("READER_API_KEY")

        argv = ["probe", str(self.reviewed), "--output-dir", str(output), "--live", "--without-proxy"]
        with patch.dict(os.environ, {"HTTPS_PROXY": "http://fixture-user:fixture-pass@proxy.invalid", "READER_API_KEY": "fixture-secret"}), \
             patch("sys.argv", argv), patch.object(probe, "run_live", new=live), redirect_stdout(io.StringIO()):
            probe.main()
        self.assertTrue(all(seen[name] is None for name in probe.PROXY_VARIABLES))
        self.assertEqual(seen["READER_API_KEY"], "fixture-secret")
        text = (output / "report.json").read_text()
        self.assertNotIn("fixture-secret", text)
        self.assertNotIn("fixture-pass", text)
        self.assertTrue(json.loads(text)["proxy_environment_before_option"]["HTTPS_PROXY"])


class SequenceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # fixture drives a synchronous asyncio.run API, so isolate it in a thread.
        import asyncio
        self.source, self.reviewed = await asyncio.to_thread(fixture, self.root)
        self.report, self.args, self.job, self.reader_messages = probe.prepare_probe(self.reviewed)
        self.output = self.root / "report.json"

    async def run_sequence(self, responses, **options):
        calls = []

        def call(url, credential, body, **kwargs):
            calls.append(("requests", url, credential, copy.deepcopy(body)))
            return copy.deepcopy(responses[len(calls) - 1])

        async def sdk(url, credential, body, **kwargs):
            calls.append(("sdk", url, credential, copy.deepcopy(body)))
            return copy.deepcopy(responses[len(calls) - 1])

        async def sse(args, credential, messages, **kwargs):
            calls.append(("sse", args.base_url, credential, probe.request_body(args, messages, stream=True)))
            return copy.deepcopy(responses[len(calls) - 1])

        with patch.object(probe, "load_credentials", return_value=["fixture-key-one", "fixture-key-two"]), \
             patch.object(probe, "requests_probe", side_effect=call), \
             patch.object(probe, "sdk_raw_probe", new=sdk), patch.object(probe, "sse_probe", new=sse), \
             redirect_stdout(io.StringIO()):
            await probe.run_live(self.report, self.args, self.job, self.reader_messages,
                                 self.output, timeout=180, key_index=2, **options)
        return calls

    async def test_six_calls_use_same_key_and_matching_b1_body_and_keep_runs(self):
        before = snapshot(self.reviewed)
        calls = await self.run_sequence([reply()] * 6)
        self.assertEqual(len(calls), 6)
        self.assertEqual({c[2] for c in calls}, {"fixture-key-two"})
        self.assertEqual(calls[0][3], calls[1][3])
        self.assertEqual(calls[0][3], probe.DEMO_BODY)
        self.assertEqual(calls[3][3], calls[4][3])
        self.assertNotIn("stream", calls[3][3])
        sse = dict(calls[5][3])
        self.assertIs(sse.pop("stream"), True)
        self.assertEqual(sse, calls[3][3])
        self.assertNotIn("OLD_ANSWER_SENTINEL", json.dumps(calls))
        self.assertEqual(before, snapshot(self.reviewed))
        saved = self.output.read_text()
        self.assertNotIn("fixture-key-", saved)
        self.assertNotIn("ANALYSIS_SENTINEL", saved)
        self.assertEqual(self.report["judge_calls"], 0)

    async def test_both_demo_envelopes_failed_stops_after_two_requests(self):
        calls = await self.run_sequence([reply(False, False)] * 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.report["interpretation"]["finding"], "both_short_demo_envelopes_failed")

    async def test_length_limited_demo_does_not_stop_transport_comparison(self):
        calls = await self.run_sequence([reply(True, False), reply(True, False)] + [reply()] * 4)
        self.assertEqual(len(calls), 6)

    async def test_successful_b1_body_response_is_not_applied_or_scored(self):
        before = snapshot(self.reviewed)
        responses = [reply()] * 6
        responses[3] = reply(text='{"decision":"INSUFFICIENT","checks":[]}')
        await self.run_sequence(responses)
        result = self.report["probes"][3]
        self.assertIn("review_validation", result)
        self.assertEqual(before, snapshot(self.reviewed))
        self.assertEqual(self.report["applied_revisions"], 0)

    async def test_sse_reasoning_only_complete_envelope_is_not_an_answer(self):
        result = {"status": "reasoning_only", "complete": False, "http_status": 200,
                  "content_type": "text/event-stream", "body_bytes": 300, "done_marker": True,
                  "finish_reason": "stop", "malformed_events": 0, "upstream_error": None}
        with patch.object(probe.common, "probe_one", new=AsyncMock(return_value=(result, ""))):
            actual, text = await probe.sse_probe(self.args, "fixture-key", self.job["messages"],
                                                  timeout=180, secrets=("fixture-key",))
        self.assertTrue(actual["response_envelope_valid"])
        self.assertFalse(actual["complete"])
        self.assertEqual(text, "")

    async def test_only_sse_captures_final_content_once_without_other_requests_or_run_changes(self):
        before = snapshot(self.reviewed)
        text = 'Explanation before JSON, fixture-key-two. {"decision":"ANSWER"}'
        calls = await self.run_sequence([reply(text=text)], only="b1_sdk_sse", save_b1_content=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "sse")
        self.assertEqual(self.report["probe_policy"]["max_requests"], 1)
        self.assertEqual(self.report["interpretation"]["finding"], "single_probe_completed")
        capture = self.root / self.report["probes"][0]["final_content_file"]
        value = json.loads(capture.read_text())
        self.assertEqual(value["credential_replacements"], 1)
        self.assertIn("[REDACTED_CREDENTIAL]", value["final_content"])
        self.assertNotIn("fixture-key-two", capture.read_text())
        self.assertNotIn("ANALYSIS_SENTINEL", capture.read_text())
        self.assertNotIn("reasoning", value)
        self.assertEqual(value["review_validation"]["stage"], "parse")
        self.assertEqual(before, snapshot(self.reviewed))

    async def test_explicit_false_probe_keeps_input_and_parameters(self):
        calls = await self.run_sequence([reply(False, False)], only="b1_sdk_false")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "sdk")
        expected = probe.request_body(self.args, self.job["messages"], stream=False)
        self.assertEqual(calls[0][3], expected)
        self.assertEqual(self.report["probes"][0]["name"], "b1_sdk_false")
        self.assertNotIn("final_content_file", self.report["probes"][0])


if __name__ == "__main__":
    unittest.main()
