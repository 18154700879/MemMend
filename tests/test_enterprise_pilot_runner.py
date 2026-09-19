"""Enterprise pilot integration over a local OpenAI-compatible SSE transport."""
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

import run_enterprise_evidence_pilot as runner
from evaluation import harness
from evaluation import probe_review_http as common
from tests.test_review_web_evidence import record, web_prompt, write_source


USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
IMAGE_URL = "data:image/png;base64,c2F2ZWQtc2NyZWVuc2hvdA=="
ENTERPRISE_URL = "https://instance.test/alm_asset_list.do"


def correction():
    return {"decision": "CORRECT", "answer": "In Stock", "answer_kind": "direct",
            "old_quote": "Out of Stock", "condition": "stock status",
            "reason": "The saved current status says In Stock; the old answer says Out of Stock.",
            "refs": ["S2.O3"]}


def keep():
    return {"decision": "KEEP", "reason": "The saved state confirms the answer.", "refs": ["S2.O3"]}


def need_evidence():
    return {"decision": "NEED_EVIDENCE", "gap_type": "missing_post_state",
            "gap": "The state after the requested operation is missing.", "refs": ["S2.O3"]}


def frame(value):
    return ("data: " + json.dumps(value) + "\n\n").encode()


def response(proposal=None, *, finish="stop", done=True):
    body = frame({"choices": [{"index": 0, "delta": {"reasoning_content": "PRIVATE_REASONING_SENTINEL"},
                                "finish_reason": None}]})
    body += frame({"choices": [{"index": 0, "delta": {"content": json.dumps(proposal or correction())},
                                 "finish_reason": None}]})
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


class EnterprisePilotIntegrationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, self.output = self.root / "source", self.root / "enterprise_pilot"
        self.prompts = [self.prompt(qid) for qid in
                        ("changed", "same", "need", "invalid", "length", "incomplete", "empty")]
        self.prompts[-1]["memory_context"] = []
        self.records = [record(row, "In Stock" if row["question_id"] == "same" else "Out of Stock",
                               row["question_id"] == "same") for row in self.prompts]
        self.settings = {"domain": "enterprise", "model": "fixture_saved_reader",
                         "base_url": "https://gateway.test/v1", "evaluator_model": "fixture_judge",
                         "evaluator_base_url": "https://gateway.test/v1", "temperature": 0.6,
                         "top_p": 0.95, "top_k": 20, "max_completion_tokens": 20000,
                         "reader_enable_thinking": True}
        self.save_source()

    def save_source(self):
        write_source(self.source, self.prompts, self.records)
        (self.source / "run_args.json").write_text(json.dumps(self.settings))
        self.source_bytes = snapshot(self.source)

    @staticmethod
    def prompt(qid):
        row = web_prompt(qid)
        row["question_text"] = ("I am using ServiceNow. Which stock status is selected? "
                                "Put the answer in \\boxed{}. CASE_ID=" + qid)
        row["question_item"].update(question=row["question_text"], answer="NESTED_GOLD_SENTINEL")
        row["category"] = "LABEL_SENTINEL"
        for item in row["memory_context"]:
            item["value"] = item["value"].replace("http://localhost:9083/admin/catalog/product/", ENTERPRISE_URL)
        row["memory_context"].append({"type": "image", "value": "/fixture/saved.png"})
        content = [{"type": "text", "text": "### Memory context:\n"}]
        content += [{"type": "text", "text": part["value"]} if part["type"] == "text" else
                    {"type": "image_url", "image_url": {"url": IMAGE_URL}}
                    for part in row["memory_context"]]
        content.append({"type": "text", "text": "\n\n### Question to answer:\n" + row["question_text"]})
        row["messages"][1]["content"] = content
        row["prompt_messages"] = copy.deepcopy(row["messages"])
        return row

    def invoke(self, **kwargs):
        with ExitStack() as stack:
            guards = [stack.enter_context(patch.object(harness, name,
                       side_effect=AssertionError(name + " must not run"))) for name in
                       ("build_memory", "build_prompt_row", "build_prompt_row_with_per_question_memory")]
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            result = runner.run_pilot(run_dir=self.source, output_dir=self.output,
                                      selection={"fixture": tuple(self.records)}, **kwargs)
            for guard in guards:
                guard.assert_not_called()
            return result

    def rows(self, name):
        return {row["question_id"]: row for row in
                (json.loads(line) for line in (self.output / name).read_text().splitlines())}

    def assert_request(self, request):
        body = json.loads(request.content)
        messages = body.pop("messages")
        self.assertEqual(body, {"model": "fixture_saved_reader", "max_tokens": 20000,
                                "temperature": 0.6, "top_p": 0.95, "top_k": 20, "stream": True,
                                "chat_template_kwargs": {"enable_thinking": True}})
        serialized = json.dumps(messages)
        qid = re.search(r"CASE_ID=([a-z]+)", serialized).group(1)
        for forbidden in ("NESTED_GOLD_SENTINEL", "LABEL_SENTINEL", '"answer_gold"',
                          "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL"):
            self.assertNotIn(forbidden, serialized)
        self.assertIn(IMAGE_URL, serialized)
        self.assertIn(ENTERPRISE_URL, serialized)
        self.assertIn("S2.O3", serialized)
        self.assertIn("In Stock", serialized)
        return qid

    def test_one_request_only_grade_corrections_and_backlog_excludes_transport_and_invalid(self):
        builders = common.build_reader_request, harness.build_reader_request
        calls = Counter()

        async def initial(request):
            qid = self.assert_request(request)
            calls[qid] += 1
            proposal = (keep() if qid == "same" else need_evidence() if qid == "need" else
                        {**correction(), "refs": ["S2.O999"]} if qid == "invalid" else correction())
            return response(proposal, finish="length" if qid == "length" else "stop", done=qid != "incomplete")

        with patch.object(runner, "create_async_client", return_value=client_for(initial)) as factory, \
             patch.object(runner, "score_prediction", wraps=harness.score_prediction) as judge:
            metrics = self.invoke()
        self.assertEqual(factory.call_args.args[-1], 450)
        self.assertEqual(calls, Counter({row["question_id"]: 1 for row in self.prompts if row["question_id"] != "empty"}))
        self.assertEqual(judge.call_count, 1)
        for forbidden in ("old_quote", "condition", "reason", "refs", "baseline", "proposal"):
            self.assertNotIn(forbidden, judge.call_args.args[0])
        self.assertEqual(judge.call_args.args[0]["response_parsed_boxed"], "In Stock")
        self.assertFalse((self.output / "per_question.jsonl").exists())
        self.assertEqual(metrics["pilot"]["selected_questions"], 7)
        self.assertEqual(metrics["pilot"]["proposed_corrections"], 1)
        self.assertEqual(metrics["pilot"]["scored_candidates"], 1)
        self.assertEqual(metrics["pilot"]["improved"], 1)
        self.assertEqual(metrics["pilot"]["regressed"], 0)
        self.assertEqual(metrics["pilot"]["applied_revisions"], 0)
        self.assertEqual(metrics["transport"]["requests_started"], 6)
        candidates = self.rows("candidate_results.jsonl")
        self.assertEqual(set(candidates), {row["question_id"] for row in self.prompts})
        self.assertEqual(candidates["changed"]["candidate_score"], True)
        self.assertTrue(all(row["candidate_applied"] is False for row in candidates.values()))
        for qid in ("same", "need", "invalid", "length", "incomplete", "empty"):
            self.assertIsNone(candidates[qid]["candidate_score"])
        self.assertEqual(set(self.rows("retrieval_backlog.jsonl")), {"need", "empty"})
        old_attempts = {str(path.relative_to(self.output)): path.read_bytes()
                        for path in self.output.rglob("attempt_*.json")}
        self.assertEqual(len(old_attempts), 6)
        for raw in old_attempts.values():
            event = json.loads(raw)
            self.assertEqual(event["attempt"], 1)
            self.assertNotIn("PRIVATE_REASONING_SENTINEL", raw.decode())
            if event["question_id"] in {"length", "incomplete"}:
                self.assertNotEqual(event["status"], "ok")
                self.assertEqual(event["response_raw"], "")
        recovered_calls = []

        async def recovered(request):
            recovered_calls.append(self.assert_request(request))
            return response(correction())

        with patch.object(runner, "create_async_client", return_value=client_for(recovered)), \
             patch.object(runner, "score_prediction", wraps=harness.score_prediction) as judge:
            resumed = self.invoke()
        self.assertCountEqual(recovered_calls, {"length", "incomplete"})
        self.assertEqual(judge.call_count, 2)
        self.assertEqual(resumed["transport"]["requests_started"], 8)
        self.assertEqual(resumed["pilot"]["applied_revisions"], 0)
        self.assertEqual(old_attempts, {name: (self.output / name).read_bytes() for name in old_attempts})
        with patch.object(runner, "create_async_client") as factory, patch.object(runner, "score_prediction") as judge:
            self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertEqual(set(self.rows("retrieval_backlog.jsonl")), {"need", "empty"})
        self.assertEqual(snapshot(self.source), self.source_bytes)
        self.assertEqual((common.build_reader_request, harness.build_reader_request), builders)

    def test_dry_run_is_read_only_and_does_not_send_credentials_or_score(self):
        with patch.object(runner, "create_async_client") as factory, patch.object(runner, "score_prediction") as judge:
            plan = self.invoke(dry_run=True)
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(snapshot(self.source), self.source_bytes)

    def test_at_most_four_requests_and_configuration_change_cannot_reuse_checkpoints(self):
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
                return response(keep())
            finally:
                active -= 1

        with patch.object(runner, "create_async_client", return_value=client_for(handler)):
            self.invoke()
        self.assertEqual(peak, 4)
        self.assertEqual(active, 0)
        self.assertEqual(len(calls), 6)
        with patch.object(runner, "MAX_TOKENS", 16000), patch.object(runner, "create_async_client") as factory:
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                self.invoke()
        factory.assert_not_called()
        self.settings["temperature"] = 0.2
        (self.source / "run_args.json").write_text(json.dumps(self.settings))
        with patch.object(runner, "create_async_client") as factory:
            with self.assertRaisesRegex(RuntimeError, "identity changed"):
                self.invoke()
        factory.assert_not_called()

    def test_deadline_discards_partial_answer_and_saves_no_retrieval_gap(self):
        self.prompts, self.records = self.prompts[:1], self.records[:1]
        self.save_source()
        calls = []

        class StalledBody(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield frame({"choices": [{"index": 0, "delta": {"content": json.dumps(correction())},
                                           "finish_reason": None}]})
                await asyncio.Future()

            async def aclose(self):
                self.closed = True

        body = StalledBody()

        async def stalled(request):
            calls.append(self.assert_request(request))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

        with patch.object(runner, "REQUEST_TIMEOUT_SECONDS", 0.03), \
             patch.object(runner, "create_async_client", return_value=client_for(stalled)), \
             patch.object(runner, "score_prediction") as judge:
            self.invoke()
        self.assertEqual(calls, ["changed"])
        self.assertTrue(body.closed)
        judge.assert_not_called()
        self.assertEqual(self.rows("retrieval_backlog.jsonl"), {})
        self.assertIsNone(self.rows("candidate_results.jsonl")["changed"]["candidate_score"])
        events = [json.loads(p.read_text()) for p in self.output.rglob("attempt_*.json")]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["response_raw"], "")

    def test_cancellation_persists_attempt_closes_body_and_never_retries(self):
        self.prompts, self.records = self.prompts[:1], self.records[:1]
        self.save_source()
        calls = []
        builders = common.build_reader_request, harness.build_reader_request

        class CancelledBody(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield frame({"choices": [{"index": 0, "delta": {"content": json.dumps(correction())},
                                           "finish_reason": None}]})
                raise asyncio.CancelledError

            async def aclose(self):
                self.closed = True

        body = CancelledBody()

        async def cancelled(request):
            calls.append(self.assert_request(request))
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

        with patch.object(runner, "create_async_client", return_value=client_for(cancelled)), \
             patch.object(runner, "score_prediction") as judge:
            with self.assertRaises(asyncio.CancelledError):
                self.invoke()
        judge.assert_not_called()
        self.assertEqual(calls, ["changed"])
        self.assertTrue(body.closed)
        events = [json.loads(p.read_text()) for p in self.output.rglob("attempt_*.json")]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["status"], "interrupted")
        self.assertEqual(events[0]["response_raw"], "")
        self.assertEqual((common.build_reader_request, harness.build_reader_request), builders)
        self.assertEqual(snapshot(self.source), self.source_bytes)

    def test_normative_workflow_can_use_saved_task_without_observation_or_image(self):
        row = self.prompt("workflow")
        question = "In ServiceNow, what is the prescribed workflow order? CASE_ID=workflow"
        row["question_text"] = question
        row["question_item"]["question"] = question
        row["answer_gold"] = "Create user profile, Order device"
        row["eval_function"] = row["eval_name"] = "norm_phrase_set_match_ordered"
        goal = "Create user profile, Order device"
        header = ("### Trajectory span 1: inventory states 0-0\n\nGoal\n- " + goal
                  + "\n\nStart URL\n- " + ENTERPRISE_URL + "\n\nActions\n1. noop()\n\nLinked state evidence\n")
        row["memory_context"] = [{"type": "text", "value": header},
            {"type": "text", "value": "State 0 (step 0)\n- URL: " + ENTERPRISE_URL + "\n- Action: noop()"}]
        row["messages"][1]["content"] = [{"type": "text", "text": p["value"]} for p in row["memory_context"]]
        row["messages"][1]["content"].append({"type": "text", "text": "### Question to answer:\n" + question})
        row["prompt_messages"] = copy.deepcopy(row["messages"])
        self.prompts = [row]
        self.records = [record(row, "Order device, Create user profile", False)]
        self.save_source()
        calls = []

        async def workflow(request):
            body = json.loads(request.content)
            calls.append(body)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
            self.assertIn("S1.T1", json.dumps(body["messages"]))
            self.assertNotIn("image_url", json.dumps(body["messages"]))
            return response({"decision": "CORRECT", "answer": goal, "answer_kind": "direct",
                "old_quote": "Order device, Create user profile", "condition": "workflow order",
                "reason": "The explicit workflow puts profile creation before ordering the device.",
                "refs": ["S1.T1"]})

        with patch.object(runner, "create_async_client", return_value=client_for(workflow)), \
             patch.object(runner, "score_prediction", wraps=harness.score_prediction) as judge:
            metrics = self.invoke()
        self.assertEqual(len(calls), 1)
        self.assertEqual(judge.call_count, 1)
        self.assertEqual(metrics["pilot"]["improved"], 1)
        self.assertEqual(metrics["pilot"]["applied_revisions"], 0)
        self.assertEqual(self.rows("retrieval_backlog.jsonl"), {})
        self.assertEqual(snapshot(self.source), self.source_bytes)

    def test_empty_source_backlog_requests_retrieval_instead_of_packet_repair(self):
        self.prompts, self.records = self.prompts[-1:], self.records[-1:]
        self.save_source()
        with patch.object(runner, "create_async_client") as factory, patch.object(runner, "score_prediction") as judge:
            metrics = self.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        backlog = self.rows("retrieval_backlog.jsonl")
        self.assertEqual(set(backlog), {"empty"})
        self.assertEqual(backlog["empty"]["route"], "retrieve_missing_sources")
        self.assertEqual(backlog["empty"]["gap_type"], "no_saved_sources")
        self.assertEqual(metrics["pilot"]["applied_revisions"], 0)
        self.assertFalse((self.output / "per_question.jsonl").exists())
        self.assertEqual(snapshot(self.source), self.source_bytes)

    def test_judge_failure_resumes_only_missing_score_and_preserves_reader_and_score_caches(self):
        self.prompts = [self.prompts[0], self.prompts[4]]
        self.records = [self.records[0], self.records[4]]
        self.save_source()
        reader_calls, score_calls = [], []

        async def reply(request):
            reader_calls.append(self.assert_request(request))
            return response(correction())

        def intermittent_judge(row, config):
            score_calls.append(row["question_item"]["id"])
            if len(score_calls) == 2:
                raise RuntimeError("fixture Judge unavailable")
            return harness.score_prediction(row, config)

        with patch.object(runner, "create_async_client", return_value=client_for(reply)), \
             patch.object(runner, "score_prediction", side_effect=intermittent_judge):
            with self.assertRaisesRegex(RuntimeError, "fixture Judge unavailable"):
                self.invoke()
        self.assertCountEqual(reader_calls, {"changed", "length"})
        self.assertEqual(score_calls, ["changed", "length"])
        score_cache = snapshot(self.output / "score_checkpoints")
        self.assertEqual(set(score_cache), {"changed.json"})
        attempts = {str(path.relative_to(self.output)): path.read_bytes()
                    for path in self.output.rglob("attempt_*.json")}
        self.assertEqual(len(attempts), 2)
        self.assertEqual(snapshot(self.source), self.source_bytes)

        with patch.object(runner, "create_async_client") as factory, \
             patch.object(runner, "score_prediction", wraps=harness.score_prediction) as judge:
            metrics = self.invoke()
        factory.assert_not_called()
        self.assertEqual(judge.call_count, 1)
        self.assertEqual(judge.call_args.args[0]["question_item"]["id"], "length")
        self.assertEqual(metrics["pilot"]["scores_new"], 1)
        self.assertEqual(metrics["pilot"]["scores_reused"], 1)
        self.assertEqual(metrics["pilot"]["improved"], 2)
        self.assertEqual(metrics["pilot"]["applied_revisions"], 0)
        self.assertEqual(metrics["transport"]["requests_started_this_invocation"], 0)
        self.assertEqual(score_cache, {name: (self.output / "score_checkpoints" / name).read_bytes()
                                      for name in score_cache})
        self.assertEqual(attempts, {name: (self.output / name).read_bytes() for name in attempts})
        self.assertFalse((self.output / "per_question.jsonl").exists())
        self.assertEqual(snapshot(self.source), self.source_bytes)


if __name__ == "__main__":
    unittest.main()
