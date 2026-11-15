"""Orchestration regressions for saved-source Web B1; no network or Judge calls."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from evaluation import review_web_evidence as web
from evaluation.prompt_checkpoints import file_sha256


def fake_client():
    client = MagicMock()
    client.with_options.return_value = client
    client.close = AsyncMock()
    return client


def event(proposal, status="ok", retryable=False, usage=True):
    return {"status": status, "retryable": retryable,
            "response_raw": json.dumps(proposal) if isinstance(proposal, dict) else proposal or "",
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120} if usage else None,
            "finish_reason": "stop", "error_type": None, "http": {"status": 200, "content_type": "application/json",
            "response_bytes": 200, "body_shape": "json_like", "request_id_sha256": None}}


def record(row, answer, correct):
    return {**{key: copy.deepcopy(value) for key, value in row.items() if key not in {"eval_name", "question_item", "messages"}},
            "response_raw": "An existing explanation. \\boxed{" + answer + "}", "response_parsed_boxed": answer,
            "is_unknown": False, "score_bool": correct, "score": float(correct),
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}


def write_source(root, prompts, records):
    root.mkdir(parents=True, exist_ok=True)
    for name, rows in (("prompt_rows.jsonl", prompts), ("per_question.jsonl", records)):
        (root / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    (root / "run_args.json").write_text(json.dumps({"model": "fixture_reader", "base_url": "https://gateway.test/v1",
        "evaluator_model": "fixture_judge", "evaluator_base_url": "https://gateway.test/v1",
        "temperature": 0.6, "max_completion_tokens": 20000}))


def web_prompt(qid="q1"):
    question = ("I am using our magento-based shopping admin dashboard. Which stock status is selected? "
                "Put the answer in \\boxed{}.")
    context = [
        {"type": "text", "value": "## Support Analysis\nANALYSIS_SENTINEL Out of Stock is selected."},
        {"type": "text", "value": "### Trajectory span 1: inventory states 0-0\n\nGoal\n- Read stock status.\n\nStart URL\n- http://localhost:9083/admin/catalog/product/\n\nActions\n1. noop()\n\nLinked state evidence\n"},
        {"type": "text", "value": "State 0 (step 0)\n- URL: http://localhost:9083/admin/catalog/product/\n- Action: noop()\n- AXTree:\n[1] RootWebArea 'Inventory'\n  [2] main 'Inventory panel'\n    [3] combobox 'Stock Status' value='In Stock', expanded=True, 2 items\n      [4] option 'In Stock', selected=True\n      [5] option 'Out of Stock', selected=False\n"}]
    content = [{"type": "text", "text": "### Memory context:\n"}]
    content += [{"type": "text", "text": part["value"]} for part in context]
    content.append({"type": "text", "text": "\n\n### Question to answer:\n" + question})
    messages = [{"role": "system", "content": "ORIGINAL_SYSTEM_SENTINEL"}, {"role": "user", "content": content}]
    return {"question_id": qid, "question_text": question, "question_image": None,
            "question_type": "static-environment", "category": "static", "is_abstention_problem": False,
            "answer_gold": "In Stock", "eval_function": "norm_phrase_set_match", "eval_name": "norm_phrase_set_match",
            "haystack_ids": ["inventory"], "question_item": {"id": qid, "question": question, "answer": "In Stock"},
            "memory_context": context, "memory_context_was_truncated": False,
            "memory_context_token_count": 300, "memory_context_original_token_count": 300,
            "messages": messages, "prompt_messages": copy.deepcopy(messages)}


def answer(value="In Stock"):
    return {"decision": "ANSWER", "answer": value, "answer_kind": "direct", "reason": "Recorded stock status.",
            "checks": [{"id": "answer", "status": "supported", "refs": ["S2.O3"], "reason": "Selected value."}]}


def valid_assessment(*args, **kwargs):
    # Tests below isolate orchestration; actual evidence validation has its own
    # synthetic adversarial suite in test_web_evidence_review.py.
    return {"valid": True, "errors": [], "issues": [], "required_facets": ["scope", "premise", "answer"],
            "unresolved_facets": [], "resolved_checks": []}


class WebReviewDriverTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.output = self.root / "source", self.root / "web_b1"
        self.prompts = [web_prompt()]
        self.records = [record(self.prompts[0], "Out of Stock", False)]
        write_source(self.source, self.prompts, self.records)

    def run_review(self, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return web.review(run_dir=self.source, output_dir=self.output, **kwargs)

    def output_rows(self):
        return [json.loads(line) for line in (self.output / "per_question.jsonl").read_text().splitlines()]

    def test_blind_input_and_selection_ignore_old_answers_and_benchmark_labels(self):
        original = copy.deepcopy(self.prompts)
        a, routed = web.prepare_jobs(self.records, self.prompts, selection="all", sample_size=None, sample_seed="s")
        self.prompts[0].update(answer_gold="GOLD_SENTINEL", category="LABEL_SENTINEL", is_abstention_problem=True)
        self.prompts[0]["question_item"]["answer"] = "NESTED_GOLD_SENTINEL"
        self.records[0].update(response_raw="OLD_ANSWER_SENTINEL", score_bool=True)
        b, _ = web.prepare_jobs(self.records, self.prompts, selection="all", sample_size=None, sample_seed="s")
        self.assertEqual(routed, 1)
        self.assertEqual(a["q1"]["messages"], b["q1"]["messages"])
        self.assertEqual(a["q1"]["sample_key"], b["q1"]["sample_key"])
        text = json.dumps(b["q1"]["messages"])
        for sentinel in ("GOLD_SENTINEL", "NESTED_GOLD_SENTINEL", "LABEL_SENTINEL", "OLD_ANSWER_SENTINEL", "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL"):
            self.assertNotIn(sentinel, text)
        self.assertEqual(original[0]["messages"], self.prompts[0]["messages"])

    def test_dry_run_requires_no_keys_writes_or_network(self):
        hashes = {p.name: file_sha256(p) for p in self.source.iterdir()}
        with patch.object(web, "create_async_client") as client:
            plan = self.run_review(dry_run=True)
        client.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(plan["method"], "saved_web_evidence_review_b1")
        self.assertFalse(plan["old_answer_visible_to_model"])
        self.assertEqual(plan["runtime_policy"]["concurrency"], 1)
        self.assertEqual(hashes, {p.name: file_sha256(p) for p in self.source.iterdir()})

    def test_full_path_uses_real_evidence_validator_and_local_original_grader(self):
        fact = {"kind": "property", "ref": "S2.O3", "property": "value", "value": "In Stock"}
        scope = {"kind": "property", "ref": "S2.O2", "property": "name", "value": "Inventory panel"}
        proposal = {"decision": "ANSWER", "answer": "In Stock", "answer_kind": "direct", "checks": []}
        for cid, binding in (("scope", scope), ("premise", fact), ("answer", fact)):
            proposal["checks"].append({"id": cid, "status": "supported", "refs": [binding["ref"]],
                "reason": "The recorded stock status is selected.", "bindings": [binding]})
        with patch.object(web, "create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal))):
            stats = self.run_review()["answer_review"]
        self.assertEqual(stats["applied_revisions"], 1)
        self.assertEqual(stats["net_correct_change"], 1)
        self.assertTrue(self.output_rows()[0]["score_bool"])

    def test_missing_sources_and_mismatched_messages_remain_in_full_denominator(self):
        missing, malformed = web_prompt("q2"), web_prompt("q3")
        missing["memory_context"] = []
        del malformed["messages"][1]["content"][3]
        self.prompts.extend([missing, malformed])
        self.records = [record(p, "Out of Stock", False) for p in self.prompts]
        write_source(self.source, self.prompts, self.records)
        with patch.object(web, "create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(answer()))) as call, \
             patch.object(web, "validate_assessment", side_effect=valid_assessment), \
             patch.object(web, "score_prediction", return_value=(True, "fixture")):
            stats = self.run_review()["answer_review"]
        self.assertEqual(call.await_count, 1)
        self.assertEqual(stats["source_questions"], 3)
        self.assertEqual(stats["selected_sample"]["count"], 3)
        self.assertEqual(stats["preflight_skips"], {"no_saved_sources": 1, "invalid_saved_prompt": 1})
        self.assertEqual(len(self.output_rows()), 3)
        self.assertEqual(self.output_rows()[1]["response_raw"], self.records[1]["response_raw"])

    def test_changed_independent_answer_is_scored_and_resume_reuses_everything(self):
        source_hashes = {p.name: file_sha256(p) for p in self.source.iterdir()}
        with patch.object(web, "create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(answer()))) as call, \
             patch.object(web, "validate_assessment", side_effect=valid_assessment), \
             patch.object(web, "score_prediction", return_value=(True, "fixture")) as score:
            stats = self.run_review()["answer_review"]
        self.assertEqual(call.await_count, 1)
        self.assertEqual(stats["applied_revisions"], 1)
        self.assertEqual(stats["net_correct_change"], 1)
        self.assertNotIn("answer_review", score.call_args.args[0])
        self.assertEqual(self.output_rows()[0]["response_parsed_boxed"], "In Stock")
        with patch.object(web, "create_async_client") as client, patch.object(web, "score_prediction") as score:
            stats = self.run_review(resume=True)["answer_review"]
        client.assert_not_called()
        score.assert_not_called()
        self.assertEqual(stats["scores_reused"], 1)
        self.assertEqual(source_hashes, {p.name: file_sha256(p) for p in self.source.iterdir()})
        with self.assertRaisesRegex(RuntimeError, "identity changed"):
            self.run_review(resume=True, max_completion_tokens=1000)

    def test_same_answer_and_insufficient_preserve_original_without_scoring(self):
        for i, proposal in enumerate((answer("Out of Stock"), {"decision": "INSUFFICIENT", "reason": "Missing target menu.",
                "checks": [{"id": "answer", "status": "unresolved", "refs": [], "reason": "The target menu is closed."}]})):
            self.output = self.root / f"keep_{i}"
            with patch.object(web, "create_async_client", return_value=fake_client()), \
                 patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(proposal))), \
                 patch.object(web, "validate_assessment", side_effect=valid_assessment), patch.object(web, "score_prediction") as score:
                stats = self.run_review()["answer_review"]
            score.assert_not_called()
            self.assertEqual(stats["applied_revisions"], 0)
            self.assertEqual(self.output_rows()[0]["response_raw"], self.records[0]["response_raw"])
            self.assertEqual(stats["statuses"], {"kept_supported" if i == 0 else "retained_unresolved": 1})

    def test_repair_stays_blind_and_only_one_lookup_and_two_rounds_are_used(self):
        bad = answer()
        bad["checks"][0]["refs"] = ["S2.O999"]
        bad_validation = {"valid": False, "errors": ["unknown_citation_reference"],
            "issues": [{"code": "unknown_citation_reference", "path": "/checks/0/refs/0", "detail": "Unknown ref"}]}
        seen = []
        async def reply(client, args, messages, **kwargs):
            seen.append(copy.deepcopy(messages))
            return event(bad if len(seen) == 1 else answer())
        with patch.object(web, "create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", side_effect=reply), \
             patch.object(web, "validate_assessment", side_effect=[bad_validation, valid_assessment()]), \
             patch.object(web, "score_prediction", return_value=(True, "fixture")):
            stats = self.run_review()["answer_review"]
        self.assertEqual(len(seen), 2)
        self.assertLessEqual(stats["local_lookup_questions"], 1)
        self.assertEqual(stats["revisions_after_validation_repair"], 1)
        for messages in seen:
            self.assertNotIn("ANALYSIS_SENTINEL", json.dumps(messages))
            self.assertNotIn("An existing explanation.", json.dumps(messages))
        self.assertNotIn("KEEP, REVISE", seen[-1][-1]["content"])

    def test_http_empty_body_failure_resumes_without_losing_completed_work(self):
        failure = event(None, "invalid_json_response", True, False)
        failure["http"].update(response_bytes=0, body_shape="empty")
        with patch.object(web, "create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=failure)), \
             patch("evaluation.review_reader.asyncio.sleep", new=AsyncMock()):
            stats = self.run_review()["answer_review"]
        self.assertEqual(stats["http_200_empty_body_attempts"], 2)
        self.assertEqual(stats["retryable_questions"], 1)
        self.assertEqual(self.output_rows()[0]["response_raw"], self.records[0]["response_raw"])
        with patch.object(web, "create_async_client", return_value=fake_client()), \
             patch("evaluation.review_reader.request_review", new=AsyncMock(return_value=event(answer()))) as call, \
             patch.object(web, "validate_assessment", side_effect=valid_assessment), \
             patch.object(web, "score_prediction", return_value=(True, "fixture")):
            stats = self.run_review(resume=True)["answer_review"]
        self.assertEqual(call.await_count, 1)
        self.assertEqual(stats["requests_started"], 3)

    def test_non_web_run_rejected_without_calls(self):
        p = self.prompts[0]
        p["question_text"] = "In ServiceNow, which asset is selected?"
        for part in p["memory_context"]:
            part["value"] = part["value"].replace("http://localhost:9083/admin/catalog/product/", "https://instance.test/alm_asset_list.do")
        with self.assertRaisesRegex(RuntimeError, "Web B1 requires"):
            web.prepare_jobs(self.records, self.prompts, selection="all", sample_size=None, sample_seed="s")


if __name__ == "__main__":
    unittest.main()
