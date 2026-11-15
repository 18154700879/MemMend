from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import BadRequestError

from evaluation.harness import EmptyReaderResponse, call_reader_model_async, generate_all_reader_outputs, score_prediction
from evaluation.analyze_evidence_results import analyze
from evaluation.replay_reader import ANALYSIS_HEADER, TOP10_ANALYSIS_HEADER, prepare_prompt, reader_args, replay, select_questions


def output(text):
    return {"response_raw": text, "response_parsed_boxed": text, "is_unknown": text == "UNKNOWN",
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            "reader_diagnostics": {"status": "ok" if text else "failed", "attempts": 1, "failures": []}}


def prompt(qid):
    context = [{"type": "text", "value": "Full original source observation with exact properties"},
               {"type": "text", "value": ANALYSIS_HEADER + "An unsupported proposed answer"},
               {"type": "image", "value": "/fixture/source.png"}]
    content = [{"type": "text", "text": "### Memory context:\n"},
               {"type": "text", "text": context[0]["value"]}, {"type": "text", "text": context[1]["value"]},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64,TEST"}},
               {"type": "text", "text": "### Question to answer:\nWhat happened?"}]
    return {"question_id": qid, "question_type": "procedure", "question_text": "What happened?", "question_image": None,
            "answer_gold": "recovered", "category": "procedure", "is_abstention_problem": False,
            "eval_function": "norm_phrase_set_match", "eval_name": "norm_phrase_set_match", "haystack_ids": ["t1"],
            "question_item": {"id": qid, "question": "What happened?", "answer": "recovered"},
            "memory_context": context, "memory_context_token_count": 300,
            "memory_context_original_token_count": 300, "memory_context_was_truncated": False,
            "messages": [{"role": "system", "content": "Original system prompt"}, {"role": "user", "content": content}],
            "prompt_messages": [{"role": "system", "content": "Original system prompt"},
                                {"role": "user", "content": copy.deepcopy(content)}]}


class ReaderDiagnosticsTest(unittest.IsolatedAsyncioTestCase):
    async def test_bad_request_is_recorded_and_callback_receives_failed_output(self):
        args = SimpleNamespace(reader_max_concurrent_requests=1, base_url="https://gateway.test/v1",
                               api_keys_env="READER_KEYS_TEST", api_key_env="READER_KEY_TEST",
                               api_key_file=None, timeout_seconds=1)
        error = BadRequestError("maximum context length is 65536 tokens", response=httpx.Response(400,
                    request=httpx.Request("POST", "https://gateway.test/v1")), body={})
        client = MagicMock()
        client.close = AsyncMock()
        saved = {}
        with patch("evaluation.harness.create_async_client", return_value=client), \
                patch("evaluation.harness.call_reader_model_async", new=AsyncMock(side_effect=error)) as call, \
                redirect_stderr(io.StringIO()):
            result = await generate_all_reader_outputs(args, [{"question_id": "q1", "messages": []}],
                                                      on_output=lambda qid, value: saved.update({qid: value}))
        self.assertEqual(result, saved)
        self.assertEqual(result["q1"]["response_raw"], "")
        self.assertFalse(result["q1"]["is_unknown"])
        self.assertEqual(result["q1"]["reader_diagnostics"]["failures"][0]["kind"], "context_length_exceeded")
        self.assertEqual(call.await_count, 1)
        client.close.assert_awaited_once()

    async def test_empty_response_preserves_usage_and_finish_reason(self):
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", reasoning=None), finish_reason="length")],
                            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30))))))
        with patch("evaluation.harness.build_reader_request", return_value={}):
            with self.assertRaises(EmptyReaderResponse) as failure:
                await call_reader_model_async(client, SimpleNamespace(), [])
        self.assertEqual(failure.exception.finish_reason, "length")
        self.assertEqual(failure.exception.usage["completion_tokens"], 20)

    async def test_no_choices_is_an_empty_response_and_preserves_usage(self):
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=
            SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=10, completion_tokens=0, total_tokens=10))))))
        with patch("evaluation.harness.build_reader_request", return_value={}):
            with self.assertRaises(EmptyReaderResponse) as failure:
                await call_reader_model_async(client, SimpleNamespace(), [])
        self.assertIsNone(failure.exception.finish_reason)
        self.assertEqual(failure.exception.usage["prompt_tokens"], 10)

    async def test_credentials_are_redacted_in_reader_diagnostics_and_logs(self):
        args = SimpleNamespace(reader_max_concurrent_requests=1, base_url="https://gateway.test/v1",
                               api_keys_env="READER_KEYS_TEST", api_key_env="READER_KEY_TEST",
                               api_key_file=None, timeout_seconds=1)
        error = BadRequestError("invalid request using fixture-secret-key", response=httpx.Response(400,
                    request=httpx.Request("POST", "https://gateway.test/v1")), body={})
        client = MagicMock()
        client.close = AsyncMock()
        log = io.StringIO()
        with patch.dict(os.environ, {"READER_KEYS_TEST": "fixture-secret-key"}), \
                patch("evaluation.harness.create_async_client", return_value=client), \
                patch("evaluation.harness.call_reader_model_async", new=AsyncMock(side_effect=error)), redirect_stderr(log):
            result = await generate_all_reader_outputs(args, [{"question_id": "q1", "messages": []}])
        self.assertNotIn("fixture-secret-key", json.dumps(result) + log.getvalue())
        self.assertIn("[REDACTED]", result["q1"]["reader_diagnostics"]["failures"][0]["detail"])

    async def test_transient_empty_retry_records_failure_then_success(self):
        args = SimpleNamespace(reader_max_concurrent_requests=1, base_url="https://gateway.test/v1",
                               api_keys_env="READER_KEYS_TEST", api_key_env="READER_KEY_TEST",
                               api_key_file=None, timeout_seconds=1)
        client = MagicMock()
        client.close = AsyncMock()
        responses = [EmptyReaderResponse({"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "length"),
                     ("recovered", output("recovered")["usage"])]
        with patch("evaluation.harness.create_async_client", return_value=client), \
                patch("evaluation.harness.call_reader_model_async", new=AsyncMock(side_effect=responses)), \
                patch("evaluation.harness.asyncio.sleep", new=AsyncMock()), redirect_stderr(io.StringIO()):
            result = await generate_all_reader_outputs(args, [{"question_id": "q1", "messages": []}])
        self.assertEqual(result["q1"]["response_raw"], "recovered")
        self.assertEqual(result["q1"]["reader_diagnostics"]["status"], "ok")
        self.assertEqual(result["q1"]["reader_diagnostics"]["attempts"], 2)
        self.assertEqual(result["q1"]["reader_diagnostics"]["failures"][0]["finish_reason"], "length")
        self.assertEqual(result["q1"]["reader_diagnostics"]["failures"][0]["usage"]["completion_tokens"], 20)


class SourceOnlyPromptTest(unittest.TestCase):
    def test_removes_only_analysis_preserving_images_question_and_sources(self):
        original = prompt("q1")
        saved = copy.deepcopy(original)
        changed = prepare_prompt(original, "sources_only")
        self.assertEqual(original, saved)
        self.assertEqual(changed["memory_context"], [original["memory_context"][0], original["memory_context"][2]])
        for key in ("messages", "prompt_messages"):
            self.assertEqual(changed[key][0], original[key][0])
            expected = original[key][1]["content"][:2] + original[key][1]["content"][3:]
            self.assertEqual(changed[key][1]["content"], expected)
        self.assertEqual(prepare_prompt(original, "original"), original)

    def test_removes_top10_analysis_but_preserves_source_mentions_and_question_images(self):
        row = prompt("q1")
        previous = row["memory_context"][1]["value"]
        analysis = TOP10_ANALYSIS_HEADER + "An unsupported product name and proposed answer"
        source = "State 7\n- AXTree:\nA page quoting the following heading:\n" + TOP10_ANALYSIS_HEADER
        row["memory_context"][0]["value"] = source
        row["memory_context"][1]["value"] = analysis
        for key in ("messages", "prompt_messages"):
            row[key][1]["content"][1]["text"] = source
            for part in row[key][1]["content"]:
                if part.get("text") == previous:
                    part["text"] = analysis
            row[key][1]["content"].append({"type": "image_url", "image_url": {"url": "data:image/png;base64,QUESTION"}})
        before = copy.deepcopy(row)
        changed = prepare_prompt(row, "sources_only")
        self.assertEqual(row, before)
        self.assertEqual(changed["memory_context"], [before["memory_context"][0], before["memory_context"][2]])
        for key in ("messages", "prompt_messages"):
            expected = copy.deepcopy(before[key])
            expected[1]["content"].pop(2)
            self.assertEqual(changed[key], expected)
        self.assertEqual(changed["reader_replay_transformation"]["removed_analysis_by_header"], {TOP10_ANALYSIS_HEADER: 1})
        self.assertEqual(prepare_prompt(row, "original"), before)

    def test_mixed_renderer_analysis_blocks_are_removed_with_exact_message_multiplicity(self):
        row = prompt("q1")
        extra = {"type": "text", "value": TOP10_ANALYSIS_HEADER + "A generated interpretation"}
        row["memory_context"].extend([copy.deepcopy(extra), copy.deepcopy(extra)])
        for key in ("messages", "prompt_messages"):
            row[key][1]["content"][3:3] = [{"type": "text", "text": extra["value"]}] * 2
        changed = prepare_prompt(row, "sources_only")
        self.assertEqual(changed["reader_replay_transformation"]["removed_analysis_items"], 3)
        self.assertEqual(changed["reader_replay_transformation"]["removed_analysis_by_header"],
                         {ANALYSIS_HEADER: 1, TOP10_ANALYSIS_HEADER: 2})
        self.assertEqual(changed["memory_context"], [row["memory_context"][0], row["memory_context"][2]])
        for key in ("messages", "prompt_messages"):
            self.assertEqual(changed[key][1]["content"], row[key][1]["content"][:2] + row[key][1]["content"][5:])

    def test_top10_analysis_does_not_silently_survive_a_missing_saved_message_mapping(self):
        row = prompt("q1")
        row["memory_context"][1]["value"] = TOP10_ANALYSIS_HEADER + "An unsupported proposed answer"
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            prepare_prompt(row, "sources_only")

    def test_gold_and_category_do_not_change_model_input_transformation(self):
        for header in (ANALYSIS_HEADER, TOP10_ANALYSIS_HEADER):
            with self.subTest(header=header):
                before = prompt("q1")
                before["memory_context"][1]["value"] = header + "An unsupported proposed answer"
                for key in ("messages", "prompt_messages"):
                    before[key][1]["content"][2]["text"] = before["memory_context"][1]["value"]
                after = copy.deepcopy(before)
                after.update(answer_gold="DIFFERENT_GOLD", question_type="errors-gotchas", score_bool=True)
                self.assertEqual(prepare_prompt(before, "sources_only")["messages"], prepare_prompt(after, "sources_only")["messages"])

    def test_missing_message_analysis_mapping_is_rejected(self):
        row = prompt("q1")
        row["messages"][1]["content"].pop(2)
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            prepare_prompt(row, "sources_only")

    def test_empty_selection_ignores_correctness_and_keeps_unknown_answers(self):
        rows = [{"question_id": "empty", "response_raw": "", "score_bool": True},
                {"question_id": "wrong", "response_raw": "A", "score_bool": False},
                {"question_id": "unknown", "response_raw": "UNKNOWN", "score_bool": False}]
        self.assertEqual(select_questions(rows, "empty"), ["empty"])
        self.assertEqual(select_questions(rows, "all"), ["empty", "wrong", "unknown"])

    def test_reader_configuration_preserves_saved_reader_unless_explicitly_overridden(self):
        saved = {"reader_model": "userprofile_reader_3", "reader_base_url": "https://gateway.test/v1",
                 "reader_temperature": 0.6, "max_completion_tokens": 20000, "api_key": "NOT_EXPORTED"}
        args = reader_args(saved)
        self.assertEqual(args.model, "userprofile_reader_3")
        self.assertEqual(args.temperature, 0.6)
        self.assertNotIn("NOT_EXPORTED", json.dumps(vars(args)))
        self.assertEqual(reader_args(saved, model="userprofile_reader_2").model, "userprofile_reader_2")


class ReaderReplayIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.destination = self.root / "replayed"
        self.prompts = [prompt(qid) for qid in ("q1", "q2", "nonempty_wrong")]
        self.records = [{**{key: value for key, value in row.items() if key not in {"eval_name", "question_item", "messages"}},
                         **output("" if row["question_id"] != "nonempty_wrong" else "A"),
                         "score_bool": False, "score": 0.0} for row in self.prompts]
        for name, rows in (("prompt_rows.jsonl", self.prompts), ("per_question.jsonl", self.records)):
            (self.source / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
        (self.source / "run_args.json").write_text(json.dumps({"model": "fixture_reader", "base_url": "https://gateway.test/v1"}))
        self.original_bytes = {path.name: path.read_bytes() for path in self.source.iterdir()}

    def run_replay(self, generator, **kwargs):
        with patch("evaluation.replay_reader.generate_all_reader_outputs", new=AsyncMock(side_effect=generator)) as calls, \
                patch("evaluation.replay_reader.score_prediction", wraps=score_prediction) as judge, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = replay(run_dir=self.source, output_dir=self.destination, **kwargs)
        return result, calls, judge

    def assert_source_unchanged(self):
        self.assertEqual({path.name: path.read_bytes() for path in self.source.iterdir()}, self.original_bytes)

    def test_repairs_only_empty_rows_and_reuses_nonempty_reader_and_judge_checkpoints(self):
        async def generate(args, rows, *, on_output):
            self.assertEqual([row["question_id"] for row in rows], ["q1", "q2"])
            result = {row["question_id"]: output("recovered") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result
        report, _, judge = self.run_replay(generate)
        self.assertEqual(report["overall"]["overall_full_set"], 2 / 3)
        self.assertEqual(judge.call_count, 2)
        self.assertEqual(judge.call_args.args[0]["question_item"], self.prompts[1]["question_item"])
        rows = [json.loads(line) for line in (self.destination / "per_question.jsonl").read_text().splitlines()]
        self.assertEqual(rows[-1], self.records[-1])
        audit = analyze(self.destination, baseline_run=self.source)
        self.assertEqual(audit["reader_replay"]["reader_model"], "fixture_reader")
        self.assertEqual(audit["reader_replay"]["selection"], "empty")
        self.assertEqual(audit["reader_diagnostics"]["empty_response_ids"], [])
        self.assertEqual(audit["baseline_comparison"]["improved_ids"], ["q1", "q2"])
        _, resumed, judge = self.run_replay(generate, resume=True)
        resumed.assert_not_awaited()
        judge.assert_not_called()
        self.assert_source_unchanged()

    def test_reader_completion_checkpoint_survives_interruption(self):
        async def interrupted(args, rows, *, on_output):
            on_output("q1", output("recovered"))
            raise RuntimeError("fixture interruption")
        with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
            self.run_replay(interrupted)
        self.assertTrue((self.destination / "reader_checkpoints/q1/attempt_000001.json").is_file())
        async def resumed(args, rows, *, on_output):
            self.assertEqual([row["question_id"] for row in rows], ["q2"])
            on_output("q2", output("recovered"))
            return {"q2": output("recovered")}
        self.run_replay(resumed, resume=True)
        self.assert_source_unchanged()

    def test_failed_output_is_retryable_on_resume_and_keeps_attempt_history(self):
        async def failed(args, rows, *, on_output):
            result = {row["question_id"]: output("") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result
        _, _, judge = self.run_replay(failed)
        judge.assert_not_called()
        async def recovered(args, rows, *, on_output):
            result = {row["question_id"]: output("recovered") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result
        self.run_replay(recovered, resume=True)
        self.assertTrue((self.destination / "reader_checkpoints/q1/attempt_000001.json").is_file())
        self.assertTrue((self.destination / "reader_checkpoints/q1/attempt_000002.json").is_file())
        self.assert_source_unchanged()

    def test_full_ablation_uses_all_questions_and_reuses_unknown_without_resampling(self):
        async def generate(args, rows, *, on_output):
            self.assertEqual({row["question_id"] for row in rows}, {row["question_id"] for row in self.records})
            for row, original in zip(rows, self.prompts):
                self.assertEqual(row["memory_context"], [original["memory_context"][0], original["memory_context"][2]])
            result = {row["question_id"]: output("UNKNOWN") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result
        report, _, _ = self.run_replay(generate, selection="all", evidence_policy="sources_only")
        self.assertEqual(report["reader_replay"]["selected_questions"], 3)
        self.assertEqual(report["reader_replay"]["changed_prompts"], 3)
        self.assertEqual(report["reader_replay"]["removed_analysis_items"], 3)
        self.assertEqual(report["overall"]["overall_full_set"], 0)
        _, calls, judge = self.run_replay(generate, selection="all", evidence_policy="sources_only", resume=True)
        calls.assert_not_awaited()
        judge.assert_not_called()
        self.assert_source_unchanged()

    def test_judge_interruption_reuses_reader_and_completed_grades(self):
        async def generate(args, rows, *, on_output):
            result = {row["question_id"]: output("recovered") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result
        def score_once(row, config):
            if row["question_id"] == "q2":
                raise RuntimeError("fixture Judge interruption")
            return score_prediction(row, config)
        with patch("evaluation.replay_reader.generate_all_reader_outputs", new=AsyncMock(side_effect=generate)), \
                patch("evaluation.replay_reader.score_prediction", side_effect=score_once), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "fixture Judge interruption"):
                replay(run_dir=self.source, output_dir=self.destination)
        _, calls, judge = self.run_replay(generate, resume=True)
        calls.assert_not_awaited()
        self.assertEqual(judge.call_count, 1)
        self.assertEqual(judge.call_args.args[0]["question_id"], "q2")
        self.assert_source_unchanged()

    def test_transient_score_write_failure_does_not_repeat_reader_or_judge(self):
        async def generate(args, rows, *, on_output):
            result = {row["question_id"]: output("recovered") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result

        original_replace = Path.replace
        failed_once = False

        def replace(source, destination):
            nonlocal failed_once
            if destination == self.destination / "score_checkpoints/q1.json" and not failed_once:
                failed_once = True
                source.unlink()
            return original_replace(source, destination)

        with patch.object(Path, "replace", replace), patch("evaluation.prompt_checkpoints.time.sleep"):
            report, reader, judge = self.run_replay(generate)
        self.assertTrue(failed_once)
        self.assertEqual(reader.await_count, 1)
        self.assertEqual(judge.call_count, 2)
        self.assertEqual(report["overall"]["overall_full_set"], 2 / 3)
        self.assert_source_unchanged()

    def test_score_write_failure_resumes_only_empty_reader_outputs_and_unfinished_scores(self):
        async def initial(args, rows, *, on_output):
            result = {row["question_id"]: output("" if row["question_id"] == "q2" else "recovered") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result

        original_replace = Path.replace

        def replace(source, destination):
            if destination == self.destination / "score_checkpoints/nonempty_wrong.json":
                source.unlink()
            return original_replace(source, destination)

        options = {"selection": "all", "evidence_policy": "sources_only", "concurrency": 8}
        with patch.object(Path, "replace", replace), patch("evaluation.prompt_checkpoints.time.sleep"):
            with self.assertRaises(FileNotFoundError):
                self.run_replay(initial, **options)
        # The Reader export is usable before scoring finishes, and all latest
        # Reader attempts survive, including the failed request's empty answer.
        exported = [json.loads(line) for line in (self.destination / "reader_outputs.jsonl").read_text().splitlines()]
        self.assertEqual(len(exported), 3)
        q1_score_path = self.destination / "score_checkpoints/q1.json"
        q1_score_bytes = q1_score_path.read_bytes()
        manifest_path = self.destination / "reader_replay_manifest.json"
        fingerprint = json.loads(manifest_path.read_text())["fingerprint"]
        reader_bytes = {qid: (self.destination / f"reader_checkpoints/{qid}/attempt_000001.json").read_bytes()
                        for qid in ("q1", "q2", "nonempty_wrong")}

        async def recovered(args, rows, *, on_output):
            self.assertEqual(args.reader_max_concurrent_requests, 8)
            self.assertEqual([row["question_id"] for row in rows], ["q2"])
            on_output("q2", output("recovered"))
            return {"q2": output("recovered")}

        report, reader, judge = self.run_replay(recovered, resume=True, **options)
        self.assertEqual(reader.await_count, 1)
        self.assertEqual([call.args[0]["question_id"] for call in judge.call_args_list], ["q2", "nonempty_wrong"])
        self.assertEqual(report["overall"]["overall_full_set"], 1)
        self.assertEqual(q1_score_path.read_bytes(), q1_score_bytes)
        self.assertEqual(json.loads(manifest_path.read_text())["fingerprint"], fingerprint)
        for qid, saved in reader_bytes.items():
            self.assertEqual((self.destination / f"reader_checkpoints/{qid}/attempt_000001.json").read_bytes(), saved)
        self.assertTrue((self.destination / "reader_checkpoints/q2/attempt_000002.json").is_file())
        self.assertFalse((self.destination / "reader_checkpoints/q1/attempt_000002.json").exists())
        self.assert_source_unchanged()

    def test_real_llm_scoring_receives_original_question_and_saved_judge_config(self):
        self.prompts[0].update(eval_function="llm_abstention_checker", eval_name="llm_abstention_checker")
        self.records[0]["eval_function"] = "llm_abstention_checker"
        for name, rows in (("prompt_rows.jsonl", self.prompts), ("per_question.jsonl", self.records)):
            (self.source / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
        saved = json.loads((self.source / "run_args.json").read_text())
        saved.update(evaluator_model="fixture_judge", evaluator_base_url="https://judge.test/v1")
        (self.source / "run_args.json").write_text(json.dumps(saved))
        async def generate(args, rows, *, on_output):
            result = {row["question_id"]: output("recovered") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result
        with patch("evaluation.harness.eval_from_spec", return_value=True) as evaluate:
            self.run_replay(generate)
        judge_call = evaluate.call_args_list[0]
        self.assertEqual(judge_call.kwargs["question_item"], self.prompts[0]["question_item"])
        self.assertEqual(judge_call.kwargs["evaluator_model"], "fixture_judge")
        self.assertEqual(judge_call.kwargs["model_response"], "recovered")

    def test_dry_run_and_changed_resume_identity_do_not_call_models(self):
        report, generator, judge = self.run_replay(None, dry_run=True)
        self.assertEqual(report["selected_questions"], 2)
        generator.assert_not_awaited()
        judge.assert_not_called()
        self.assertFalse(self.destination.exists())
        async def generate(args, rows, *, on_output):
            result = {row["question_id"]: output("recovered") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result
        self.run_replay(generate)
        with self.assertRaisesRegex(RuntimeError, "resume identity changed"):
            self.run_replay(generate, resume=True, evidence_policy="sources_only")

    def test_top10_full_ablation_dry_run_reports_removal_and_rejects_old_unstripped_resume(self):
        for row in self.prompts:
            row["memory_context"][1]["value"] = TOP10_ANALYSIS_HEADER + "An unsupported proposed answer"
            for key in ("messages", "prompt_messages"):
                row[key][1]["content"][2]["text"] = row["memory_context"][1]["value"]
        for row, original in zip(self.records, self.prompts):
            row["memory_context"] = copy.deepcopy(original["memory_context"])
        for name, rows in (("prompt_rows.jsonl", self.prompts), ("per_question.jsonl", self.records)):
            (self.source / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.original_bytes = {path.name: path.read_bytes() for path in self.source.iterdir()}
        plan, generator, judge = self.run_replay(None, selection="all", evidence_policy="sources_only", dry_run=True)
        self.assertEqual(plan["selected_questions"], 3)
        self.assertEqual(plan["changed_prompts"], 3)
        self.assertEqual(plan["removed_analysis_items"], 3)
        generator.assert_not_awaited()
        judge.assert_not_called()
        self.assertFalse(self.destination.exists())
        # Older code did not recognize Top-10's renderer heading. A resumed
        # run must not mix its unchanged prompts with the corrected ablation.
        async def generate(args, rows, *, on_output):
            result = {row["question_id"]: output("recovered") for row in rows}
            for qid, value in result.items():
                on_output(qid, value)
            return result
        with patch("evaluation.replay_reader.ANALYSIS_HEADERS", (ANALYSIS_HEADER,)):
            self.run_replay(generate, selection="all", evidence_policy="sources_only")
        with self.assertRaisesRegex(RuntimeError, "resume identity changed"):
            self.run_replay(generate, selection="all", evidence_policy="sources_only", resume=True)
        self.assert_source_unchanged()


if __name__ == "__main__":
    unittest.main()
