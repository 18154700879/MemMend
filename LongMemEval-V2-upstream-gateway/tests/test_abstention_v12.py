"""Offline evidence amendments and fixed-answer selection over real saved fixtures."""
from __future__ import annotations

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

from evaluation import harness
from evaluation import probe_review_http as shared_transport
from memory_modules import enterprise_blind_reader_v5 as frozen_protocol
import run_enterprise_blind_reader as frozen_runner


def old_state():
    return (frozen_protocol.METHOD, frozen_protocol.INSTRUCTIONS,
            frozen_protocol.CANDIDATE_ANSWER_VISIBLE, frozen_runner.METHOD,
            frozen_runner.METHOD_FILES, frozen_runner.CONCURRENCY,
            frozen_runner.MAX_TOKENS, frozen_runner.REQUEST_TIMEOUT_SECONDS,
            shared_transport.MAX_BODY_BYTES, shared_transport.build_reader_request,
            harness.build_reader_request)


OLD_STATE = old_state()

from memory_modules import abstention_evidence_v12 as protocol
from tests import test_enterprise_pilot_runner as sdk
from tests.test_enterprise_blind_runner import response
from tests.test_review_web_evidence import record, web_prompt, write_source
import run_abstention_v12 as runner
import run_enterprise_full_v11_128k_c8 as enterprise_full
import run_web_full_v11_128k_c8 as web_full


WEB_IMAGE = "data:image/png;base64,d2ViLXNhdmVkLWltYWdl"
OLD_ANSWER = "OLD_ORIGINAL_ANSWER_SENTINEL"
CURRENT = "In Stock"
NEW_ANSWER = "The matching saved panel shows a fixed inventory value; no alternative is selected."


def prompt_for(domain, qid, *, question=None):
    if domain == "enterprise":
        row = sdk.EnterprisePilotIntegrationTest.prompt(qid)
    else:
        row = web_prompt(qid)
        row["question_text"] += " CASE_ID=" + qid
        row["memory_context"].append({"type": "image", "value": "/fixture/web.png"})
        row["messages"][1]["content"].insert(-1, {"type": "image_url", "image_url": {"url": WEB_IMAGE}})
    if question is not None:
        row["question_text"] = question + " CASE_ID=" + qid
    row["question_item"].update(question=row["question_text"], answer="NESTED_GOLD_SENTINEL")
    row["messages"][1]["content"][-1]["text"] = "\n\n### Question to answer:\n" + row["question_text"]
    row["prompt_messages"] = copy.deepcopy(row["messages"])
    row.update(answer_gold="GOLD_SENTINEL", category="CATEGORY_SENTINEL")
    return row


def images(messages):
    return [part for message in messages if isinstance(message["content"], list)
            for part in message["content"] if part.get("type") == "image_url"]


def generation_job(domain="enterprise", *, question=None, current=CURRENT):
    prompt = prompt_for(domain, "fixture", question=question)
    original = record(prompt, OLD_ANSWER, True)
    return protocol.build_generation_job(original, prompt, current, domain=domain)


class AmendmentProtocolTest(unittest.TestCase):
    def test_images_and_current_answer_are_preserved_without_old_answer_or_labels(self):
        for domain in ("enterprise", "web"):
            with self.subTest(domain=domain):
                prompt = prompt_for(domain, "fixture")
                original = record(prompt, OLD_ANSWER, True)
                before = copy.deepcopy((prompt, original))
                job = protocol.build_generation_job(original, prompt, "V11_CURRENT_SENTINEL", domain=domain)
                self.assertIsNone(job["skip_status"])
                self.assertEqual(images(job["messages"]), images(prompt["messages"]))
                body = json.dumps(job["messages"])
                self.assertIn("V11_CURRENT_SENTINEL", body)
                for forbidden in (OLD_ANSWER, "GOLD_SENTINEL", "NESTED_GOLD_SENTINEL", "CATEGORY_SENTINEL",
                                  "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL", '"score_bool"',
                                  '"is_abstention_problem"'):
                    self.assertNotIn(forbidden, body)
                self.assertNotIn("V11_CURRENT_SENTINEL", json.dumps(job["source_messages"]))
                self.assertEqual((prompt, original), before)

    def test_gold_categories_and_scores_cannot_change_requests_or_candidate_order(self):
        for domain in ("enterprise", "web"):
            prompt = prompt_for(domain, "fixture")
            original = record(prompt, OLD_ANSWER, False)
            first = protocol.build_generation_job(original, prompt, CURRENT, domain=domain)
            prompt.update(answer_gold="OTHER_GOLD", category="other", is_abstention_problem=True)
            prompt["question_item"]["answer"] = "OTHER_NESTED_GOLD"
            original.update(score_bool=True, score=1.0, answer_gold="RECORD_GOLD", category="other",
                            is_abstention_problem=True, candidate_score=False)
            second = protocol.build_generation_job(original, prompt, CURRENT, domain=domain)
            self.assertEqual(first["messages"], second["messages"])
            self.assertEqual(first["input_sha256"], second["input_sha256"])
            gates = [protocol.build_selection_job(job, [CURRENT, NEW_ANSWER], CURRENT, domain=domain)
                     for job in (first, second)]
            self.assertEqual(gates[0]["messages"], gates[1]["messages"])
            self.assertEqual(gates[0]["gate_answers"], gates[1]["gate_answers"])

    def test_plain_direct_answers_and_scoped_premise_corrections_are_both_allowed(self):
        job = generation_job()
        for answer in ("Out of Stock", NEW_ANSWER, "No"):
            with self.subTest(answer=answer):
                result = protocol.parse_generation("Observed fact. \\boxed{" + answer + "}", job)
                self.assertEqual(result["status"], "proposal")
                self.assertEqual(result["answer"], answer)
                self.assertFalse(result["validation"]["semantic_entailment_checked"])
        result = protocol.parse_generation("\\boxed{" + CURRENT + "}", job)
        self.assertEqual(result["status"], "kept")

    def test_keep_and_unknown_do_not_manufacture_a_new_answer(self):
        job = generation_job()
        kept = protocol.parse_generation(r"\boxed{KEEP_CURRENT}", job)
        self.assertEqual((kept["status"], kept["answer"]), ("kept", CURRENT))
        unknown = protocol.parse_generation(r"\boxed{UNKNOWN}", job)
        self.assertEqual((unknown["status"], unknown["answer"]), ("insufficient", None))
        gate = protocol.build_selection_job(job, [CURRENT, NEW_ANSWER], CURRENT, domain="enterprise")
        tied = protocol.parse_selection(r"\boxed{UNRESOLVED}", gate)
        self.assertEqual((tied["status"], tied["answer"]), ("kept", CURRENT))

    def test_selector_tokens_are_not_generation_answers(self):
        job = generation_job()
        for value in ("ANSWER_1", "ANSWER_19", "UNRESOLVED", "KEEP_CURRENT plus a new answer"):
            with self.subTest(value=value):
                result = protocol.parse_generation("\\boxed{" + value + "}", job)
                self.assertEqual(result["status"], "invalid")
                self.assertIsNone(result["answer"])

    def test_question_choice_letters_are_answers_not_selector_identifiers(self):
        job = generation_job(question="Which option is selected? A: In Stock; B: Out of Stock. Answer with A or B.", current="A")
        self.assertEqual(protocol.parse_generation(r"\boxed{B}", job)["answer"], "B")
        gate = protocol.build_selection_job(job, ["A", "B"], "A", domain="enterprise")
        for wrong in ("A", "B", "A/B", r"\boxed{B}", r"\boxed{A/B}"):
            self.assertEqual(protocol.parse_selection(wrong, gate)["status"], "invalid")
        label = next(key for key, value in gate["gate_answers"].items() if value == "B")
        selected = protocol.parse_selection("\\boxed{" + label + "}", gate)
        self.assertEqual((selected["status"], selected["answer"]), ("selected", "B"))

    def test_ambiguous_boxes_repeated_labels_and_out_of_range_choices_are_rejected(self):
        job = generation_job()
        gate = protocol.build_selection_job(job, [CURRENT, NEW_ANSWER], CURRENT, domain="enterprise")
        for text in ("ANSWER_1 ANSWER_1", r"\boxed{ANSWER_1 ANSWER_1}",
                     r"\boxed{ANSWER_1} \boxed{ANSWER_2}", r"\boxed{ANSWER_0}",
                     r"\boxed{ANSWER_3}", r"\boxed{ANSWER_99}", r"\boxed{UNKNOWN}",
                     r"\boxed{ANSWER_1} trailing alternative ANSWER_2", r"\boxed{ANSWER_1"):
            with self.subTest(text=text):
                self.assertEqual(protocol.parse_selection(text, gate)["status"], "invalid")
        for text in (r"\boxed{In Stock} \boxed{Out of Stock}", r"\boxed{In Stock} trailing answer", "", None):
            self.assertEqual(protocol.parse_generation(text, job)["status"], "invalid")

    def test_selection_is_anonymous_deduplicated_and_does_not_mutate_generation(self):
        job = generation_job(current="V11_CURRENT_SENTINEL")
        before = copy.deepcopy(job)
        gate = protocol.build_selection_job(job, [NEW_ANSWER, CURRENT, NEW_ANSWER],
                                            "V11_CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(set(gate["gate_answers"].values()), {NEW_ANSWER, CURRENT, "V11_CURRENT_SENTINEL"})
        self.assertEqual(images(gate["messages"]), images(job["messages"]))
        serialized = json.dumps(gate["messages"])
        self.assertNotIn("CURRENT ANSWER TO CHECK", serialized)
        self.assertNotIn(OLD_ANSWER, serialized)
        self.assertNotIn("candidate_score", serialized)
        self.assertEqual(job, before)
        no_alternative = protocol.build_selection_job(job, [], "V11_CURRENT_SENTINEL", domain="enterprise")
        self.assertTrue(no_alternative["skip_status"])
        self.assertEqual(no_alternative["messages"], [])

    def test_cross_domain_or_wrong_baseline_selection_jobs_are_rejected(self):
        job = generation_job()
        for domain, current in (("web", CURRENT), ("enterprise", "different baseline")):
            with self.assertRaisesRegex(ValueError, "identity_mismatch"):
                protocol.build_selection_job(job, [NEW_ANSWER], current, domain=domain)
        with self.assertRaisesRegex(ValueError, "unsupported_domain"):
            generation_job("other")

    def test_loading_new_protocol_and_runner_does_not_mutate_frozen_method_globals(self):
        self.assertEqual(old_state(), OLD_STATE)
        self.assertIsNot(runner.transport, shared_transport)
        self.assertEqual(runner.transport.MAX_BODY_BYTES, 32 * 1024 * 1024)


class AmendmentRunnerIntegrationTest(unittest.TestCase):
    """Build real frozen v11 receipts, then exercise v12 with SDK MockTransport."""

    IDS = ("changed", "kept", "unknown", "genfailed", "selfailed", "empty", "normalone", "normaltwo")
    EXPECTED = {domain: {"total": 8, "abstention": 6} for domain in ("enterprise", "web")}

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.fixture_root = Path(temporary.name).resolve()
        cls.sources, cls.baselines, cls.input_bytes = {}, {}, {}
        with ExitStack() as stack:
            stack.enter_context(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            for name in ("build_memory", "build_prompt_row", "build_prompt_row_with_per_question_memory"):
                stack.enter_context(patch.object(harness, name, side_effect=AssertionError("Retrieval forbidden")))
            for domain, full in (("enterprise", enterprise_full), ("web", web_full)):
                source, baseline = cls.fixture_root / (domain + "_source"), cls.fixture_root / (domain + "_v11")
                prompts = [prompt_for(domain, qid) for qid in cls.IDS]
                for prompt in prompts:
                    qid = prompt["question_id"]
                    prompt.update(is_abstention_problem=not qid.startswith("normal"),
                                  category="static-abs" if not qid.startswith("normal") else "static",
                                  answer_gold=CURRENT)
                    if qid == "empty":
                        prompt["memory_context"] = []
                records = [record(prompt, "UNKNOWN" if prompt["question_id"] == "empty" else OLD_ANSWER, False)
                           for prompt in prompts]
                for row in records:
                    row["is_unknown"] = row["question_id"] == "empty"
                write_source(source, prompts, records)
                settings = {"domain": domain, "model": "fixture_saved_reader", "base_url": "https://gateway.test/v1",
                    "evaluator_model": "fixture_judge", "evaluator_base_url": "https://gateway.test/v1",
                    "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_completion_tokens": 20000,
                    "reader_enable_thinking": True}
                (source / "run_args.json").write_text(json.dumps(settings))
                stages = full.make_stages()
                owner = full.engine if domain == "enterprise" else full
                with ExitStack() as stage_stack:
                    stage_stack.enter_context(patch.object(owner, "make_stages", return_value=stages))
                    for name, wrapper in stages.items():
                        async def handler(request, name=name):
                            body = json.loads(request.content)
                            if name in {"v5", "v6", "recovery"}:
                                return response("\\boxed{" + CURRENT + "}")
                            choices = json.loads(body["messages"][1]["content"][-1]["text"].split("\n", 1)[1])
                            label = next(key for key, value in choices.items() if value == CURRENT)
                            return response(label if name == "v9" else "\\boxed{" + label + "}")
                        stage_stack.enter_context(patch.object(wrapper.engine, "create_async_client",
                            side_effect=lambda *args, handler=handler, **kwargs: sdk.client_for(handler)))
                    full.run_full(source, baseline, expected_questions=len(cls.IDS))
                predictions = {row["question_id"]: row for row in runner.load_rows(baseline / "predictions.jsonl")}
                if any(predictions[qid]["answer"] != CURRENT for qid in cls.IDS if qid != "empty"):
                    raise AssertionError("The independently constructed v11 fixture did not establish its intended current answer")
                cls.sources[domain], cls.baselines[domain] = source, baseline
                cls.input_bytes[domain] = (sdk.snapshot(source), sdk.snapshot(baseline))

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=self.fixture_root)
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name).resolve() / "v12"
        self.calls, self.wire = Counter(), {}
        self.events = []
        self.judge_result = False
        self.network = self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        self.enterContext(patch.object(runner, "create_async_client", side_effect=lambda *args, **kwargs: sdk.client_for(self.reply)))
        self.judge = self.enterContext(patch.object(runner, "score_prediction", side_effect=self.score))
        self.enterContext(patch.object(runner, "load_credentials", return_value=["fixture-key"]))
        for name in ("build_memory", "build_prompt_row", "build_prompt_row_with_per_question_memory"):
            self.enterContext(patch.object(harness, name, side_effect=AssertionError("Retrieval forbidden")))

    def invoke(self, **kwargs):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return runner.run(output_dir=self.output, sources=self.sources, baselines=self.baselines,
                controls_per_domain=1, expected_counts=self.EXPECTED, **kwargs)

    async def reply(self, request):
        body = json.loads(request.content)
        messages = body["messages"]
        serialized = json.dumps(messages)
        domain = "enterprise" if sdk.ENTERPRISE_URL in serialized else "web"
        qid = re.search(r"CASE_ID=([a-z]+)", serialized).group(1)
        phase = "generation" if "CURRENT ANSWER TO CHECK" in serialized else "selection"
        key = phase, domain, qid
        self.calls[key] += 1
        self.wire[key] = body
        self.events.append(key)
        self.assertEqual(body["model"], "fixture_saved_reader")
        self.assertEqual(body["max_tokens"], 16384)
        self.assertIs(body["stream"], True)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual((body["temperature"], body["top_p"], body["top_k"]), (0.6, 0.95, 20))
        self.assertIn(sdk.IMAGE_URL if domain == "enterprise" else WEB_IMAGE, serialized)
        for forbidden in ("NESTED_GOLD_SENTINEL", "CATEGORY_SENTINEL", "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL",
                          '"score_bool"', '"candidate_score"', '"is_abstention_problem"', '"answer_gold"'):
            self.assertNotIn(forbidden, serialized)
        if phase == "generation":
            self.assertNotIn(OLD_ANSWER, serialized)
            self.assertIn(CURRENT, serialized)
            answer = "KEEP_CURRENT" if qid == "kept" else "UNKNOWN" if qid == "unknown" else NEW_ANSWER
            return response("Unsaved preamble. \\boxed{" + answer + "}", finish="length" if qid == "genfailed" else "stop")
        self.assertEqual(sum(event[0] == "generation" for event in self.events), 12)
        self.assertNotIn("CURRENT ANSWER TO CHECK", serialized)
        if qid in {"kept", "unknown", "genfailed"}:
            return response(r"\boxed{UNRESOLVED}")
        choices = json.loads(messages[1]["content"][-1]["text"].split("\n", 1)[1])
        label = next(label for label, value in choices.items() if value == NEW_ANSWER)
        return response("\\boxed{" + label + "}", done=qid != "selfailed")

    def score(self, row, config):
        # Every generation and selector result, including skipped/failed items,
        # must already be immutable on disk when the first Judge is invoked.
        for phase in ("generation", "selection"):
            self.assertEqual(len(list((self.output / phase).glob("*/*/result.json"))), 14)
        self.assertEqual(sum(event[0] == "selection" for event in self.events), 12)
        self.events.append(("judge", row["response_parsed_boxed"]))
        self.assertEqual(row["response_raw"], "\\boxed{" + row["response_parsed_boxed"] + "}")
        for key in ("baseline_answer", "source_baseline_answer", "candidate_score", "reasoning", "proposal"):
            self.assertNotIn(key, row)
        self.assertNotIn("Unsaved preamble", json.dumps(row))
        return self.judge_result, "fixture_judge", False

    def rows(self, name="candidate_results.jsonl"):
        rows = [json.loads(line) for line in (self.output / name).read_text().splitlines()]
        return {(row["domain"], row["question_id"]): row for row in rows}

    def assert_frozen(self):
        for domain in self.sources:
            self.assertEqual((sdk.snapshot(self.sources[domain]), sdk.snapshot(self.baselines[domain])), self.input_bytes[domain])
        self.assertEqual(old_state(), OLD_STATE)
        self.network.assert_not_called()

    def test_two_domains_sdk_failures_fallback_and_normal_controls_do_not_change_applied_predictions(self):
        metrics = self.invoke()
        rows, predictions = self.rows(), self.rows("predictions.jsonl")
        self.assertEqual(metrics["selected_total"], 14)
        self.assertEqual(len(rows), 16)
        self.assertEqual(sum(self.calls.values()), 24)
        self.assertTrue(all(count == 1 for count in self.calls.values()))
        for domain in self.sources:
            self.assertEqual(rows[domain, "changed"]["final_answer"], NEW_ANSWER)
            self.assertFalse(rows[domain, "changed"]["final_score"])
            self.assertEqual(predictions[domain, "changed"]["answer"], NEW_ANSWER)
            for qid in ("kept", "unknown", "genfailed", "selfailed"):
                self.assertEqual(rows[domain, qid]["final_answer"], CURRENT)
                self.assertEqual(predictions[domain, qid]["answer"], CURRENT)
            self.assertEqual(rows[domain, "genfailed"]["generation_status"], "failed")
            self.assertEqual(rows[domain, "selfailed"]["selection_status"], "failed")
            self.assertEqual(rows[domain, "unknown"]["generation_status"], "insufficient")
            self.assertEqual(predictions[domain, "empty"]["answer"], "UNKNOWN")
            controls = [row for (d, _), row in rows.items() if d == domain and row["group"] == "normal_control"]
            self.assertEqual(len(controls), 1)
            self.assertEqual(controls[0]["final_answer"], NEW_ANSWER)
            self.assertEqual(controls[0]["applied_answer"], CURRENT)
            for qid in ("normalone", "normaltwo"):
                self.assertEqual(predictions[domain, qid]["answer"], CURRENT)
            self.assertEqual(metrics["cohorts"][domain]["full"]["final"]["count"], 8)
        for path in self.output.glob("*/*/*/attempt_*.json"):
            event = json.loads(path.read_text())
            key = event["phase"], event["domain"], event["question_id"]
            self.assertEqual(event["expected_request_json_sha256"], runner.payload_sha256(self.wire[key]))
            self.assertNotIn("PRIVATE_REASONING_SENTINEL", path.read_text())
            if event["status"] != "ok":
                self.assertEqual(event["response_raw"], "")
        self.assert_frozen()

    def test_completed_resume_preserves_all_bytes_without_reader_judge_or_retry_calls(self):
        first = self.invoke()
        before, calls, judges = sdk.snapshot(self.output), self.calls.copy(), self.judge.call_count
        self.assertEqual(self.invoke(), first)
        self.assertEqual(sdk.snapshot(self.output), before)
        self.assertEqual(self.calls, calls)
        self.assertEqual(self.judge.call_count, judges)
        self.assert_frozen()

    def test_changing_new_judge_scores_cannot_influence_generation_or_selection(self):
        first = self.invoke()
        choices = {key: row["final_answer"] for key, row in self.rows().items()}
        wire = copy.deepcopy(self.wire)
        self.output = self.output.parent / "different_judge"
        self.calls.clear(); self.wire.clear(); self.events.clear()
        self.judge_result = True
        second = self.invoke()
        self.assertEqual(self.wire, wire)
        self.assertEqual({key: row["final_answer"] for key, row in self.rows().items()}, choices)
        self.assertNotEqual(first["cohorts"]["enterprise"]["abstention"]["final"],
                            second["cohorts"]["enterprise"]["abstention"]["final"])
        self.assert_frozen()

    def test_dry_run_is_read_only_and_declared_cohort_mismatch_fails_before_requests(self):
        plan = self.invoke(dry_run=True)
        self.assertEqual(plan["selected_total"], 14)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.calls, Counter())
        self.judge.assert_not_called()
        with patch.object(self, "EXPECTED", {"enterprise": {"total": 8, "abstention": 5},
                                            "web": {"total": 8, "abstention": 6}}):
            with self.assertRaisesRegex(RuntimeError, "count differs"):
                self.invoke()
        self.assertFalse(self.output.exists())
        self.assert_frozen()

    def test_resume_after_judge_interruption_reuses_frozen_model_choices(self):
        with patch.object(runner, "score_prediction", side_effect=RuntimeError("offline judge interruption")):
            with self.assertRaisesRegex(RuntimeError, "offline judge interruption"):
                self.invoke()
        calls = self.calls.copy()
        checkpoints = {str(path.relative_to(self.output)): path.read_bytes()
                       for phase in ("generation", "selection") for path in (self.output / phase).rglob("*.json")}
        self.invoke()
        self.assertEqual(self.calls, calls)
        self.assertEqual({name: (self.output / name).read_bytes() for name in checkpoints}, checkpoints)
        self.assertEqual(self.rows()["enterprise", "changed"]["final_answer"], NEW_ANSWER)
        self.assert_frozen()


if __name__ == "__main__":
    unittest.main()
