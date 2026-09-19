"""Offline provenance, scope and input-binding checks for the v4 review protocol."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.review_reader import ReviewStore
from memory_modules import enterprise_evidence_review_v4 as review
from tests.test_enterprise_evidence_pilot import fixture
from tests.test_web_review_packet import messages_for


def proposal(verdict="ANSWER_ERROR", **overrides):
    return {
        "scope": "matched",
        "verdict": verdict,
        "finding": "The saved stock control displays In Stock.",
        "answer": "In Stock" if verdict in ("ANSWER_ERROR", "PREMISE_ERROR") else None,
        "refs": ["S2.O3"],
        **overrides,
    }


def saved_input(*, question=None, candidate="Out of Stock", images=False,
                observation=None, task=None):
    kwargs = {} if question is None else {"question": question}
    record, prompt = fixture(candidate=candidate, images=images, **kwargs)
    if observation is not None:
        prefix = prompt["memory_context"][3]["value"].split("- AXTree:\n", 1)[0]
        prompt["memory_context"][3]["value"] = prefix + "- AXTree:\n" + observation
    if task is not None:
        old = prompt["memory_context"][2]["value"]
        prefix, suffix = old.split("\nGoal\n- ", 1)
        _, tail = suffix.split("\n\nStart URL\n", 1)
        prompt["memory_context"][2]["value"] = prefix + "\nGoal\n- " + task + "\n\nStart URL\n" + tail
    if observation is not None or task is not None:
        prompt["messages"], prompt["prompt_messages"] = messages_for(
            prompt["memory_context"], prompt["question_text"], prompt["question_image"])
    return record, prompt


class EnterpriseV4SchemaTest(unittest.TestCase):
    def job(self, **kwargs):
        return review.prepare_job(*saved_input(**kwargs))

    def validate(self, verdict="ANSWER_ERROR", *, question=None, **overrides):
        return review.validate_assessment(proposal(verdict, **overrides), self.job(question=question))

    def test_uniform_schema_derives_decisions_without_model_copied_spans(self):
        for verdict, decision, answer in (
            ("SUPPORTED", "KEEP", None),
            ("ANSWER_ERROR", "CORRECT", "In Stock"),
            ("PREMISE_ERROR", "CORRECT", "The question assumes unavailable stock, but the control shows In Stock."),
            ("EVIDENCE_GAP", "NEED_EVIDENCE", None),
        ):
            result = self.validate(verdict, answer=answer)
            with self.subTest(verdict=verdict):
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["decision"], decision)
                self.assertEqual(result["candidate_answer"], answer if decision == "CORRECT" else None)
                self.assertEqual(result["normalized_proposal"]["decision"], decision)
                self.assertFalse(result["apply"])
                self.assertFalse(result["semantic_entailment_checked"])
                self.assertTrue(result["provenance_only"])

    def test_missing_or_extra_model_fields_are_rejected(self):
        job = self.job()
        value = proposal()
        for field in value:
            incomplete = dict(value)
            del incomplete[field]
            with self.subTest(missing=field):
                result = review.validate_assessment(incomplete, job)
                self.assertFalse(result["valid"])
                self.assertIsNone(result["candidate_answer"])
        for field, content in (("condition", job["question"]), ("old_quote", job["candidate_final"]),
                               ("decision", "CORRECT"), ("answer_kind", "direct"),
                               ("gap_type", "missing_page"), ("extra", True)):
            with self.subTest(extra=field):
                self.assertFalse(review.validate_assessment({**value, field: content}, job)["valid"])

    def test_malformed_scope_verdict_finding_and_ref_types_are_rejected(self):
        for field, values in (
            ("scope", ("", "MATCHED", "wrong", None, [])),
            ("verdict", ("KEEP", "CORRECT", "unknown", None, [])),
            ("finding", ("", "   ", None, [])),
            ("refs", (None, "S2", [1], [None])),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    result = self.validate(**{field: value})
                    self.assertFalse(result["valid"])
                    self.assertIsNone(result["candidate_answer"])

    def test_missing_and_uncertain_scope_never_produce_a_correction(self):
        for scope in ("missing", "uncertain"):
            for verdict in ("SUPPORTED", "ANSWER_ERROR", "PREMISE_ERROR", "EVIDENCE_GAP"):
                original = proposal(verdict, scope=scope, answer="A proposed but ungrounded answer", refs=[])
                preserved = copy.deepcopy(original)
                result = review.validate_assessment(original, self.job())
                with self.subTest(scope=scope, verdict=verdict):
                    self.assertTrue(result["valid"], result["errors"])
                    self.assertEqual(result["decision"], "NEED_EVIDENCE")
                    self.assertIsNone(result["candidate_answer"])
                    self.assertFalse(result["apply"])
                    self.assertEqual(result["normalized_proposal"]["verdict"], verdict)
                    self.assertEqual(result["normalized_proposal"]["scope"], scope)
                    self.assertIsNone(result["normalized_proposal"]["answer"])
                    self.assertIn("scope_suppressed_candidate_answer", result["normalizations"])
                    if verdict != "EVIDENCE_GAP":
                        self.assertIn("scope_overrode_verdict", result["normalizations"])
                    self.assertEqual(original, preserved)

    def test_matched_scope_keeps_answer_requirements_strict(self):
        for verdict in ("SUPPORTED", "EVIDENCE_GAP"):
            for answer in ("In Stock", []):
                with self.subTest(verdict=verdict, answer=answer):
                    self.assertFalse(self.validate(verdict, answer=answer)["valid"])
            empty = self.validate(verdict, answer="")
            self.assertTrue(empty["valid"], empty["errors"])
            self.assertIsNone(empty["candidate_answer"])
            self.assertIsNone(empty["normalized_proposal"]["answer"])
        for verdict in ("ANSWER_ERROR", "PREMISE_ERROR"):
            for answer in (None, "", "   ", []):
                with self.subTest(verdict=verdict, answer=answer):
                    self.assertFalse(self.validate(verdict, answer=answer)["valid"])

    def test_known_gap_can_have_empty_refs_but_supported_and_errors_cannot(self):
        self.assertTrue(self.validate("EVIDENCE_GAP", refs=[])["valid"])
        for verdict in ("SUPPORTED", "ANSWER_ERROR", "PREMISE_ERROR"):
            self.assertFalse(self.validate(verdict, refs=[])["valid"])

    def test_unknown_and_malformed_boxing_cannot_be_corrections(self):
        for verdict in ("ANSWER_ERROR", "PREMISE_ERROR"):
            for answer in ("UNKNOWN", "unknown", "\\boxed{UNKNOWN}",
                           "Before \\boxed{In Stock}", "\\boxed{In Stock} after", "Stock:\x00value"):
                with self.subTest(verdict=verdict, answer=answer):
                    self.assertFalse(self.validate(verdict, answer=answer)["valid"])
        self.assertEqual(self.validate(answer="\\boxed{In Stock}")["candidate_answer"], "In Stock")

    def test_boolean_choice_and_numeric_formatting_remains_enforced(self):
        boolean = "True or False: the saved form has a stock label."
        choice = "Which workflow?\nA. Create user\nB. Delete user\nSelect ONE."
        multiple = "Select all applicable steps.\nA. Create user\nB. Order device\nC. Register hardware"
        for verdict in ("ANSWER_ERROR", "PREMISE_ERROR"):
            with self.subTest(verdict=verdict):
                self.assertEqual(self.validate(verdict, question=boolean, answer="\\boxed{FALSE.}")["candidate_answer"], "false")
                self.assertFalse(self.validate(verdict, question=boolean, answer="False; the label is present.")["valid"])
                self.assertEqual(self.validate(verdict, question=choice, answer="b.")["candidate_answer"], "B")
                self.assertFalse(self.validate(verdict, question=choice, answer="The premise is false")["valid"])
                self.assertEqual(self.validate(verdict, question=multiple, answer="a and c, a")["candidate_answer"], "A, C")
                self.assertFalse(self.validate(verdict, question=multiple, answer="A, Z")["valid"])
        count = "How many steps remain? Your answer should be an English number."
        self.assertEqual(self.validate(question=count, answer="3")["candidate_answer"], "three")
        self.assertFalse(self.validate(question=count, answer="two three")["valid"])

    def test_complete_premise_explanation_has_no_fixed_negative_keyword_gate(self):
        answer = "The question assumes a completed workflow, but the matching record is an empty draft."
        result = self.validate("PREMISE_ERROR", answer=answer)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["candidate_answer"], answer)
        self.assertFalse(result["semantic_entailment_checked"])
        self.assertFalse(result["apply"])
        invalid = self.validate("PREMISE_ERROR", answer=answer, refs=["S2.O3", "unknown"])
        self.assertFalse(invalid["valid"])
        self.assertIsNone(invalid["candidate_answer"])

    def test_parser_rejects_duplicate_fields_and_non_object_json(self):
        value = proposal()
        self.assertEqual(review.parse_assessment("```json\n" + json.dumps(value) + "\n```"), value)
        for text in ('{"scope":"matched","scope":"missing"}', '{"x":NaN}', "[]", "null", "{} {}",
                     'prefix {"scope":"matched"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                review.parse_assessment(text)


class EnterpriseV4ReferenceTest(unittest.TestCase):
    def job(self, **kwargs):
        return review.prepare_job(*saved_input(**kwargs))

    def validate_refs(self, refs, *, job=None, **overrides):
        return review.validate_assessment(proposal(refs=refs, **overrides), job or self.job())

    def test_whole_state_alias_and_native_id_support_observation_provenance(self):
        for ref in ("S2", "laptop:0"):
            result = self.validate_refs([ref])
            with self.subTest(ref=ref):
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["resolved_refs"][0]["source_id"], "laptop:0")
                self.assertEqual(result["resolved_refs"][0]["field"], "observation")
                self.assertFalse(result["semantic_entailment_checked"])
                self.assertFalse(result["apply"])

    def test_whole_source_resolver_records_exact_ranges_and_hashes_without_copying_text(self):
        job = self.job()
        original = copy.deepcopy(job)
        for ref, sid, field in (("S2", "laptop:0", "observation"),
                                ("laptop:0", "laptop:0", "observation"),
                                ("S1", "laptop:task", "task"),
                                ("laptop:task", "laptop:task", "task")):
            resolved = review.resolve_reference(ref, job)
            text = job["catalog"]["sources"][sid][field]
            digest = hashlib.sha256(text.encode()).hexdigest()
            with self.subTest(ref=ref):
                self.assertEqual(resolved["ref"], ref)
                self.assertEqual(resolved["citation_scope"], "whole_source_field")
                self.assertEqual(resolved["source_id"], sid)
                self.assertEqual(resolved["field"], field)
                self.assertEqual((resolved["start"], resolved["end"]), (0, len(text)))
                self.assertEqual(resolved["source_sha256"], digest)
                self.assertEqual(resolved["quote_sha256"], digest)
                self.assertNotIn("quote", resolved)
                self.assertNotIn("text", resolved)
                self.assertFalse(resolved["semantic_entailment_checked"])
        self.assertEqual(job, original)

    def test_line_image_and_invalid_reference_resolutions_are_pure(self):
        job = self.job(images=True)
        original = copy.deepcopy(job)
        line = review.resolve_reference("S2.O3", job)
        self.assertEqual(line["citation_scope"], "line")
        self.assertEqual(line["quote"], "  [2] StaticText 'In Stock'")
        for ref, kind in (("I1", "source"), ("Q1", "question")):
            image = review.resolve_reference(ref, job)
            self.assertEqual(image["citation_scope"], "image")
            self.assertEqual(image["kind"], kind)
        for ref in ("S2.O999", "S999", "laptop:999", "SOURCE S2", "[S2]", None, 3):
            self.assertIsNone(review.resolve_reference(ref, job))
        self.assertEqual(job, original)

    def test_whole_task_alias_and_native_id_support_only_normative_rules(self):
        normative = self.job(question="According to the onboarding workflow, what steps are required?")
        for ref in ("S1", "laptop:task", "S1.T1"):
            with self.subTest(ref=ref):
                result = self.validate_refs([ref], job=normative,
                    answer="Create a user, order a device, register hardware")
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["resolved_refs"][0]["field"], "task")
                self.assertFalse(self.validate_refs([ref])["valid"])
                executed = self.job(question="After clicking Save on the page, did the workflow actually succeed?")
                self.assertFalse(self.validate_refs([ref], job=executed, answer="Saved successfully")["valid"])

    def test_workflow_wording_does_not_turn_observed_outcomes_into_normative_rules(self):
        questions = (
            "After the onboarding workflow finished, was the user created?",
            "Which field becomes mandatory after the onboarding workflow finishes?",
            "According to the onboarding workflow, which button is required?",
        )
        for question in questions:
            job = self.job(question=question)
            for ref in ("S1", "laptop:task", "S1.T1"):
                with self.subTest(question=question, ref=ref):
                    result = self.validate_refs([ref], job=job, answer="User created successfully")
                    self.assertFalse(result["valid"])
                    self.assertIsNone(result["candidate_answer"])

    def test_line_and_image_refs_preserve_historical_source_boundaries(self):
        job = self.job(images=True)
        for refs in (["S2.O3"], ["I1"], ["S2", "I1"], ["Q1", "S2.O3"]):
            with self.subTest(refs=refs):
                self.assertTrue(self.validate_refs(refs, job=job)["valid"])
        for refs in (["Q1"], ["S2.U1"], ["S2.A1"], ["S2.U1", "S2.A1"], ["S2.O1"]):
            with self.subTest(refs=refs):
                self.assertFalse(self.validate_refs(refs, job=job)["valid"])

    def test_unknown_ids_are_never_guessed_dropped_or_shortened_to_source_alias(self):
        for refs in (["S999"], ["laptop:999"], ["S2.O999"], ["S2.O999", "S2"],
                     ["S2", "unknown"], ["S2.O3", "unknown"], ["I2"], ["SOURCE S2"], ["[S2]"]):
            for scope in ("matched", "missing"):
                with self.subTest(refs=refs, scope=scope):
                    value = proposal(scope=scope, refs=refs)
                    original = copy.deepcopy(value)
                    result = review.validate_assessment(value, self.job(images=True))
                    self.assertFalse(result["valid"])
                    self.assertIsNone(result["candidate_answer"])
                    self.assertEqual(value, original)

    def test_duplicate_known_references_do_not_create_false_invalid(self):
        result = self.validate_refs(["S2", "S2", "S2.O3"])
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["normalized_proposal"]["refs"], ["S2", "S2.O3"])

    def test_empty_whole_source_fields_are_rejected(self):
        normative = "According to the onboarding workflow, what steps are required?"
        empty_state = self.job(question=normative, observation="")
        self.assertIsNone(empty_state["skip_status"])
        for ref in ("S2", "laptop:0"):
            self.assertFalse(self.validate_refs([ref], job=empty_state)["valid"])
        empty_task = self.job(question=normative, task="")
        self.assertIsNone(empty_task["skip_status"])
        for ref in ("S1", "laptop:task"):
            self.assertFalse(self.validate_refs([ref], job=empty_task)["valid"])

    def test_whole_multiline_title_only_source_is_not_substantive_observation(self):
        observation = "RootWebArea 'Laptop order form'\n  [1] heading 'Laptop order form'\n"
        job = self.job(observation=observation)
        self.assertIsNone(job["skip_status"])
        for ref in ("S2", "laptop:0", "S2.O1", "S2.O2"):
            with self.subTest(ref=ref):
                self.assertFalse(self.validate_refs([ref], job=job)["valid"])

    def test_cited_source_text_and_index_hash_cannot_be_modified_after_preparation(self):
        for ref in ("S2", "laptop:0", "S2.O3"):
            for tamper in ("source", "index"):
                job = self.job()
                if tamper == "source":
                    job["catalog"]["sources"]["laptop:0"]["observation"] += "\nInjected observation"
                else:
                    job["reference_index"]["sources"]["laptop:0"]["fields"]["observation"]["sha256"] = "0" * 64
                with self.subTest(ref=ref, tamper=tamper):
                    # Either a validation error or a fail-closed resolver exception is safe.
                    try:
                        result = self.validate_refs([ref], job=job)
                    except ValueError:
                        continue
                    self.assertFalse(result["valid"])
                    self.assertIsNone(result["candidate_answer"])

    def test_whole_task_source_is_also_hash_checked(self):
        job = self.job(question="According to the onboarding workflow, what steps are required?")
        job["catalog"]["sources"]["laptop:task"]["task"] += " A changed instruction."
        for ref in ("S1", "laptop:task", "S1.T1"):
            with self.subTest(ref=ref):
                with self.assertRaisesRegex(ValueError, "source_changed_after_reference_index"):
                    review.resolve_reference(ref, job)
                self.assertFalse(self.validate_refs([ref], job=job)["valid"])


class EnterpriseV4InputTest(unittest.TestCase):
    def test_program_owned_binding_uses_full_question_and_old_answer(self):
        record, prompt = saved_input()
        job = review.prepare_job(record, prompt)
        result = review.validate_assessment(proposal(), job)
        self.assertEqual(result["input_binding"], {
            "question_id": job["question_id"],
            "input_sha256": job["input_sha256"],
            "question_sha256": hashlib.sha256(job["question"].encode()).hexdigest(),
            "old_answer_sha256": hashlib.sha256(job["candidate_final"].encode()).hexdigest(),
        })
        spoof = proposal(input_binding={"question_sha256": "invented"})
        self.assertFalse(review.validate_assessment(spoof, job)["valid"])

    def test_full_input_binding_does_not_inherit_model_span_length_limits(self):
        question = "On the saved laptop form, what is the stock status? " + "Use the saved evidence. " * 60
        candidate = "An extended old explanation. " * 60 + "Out of Stock"
        self.assertGreater(len(question), 1000)
        self.assertGreater(len(candidate), 1200)
        job = review.prepare_job(*saved_input(question=question, candidate=candidate))
        result = review.validate_assessment(proposal(), job)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["input_binding"]["question_sha256"], hashlib.sha256(question.encode()).hexdigest())
        self.assertEqual(result["input_binding"]["old_answer_sha256"], hashlib.sha256(candidate.encode()).hexdigest())

    def test_source_packet_hides_gold_analysis_and_old_reasoning(self):
        record, prompt = saved_input(images=True)
        record["group"] = "RECORD_GROUP_SENTINEL"
        prompt["group"] = "PROMPT_GROUP_SENTINEL"
        originals = copy.deepcopy((record, prompt))
        job = review.prepare_job(record, prompt)
        self.assertIsNone(job["skip_status"])
        encoded = json.dumps(job["messages"])
        for forbidden in ("ANALYSIS_SENTINEL", "OLD_REASONING_SENTINEL", "GLOBAL_ACTION_SENTINEL",
                          "SECRET_LABEL", "SECRET_GOLD", "NESTED_GOLD", "RECORD_GOLD", "OLD_SYSTEM_SECRET",
                          "RECORD_GROUP_SENTINEL", "PROMPT_GROUP_SENTINEL"):
            self.assertNotIn(forbidden, encoded)
        for required in ("In Stock", "Out of Stock", "S1.T1", "IMAGE REFERENCE [I1]", "IMAGE REFERENCE [Q1]"):
            self.assertIn(required, encoded)
        self.assertEqual(job["image_refs"]["I1"]["source_id"], "laptop:0")
        self.assertEqual(job["image_refs"]["Q1"]["kind"], "question")
        def image_parts(messages):
            return [part for message in messages if isinstance(message.get("content"), list)
                    for part in message["content"] if part.get("type") == "image_url"]
        self.assertEqual(image_parts(job["messages"]), image_parts(prompt["messages"]))
        self.assertEqual((record, prompt), originals)

    def test_missing_saved_images_are_not_silently_replaced_by_question_images(self):
        record, prompt = saved_input(images=True)
        content = prompt["messages"][1]["content"]
        first_image = next(index for index, part in enumerate(content) if part.get("type") == "image_url")
        del content[first_image]
        job = review.prepare_job(record, prompt)
        self.assertIsNotNone(job["skip_status"])
        self.assertFalse(review.validate_assessment(proposal(), job)["valid"])

    def test_grade_metadata_does_not_change_the_input_hash(self):
        record, prompt = saved_input()
        before = review.prepare_job(record, prompt)
        record.update(answer_gold="changed", score_bool=True, group="CHANGED_RECORD_GROUP")
        prompt.update(category="another", answer_gold="other", group="CHANGED_PROMPT_GROUP",
                      question_item={"answer": "changed"})
        after = review.prepare_job(record, prompt)
        self.assertEqual(before["messages"], after["messages"])
        self.assertEqual(before["input_sha256"], after["input_sha256"])

    def test_question_candidate_or_evidence_change_invalidates_input_identity(self):
        record, prompt = saved_input()
        original = review.prepare_job(record, prompt)
        changed_candidates = [
            saved_input(candidate="In Stock"),
            saved_input(question="On the saved laptop form, what is the SSD value?"),
            saved_input(observation="RootWebArea 'Laptop order form'\n  [1] StaticText 'New observation'\n"),
        ]
        for modified in changed_candidates:
            self.assertNotEqual(original["input_sha256"], review.prepare_job(*modified)["input_sha256"])

    def test_existing_checkpoint_store_rejects_an_answer_bound_to_another_input(self):
        job = review.prepare_job(*saved_input())
        changed = review.prepare_job(*saved_input(candidate="In Stock"))
        with tempfile.TemporaryDirectory() as folder:
            store = ReviewStore(Path(folder), "v4-fingerprint")
            path = store.root / job["question_id"] / "result.json"
            store.save(path, job, {"terminal": True, "status": "kept"})
            self.assertEqual(store.result(job)["status"], "kept")
            with self.assertRaisesRegex(RuntimeError, "checkpoint identity mismatch"):
                store.result(changed)


if __name__ == "__main__":
    unittest.main()
