"""Offline regressions for the evidence-first, four-verdict Enterprise protocol."""
from __future__ import annotations

import copy
import json
import unittest

from memory_modules import enterprise_evidence_pilot_v2 as pilot
from tests.test_enterprise_evidence_pilot import fixture


def assessment(job, verdict="ANSWER_ERROR", **overrides):
    value = {
        "verdict": verdict,
        "condition": job["question"],
        "finding": "The saved stock control displays In Stock.",
        "refs": ["S2.O3"],
    }
    if verdict in {"ANSWER_ERROR", "PREMISE_ERROR"}:
        value.update(old_quote=job["candidate_final"], answer="In Stock")
    elif verdict == "EVIDENCE_GAP":
        value.update(gap_type="missing_post_state", refs=[],
                     finding="The matching post-save state is needed to establish success.")
    return {**value, **overrides}


class EnterpriseV2ProtocolTest(unittest.TestCase):
    def job(self, question=None, candidate="Out of Stock", images=False):
        kwargs = {} if question is None else {"question": question}
        return pilot.prepare_job(*fixture(candidate=candidate, images=images, **kwargs))

    def validate(self, verdict="ANSWER_ERROR", answer="In Stock", question=None, **overrides):
        job = self.job(question)
        value = assessment(job, verdict, **overrides)
        if verdict in {"ANSWER_ERROR", "PREMISE_ERROR"}:
            value["answer"] = answer
        return pilot.validate_assessment(value, job)

    def test_supported_and_answer_error_map_to_runner_decisions(self):
        supported_job = self.job(candidate="In Stock")
        supported = pilot.validate_assessment(assessment(supported_job, "SUPPORTED"), supported_job)
        corrected = self.validate()
        for verdict, result, decision, answer in (
            ("SUPPORTED", supported, "KEEP", None),
            ("ANSWER_ERROR", corrected, "CORRECT", "In Stock"),
        ):
            with self.subTest(verdict=verdict):
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["decision"], decision)
                self.assertEqual(result["candidate_answer"], answer)
                normalized = result["normalized_proposal"]
                self.assertEqual(normalized["verdict"], verdict)
                self.assertEqual(normalized["decision"], decision)
                self.assertEqual(normalized["condition"], supported_job["question"])
                self.assertEqual(normalized["reason"], normalized["finding"])
                self.assertFalse(result["apply"])
                self.assertFalse(result["semantic_entailment_checked"])
                self.assertTrue(result["provenance_only"])
        self.assertEqual(corrected["normalized_proposal"]["answer_kind"], "direct")

    def test_gap_has_no_candidate_and_can_have_no_refs(self):
        job = self.job()
        for gap_type in pilot.GAP_TYPES:
            proposal = assessment(job, "EVIDENCE_GAP", gap_type=gap_type)
            result = pilot.validate_assessment(proposal, job)
            with self.subTest(gap_type=gap_type):
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["decision"], "NEED_EVIDENCE")
                self.assertIsNone(result["candidate_answer"])
                self.assertEqual(result["normalized_proposal"]["gap"], proposal["finding"])
                self.assertEqual(result["normalized_proposal"]["condition"], proposal["condition"])
                self.assertEqual(result["normalized_proposal"]["verdict"], "EVIDENCE_GAP")
                self.assertFalse(result["apply"])
        for gap_type in ("no_such_page", [], None):
            self.assertFalse(pilot.validate_assessment(
                assessment(job, "EVIDENCE_GAP", gap_type=gap_type), job)["valid"])

    def test_all_verdicts_require_their_exact_schema(self):
        job = self.job()
        for verdict in ("SUPPORTED", "ANSWER_ERROR", "PREMISE_ERROR", "EVIDENCE_GAP"):
            good = assessment(job, verdict)
            if verdict == "PREMISE_ERROR":
                good["answer"] = "The question assumes unavailable stock, but the saved control shows In Stock."
            for required in good:
                missing = dict(good)
                del missing[required]
                with self.subTest(verdict=verdict, missing=required):
                    self.assertFalse(pilot.validate_assessment(missing, job)["valid"])
            for extra, value in (("decision", "KEEP"), ("answer_kind", "direct"),
                                 ("reason", "Supported."), ("gap", "Missing state."),
                                 ("checks", []), ("unknown", True)):
                with self.subTest(verdict=verdict, extra=extra):
                    self.assertFalse(pilot.validate_assessment({**good, extra: value}, job)["valid"])
            if verdict in {"SUPPORTED", "EVIDENCE_GAP"}:
                for extra in ("answer", "old_quote"):
                    with self.subTest(verdict=verdict, correction_only=extra):
                        self.assertFalse(pilot.validate_assessment({**good, extra: "In Stock"}, job)["valid"])
            if verdict != "EVIDENCE_GAP":
                self.assertFalse(pilot.validate_assessment({**good, "gap_type": "missing_page"}, job)["valid"])

    def test_legacy_or_malformed_verdicts_are_not_interpreted_as_v2(self):
        job = self.job()
        for verdict in ("KEEP", "CORRECT", "NEED_EVIDENCE", "supported", "UNKNOWN", [], {}, None):
            proposal = {**assessment(job), "verdict": verdict}
            with self.subTest(verdict=verdict):
                self.assertFalse(pilot.validate_assessment(proposal, job)["valid"])
        legacy = {"decision": "KEEP", "reason": "Supported.", "refs": ["S2.O3"]}
        self.assertFalse(pilot.validate_assessment(legacy, job)["valid"])

    def test_every_verdict_binds_an_exact_nonempty_question_condition(self):
        job = self.job()
        for verdict in ("SUPPORTED", "ANSWER_ERROR", "PREMISE_ERROR", "EVIDENCE_GAP"):
            for condition in ("", "   ", "stock availability", "STOCK STATUS", None, 42):
                with self.subTest(verdict=verdict, condition=condition):
                    self.assertFalse(pilot.validate_assessment(
                        assessment(job, verdict, condition=condition), job)["valid"])
            self.assertTrue(pilot.validate_assessment(assessment(
                job, verdict, condition="stock status",
                **({"answer": "The question assumes unavailable stock, but the saved control shows In Stock."}
                   if verdict == "PREMISE_ERROR" else {})), job)["valid"])

    def test_error_quotes_must_refer_to_the_exact_old_answer(self):
        job = self.job()
        for verdict in ("ANSWER_ERROR", "PREMISE_ERROR"):
            answer = "The question assumes unavailable stock, but the saved control shows In Stock."
            for old_quote in ("", "out of stock", "unavailable", None, 3):
                with self.subTest(verdict=verdict, old_quote=old_quote):
                    self.assertFalse(pilot.validate_assessment(
                        assessment(job, verdict, old_quote=old_quote, answer=answer), job)["valid"])
            self.assertTrue(pilot.validate_assessment(
                assessment(job, verdict, old_quote="Out of Stock", answer=answer), job)["valid"])

    def test_finding_is_required_for_every_verdict(self):
        job = self.job()
        for verdict in ("SUPPORTED", "ANSWER_ERROR", "PREMISE_ERROR", "EVIDENCE_GAP"):
            for finding in ("", "   ", None, []):
                with self.subTest(verdict=verdict, finding=finding):
                    self.assertFalse(pilot.validate_assessment(
                        assessment(job, verdict, finding=finding), job)["valid"])

    def test_contrastive_premise_answer_is_valid_without_negative_keyword_heuristic(self):
        question = "On the Private Task form, which field is mandatory?"
        job = self.job(question, candidate="Problem statement")
        answer = ("The question refers to a `Private Task` form, but the evidence shows a `Problem` form. "
                  "On the `Problem` form, the mandatory field is `Problem statement`.")
        result = pilot.validate_assessment(assessment(job, "PREMISE_ERROR", answer=answer), job)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["candidate_answer"], answer)
        self.assertEqual(result["normalized_proposal"]["answer_kind"], "premise_correction")
        # Protocol validity cannot prove the semantic premise error from these refs.
        self.assertFalse(result["semantic_entailment_checked"])
        self.assertFalse(result["apply"])

    def test_removing_the_premise_keyword_gate_preserves_all_other_errors(self):
        job = self.job(images=True)
        # Avoid every token recognized by the old English-negative-word gate.
        answer = "The question assumes Out of Stock; the observed stock control instead displays In Stock."
        changes = (
            {"old_quote": "invented old text"},
            {"condition": "invented question condition"},
            {"finding": ""},
            {"refs": ["S2.O3", "S2.O999"]},
            {"refs": ["Q1"]},
            {"refs": []},
            {"decision": "CORRECT"},
        )
        for override in changes:
            result = pilot.validate_assessment(
                assessment(job, "PREMISE_ERROR", answer=answer, **override), job)
            with self.subTest(override=override):
                self.assertFalse(result["valid"])
                self.assertTrue(result["errors"])
                self.assertNotIn("premise_correction_needs_explicit_explanation", result["errors"])
                self.assertIsNone(result["candidate_answer"])
        for invalid_answer in ("UNKNOWN", "Before \\boxed{In Stock}", "Stock:\x00In Stock"):
            result = pilot.validate_assessment(
                assessment(job, "PREMISE_ERROR", answer=invalid_answer), job)
            self.assertFalse(result["valid"])
            self.assertIsNone(result["candidate_answer"])

    def test_empty_old_answer_can_be_corrected_but_cannot_be_supported(self):
        job = self.job(candidate="")
        corrected = pilot.validate_assessment(assessment(job), job)
        self.assertTrue(corrected["valid"], corrected["errors"])
        self.assertEqual(corrected["candidate_answer"], "In Stock")
        self.assertFalse(pilot.validate_assessment(assessment(job, "SUPPORTED"), job)["valid"])

    def test_numeric_format_is_preserved_except_for_explanatory_premise_answers(self):
        question = "How many steps remain? Your answer should be an English number."
        direct = self.validate(answer="3", question=question)
        self.assertTrue(direct["valid"], direct["errors"])
        self.assertEqual(direct["candidate_answer"], "three")
        self.assertFalse(self.validate(answer="two three", question=question)["valid"])
        explanation = "The question assumes a saved workflow, but the matching record is an empty draft."
        premise = self.validate("PREMISE_ERROR", explanation, question)
        self.assertTrue(premise["valid"], premise["errors"])
        self.assertEqual(premise["candidate_answer"], explanation)

    def test_unknown_cannot_be_used_as_a_correction(self):
        for verdict in ("ANSWER_ERROR", "PREMISE_ERROR"):
            for answer in ("UNKNOWN", "unknown", "\\boxed{UNKNOWN}"):
                with self.subTest(verdict=verdict, answer=answer):
                    self.assertFalse(self.validate(verdict, answer)["valid"])

    def test_boolean_and_choice_answers_remain_exact_for_both_error_types(self):
        boolean = "True or False: the saved form has a stock label."
        choice = "Which workflow?\nA. Create user\nB. Delete user\nSelect ONE."
        multiple = "Select all applicable steps.\nA. Create user\nB. Order device\nC. Register hardware"
        for verdict in ("ANSWER_ERROR", "PREMISE_ERROR"):
            with self.subTest(verdict=verdict):
                result = self.validate(verdict, "\\boxed{FALSE.}", boolean)
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["candidate_answer"], "false")
                self.assertFalse(self.validate(verdict, "False; the label is present.", boolean)["valid"])
                self.assertEqual(self.validate(verdict, "b.", choice)["candidate_answer"], "B")
                self.assertFalse(self.validate(verdict, "The premise is false", choice)["valid"])
                self.assertEqual(self.validate(verdict, "a and c, a", multiple)["candidate_answer"], "A, C")
                self.assertFalse(self.validate(verdict, "A, Z", multiple)["valid"])

    def test_unknown_refs_are_errors_even_beside_valid_evidence_or_in_a_gap(self):
        job = self.job()
        for verdict in ("SUPPORTED", "ANSWER_ERROR", "PREMISE_ERROR", "EVIDENCE_GAP"):
            for refs in (["S1"], ["S2"], ["S2.O999"], ["S2.O3", "unknown"]):
                proposal = assessment(job, verdict, refs=refs)
                original = copy.deepcopy(proposal)
                result = pilot.validate_assessment(proposal, job)
                with self.subTest(verdict=verdict, refs=refs):
                    self.assertFalse(result["valid"])
                    self.assertIn("unknown_citation_reference", result["errors"])
                    self.assertEqual(result["normalized_proposal"]["refs"], refs)
                    self.assertEqual(proposal, original)

    def test_question_image_alone_cannot_support_keep_or_correction(self):
        job = self.job(images=True)
        for verdict in ("SUPPORTED", "ANSWER_ERROR", "PREMISE_ERROR"):
            answer = "The question assumes unavailable stock, but the saved control shows In Stock."
            extra = {"answer": answer} if verdict == "PREMISE_ERROR" else {}
            with self.subTest(verdict=verdict):
                self.assertTrue(pilot.validate_assessment(
                    assessment(job, verdict, refs=["I1"], **extra), job)["valid"])
                self.assertFalse(pilot.validate_assessment(
                    assessment(job, verdict, refs=["Q1"], **extra), job)["valid"])

    def test_task_specifications_support_normative_rules_but_not_execution(self):
        normative = "According to the onboarding workflow, what steps are required?"
        result = self.validate(answer="Create a user, order a device, register hardware",
                               question=normative, refs=["S1.T1"])
        self.assertTrue(result["valid"], result["errors"])
        for question in ("Which fields on the laptop form are mandatory?",
                         "After clicking Save on the page, did the workflow actually succeed?"):
            self.assertFalse(self.validate(answer="Saved successfully", question=question,
                                           refs=["S1.T1"])["valid"])

    def test_parser_rejects_duplicate_or_ambiguous_json(self):
        job = self.job()
        good = assessment(job, "SUPPORTED")
        self.assertEqual(pilot.parse_assessment("```json\n" + json.dumps(good) + "\n```"), good)
        for text in ('{"verdict":"SUPPORTED","verdict":"ANSWER_ERROR"}', '{"x":NaN}',
                     "[]", "null", 'prefix {"verdict":"SUPPORTED"}', "{} {}"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                pilot.parse_assessment(text)


class EnterpriseV2PacketTest(unittest.TestCase):
    def test_packet_preserves_source_images_and_hides_gold_analysis_and_old_reasoning(self):
        record, prompt = fixture(images=True)
        originals = copy.deepcopy((record, prompt))
        job = pilot.prepare_job(record, prompt)
        self.assertIsNone(job["skip_status"])
        text = json.dumps(job["messages"])
        for forbidden in ("ANALYSIS_SENTINEL", "OLD_REASONING_SENTINEL", "GLOBAL_ACTION_SENTINEL",
                          "SECRET_LABEL", "SECRET_GOLD", "NESTED_GOLD", "RECORD_GOLD", "OLD_SYSTEM_SECRET"):
            self.assertNotIn(forbidden, text)
        for expected in ("Out of Stock", "In Stock", "S1.T1", "ALIGNMENT UNKNOWN",
                         "IMAGE REFERENCE [I1]", "IMAGE REFERENCE [Q1]"):
            self.assertIn(expected, text)
        self.assertEqual(job["image_refs"]["I1"]["source_id"], "laptop:0")
        self.assertEqual(job["image_refs"]["Q1"]["kind"], "question")
        self.assertEqual(job["packet_diagnostics"]["removed_analysis_items"], 2)
        self.assertEqual((record, prompt), originals)

    def test_labels_and_scores_do_not_change_input_but_candidate_does(self):
        record, prompt = fixture()
        before = pilot.prepare_job(record, prompt)
        prompt.update(question_id="changed", category="different", answer_gold="another")
        record.update(question_id="changed", answer_gold="changed", score_bool=True)
        after = pilot.prepare_job(record, prompt)
        self.assertEqual(before["messages"], after["messages"])
        self.assertEqual(before["input_sha256"], after["input_sha256"])
        record["response_parsed_boxed"] = "In Stock"
        self.assertNotEqual(after["input_sha256"], pilot.prepare_job(record, prompt)["input_sha256"])


if __name__ == "__main__":
    unittest.main()
