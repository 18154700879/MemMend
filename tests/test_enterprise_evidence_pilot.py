"""Offline Enterprise candidate protocol and saved-input boundary regressions."""
from __future__ import annotations

import copy
import json
import unittest

from memory_modules import enterprise_evidence_pilot as pilot
from tests.test_web_review_packet import messages_for


def fixture(question="On the saved laptop form, what is the stock status?", candidate="Out of Stock", *, images=False):
    memory = [
        {"type": "text", "value": "## Support Analysis\nUNTRUSTED_ANALYSIS_SENTINEL"},
        {"type": "text", "value": "## Unverified Retrieval-Agent Analysis\nANOTHER_ANALYSIS_SENTINEL"},
        {"type": "text", "value": "### Trajectory span 1: laptop states 0-0\n\nGoal\n- Follow the onboarding workflow: create the user, order their device, then register hardware.\n\nStart URL\n- http://localhost:9000/laptop\n\nActions\n1. GLOBAL_ACTION_SENTINEL()\n"},
        {"type": "text", "value": "State 0 (step 0)\n- URL: http://localhost:9000/laptop\n- Action: click('9')\n- AXTree:\nRootWebArea 'Laptop order form'\n  [1] heading 'Device'\n  [2] StaticText 'In Stock'\n  [3] combobox 'SSD' value='250GB'\n    [4] option '250GB', selected=True\n    [5] option '500GB', selected=False\n"},
    ]
    if images:
        memory.append({"type": "image", "value": "/archive/screenshots/laptop/0.png"})
    prompt = {"question_id": "fixture", "question_text": question, "memory_context": memory,
              "question_image": "/question/current.png" if images else None,
              "haystack_ids": ["laptop"], "category": "SECRET_LABEL", "answer_gold": "SECRET_GOLD",
              "question_item": {"answer": "NESTED_GOLD"}, "memory_context_was_truncated": False}
    prompt["messages"], prompt["prompt_messages"] = messages_for(memory, question, prompt["question_image"])
    record = {"question_id": "fixture", "response_parsed_boxed": candidate,
              "response_raw": "OLD_REASONING_SENTINEL " + candidate, "score_bool": False,
              "answer_gold": "RECORD_GOLD"}
    return record, prompt


def correction(job, answer="In Stock", **overrides):
    return {"decision": "CORRECT", "answer": answer, "answer_kind": "direct",
            "old_quote": job["candidate_final"], "condition": job["question"],
            "reason": "The original stock claim contradicts the saved status control.",
            "refs": ["S2.O3"], **overrides}


class EnterprisePacketTest(unittest.TestCase):
    def test_source_question_and_candidate_only_with_strict_image_association(self):
        record, prompt = fixture(images=True)
        originals = copy.deepcopy((record, prompt))
        job = pilot.prepare_job(record, prompt)
        self.assertIsNone(job["skip_status"])
        text = json.dumps(job["messages"])
        for forbidden in ("ANALYSIS_SENTINEL", "OLD_REASONING_SENTINEL", "GLOBAL_ACTION_SENTINEL",
                          "SECRET_LABEL", "SECRET_GOLD", "NESTED_GOLD", "RECORD_GOLD", "OLD_SYSTEM_SECRET"):
            self.assertNotIn(forbidden, text)
        self.assertIn("Out of Stock", text)
        self.assertIn("In Stock", text)
        self.assertIn("S1.T1", text)
        self.assertIn("ALIGNMENT UNKNOWN", text)
        self.assertIn("IMAGE REFERENCE [I1]", text)
        self.assertIn("IMAGE REFERENCE [Q1]", text)
        self.assertEqual(job["image_refs"]["I1"]["source_id"], "laptop:0")
        self.assertEqual(job["image_refs"]["Q1"]["kind"], "question")
        self.assertEqual(job["packet_diagnostics"]["removed_analysis_items"], 2)
        self.assertEqual((record, prompt), originals)

    def test_labels_scores_and_qid_do_not_change_input_identity_or_content(self):
        record, prompt = fixture()
        before = pilot.prepare_job(record, prompt)
        prompt.update(question_id="changed", category="different", answer_gold="another")
        record.update(question_id="changed", answer_gold="changed", score_bool=True)
        after = pilot.prepare_job(record, prompt)
        self.assertEqual(before["messages"], after["messages"])
        self.assertEqual(before["input_sha256"], after["input_sha256"])

    def test_changed_candidate_changes_input_identity(self):
        record, prompt = fixture()
        before = pilot.prepare_job(record, prompt)
        record["response_parsed_boxed"] = "In Stock"
        self.assertNotEqual(before["input_sha256"], pilot.prepare_job(record, prompt)["input_sha256"])

    def test_missing_or_misassociated_saved_images_fail_closed(self):
        record, prompt = fixture(images=True)
        prompt["messages"][1]["content"] = [p for p in prompt["messages"][1]["content"]
                                            if p["type"] != "image_url"]
        self.assertIsNotNone(pilot.prepare_job(record, prompt)["skip_status"])
        record, prompt = fixture(images=True)
        prompt["memory_context"][-1]["value"] = "/archive/screenshots/wrong/0.png"
        prompt["messages"], prompt["prompt_messages"] = messages_for(
            prompt["memory_context"], prompt["question_text"], prompt["question_image"])
        self.assertEqual(pilot.prepare_job(record, prompt)["skip_status"], "saved_image_path_source_mismatch")

    def test_empty_and_ambiguous_sources_are_skipped(self):
        record, prompt = fixture()
        prompt["memory_context"] = []
        prompt["messages"], prompt["prompt_messages"] = messages_for([], prompt["question_text"], None)
        job = pilot.prepare_job(record, prompt)
        self.assertEqual(job["skip_status"], "no_saved_sources")
        self.assertEqual(job["skip_detail"], "no_raw_saved_sources")
        record, prompt = fixture()
        prompt["memory_context"][2]["value"] = prompt["memory_context"][2]["value"].replace("states 0-0", "states 0-1")
        self.assertEqual(pilot.prepare_job(record, prompt)["skip_status"], "ambiguous_original_source_boundaries")

    def test_task_source_without_observations_is_distinct_from_empty_memory(self):
        record, prompt = fixture()
        prompt["memory_context"][3]["value"] = "State 0 (step 0)\n- URL: http://localhost:9000/laptop\n- Action: <none>\n- AXTree:\n"
        prompt["messages"], prompt["prompt_messages"] = messages_for(prompt["memory_context"], prompt["question_text"], None)
        job = pilot.prepare_job(record, prompt)
        self.assertEqual(job["skip_status"], "source_scope_requires_observation")
        self.assertIn("laptop:task", job["catalog"]["sources"])
        prompt["question_text"] = "According to the onboarding workflow, what steps are required?"
        prompt["messages"], prompt["prompt_messages"] = messages_for(prompt["memory_context"], prompt["question_text"], None)
        self.assertIsNone(pilot.prepare_job(record, prompt)["skip_status"])


class EnterpriseProtocolTest(unittest.TestCase):
    def job(self, question=None, candidate="Out of Stock", images=False):
        args = {} if question is None else {"question": question}
        return pilot.prepare_job(*fixture(candidate=candidate, images=images, **args))

    def validate(self, answer="In Stock", question=None, **overrides):
        job = self.job(question)
        return pilot.validate_assessment(correction(job, answer, **overrides), job)

    def test_candidate_evaluation_is_explicitly_not_application_or_entailment(self):
        job = self.job()
        result = pilot.validate_assessment(correction(job), job)
        self.assertTrue(result["valid"])
        self.assertEqual(result["candidate_answer"], "In Stock")
        self.assertFalse(result["apply"])
        self.assertFalse(result["semantic_entailment_checked"])
        self.assertTrue(result["provenance_only"])
        self.assertEqual(result["resolved_refs"][0]["quote"], "  [2] StaticText 'In Stock'")
        keep = {"decision": "KEEP", "reason": "The original answer matches the source.", "refs": ["S2.O3"]}
        result = pilot.validate_assessment(keep, job)
        self.assertTrue(result["valid"])
        self.assertIsNone(result["candidate_answer"])

    def test_specific_old_error_and_question_condition_are_required(self):
        for overrides in ({"old_quote": "wrong text"}, {"old_quote": ""},
                          {"condition": "invented condition"}, {"condition": ""},
                          {"reason": ""}, {"reason": "x" * 1201}, {"answer_kind": []}):
            with self.subTest(overrides=overrides):
                self.assertFalse(self.validate(**overrides)["valid"])

    def test_unknown_refs_and_title_url_action_only_do_not_pass(self):
        for refs in ([], ["S2.O999"], ["S2.O3", "unknown"], ["S2.O1"], ["S2.U1", "S2.A1"], [1]):
            with self.subTest(refs=refs):
                self.assertFalse(self.validate(refs=refs)["valid"])
        good = self.validate(refs=["S2.O3", "S2.O3"])
        self.assertTrue(good["valid"])
        self.assertEqual(good["normalized_proposal"]["refs"], ["S2.O3"])
        self.assertIn("deduplicated_citation_references", good["normalizations"])

    def test_task_rules_can_support_normative_workflow_but_not_ui_execution(self):
        question = "According to the onboarding workflow, what steps are required?"
        result = self.validate("Create a user, order a device, register hardware", question, refs=["S1.T1"])
        self.assertTrue(result["valid"])
        for question in ("Which fields on the laptop form are mandatory?",
                         "After clicking Save on the page, did the workflow actually succeed?"):
            self.assertFalse(self.validate("Saved successfully", question, refs=["S1.T1"])["valid"])

    def test_question_image_alone_is_not_historical_evidence(self):
        job = self.job(images=True)
        self.assertTrue(pilot.validate_assessment(correction(job, refs=["I1"]), job)["valid"])
        self.assertFalse(pilot.validate_assessment(correction(job, refs=["Q1"]), job)["valid"])
        self.assertFalse(pilot.validate_assessment(correction(job, refs=["I2"]), job)["valid"])

    def test_gap_records_do_not_make_answers_or_prove_wrong_premises(self):
        job = self.job()
        for gap_type in pilot.GAP_TYPES:
            gap = {"decision": "NEED_EVIDENCE", "gap_type": gap_type,
                   "gap": "Need the matching post-save page.", "refs": []}
            result = pilot.validate_assessment(gap, job)
            self.assertTrue(result["valid"])
            self.assertIsNone(result["candidate_answer"])
        for gap_type in ("no_such_page", []):
            self.assertFalse(pilot.validate_assessment({**gap, "gap_type": gap_type}, job)["valid"])
        self.assertFalse(pilot.validate_assessment({**gap, "answer": "UNKNOWN"}, job)["valid"])

    def test_empty_original_can_be_corrected_but_not_kept(self):
        job = self.job(candidate="")
        self.assertTrue(pilot.validate_assessment(correction(job), job)["valid"])
        self.assertFalse(pilot.validate_assessment({"decision": "KEEP", "reason": "Keep it.",
                                                    "refs": ["S2.O3"]}, job)["valid"])

    def test_boolean_and_choices_stay_exact_even_for_premise_correction(self):
        question = "True or False: the saved form has a stock label."
        result = self.validate("\\boxed{FALSE.}", question, answer_kind="premise_correction")
        self.assertTrue(result["valid"])
        self.assertEqual(result["candidate_answer"], "false")
        self.assertFalse(self.validate("False; the stock label is present.", question,
                                       answer_kind="premise_correction")["valid"])
        question = "Which workflow?\nA. Create user\nB. Delete user\nSelect ONE."
        self.assertEqual(self.validate("b.", question)["candidate_answer"], "B")
        self.assertFalse(self.validate("The premise is false", question,
                                       answer_kind="premise_correction")["valid"])
        question = "Select all applicable steps.\nA. Create user\nB. Order device\nC. Register hardware"
        result = self.validate("a and c, a", question)
        self.assertTrue(result["valid"])
        self.assertEqual(result["candidate_answer"], "A, C")
        self.assertFalse(self.validate("A, Z", question)["valid"])

    def test_english_counts_pairs_and_true_premise_corrections(self):
        question = "How many steps remain? Your answer should be an English number."
        for raw, expected in (("3", "three"), ("Twenty-one", "twenty one"),
                              ("one hundred and two", "one hundred two"), ("0", "zero")):
            self.assertEqual(self.validate(raw, question)["candidate_answer"], expected)
        self.assertFalse(self.validate("two three", question)["valid"])
        question = "Provide two English numbers separated by a semicolon."
        self.assertEqual(self.validate("3; 2", question)["candidate_answer"], "three; two")
        self.assertFalse(self.validate("three", question)["valid"])
        result = self.validate("The form has no 1TB option, so that upgrade price is unavailable.",
                               question, answer_kind="premise_correction")
        self.assertTrue(result["valid"])
        self.assertFalse(self.validate("500GB", question, answer_kind="premise_correction")["valid"])

    def test_format_normalization_never_discards_unboxed_explanations_or_guesses_refs(self):
        self.assertEqual(self.validate("\\boxed{In Stock}")["candidate_answer"], "In Stock")
        for raw in ("Before \\boxed{In Stock}", "\\boxed{In Stock} after", "UNKNOWN"):
            self.assertFalse(self.validate(raw)["valid"])
        self.assertEqual(self.validate("A saved profile update confirms success; no refresh is needed.")["candidate_answer"],
                         "A saved profile update confirms success; no refresh is needed.")

    def test_literal_search_braces_are_valid_but_control_characters_are_not(self):
        question = "Which search syntax specifies an author? Wrap the final answer in \\boxed{}."
        self.assertEqual(self.validate("author:{author_name}", question)["candidate_answer"], "author:{author_name}")
        self.assertEqual(self.validate("\\boxed{author:{author_name}}", question)["candidate_answer"], "author:{author_name}")
        for answer in ("\x08oxed{author:{author_name}}", "author:\x00name", "author:\x1fname"):
            self.assertFalse(self.validate(answer, question)["valid"])

    def test_english_count_plus_names_preserves_non_numeric_items(self):
        question = ("How many stages are in the create product configurations pipeline, not counting summary? "
                    "Say the number in English (e.g., one, two, three) and then list the stage names, separated by comma.")
        expected = "three, Select Attributes, Attribute Values, Bulk Images & Price"
        self.assertEqual(self.validate("\\boxed{3, Select Attributes, Attribute Values, Bulk Images & Price}", question)["candidate_answer"], expected)
        question = ("How many tabs are shown, and what is the name of the second-to-last tab? "
                    "Your final answer should be an English number followed by the tab name, separated by a comma.")
        self.assertEqual(self.validate("3, Submissions", question)["candidate_answer"], "three, Submissions")
        question = ("What is the active tab index and the tab names? Your final answer should be in English, "
                    "for example one, two, three, followed by the tab names. Separate everything with commas.")
        self.assertEqual(self.validate("2, My Orders, My Account", question)["candidate_answer"], "two, My Orders, My Account")
        self.assertFalse(self.validate("2, My Orders,", question)["valid"])
        question = "Give an English number followed by a comma-separated list of shared actions."
        self.assertEqual(self.validate("3, Back, Login as Customer, Reorder", question)["candidate_answer"],
                         "three, Back, Login as Customer, Reorder")
        self.assertEqual(self.validate("2, author:{author_name}, author:{author_name}", question)["candidate_answer"],
                         "two, author:{author_name}, author:{author_name}")

    def test_json_duplicates_constants_and_ambiguous_outputs_are_rejected(self):
        good = {"decision": "KEEP", "reason": "Supported.", "refs": ["S2.O3"]}
        self.assertEqual(pilot.parse_assessment("```json\n" + json.dumps(good) + "\n```"), good)
        for text in ('{"decision":"KEEP","decision":"CORRECT"}', '{"x":NaN}', "[]", "null",
                     'prefix {"decision":"KEEP"}', "{} {}"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                pilot.parse_assessment(text)


if __name__ == "__main__":
    unittest.main()
