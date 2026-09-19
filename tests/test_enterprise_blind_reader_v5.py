"""Offline blind Reader input, final-answer parsing and comparison boundaries."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.review_reader import ReviewStore
from memory_modules import enterprise_blind_reader_v5 as reader
from tests.test_enterprise_evidence_pilot import fixture
from tests.test_web_review_packet import messages_for


class BlindReaderInputTest(unittest.TestCase):
    def test_changing_old_answer_preserves_every_sent_message_but_changes_comparison_identity(self):
        record, prompt = fixture(candidate="OLD_ANSWER_SENTINEL_A", images=True)
        before = reader.prepare_job(record, prompt)
        record["response_parsed_boxed"] = "OLD_ANSWER_SENTINEL_B"
        after = reader.prepare_job(record, prompt)
        self.assertEqual(before["messages"], after["messages"])
        self.assertNotEqual(before["input_sha256"], after["input_sha256"])
        self.assertEqual(before["candidate_final"], "OLD_ANSWER_SENTINEL_A")
        self.assertEqual(after["candidate_final"], "OLD_ANSWER_SENTINEL_B")
        for job in (before, after):
            serialized = json.dumps(job["messages"])
            self.assertNotIn("OLD_ANSWER_SENTINEL", serialized)
            self.assertNotIn("ORIGINAL FINAL ANSWER (data)", serialized)
            self.assertIs(job["packet_diagnostics"]["candidate_visible"], False)

    def test_removing_the_old_answer_does_not_remove_matching_source_facts(self):
        record, prompt = fixture(candidate="In Stock")
        first = reader.prepare_job(record, prompt)
        record["response_parsed_boxed"] = "Out of Stock"
        second = reader.prepare_job(record, prompt)
        self.assertEqual(first["messages"], second["messages"])
        self.assertIn("In Stock", json.dumps(first["messages"]))
        self.assertIn("S2.O3", json.dumps(first["messages"]))
        self.assertNotIn("Out of Stock", json.dumps(second["messages"]))

    def test_grade_group_label_and_old_reasoning_are_hidden_and_do_not_affect_messages(self):
        record, prompt = fixture(candidate="OLD_FINAL_SECRET")
        record.update(group="RECORD_GROUP_SECRET", response_raw="OLD_REASONING_SENTINEL")
        prompt["group"] = "PROMPT_GROUP_SECRET"
        originals = copy.deepcopy((record, prompt))
        before = reader.prepare_job(record, prompt)
        serialized = json.dumps(before["messages"])
        for forbidden in ("OLD_FINAL_SECRET", "OLD_REASONING_SENTINEL", "ANALYSIS_SENTINEL",
                          "GLOBAL_ACTION_SENTINEL", "SECRET_LABEL", "SECRET_GOLD", "NESTED_GOLD",
                          "RECORD_GOLD", "RECORD_GROUP_SECRET", "PROMPT_GROUP_SECRET"):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual((record, prompt), originals)
        record.update(score_bool=True, answer_gold="changed", group="changed", response_raw="changed reasoning")
        prompt.update(category="changed", answer_gold="changed", group="changed", question_item={"answer": "changed"})
        after = reader.prepare_job(record, prompt)
        self.assertEqual(before["messages"], after["messages"])
        self.assertEqual(before["input_sha256"], after["input_sha256"])

    def test_image_bytes_order_and_history_question_ownership_are_preserved(self):
        record, prompt = fixture(images=True)
        job = reader.prepare_job(record, prompt)
        self.assertIsNone(job["skip_status"])

        def images(messages):
            return [part for message in messages if isinstance(message.get("content"), list)
                    for part in message["content"] if part.get("type") == "image_url"]

        self.assertEqual(images(job["messages"]), images(prompt["messages"]))
        self.assertEqual(job["image_refs"]["I1"]["source_id"], "laptop:0")
        self.assertEqual(job["image_refs"]["Q1"]["kind"], "question")
        serialized = json.dumps(job["messages"])
        self.assertIn("IMAGE REFERENCE [I1]", serialized)
        self.assertIn("IMAGE REFERENCE [Q1]", serialized)

    def test_missing_saved_source_image_still_fails_closed(self):
        record, prompt = fixture(images=True)
        content = prompt["messages"][1]["content"]
        index = next(i for i, part in enumerate(content) if part.get("type") == "image_url")
        del content[index]
        self.assertIsNotNone(reader.prepare_job(record, prompt)["skip_status"])

    def test_question_and_source_changes_change_blind_request_and_input_identity(self):
        record, prompt = fixture()
        before = reader.prepare_job(record, prompt)
        for change in ("question", "source"):
            r, p = copy.deepcopy((record, prompt))
            if change == "question":
                p["question_text"] = "On the saved laptop form, what SSD value is selected?"
            else:
                p["memory_context"][3]["value"] = p["memory_context"][3]["value"].replace("In Stock", "Backordered")
            p["messages"], p["prompt_messages"] = messages_for(p["memory_context"], p["question_text"], None)
            after = reader.prepare_job(r, p)
            with self.subTest(change=change):
                self.assertNotEqual(before["messages"], after["messages"])
                self.assertNotEqual(before["input_sha256"], after["input_sha256"])

    def test_identical_blind_messages_do_not_permit_reuse_of_another_baseline_checkpoint(self):
        record, prompt = fixture(candidate="In Stock")
        before = reader.prepare_job(record, prompt)
        record["response_parsed_boxed"] = "Out of Stock"
        after = reader.prepare_job(record, prompt)
        self.assertEqual(before["messages"], after["messages"])
        with tempfile.TemporaryDirectory() as folder:
            store = ReviewStore(Path(folder), "blind-v5-fingerprint")
            store.save(store.root / before["question_id"] / "result.json", before,
                       {"terminal": True, "status": "unchanged_proposal"})
            self.assertEqual(store.result(before)["status"], "unchanged_proposal")
            with self.assertRaisesRegex(RuntimeError, "checkpoint identity mismatch"):
                store.result(after)


class BlindReaderFinalAnswerTest(unittest.TestCase):
    def validate(self, text, question=None, candidate="Out of Stock"):
        kwargs = {} if question is None else {"question": question}
        job = reader.prepare_job(*fixture(candidate=candidate, **kwargs))
        return reader.validate_assessment(reader.parse_assessment(text), job)

    def test_single_box_or_unwrapped_final_answer_is_not_a_review_json(self):
        for text in ("\\boxed{In Stock}", "  \\boxed{In Stock}\n", "In Stock"):
            with self.subTest(text=text):
                self.assertEqual(reader.parse_assessment(text), {"answer": "In Stock"})
                result = self.validate(text)
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["decision"], "CORRECT")
                self.assertEqual(result["candidate_answer"], "In Stock")
                self.assertFalse(result["apply"])
                self.assertFalse(result["semantic_entailment_checked"])

    def test_literal_nested_braces_in_the_answer_are_preserved(self):
        for text in ("author:{author_name}", "\\boxed{author:{author_name}}"):
            self.assertEqual(reader.parse_assessment(text), {"answer": "author:{author_name}"})
            self.assertEqual(self.validate(text)["candidate_answer"], "author:{author_name}")

    def test_multiple_malformed_boxes_or_text_after_the_final_box_are_rejected(self):
        for text in ("\\boxed{In Stock} \\boxed{Out of Stock}",
                     "\\boxed{In Stock} after",
                     "\\boxed{In Stock", "\\boxedIn Stock}", "\\boxed{In Stock}}",
                     "\\boxed{{In Stock}", "```\n\\boxed{In Stock}\n```"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                reader.parse_assessment(text)

    def test_preceding_prose_is_not_part_of_the_answer_or_a_semantic_claim(self):
        parsed = reader.parse_assessment("PREFIX_EXPLANATION_SENTINEL \\boxed{In Stock}")
        self.assertEqual(parsed, {"answer": "In Stock"})
        result = self.validate("PREFIX_EXPLANATION_SENTINEL \\boxed{In Stock}")
        self.assertEqual(result["candidate_answer"], "In Stock")
        self.assertFalse(result["semantic_entailment_checked"])

    def test_unknown_records_a_gap_without_a_candidate_or_semantic_claim(self):
        for text in ("UNKNOWN", "unknown", "\\boxed{UNKNOWN}", "  \\boxed{unknown}  "):
            result = self.validate(text)
            with self.subTest(text=text):
                self.assertTrue(result["valid"], result["errors"])
                self.assertEqual(result["decision"], "NEED_EVIDENCE")
                self.assertIsNone(result["candidate_answer"])
                self.assertTrue(result["normalized_proposal"]["gap"])
                self.assertTrue(result["normalized_proposal"]["gap_type"])
                self.assertFalse(result["apply"])
                self.assertFalse(result["semantic_entailment_checked"])

    def test_boolean_and_choice_output_formats_remain_exact(self):
        boolean = "True or False: the saved form has a stock label."
        self.assertEqual(self.validate("\\boxed{FALSE.}", boolean)["candidate_answer"], "false")
        self.assertFalse(self.validate("\\boxed{False; the label is present.}", boolean)["valid"])
        choice = "Which workflow?\nA. Create user\nB. Delete user\nSelect ONE."
        self.assertEqual(self.validate("\\boxed{b.}", choice)["candidate_answer"], "B")
        self.assertFalse(self.validate("\\boxed{A and B}", choice)["valid"])
        multiple = "Select all applicable steps.\nA. Create user\nB. Order device\nC. Register hardware"
        self.assertEqual(self.validate("\\boxed{a and c, a}", multiple)["candidate_answer"], "A, C")
        self.assertFalse(self.validate("\\boxed{A, Z}", multiple)["valid"])

    def test_number_format_is_left_to_judge_and_factual_premise_explanations_survive(self):
        count = "How many steps remain? Your answer should be an English number."
        # Blind final text does not declare whether this is a count or a premise
        # explanation. Preserve its factual content for the existing evaluator.
        self.assertEqual(self.validate("\\boxed{3}", count)["candidate_answer"], "3")
        explanation = "The question assumes a completed workflow, but the matching record is an empty draft."
        result = self.validate("\\boxed{" + explanation + "}", count)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["candidate_answer"], explanation)
        integer = "What is the upgrade price? Your answer should be an integer."
        result = self.validate("\\boxed{" + explanation + "}", integer)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["candidate_answer"], explanation)

    def test_empty_or_control_character_answers_never_become_candidates(self):
        for text in ("", "   ", "\\boxed{}", "\\boxed{ }", "\\boxed{Stock:\x00value}"):
            with self.subTest(text=text):
                try:
                    result = self.validate(text)
                except ValueError:
                    continue
                self.assertFalse(result["valid"])
                self.assertIsNone(result["candidate_answer"])

    def test_model_output_does_not_need_old_answer_or_generated_reference_fields(self):
        job = reader.prepare_job(*fixture())
        result = reader.validate_assessment({"answer": "In Stock"}, job)
        self.assertTrue(result["valid"], result["errors"])
        for extra in ("old_quote", "condition", "refs", "score_bool"):
            with self.subTest(extra=extra):
                self.assertFalse(reader.validate_assessment({"answer": "In Stock", extra: "invented"}, job)["valid"])

    def test_the_same_model_answer_does_not_depend_on_the_old_answer_for_validation(self):
        same = self.validate("\\boxed{In Stock}", candidate="In Stock")
        different = self.validate("\\boxed{In Stock}", candidate="Out of Stock")
        self.assertTrue(same["valid"])
        self.assertTrue(different["valid"])
        self.assertEqual(same["candidate_answer"], different["candidate_answer"])
        self.assertEqual(same["decision"], "CORRECT")
        self.assertEqual(different["decision"], "CORRECT")


if __name__ == "__main__":
    unittest.main()
