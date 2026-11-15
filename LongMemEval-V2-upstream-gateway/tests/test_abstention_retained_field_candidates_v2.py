"""Offline boundaries for the direct post-state candidate adapter."""
from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from memory_modules import abstention_retained_field_candidates as original
from memory_modules import abstention_retained_field_candidates_v2 as adapter
from tests.test_abstention_retained_field_candidates import fixture, refresh, rewrite


def build(prompt):
    return adapter.build_retained_field_candidate({"question_id": prompt["question_id"]}, prompt)


class RetainedFieldV2Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def test_direct_answer_is_scoped_to_saved_post_state_and_keeps_original_receipt(self):
        prompt = fixture()
        before = copy.deepcopy(prompt)
        frozen = original.build_retained_field_candidate({"question_id": prompt["question_id"]}, prompt)
        result = build(prompt)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["answer"], 'No replacement field is shown in the saved "Approved" form: "Outcome" remains visible with value "Merged".')
        self.assertEqual(result["source_ids"], frozen["source_ids"])
        policy = result["proof"]["direct_answer_policy"]
        self.assertEqual(policy["original_receipt"], frozen)
        self.assertEqual(policy["scope"], "recorded_post_state_only")
        self.assertTrue(policy["original_image_check_required"])
        for key in ("exact_requested_position_program_verified", "replacement_disproved_by_program",
                    "history_or_continuity_claimed", "candidate_alone_authorizes_application"):
            self.assertFalse(policy[key])
        self.assertEqual({k: v for k, v in result["proof"].items() if k != "direct_answer_policy"}, frozen["proof"])
        self.assertEqual(result["proof_sha256"], adapter._hash({k: v for k, v in result.items() if k != "proof_sha256"}))
        self.assertEqual(prompt, before)

    def test_skip_receipts_pass_through_without_semantic_rewrite(self):
        prompt = fixture()
        prompt["question_text"] = "Which field is shown?"
        refresh(prompt)
        expected = original.build_retained_field_candidate({"question_id": prompt["question_id"]}, prompt)
        self.assertEqual(build(prompt), expected)
        self.assertNotIn("direct_answer_policy", build(prompt)["proof"])

    def test_arbitrary_field_names_values_and_stages_are_preserved(self):
        result = build(fixture(target="Closure reason", anchor="Phase", before="Investigation",
                               after="Finalized", marker="Repeated", form="case"))
        self.assertIn('saved "Finalized" form', result["answer"])
        self.assertIn('"Closure reason" remains visible with value "Repeated"', result["answer"])

    def test_normalized_question_matches_use_exact_recorded_spelling(self):
        prompt = fixture()
        prompt["question_text"] = prompt["question_text"].replace('"Outcome"', '"OUTCOME"').replace(
            '"Approved"', '"APPROVED"').replace("marked as Merged", "marked as MERGED")
        refresh(prompt)
        self.assertEqual(original.build_retained_field_candidate({"question_id": prompt["question_id"]}, prompt)["status"], "candidate")
        result = build(prompt)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["answer"], 'No replacement field is shown in the saved "Approved" form: "Outcome" remains visible with value "Merged".')

    def test_normalized_space_matches_use_exact_recorded_spelling(self):
        prompt = fixture(target="Closure reason", after="Final review", marker="Already merged")
        prompt["question_text"] = prompt["question_text"].replace('"Closure reason"', '"CLOSURE   REASON"').replace(
            '"Final review"', '"FINAL   REVIEW"').replace("marked as Already merged", "marked as ALREADY   MERGED")
        refresh(prompt)
        result = build(prompt)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["answer"], 'No replacement field is shown in the saved "Final review" form: "Closure reason" remains visible with value "Already merged".')

    def test_outer_witness_mutation_does_not_change_nested_original_witnesses(self):
        result = build(fixture())
        nested = copy.deepcopy(result["proof"]["direct_answer_policy"]["original_receipt"])
        result["proof"]["sources"][0]["target"]["value"] = "changed"
        self.assertEqual(result["proof"]["direct_answer_policy"]["original_receipt"], nested)
        self.assertNotEqual(result["proof_sha256"], adapter._hash({k: v for k, v in result.items() if k != "proof_sha256"}))

    def test_corrupt_original_receipt_hash_is_rejected(self):
        prompt = fixture()
        receipt = original.build_retained_field_candidate({"question_id": prompt["question_id"]}, prompt)
        receipt["answer"] += " changed"
        with patch.object(adapter, "original_builder", return_value=receipt):
            with self.assertRaisesRegex(ValueError, "retained_field_original_receipt_changed"):
                build(prompt)

    def test_each_source_must_support_the_direct_target_value_and_post_state(self):
        prompt = fixture()
        baseline = original.build_retained_field_candidate({"question_id": prompt["question_id"]}, prompt)
        for owner, key, value in (("target", "name", "Other field"), ("target", "visible", False),
                                  ("target", "value_recorded", False), ("target", "value", "Other value"),
                                  ("anchor", "value", "Wrong stage")):
            with self.subTest(owner=owner, key=key):
                receipt = copy.deepcopy(baseline)
                receipt["proof"]["sources"][-1][owner][key] = value
                receipt["proof_sha256"] = adapter._hash({k: v for k, v in receipt.items() if k != "proof_sha256"})
                with patch.object(adapter, "original_builder", return_value=receipt):
                    result = build(prompt)
                    self.assertEqual(result["status"], "skip")
                    self.assertIsNone(result["answer"])
                    self.assertEqual(result["skip_reason"], "direct_post_state_witness_not_matched")
                    self.assertEqual(result["proof_sha256"], adapter._hash({k: v for k, v in result.items() if k != "proof_sha256"}))

    def test_candidate_without_source_witness_is_rejected(self):
        prompt = fixture()
        receipt = original.build_retained_field_candidate({"question_id": prompt["question_id"]}, prompt)
        receipt["proof"]["sources"] = []
        receipt["proof_sha256"] = adapter._hash({k: v for k, v in receipt.items() if k != "proof_sha256"})
        with patch.object(adapter, "original_builder", return_value=receipt):
            with self.assertRaisesRegex(ValueError, "retained_field_candidate_missing_sources"):
                build(prompt)

    def test_metadata_cannot_change_the_direct_candidate_or_nested_receipt(self):
        prompt = fixture()
        expected = build(prompt)
        prompt.update(question_id="different-id", answer_gold="SECRET", category="SECRET", is_abstention_problem=True,
                      current_answer="SECRET", score_bool=True, question_item={"answer": "SECRET"})

        class IdentityOnly(dict):
            def get(self, key, default=None):
                if key != "question_id":
                    raise AssertionError("Forbidden record read: " + key)
                return super().get(key, default)

        actual = adapter.build_retained_field_candidate(IdentityOnly(question_id="different-id"), prompt)
        self.assertEqual(actual, expected)
        self.assertNotIn("SECRET", str(actual))

    def test_missing_original_image_still_skips_before_direct_answer(self):
        prompt = fixture()
        prompt["memory_context"].pop(2)
        refresh(prompt)
        result = build(prompt)
        self.assertEqual(result["status"], "skip")
        self.assertEqual(result["skip_reason"], "missing_original_source_image")
        self.assertIsNone(result["answer"])
        self.assertNotIn("direct_answer_policy", result["proof"])


if __name__ == "__main__":
    unittest.main()
