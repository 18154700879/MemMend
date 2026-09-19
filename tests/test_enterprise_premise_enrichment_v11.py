"""Pure-text scope checks; no saved results, grades or model calls are used."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from memory_modules.enterprise_premise_enrichment_v11 import accept_revision


EXPLANATION = "No such field exists in the provided evidence"


class PremiseEnrichmentTest(unittest.TestCase):
    def test_short_bare_field_or_value_can_gain_an_explicit_premise_explanation(self):
        for baseline, candidate in (
            ("Description", EXPLANATION),
            ("512GB", "The storage is fixed and cannot be configured here"),
            ("Resolution code", "The premise is incorrect because this field records the outcome"),
            ("Nottingham", "There is no matching city in the displayed options"),
        ):
            with self.subTest(baseline=baseline):
                self.assertEqual(accept_revision("Which field or value applies?", baseline, candidate),
                                 (True, "bare_answer_premise_enrichment"))

    def test_boolean_and_label_answers_are_protected(self):
        for baseline in ("Yes", "No.", "(True)", "False", "Yes, it does", "A", "(B)",
                         "Option C", "A and C", "(A), (C)", "B. Description"):
            with self.subTest(baseline=baseline):
                accepted, reason = accept_revision("Which answer?", baseline, EXPLANATION)
                self.assertFalse(accepted)
                self.assertIn(reason, {"protected_boolean_answer", "protected_choice_answer"})
        self.assertTrue(accept_revision("Which code?", "CA", EXPLANATION)[0])

    def test_full_option_text_is_protected_when_question_lists_choices(self):
        for question in ("Which field?\nA. Description\nB. Resolution code",
                         "Which field? (A) Description (B) Resolution code"):
            for answer in ("Description", "Resolution code"):
                with self.subTest(question=question, answer=answer):
                    self.assertEqual(accept_revision(question, answer, EXPLANATION),
                                     (False, "protected_choice_answer"))
        self.assertTrue(accept_revision("A. Other\nB. ", "Description", EXPLANATION)[0])

    def test_existing_negation_or_premise_explanation_is_protected(self):
        for baseline in ("No such field", "Not available", "It can't be configured", "Field is absent",
                         "Incorrect premise", "Only the fixed storage value", "Use Resolution instead",
                         "It doesn't exist", "Unavailable", "Wrong record"):
            with self.subTest(baseline=baseline):
                self.assertFalse(accept_revision("Which field?", baseline, EXPLANATION)[0])

    def test_complete_answers_are_protected_even_when_short_without_a_period(self):
        for baseline in ("Description.", "This is the current record field", "The ticket is already closed",
                         "Use the filter beside Search", "Open the form", "Description\nResolution code",
                         "first second third fourth fifth sixth seventh eighth ninth", "Description!”"):
            with self.subTest(baseline=baseline):
                self.assertFalse(accept_revision("Which field?", baseline, EXPLANATION)[0])

    def test_positive_rewrites_and_too_short_negations_are_rejected(self):
        for candidate, expected in (
            ("The Description field contains the requested information", "candidate_lacks_explicit_premise_correction"),
            ("No such field exists", "candidate_explanation_too_short"),
            ("Description", "unchanged_answer"),
        ):
            with self.subTest(candidate=candidate):
                self.assertEqual(accept_revision("Which field?", "Description", candidate), (False, expected))

    def test_word_count_boundaries_are_explicit(self):
        eight = "first second third fourth fifth sixth seventh eighth"
        six = "There is no such field here"
        self.assertTrue(accept_revision("Which field?", eight, six)[0])
        self.assertFalse(accept_revision("Which field?", eight + " ninth", six)[0])
        self.assertFalse(accept_revision("Which field?", "Description", "There is no such field")[0])

    def test_only_standalone_unknown_uses_recovery_and_can_restore_a_short_answer(self):
        for baseline in ("UNKNOWN", " unknown "):
            for candidate in ("Description", "Yes", "A", "512GB"):
                with self.subTest(baseline=baseline, candidate=candidate):
                    self.assertEqual(accept_revision("Which value?", baseline, candidate),
                                     (True, "strict_unknown_recovery"))
        for baseline in ("UNKNOWN.", "I don't know", "The answer is UNKNOWN"):
            with self.subTest(baseline=baseline):
                self.assertFalse(accept_revision("Which value?", baseline, "Description")[0])
        for candidate in ("UNKNOWN", "UNKNOWN.", " unknown ", "I don't know", "I cannot answer this", "", "...", " "):
            with self.subTest(candidate=candidate):
                self.assertFalse(accept_revision("Which value?", "UNKNOWN", candidate)[0])

    def test_rule_is_pure_and_uses_no_files_network_or_grade_metadata(self):
        inputs = ("Which field?", "Description", EXPLANATION)
        with patch("builtins.open", side_effect=AssertionError("File reads forbidden")), \
             patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            first = accept_revision(*inputs)
            self.assertEqual(accept_revision(*inputs), first)
        self.assertEqual(inputs, ("Which field?", "Description", EXPLANATION))
        self.assertEqual(accept_revision(None, "Description", EXPLANATION), (False, "invalid_text_input"))
        self.assertEqual(accept_revision("Which field?", "", EXPLANATION), (False, "empty_baseline"))


if __name__ == "__main__":
    unittest.main()
