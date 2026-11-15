"""Offline proof and counterexample tests for complete saved field inventories."""
from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from memory_modules import abstention_field_inventory_candidates as candidates
from tests.test_abstention_retained_field_candidates import fixture as form_fixture, refresh, rewrite
from tests.test_web_review_packet import data_url


def fixture(*, before="Reviewing", after="Approved", marker="Merged", anchor="Status", form="request", kb=False):
    prompt = form_fixture(before=before, after=after, marker=marker, anchor=anchor, form=form)
    prompt["question_text"] = (
        f'After a {form} is marked as {marker} and the progress changes from "{before}" to "{after}", '
        f'which field disappears from the right column on the form where "{anchor}" is the first row?')
    rewrite(prompt, f"Current stage {after}", f"Current stage {before}", only_state=0)
    rewrite(prompt, f"'{anchor}' value='{after}'", f"'{anchor}' value='{before}'", only_state=0)
    rewrite(prompt, "    [6] searchbox 'Owner' value='Sam', visible\n",
            "    [6] searchbox 'Owner' value='Sam', visible\n    [7] searchbox 'Related record' value='R1', visible\n", only_state=1)
    if kb:
        prompt["memory_context"].extend([
            {"type": "text", "value": "### Trajectory span 2: knowledge states 2-2\n\nGoal\n- Read a knowledge article.\n\nStart URL\n- https://app.test/\n\nActions\n1. noop()\n\nLinked state evidence\n"},
            {"type": "text", "value": "State 2 (step 2)\n- URL: https://app.test/kb/en/help?sys_kb_id=article12345&id=kb_article_view\n- Action: noop()\n- AXTree:\n[1] RootWebArea 'Knowledge article'\n  [2] heading 'Help with requests', visible\n"},
            {"type": "image", "value": data_url("original kb pixels")},
        ])
    refresh(prompt)
    return prompt


def propose(prompt):
    return candidates.build_field_inventory_candidate({"question_id": prompt["question_id"]}, prompt)


class FieldInventoryCandidateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def test_exact_before_inventory_is_preserved_with_all_images_and_scoped_claim(self):
        prompt = fixture(kb=True)
        original = copy.deepcopy(prompt)
        result = propose(prompt)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["source_ids"], ["saved:0", "saved:1"])
        proof = result["proof"]
        self.assertEqual((proof["original_field_count"], proof["post_field_count"]), (3, 4))
        self.assertEqual(proof["retained_field_names"], ["Status", "Outcome", "Owner"])
        self.assertEqual(proof["post_names_not_recorded_in_first"], ["Related record"])
        self.assertEqual({b["source_id"] for b in proof["image_bindings"]}, {"saved:0", "saved:1", "knowledge:2"})
        self.assertEqual(proof["not_used_sources"]["knowledge:2"]["reason"], "explicit_kb_article_without_target_form")
        for key in ("apply", "global_absence_inferred", "spatial_column_inferred", "widget_identity_established",
                    "continuous_presence_inferred", "causal_relationship_inferred", "semantic_answer_correctness_checked"):
            self.assertFalse(proof[key])
        self.assertTrue(proof["requires_full_packet_selection"])
        self.assertTrue(proof["all_original_sources_required_in_selector"])
        self.assertIn("all 3 field names", result["answer"])
        self.assertIn("No original field name is missing from that saved form inventory", result["answer"])
        self.assertIn("does not establish", result["answer"])
        self.assertNotIn("must", result["answer"])
        self.assertEqual(proof["object_identity_sha256"], candidates._hash(proof["object_identity"]))
        self.assertEqual(result["proof_sha256"], candidates._hash({k: v for k, v in result.items() if k != "proof_sha256"}))
        for source in proof["sources"]:
            self.assertTrue(source["recorded_form_complete_parse"])
            self.assertEqual(set(source["refs"]), {q["ref"] for q in source["quotes"]})
            self.assertTrue(all(f["visible"] is True for f in source["fields"]))
        self.assertEqual(prompt, original)

    def test_field_and_condition_words_are_not_whitelisted(self):
        result = propose(fixture(before="Investigation", after="Finalized", marker="Repeated", anchor="Phase", form="case"))
        self.assertEqual(result["status"], "candidate")
        self.assertIn('current stage "Investigation"', result["answer"])
        self.assertIn('current stage "Finalized"', result["answer"])

    def test_current_gold_scores_qid_and_categories_do_not_affect_results(self):
        prompt = fixture(kb=True)
        expected = propose(prompt)
        prompt.update(question_id="changed-id", answer_gold="SECRET", current_answer="SECRET", category="SECRET",
                      is_abstention_problem=True, score_bool=True, question_item={"answer": "SECRET"})

        class IdentityOnly(dict):
            def get(self, key, default=None):
                if key != "question_id":
                    raise AssertionError("Forbidden record read: " + key)
                return super().get(key, default)

        result = candidates.build_field_inventory_candidate(IdentityOnly(question_id="changed-id"), prompt)
        self.assertEqual(result, expected)
        self.assertNotIn("SECRET", str(result))

    def test_contract_rejects_choices_negation_extra_conditions_and_replacement(self):
        question = fixture()["question_text"]
        for text in (
            "Choose an action.\nA. " + question,
            question.replace("marked as Merged", "not marked as Merged"),
            question.replace("marked as Merged", "marked as Merged or Canceled"),
            question.replace("which field disappears", "if approval is granted, which field disappears"),
            question.replace('"Reviewing" to "Approved"', '"Approved" to "Approved"'),
            question.replace("disappears", "replaces"),
            question + " Explain an unrelated rule.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(candidates.question_contract(text))
        suffix = "\n\nMark your final answer (should be one or more short phrases) in \\boxed{}."
        self.assertIsNotNone(candidates.question_contract(question + suffix))

    def test_equal_or_larger_total_count_cannot_hide_a_missing_original_field(self):
        prompt = fixture()
        rewrite(prompt, "combobox 'Outcome'", "combobox 'Replacement reason'", only_state=1)
        self.assertEqual(propose(prompt)["skip_reason"], "original_field_name_or_role_not_preserved")
        prompt = fixture()
        rewrite(prompt, "searchbox 'Owner'", "textbox 'Owner'", only_state=1)
        self.assertEqual(propose(prompt)["skip_reason"], "original_field_name_or_role_not_preserved")

    def test_static_text_is_not_positive_presence_of_the_original_field(self):
        prompt = fixture()
        rewrite(prompt, "combobox 'Outcome'", "StaticText 'Outcome'", only_state=1)
        self.assertEqual(propose(prompt)["status"], "skip")

    def test_hidden_unknown_visibility_duplicate_and_anonymous_scope_skip(self):
        original = "    [5] combobox 'Outcome' value='Merged', visible\n"
        replacements = [
            original.replace(", visible", ", visible=False"),
            original.replace(", visible", ""),
            original + original.replace("[5]", "[8]"),
            "    [8] form '', visible\n  " + original,
            "    [8] generic '', visible=False\n  " + original,
        ]
        for replacement in replacements:
            with self.subTest(replacement=replacement):
                prompt = fixture()
                rewrite(prompt, original, replacement, only_state=1)
                self.assertEqual(propose(prompt)["status"], "skip")

    def test_unknown_role_unparsed_line_or_malformed_attribute_prevents_complete_inventory(self):
        for replacement in (
            "    [8] checkbox 'Extra field', visible\n",
            "    [8] CustomInput 'Extra field', visible\n",
            "    ??? Unknown source line\n",
            "    [8] textbox 'Extra field' value='A' value='B', visible\n",
        ):
            with self.subTest(replacement=replacement):
                prompt = fixture()
                rewrite(prompt, "    [6] searchbox 'Owner' value='Sam', visible\n",
                        "    [6] searchbox 'Owner' value='Sam', visible\n" + replacement, only_state=0)
                self.assertEqual(propose(prompt)["status"], "skip")

    def test_missing_before_or_after_current_values_and_option_only_marker_skip(self):
        cases = (
            ("Current stage Reviewing", "Current stage Approved", 0),
            ("'Status' value='Reviewing'", "'Status' value='Approved'", 0),
            ("Current stage Approved", "Current stage Canceled", 1),
            ("'Status' value='Approved'", "'Status' value='Reviewing'", 1),
            ("combobox 'Outcome' value='Merged'", "combobox 'Outcome' value='Other'", 1),
        )
        for old, new, position in cases:
            with self.subTest(old=old):
                prompt = fixture()
                rewrite(prompt, old, new, only_state=position)
                self.assertEqual(propose(prompt)["status"], "skip")
        prompt = fixture()
        rewrite(prompt, "combobox 'Outcome' value='Merged'", "combobox 'Outcome' value='Other'", only_state=1)
        rewrite(prompt, "    [6] searchbox 'Owner'", "      [9] option 'Merged', selected=False\n    [6] searchbox 'Owner'", only_state=1)
        self.assertEqual(propose(prompt)["skip_reason"], "missing_or_ambiguous_marked_post_value")

    def test_duplicate_marker_or_multiple_current_stage_nodes_are_ambiguous(self):
        for old, new in (
            ("searchbox 'Related record' value='R1'", "combobox 'Related record' value='Merged'"),
            ("    [3] generic 'Current stage Approved 4 of 5', visible\n", "    [3] generic 'Current stage Approved 4 of 5', visible\n    [9] generic 'Current stage Approved 4 of 5', visible\n"),
        ):
            with self.subTest(new=new):
                prompt = fixture()
                rewrite(prompt, old, new, only_state=1)
                self.assertEqual(propose(prompt)["status"], "skip")

    def test_cross_object_changed_form_scope_or_unknown_page_cannot_join(self):
        for old, new in (
            ("sys_id=record12345", "sys_id=record67890"),
            ("Request form section", "Other form section"),
            ("sys_id=record12345", "missing_record=record12345"),
        ):
            with self.subTest(new=new):
                prompt = fixture()
                rewrite(prompt, old, new, only_state=1)
                self.assertEqual(propose(prompt)["status"], "skip")

    def test_only_explicit_non_target_kb_pages_can_be_ignored(self):
        prompt = fixture(kb=True)
        rewrite(prompt, "/kb/en/help?", "/unidentified/help?", only_state=2)
        self.assertEqual(propose(prompt)["status"], "skip")
        prompt = fixture(kb=True)
        rewrite(prompt, "  [2] heading 'Help with requests', visible\n", "  [2] region 'Request form section', visible\n", only_state=2)
        self.assertEqual(propose(prompt)["status"], "skip")

    def test_missing_any_original_image_or_truncated_source_skips(self):
        for remove_at in (2, -1):
            with self.subTest(remove_at=remove_at):
                prompt = fixture(kb=True)
                prompt["memory_context"].pop(remove_at)
                refresh(prompt)
                self.assertEqual(propose(prompt)["skip_reason"], "missing_original_source_image")
        prompt = fixture()
        prompt["memory_context_was_truncated"] = True
        self.assertEqual(propose(prompt)["skip_reason"], "untrusted_or_truncated_catalog")

    def test_proof_hash_changes_when_original_image_changes(self):
        prompt = fixture()
        first = propose(prompt)
        prompt["memory_context"][2]["value"] = data_url("new source pixels")
        refresh(prompt)
        second = propose(prompt)
        self.assertEqual(second["status"], "candidate")
        self.assertEqual(first["answer"], second["answer"])
        self.assertNotEqual(first["proof"]["original_packet_sha256"], second["proof"]["original_packet_sha256"])
        self.assertNotEqual(first["proof_sha256"], second["proof_sha256"])


if __name__ == "__main__":
    unittest.main()
