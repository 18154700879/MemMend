"""Offline counterexamples for the optional retained-field witness candidate."""
from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from memory_modules import abstention_retained_field_candidates as candidates
from tests.test_web_review_packet import data_url, messages_for


def fixture(*, target="Outcome", anchor="Status", before="Reviewing", after="Approved",
            marker="Merged", form="request", count=2):
    question = (f'After a {form} is marked as {marker} and the progress changes from "{before}" to "{after}", '
                f'which field replaces "{target}" directly below the "{anchor}" field on the {form} form?')
    memory = [{"type": "text", "value": f"### Trajectory span 1: saved states 0-{count - 1}\n\n"
               "Goal\n- Read the original form.\n\nStart URL\n- https://app.test/\n\n"
               "Actions\n1. noop()\n\nLinked state evidence\n"}]
    for i in range(count):
        observation = (
            "[1] RootWebArea 'Record ABC12345'\n"
            f"  [2] region '{form.capitalize()} form section', visible\n"
            f"    [3] generic 'Current stage {after} 4 of 5', visible\n"
            f"    [4] combobox '{anchor}' value='{after}', visible\n"
            f"    [5] combobox '{target}' value='{marker}', visible\n"
            "    [6] searchbox 'Owner' value='Sam', visible\n")
        memory.extend([{"type": "text", "value": f"State {i} (step {i})\n"
                       "- URL: https://app.test/record.do?sys_id=record12345\n"
                       "- Action: noop()\n- AXTree:\n" + observation},
                       {"type": "image", "value": data_url("saved pixels " + str(i))}])
    prompt = {"question_id": "fixture-id", "question_text": question, "question_image": None,
              "memory_context": memory, "memory_context_was_truncated": False}
    refresh(prompt)
    return prompt


def refresh(prompt):
    prompt["messages"], prompt["prompt_messages"] = messages_for(
        prompt["memory_context"], prompt["question_text"], prompt["question_image"])


def rewrite(prompt, old, new, *, only_state=None):
    for item in prompt["memory_context"]:
        if item["type"] == "text" and item["value"].startswith("State "):
            if only_state is None or item["value"].startswith(f"State {only_state} "):
                item["value"] = item["value"].replace(old, new)
    refresh(prompt)


def propose(prompt):
    return candidates.build_retained_field_candidate({"question_id": prompt["question_id"]}, prompt)


class RetainedFieldCandidateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def test_positive_post_state_witness_is_bounded_and_never_applied(self):
        prompt = fixture()
        original = copy.deepcopy(prompt)
        result = propose(prompt)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["source_ids"], ["saved:0", "saved:1"])
        self.assertIn('"Outcome" is still recorded as a visible field', result["answer"])
        self.assertIn("but not its exact position", result["answer"])
        self.assertIn("do not establish a replacement", result["answer"])
        self.assertNotIn("must still be checked", result["answer"])
        proof = result["proof"]
        for key in ("apply", "replacement_disproved", "spatial_adjacency_proven", "causal_relationship_inferred",
                    "continuous_presence_inferred", "before_state_proven", "semantic_answer_correctness_checked"):
            self.assertFalse(proof[key])
        self.assertTrue(proof["requires_full_packet_selection"])
        self.assertTrue(proof["all_original_states_required_in_selector"])
        self.assertEqual(len(proof["image_bindings"]), 2)
        for source in proof["sources"]:
            self.assertTrue(source["quotes"])
            self.assertEqual(set(source["refs"]), {quote["ref"] for quote in source["quotes"]})
        payload = {key: value for key, value in result.items() if key != "proof_sha256"}
        self.assertEqual(result["proof_sha256"], candidates._hash(payload))
        self.assertEqual(prompt, original)

    def test_arbitrary_field_and_condition_names_do_not_require_value_whitelists(self):
        result = propose(fixture(target="Closure reason", anchor="Phase", before="Analysis",
                                 after="Finalized", marker="Repeated", form="case"))
        self.assertEqual(result["status"], "candidate")
        self.assertIn('"Closure reason"', result["answer"])
        self.assertIn('"Phase" = "Finalized"', result["answer"])

    def test_answers_qid_scores_and_labels_do_not_affect_candidate(self):
        prompt = fixture()
        expected = propose(prompt)
        prompt.update(question_id="another-id", answer_gold="SECRET", category="SECRET",
                      is_abstention_problem=True, current_answer="SECRET", score_bool=True)

        class IdentityOnlyRecord(dict):
            def get(self, name, default=None):
                if name != "question_id":
                    raise AssertionError("Read forbidden record field: " + name)
                return super().get(name, default)

        result = candidates.build_retained_field_candidate(IdentityOnlyRecord(question_id="another-id"), prompt)
        self.assertEqual(result, expected)
        self.assertNotIn("SECRET", str(result))

    def test_question_contract_rejects_choices_disappearance_and_extra_conditions(self):
        original = fixture()["question_text"]
        for question in (
            "Which action should I take?\nA. " + original,
            original.replace('replaces "Outcome" directly below the "Status" field', 'disappears'),
            original.replace("marked as Merged", "marked as Merged or Duplicate"),
            original.replace("marked as Merged", "not marked as Merged"),
            original.replace("which field", "if permission is granted, which field"),
            original.replace('"Reviewing" to "Approved"', '"Approved" to "Approved"'),
            original + " Also count buttons.",
        ):
            with self.subTest(question=question):
                self.assertIsNone(candidates.question_contract(question))
        # An accepted output-format suffix cannot introduce a second request.
        suffix = "\n\nMark your final answer (should be one or more short phrases) in \\boxed{}."
        self.assertIsNotNone(candidates.question_contract(original + suffix))

    def test_missing_post_state_or_option_only_target_is_not_presence(self):
        for operation in ("wrong_status", "wrong_stage", "option_only", "wrong_marker", "only_one_post"):
            with self.subTest(operation=operation):
                prompt = fixture()
                if operation == "wrong_status":
                    rewrite(prompt, "'Status' value='Approved'", "'Status' value='Reviewing'")
                elif operation == "wrong_stage":
                    rewrite(prompt, "Current stage Approved", "Current stage Reviewing")
                elif operation == "option_only":
                    rewrite(prompt, "combobox 'Outcome'", "option 'Outcome'")
                elif operation == "wrong_marker":
                    rewrite(prompt, "'Outcome' value='Merged'", "'Outcome' value='Pending'")
                else:
                    rewrite(prompt, "'Status' value='Approved'", "'Status' value='Reviewing'", only_state=0)
                self.assertEqual(propose(prompt)["status"], "skip")

    def test_hidden_duplicate_or_anonymously_reowned_field_skips(self):
        for operation in ("hidden", "unknown_visibility", "duplicate_name", "anonymous_form", "different_scope"):
            with self.subTest(operation=operation):
                prompt = fixture()
                old = "    [5] combobox 'Outcome' value='Merged', visible\n"
                if operation == "hidden":
                    new = old.replace(", visible", ", visible=False")
                elif operation == "unknown_visibility":
                    new = old.replace(", visible", "")
                elif operation == "duplicate_name":
                    new = old + old.replace("[5]", "[7]")
                elif operation == "anonymous_form":
                    new = "    [7] form '', visible\n  " + old
                else:
                    new = "  [7] region 'Other form section', visible\n" + old
                rewrite(prompt, old, new)
                self.assertEqual(propose(prompt)["status"], "skip")

    def test_presence_elsewhere_cannot_claim_position_was_not_replaced(self):
        prompt = fixture()
        rewrite(prompt, "    [5] combobox 'Outcome'", "    [7] textbox 'Replacement' value='New', visible\n    [5] combobox 'Outcome'")
        result = propose(prompt)
        self.assertEqual(result["status"], "skip")
        self.assertEqual(set(result["proof"]["not_used_sources"].values()),
                         {"intervening_recorded_field_or_reversed_tree_order"})

    def test_cross_object_or_unknown_record_identity_skips(self):
        for replacement in ("sys_id=otherrecord678", "no_record_id=record12345"):
            with self.subTest(replacement=replacement):
                prompt = fixture()
                rewrite(prompt, "sys_id=record12345", replacement, only_state=1)
                self.assertEqual(propose(prompt)["status"], "skip")

    def test_truncated_or_missing_original_image_skips(self):
        prompt = fixture()
        prompt["memory_context_was_truncated"] = True
        self.assertEqual(propose(prompt)["skip_reason"], "untrusted_or_truncated_catalog")
        prompt = fixture()
        prompt["memory_context"].pop(2)
        refresh(prompt)
        self.assertEqual(propose(prompt)["skip_reason"], "missing_original_source_image")
        prompt = fixture()
        prompt["messages"][1]["content"].pop(-2)
        self.assertEqual(propose(prompt)["skip_reason"], "original_packet_validation_failed")

    def test_conflicting_extra_post_state_is_not_silently_omitted(self):
        prompt = fixture(count=3)
        rewrite(prompt, "    [5] combobox 'Outcome'", "    [7] textbox 'Replacement' value='New', visible\n    [5] combobox 'Outcome'", only_state=2)
        result = propose(prompt)
        self.assertEqual(result["status"], "skip")
        self.assertEqual(result["skip_reason"], "other_saved_state_conflicts_with_field_witness")


if __name__ == "__main__":
    unittest.main()
