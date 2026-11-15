from __future__ import annotations

import copy
import json
import unittest

from memory_modules.answer_conditions import (build_review_messages, format_correction, parse_review,
    required_facets, validate_binding, validate_review)
from tests.condition_review_fixtures import binding, check, citation, proposal
from tests.review_fixtures import QUESTION, TREE, catalog, prompt


class ConditionValidationTest(unittest.TestCase):
    def setUp(self):
        self.catalog = catalog()

    def validate(self, value, question=QUESTION, candidate="\\boxed{B}"):
        return validate_review(value, self.catalog, question, candidate)

    def test_keep_needs_ledger_and_checks_its_citations(self):
        incomplete = self.validate({"decision": "KEEP", "reason": "Looks correct."})
        self.assertFalse(incomplete["valid"])
        self.assertIn("missing_condition_checks", incomplete["errors"])
        value = proposal("KEEP")
        self.assertTrue(self.validate(value)["valid"])
        value["checks"][1]["evidence"][0]["quote"] = "The summary says 1TB."
        self.assertIn("quote_not_in_source", self.validate(value)["errors"])

    def test_keep_ignores_answer_field_but_does_not_ignore_ledger(self):
        value = proposal("KEEP")
        value["answer"] = "A"
        result = self.validate(value)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["ignored_fields"], ["answer"])
        value["checks"] = []
        self.assertFalse(self.validate(value)["valid"])

    def test_empty_unknown_or_wrong_format_cannot_be_certified_keep(self):
        for candidate in ("", "\\boxed{UNKNOWN}", "\\boxed{500GB}"):
            with self.subTest(candidate=candidate):
                self.assertFalse(self.validate(proposal("KEEP"), candidate=candidate)["valid"])

    def test_unresolved_requires_specific_gap_and_cannot_be_keep(self):
        value = proposal("UNRESOLVED")
        result = self.validate(value)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["unresolved_facets"], ["answer"])
        value["decision"] = "KEEP"
        self.assertIn("unresolved_conditions_cannot_certify_answer", self.validate(value)["errors"])
        value["decision"] = "UNRESOLVED"
        value["checks"][1].pop("gap")
        self.assertIn("unresolved_condition_needs_gap", self.validate(value)["errors"])

    def test_required_facets_and_exact_question_phrases(self):
        question = "Which required fields are editable on both forms after the change?"
        self.assertTrue({"ui_required", "editable", "comparison", "time"} <= set(required_facets(question)))
        value = proposal()
        value["checks"][0]["question_quote"] = "An invented requirement"
        self.assertIn("condition_not_in_question", self.validate(value)["errors"])
        value = proposal()
        value["checks"] = value["checks"][:1]
        self.assertIn("missing_required_facets", self.validate(value)["errors"])
        value = proposal()
        value["checks"][1]["status"] = "contradicted"
        self.assertIn("answer_check_not_supported", self.validate(value)["errors"])

    def test_manual_workflow_requirement_is_not_ui_required_or_distractor_property(self):
        question = "Which fields are required for manual onboarding workflow?\nA. Number is readonly\nB. Name"
        facets = required_facets(question)
        self.assertIn("workflow_requirement", facets)
        self.assertNotIn("ui_required", facets)
        self.assertNotIn("editable", facets)

    def test_task_can_support_normative_steps_but_not_ui_required_properties(self):
        question = "Which step is required by the onboarding workflow?\nA. Order device\nB. Finish"
        sid = next(sid for sid, s in self.catalog["sources"].items() if s["kind"] == "task")
        quote = self.catalog["sources"][sid]["task"]
        value = proposal("REVISE", "A", question)
        value["scope"]["source_ids"] = [sid]
        for c in value["checks"]:
            c["evidence"] = [citation(quote, sid=sid, field="task")]
        result = self.validate(value, question)
        self.assertTrue(result["valid"], result)
        ui = "Which fields are required on the form?"
        value = proposal("REVISE", "Justification", ui)
        value["scope"]["source_ids"] = [sid]
        for c in value["checks"]:
            c["evidence"] = [citation(quote, sid=sid, field="task")]
        self.assertIn("ui_condition_needs_observation", self.validate(value, ui)["errors"])

    def test_title_only_ui_answer_is_rejected_and_alias_is_validated(self):
        value = proposal()
        value["checks"][1]["evidence"] = [citation("[1] RootWebArea 'Developer Laptop (Mac)'")]
        self.assertIn("ui_answer_needs_observation", self.validate(value)["errors"])
        value["checks"][1]["evidence"] = [citation(field="AXTree")]
        result = self.validate(value)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["citation_field_aliases"][0]["to"], "observation")
        value["checks"][1]["evidence"][0]["field"] = "page_titles"
        self.assertIn("invalid_citation_field", self.validate(value)["errors"])

    def test_page_identity_question_can_use_a_title_despite_select_one_suffix(self):
        question = "Which page is open? Select ONE.\nA. Developer Laptop (Mac)\nB. Another page"
        value = proposal("REVISE", "A", question)
        for c in value["checks"]:
            if c["facet"] != "format":
                c["evidence"] = [citation("[1] RootWebArea 'Developer Laptop (Mac)'")]
        result = self.validate(value, question)
        self.assertTrue(result["valid"], result)

    def test_required_property_needs_binding_to_the_actual_control(self):
        question = "Which field is required on the form?"
        value = proposal("REVISE", "Justification", question)
        c = next(c for c in value["checks"] if c["facet"] == "ui_required")
        c["evidence"] = [citation("[7] textbox 'Justification', required=True")]
        self.assertIn("ui_property_binding_required", self.validate(value, question)["errors"])
        c["bindings"] = [binding("required", True, cid="7")]
        self.assertTrue(self.validate(value, question)["valid"])
        c["bindings"][0]["control_id"] = "4"
        self.assertIn("control_property_unobserved", self.validate(value, question)["errors"])

    def test_property_absence_is_unknown_and_explicit_false_is_known(self):
        sources = self.catalog["sources"]
        for attribute in ("required", "readonly", "disabled"):
            for expected in (True, False):
                self.assertEqual(validate_binding(binding(attribute, expected), sources, {"trajectory:4"}),
                                 "control_property_unobserved")
        sources["trajectory:4"]["observation"] = TREE.replace("expanded=True", "expanded=True, readonly=False")
        self.assertIsNone(validate_binding(binding("readonly", False), sources, {"trajectory:4"}))
        self.assertEqual(validate_binding(binding("readonly", True), sources, {"trajectory:4"}), "control_property_mismatch")

    def test_control_values_roles_ancestors_and_own_labels(self):
        sources = self.catalog["sources"]
        for attr, expected in (("value", "500GB"), ("role", "combobox"), ("expanded", True), ("value_missing", False)):
            self.assertIsNone(validate_binding(binding(attr, expected, ancestor_id="1"), sources, {"trajectory:4"}))
        self.assertEqual(validate_binding(binding("role", "combobox", ancestor_id="7"), sources, {"trajectory:4"}),
                         "control_ancestor_mismatch")
        self.assertEqual(validate_binding(binding("role", "textbox", cid="missing"), sources, {"trajectory:4"}),
                         "unknown_or_ambiguous_control")
        sources["trajectory:4"]["observation"] = """[1] RootWebArea 'Device'
  [2] LabelText 'Mandatory - must be populated before Submit Other field'
    [20] StaticText 'Other field'
  [3] textbox 'Other field'
  [4] textbox 'Storage'
    [8] LabelText 'Mandatory - must be populated before Submit Child'
    [9] textbox 'Child'
"""
        self.assertIsNone(validate_binding(binding("required", True, cid="3"), sources, {"trajectory:4"}))
        self.assertEqual(validate_binding(binding("required", True), sources, {"trajectory:4"}),
                         "control_property_unobserved")
        sources["trajectory:4"]["observation"] += "  [4] textbox 'Another Storage'\n"
        self.assertEqual(validate_binding(binding("role", "textbox"), sources, {"trajectory:4"}),
                         "unknown_or_ambiguous_control")

    def test_post_state_change_and_causal_have_distinct_evidence_requirements(self):
        question = "Which storage option is selected after the change?"
        value = proposal("REVISE", "500GB", question)
        value["scope"].update(time="matched", time_requirement="post_state")
        result = self.validate(value, question)
        self.assertTrue(result["valid"], result)
        value["scope"]["time_requirement"] = "change"
        self.assertIn("missing_matching_before_after_observations", self.validate(value, question)["errors"])
        value["checks"][-1]["evidence"].append(citation("option '250GB', selected=True", sid="trajectory:3"))
        self.assertTrue(self.validate(value, question)["valid"])
        value["scope"]["time_requirement"] = "causal"
        self.assertIn("causal_action_alignment_unknown", self.validate(value, question)["errors"])
        value["scope"]["time_requirement"] = "change"
        self.catalog["sources"]["trajectory:3"]["identity"]["record_id"] = "another_device"
        self.assertIn("missing_matching_before_after_observations", self.validate(value, question)["errors"])

    def test_bounded_negative_requires_contradiction_and_full_control(self):
        question = "Which 1TB storage option is available?"
        value = proposal("REVISE", "No such option in this recorded Storage control.", question)
        self.assertIn("negative_claim_requires_premise_coverage", self.validate(value, question)["errors"])
        value["answer_kind"] = "premise_correction"
        self.assertIn("premise_correction_lacks_contradiction_or_coverage", self.validate(value, question)["errors"])
        value["checks"].append(check("control_kind", question,
            evidence=[citation("[4] combobox 'Storage' value='500GB', 2 items, expanded=True")],
            status="contradicted", bindings=[binding("role", "combobox")]))
        value["completeness"] = [{"source_id": "trajectory:4", "basis": "complete_control", "label": "Storage",
                                  "match_index": 0, "explanation": "Expanded list declares two items, both saved."}]
        self.assertTrue(self.validate(value, question)["valid"])
        # A negative candidate kept by the reviewer receives the same checks.
        value["decision"] = "KEEP"
        self.assertTrue(self.validate(value, question, value["answer"])["valid"])
        self.catalog["sources"]["trajectory:4"]["complete_saved_text"] = False
        self.assertIn("truncated_scope_cannot_establish_completeness", self.validate(value, question, value["answer"])["errors"])

    def test_format_correction_changes_only_count_representation(self):
        question = "How many controls are there in each form? Answer in English, separated by a semicolon."
        self.assertEqual(format_correction(question, "Explanation. \\boxed{3; 2}"), "three; two")
        for answer in ("001; 2", "3; 4; 5", "2026; 2", "$3; $2", "A", "UNKNOWN", "3.0; 2"):
            self.assertIsNone(format_correction(question, answer))
        self.assertIsNone(format_correction("What is the date in English?", "12"))
        value = {"decision": "REVISE", "reason": "Equivalent English count format.", "answer_kind": "format_only",
                 "answer": "three; two"}
        self.assertTrue(self.validate(value, question, "3; 2")["valid"])
        value["answer"] = "four; two"
        self.assertIn("format_revision_not_equivalent", self.validate(value, question, "3; 2")["errors"])

    def test_malformed_model_fields_do_not_crash_validator(self):
        mutations = [("decision", {}), ("answer_kind", []), ("scope", []), ("checks", {}),
                     ("completeness", "text"), ("lookups", {}), ("answer", []), ("reason", None)]
        for key, bad in mutations:
            with self.subTest(key=key):
                value = proposal()
                value[key] = bad
                self.assertFalse(self.validate(parse_review(json.dumps(value)))["valid"])
        for key in ("facet", "status", "question_quote", "evidence", "bindings"):
            value = proposal()
            value["checks"][1][key] = {"unexpected": []}
            self.assertFalse(self.validate(value)["valid"])

    def test_messages_preserve_original_sources_analysis_and_images_without_labels(self):
        row = prompt()
        original = copy.deepcopy(row)
        messages = build_review_messages(row, "\\boxed{A}", self.catalog)
        self.assertEqual(row, original)
        images = lambda ms: [p for m in ms if isinstance(m.get("content"), list)
                             for p in m["content"] if p.get("type") == "image_url"]
        self.assertEqual(images(messages), images(row["messages"]))
        raw = json.dumps(messages)
        self.assertIn("The selector offers 1TB.", raw)
        for item in row["memory_context"]:
            if item["type"] == "text":
                self.assertTrue(any(item["value"] in p.get("text", "") for m in messages
                                    if isinstance(m.get("content"), list) for p in m["content"]))
        for marker in ("answer_gold", "score_bool", "question_type", "is_abstention_problem", '"category"'):
            self.assertNotIn(marker, raw)


if __name__ == "__main__":
    unittest.main()
