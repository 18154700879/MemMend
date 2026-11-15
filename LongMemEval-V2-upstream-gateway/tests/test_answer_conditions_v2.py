from __future__ import annotations

import copy
import json
import unittest

from memory_modules.answer_conditions_v2 import (INSTRUCTIONS, _comparators, build_review_messages,
    condition_contract, normative_question, required_facets, search_facts, validate_review, validation_feedback)
from memory_modules.condition_evidence import build_index
from tests.condition_review_v2_fixtures import find_ref, proposal, source_catalog, state
from tests.review_fixtures import QUESTION, URL, catalog, prompt


class ConditionV2ProtocolTest(unittest.TestCase):
    def test_every_full_prompt_example_passes_the_same_validator(self):
        source = source_catalog(state("example:0", "[1] heading 'Developer Laptop'\n[2] combobox 'Storage' value='500GB'"))
        index = build_index(source, prefix="EX")
        examples = [json.loads(line) for line in INSTRUCTIONS.splitlines() if line.startswith('{"decision"')]
        self.assertEqual(len(examples), 4)
        for n, value in enumerate(examples):
            question = QUESTION if n < 2 else "What is this laptop's warranty date?"
            answer = "B" if n == 0 else "A"
            result = validate_review(value, source, question, answer, index)
            self.assertTrue(result["valid"], result)

    def test_keep_extra_answer_is_ignored_but_missing_revision_answer_is_located(self):
        source = catalog()
        value = proposal("KEEP")
        value["answer"] = "A"
        result = validate_review(value, source, QUESTION, "B")
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["ignored_fields"], ["answer"])
        value["decision"] = "REVISE"
        value.pop("answer")
        result = validate_review(value, source, QUESTION, "A")
        self.assertEqual(result["errors"], ["invalid_answer_fields"])
        self.assertEqual(result["issues"][0]["path"], "/answer")
        feedback = validation_feedback(value, result, source, QUESTION, build_index(source))
        self.assertIn("REVISE must include", feedback["rule"])

    def test_checks_are_fixed_and_no_quote_copy_is_requested(self):
        contract = condition_contract(QUESTION)
        self.assertEqual([c["id"] for c in contract["conditions"]], ["scope", "answer"])
        value = proposal("KEEP")
        value["checks"].append({"id": "count", "status": "supported", "refs": ["S3.O4"], "reason": "Irrelevant count."})
        result = validate_review(value, catalog(), QUESTION, "B")
        self.assertIn("condition_not_requested", result["errors"])
        value["checks"][-1] = copy.deepcopy(value["checks"][0])
        self.assertIn("duplicate_condition_id", validate_review(value, catalog(), QUESTION, "B")["errors"])

    def test_bad_reference_has_precise_path_without_missing_evidence_cascade(self):
        value = proposal()
        value["checks"][1]["refs"] = ["S3.O99999"]
        result = validate_review(value, catalog(), QUESTION, "A")
        self.assertEqual(result["errors"], ["unknown_citation_reference"])
        self.assertEqual(result["issues"][0]["path"], "/checks/1/refs/0")
        self.assertEqual(result["issues"][0]["check_id"], "answer")

    def test_reconstructed_evidence_has_original_control_and_quote(self):
        source = catalog()
        result = validate_review(proposal(), source, QUESTION, "A")
        evidence = result["resolved_checks"][1]["evidence"][0]
        self.assertEqual(evidence["source_id"], "trajectory:4")
        self.assertEqual(evidence["control_id"], "4")
        self.assertEqual(evidence["quote"], source["sources"]["trajectory:4"]["observation"][evidence["start"]:evidence["end"]])
        self.assertTrue(result["provenance_only"])

    def test_invalid_model_json_shapes_do_not_crash_validation(self):
        source = catalog()
        cases = [None, [], "KEEP", 0]
        bad_values = [None, [], {}, [None], [[], {}], "", 9, True]
        for key in ("decision", "answer_kind", "reason", "checks", "answer", "completeness", "lookups"):
            for item in bad_values:
                value = proposal()
                value[key] = item
                cases.append(value)
        for key in ("id", "status", "refs", "reason", "mode"):
            for item in bad_values:
                value = proposal()
                value["checks"][1][key] = item
                cases.append(value)
        for case in cases:
            with self.subTest(value=case):
                result = validate_review(case, source, QUESTION, "A")
                self.assertIsInstance(result["valid"], bool)
                self.assertIsInstance(result["issues"], list)

    def test_missing_control_property_is_unknown_and_wrong_form_cannot_supply_it(self):
        question = "Is the Owner field required on the Incident form?"
        source = source_catalog(state("incident:0", "[1] heading 'Incident'\n[a4] textbox 'Owner'"),
                                state("problem:0", "[1] heading 'Problem'\n[a4] textbox 'Owner', required=True"))
        index = build_index(source)
        value = proposal("KEEP", question=question, source=source, index=index)
        owner = find_ref(index, "textbox", sid="incident:0")
        for check in value["checks"]:
            check["refs"] = [owner]
        result = validate_review(value, source, question, "true", index)
        self.assertIn("control_property_unobserved", result["errors"])
        field_check = next(c for c in result["resolved_checks"] if c["id"] == "ui_required")
        self.assertEqual(field_check["observed_properties"], [])
        source["sources"]["incident:0"]["observation"] += ", required=False"
        result = validate_review(value, source, question, "false", build_index(source))
        self.assertTrue(result["valid"], result)
        props = next(c for c in result["resolved_checks"] if c["id"] == "ui_required")["observed_properties"]
        self.assertEqual([(p["source_id"], p["value"]) for p in props], [("incident:0", False)])

    def test_control_role_cannot_be_borrowed_from_same_id_on_other_form(self):
        question = "Which dropdown is visible on this form?"
        source = source_catalog(state("change:0", "[1] heading 'Change'\n[a538] LabelText 'Related Search'"),
                                state("problem:0", "[1] heading 'Problem'\n[a538] combobox 'Related Search'"))
        index = build_index(source)
        value = proposal("KEEP", question=question, source=source, index=index)
        for check in value["checks"]:
            check["refs"] = [find_ref(index, "a538", sid="change:0")]
        result = validate_review(value, source, question, "Related Search", index)
        self.assertIn("control_property_unobserved", result["errors"])

    def test_normative_rules_accept_task_while_ui_properties_require_observation(self):
        rule_question = "In our workflow, which field determines the allocated time span length?"
        source = source_catalog({"id": "t:task", "kind": "task", "trajectory_id": "t", "position": None,
            "task": "Allocate durations using risk. High: 3 days; Moderate: 2 days; Low: 1 day.", "complete_saved_text": False})
        index = build_index(source)
        self.assertTrue(normative_question(rule_question))
        value = {"decision": "KEEP", "reason": "The defined workflow states the duration rule.",
            "checks": [{"id": cid, "status": "supported", "refs": ["S1.T1"], "reason": "The task defines the duration rule."}
                       for cid in required_facets(rule_question)]}
        self.assertTrue(validate_review(value, source, rule_question, "Risk", index)["valid"])
        ui_question = "Which field is visible on the workflow form?"
        self.assertFalse(normative_question(ui_question))
        value["checks"] = [{"id": cid, "status": "supported", "refs": ["S1.T1"], "reason": "The task names a field."}
                           for cid in required_facets(ui_question)]
        self.assertIn("ui_answer_needs_observation", validate_review(value, source, ui_question, "Risk", index)["errors"])

    def test_nonadjacent_same_record_change_allowed_but_different_record_rejected(self):
        question = 'After the State changes from "Assess" to "Closed", which field replaces Impact?'
        source = source_catalog(state("t:20", "[1] heading 'Problem'\n[2] combobox 'State' value='Assess'"),
                                state("t:47", "[1] heading 'Problem'\n[2] combobox 'State' value='Closed'"))
        index = build_index(source)
        value = proposal("KEEP", question=question, source=source, index=index)
        pair = [find_ref(index, "combobox", sid=sid) for sid in source["sources"]]
        next(c for c in value["checks"] if c["id"] == "time")["refs"] = pair
        result = validate_review(value, source, question, "Closure code", index)
        self.assertTrue(result["valid"], result)
        source["sources"]["t:47"]["identity"]["record_id"] = "different"
        result = validate_review(value, source, question, "Closure code", index)
        self.assertIn("missing_matching_before_after_observations", result["errors"])

    def test_causality_still_needs_action_alignment(self):
        question = "After the State changes from Assess to Closed, what caused the field change?"
        source = source_catalog(state("t:20", "[1] heading 'Problem'\n[2] combobox 'State' value='Assess'"),
                                state("t:21", "[1] heading 'Problem'\n[2] combobox 'State' value='Closed'"))
        index = build_index(source)
        value = proposal("KEEP", question=question, source=source, index=index)
        next(c for c in value["checks"] if c["id"] == "time")["refs"] = [find_ref(index, "combobox", sid=s) for s in source["sources"]]
        self.assertIn("causal_action_alignment_unknown", validate_review(value, source, question, "The update", index)["errors"])

    def test_negative_answer_requires_cited_bounded_coverage(self):
        source = catalog()
        question = "Which alternate storage selector is available on the form?"
        value = proposal("REVISE", answer="No such selector is available.", question=question)
        result = validate_review(value, source, question, "A")
        self.assertIn("premise_correction_lacks_contradiction_or_coverage", result["errors"])
        value["checks"].append({"id": "premise", "status": "contradicted", "refs": ["S3.O4"],
                                "reason": "The observed complete storage control has only these alternatives."})
        value["completeness"] = [{"refs": ["S3.O4"], "basis": "complete_control", "reason": "Expanded control with two recorded options."}]
        self.assertTrue(validate_review(value, source, question, "A")["valid"])
        source["sources"]["trajectory:4"]["complete_saved_text"] = False
        self.assertIn("truncated_scope_cannot_establish_completeness", validate_review(value, source, question, "A")["errors"])

    def test_prompt_metadata_does_not_leak_benchmark_labels(self):
        row = prompt()
        row.update(answer_gold="GOLD_SENTINEL", score_bool=True, is_abstention_problem=True, category="LABEL_SENTINEL")
        row["question_item"]["answer"] = "NESTED_GOLD_SENTINEL"
        text = json.dumps(build_review_messages(row, "A", catalog(row)))
        for sentinel in ("GOLD_SENTINEL", "LABEL_SENTINEL", "NESTED_GOLD_SENTINEL"):
            self.assertNotIn(sentinel, text)


class ConditionV2SearchTest(unittest.TestCase):
    QUESTION = 'In the Hardware list header search on "Assigned to", results still include other employees. What is the explanation?'

    def fixture(self, query="GOTOassigned_to.name>=Morgan+Wells", extra_sources=()):
        tree = "[1] RootWebArea 'Hardware list'\n[2] searchbox 'Search' value='Morgan Wells'\n[3] gridcell 'Showing rows 1 to 20 of 300'\n[4] gridcell 'Taylor Smith'"
        source = source_catalog(state("search:8", tree, url="https://instance.test/alm_hardware_list.do?sysparm_query=" + query), *extra_sources)
        index = build_index(source)
        value = proposal("KEEP", question=self.QUESTION, source=source, index=index)
        for check in value["checks"]:
            check["refs"] = [find_ref(index, "RootWebArea" if check["id"] == "scope" else "searchbox", sid="search:8")]
            if check["id"] == "search_comparator":
                check["refs"] = [find_ref(index, "sysparm_query", sid="search:8", field="url")]
            elif check["id"] == "search_results":
                check["refs"] = [find_ref(index, "Showing rows", sid="search:8")]
        return source, index, value

    def test_range_operator_and_other_results_block_enter_only_candidate(self):
        source, index, value = self.fixture()
        self.assertIn("search_comparator", required_facets(self.QUESTION))
        result = validate_review(value, source, self.QUESTION, "Press Enter", index)
        self.assertEqual(result["errors"], ["enter_does_not_resolve_observed_range_search"])
        facts = search_facts(source, index)
        self.assertTrue(any(f["observed_operator"] == ">=" and f["search_field"] == "assigned_to.name" for f in facts))
        value.update(decision="REVISE", answer="The applied Assigned to condition is a range (>=), so later names also match.")
        self.assertTrue(validate_review(value, source, self.QUESTION, "Press Enter", index)["valid"])

    def test_unrelated_range_filters_and_other_lists_do_not_trigger_guard(self):
        other = state("unrelated:9", "[1] gridcell 'Showing rows 1 to 20 of 300'",
                      url="https://elsewhere.test/alm_hardware_list.do?sysparm_query=GOTOassigned_to.name>=Morgan")
        source, index, value = self.fixture("assigned_to.name=Morgan^purchase_date>=2025-01-01", (other,))
        result = validate_review(value, source, self.QUESTION, "Press Enter", index)
        self.assertTrue(result["valid"], result)

    def test_later_equality_query_supersedes_old_range(self):
        older = state("search:2", "[1] searchbox 'Search' value='Morgan'",
                      url="https://instance.test/alm_hardware_list.do?sysparm_query=GOTOassigned_to.name>=Morgan")
        source, index, value = self.fixture("assigned_to.name=Morgan", (older,))
        result = validate_review(value, source, self.QUESTION, "Press Enter", index)
        self.assertTrue(result["valid"], result)

    def test_encoded_query_retains_individual_fields_and_operators(self):
        value = "https://instance.test/target/alm_hardware_list.do%3Fsysparm_query%3DGOTOassigned_to.name%253e%253dMorgan%26sysparm_first_row%3D1"
        self.assertEqual(_comparators(value), [("assigned_to.name", ">=")])
        self.assertEqual(_comparators("https://x.test/a.do?sysparm_query=owner.name=Ana^purchase_date>=2025"),
                         [("owner.name", "="), ("purchase_date", ">=")])

    def test_comparator_and_results_cannot_be_certified_by_search_input_only(self):
        source, index, value = self.fixture()
        for check in value["checks"]:
            if check["id"] in {"search_comparator", "search_results"}:
                check["refs"] = [find_ref(index, "searchbox")]
        result = validate_review(value, source, self.QUESTION, "Use equality", index)
        self.assertIn("search_comparator_unobserved", result["errors"])
        self.assertIn("search_results_unobserved", result["errors"])


if __name__ == "__main__":
    unittest.main()
