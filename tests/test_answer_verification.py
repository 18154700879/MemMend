from __future__ import annotations

import copy
import json
import unittest

from memory_modules.answer_verification import (build_review_messages, build_source_catalog, lookup_saved_evidence,
    parse_review, review_reasons, validate_review, validation_feedback, validation_repair_lookups)
from tests.review_fixtures import QUESTION, TREE, catalog, need_evidence, prompt, revise


class SourceCatalogTest(unittest.TestCase):
    def test_uses_span_positions_not_displayed_labels_and_separates_task_from_execution(self):
        sources = catalog()["sources"]
        self.assertEqual(set(sources), {"trajectory:task", "trajectory:3", "trajectory:4"})
        self.assertEqual(sources["trajectory:3"]["displayed_state_index"], 20)
        self.assertEqual(sources["trajectory:4"]["identity"]["record_id"], "device")
        self.assertEqual(sources["trajectory:4"]["identity"]["route"], "sc_cat_item.do")
        self.assertNotIn("fill(", sources["trajectory:task"]["task"])
        self.assertNotIn("1TB", json.dumps(sources))

    def test_invalid_span_membership_and_state_counts_cannot_create_state_sources(self):
        row = prompt()
        sources = build_source_catalog(row["memory_context"], haystack_ids=["different"])
        self.assertFalse(sources["sources"])
        row["memory_context"][0]["value"] = row["memory_context"][0]["value"].replace("states 3-4", "states 3-5")
        self.assertFalse(any(s["kind"] == "state" for s in catalog(row)["sources"].values()))

    def test_conflicting_duplicate_source_is_not_citable(self):
        row = prompt()
        duplicate = copy.deepcopy(row["memory_context"][:3])
        duplicate[2]["value"] = duplicate[2]["value"].replace("500GB", "2TB")
        row["memory_context"].extend(duplicate)
        result = catalog(row)
        self.assertNotIn("trajectory:4", result["sources"])
        self.assertIn("conflicting_source:trajectory:4", result["warnings"])

    def test_preserves_all_original_text_images_and_candidate_without_metadata_leakage(self):
        row = prompt()
        original = copy.deepcopy(row)
        messages = build_review_messages(row, "candidate", catalog(row))
        self.assertEqual(row, original)
        old_parts, new_parts = row["messages"][1]["content"], messages[1]["content"]
        for old, new in zip(old_parts, new_parts):
            if old["type"] == "image_url":
                self.assertEqual(old, new)
            else:
                self.assertIn(old["text"], new["text"])
        row.update(answer_gold="SECRET_GOLD", category="SECRET_CATEGORY", question_id="secret-abs",
                   score_bool=True, question_type="errors-gotchas")
        self.assertEqual(messages, build_review_messages(row, "candidate", catalog(row)))
        self.assertNotIn("SECRET_", json.dumps(messages))
        self.assertIn("UNVERIFIED RETRIEVAL ANALYSIS", json.dumps(messages))

    def test_missing_message_mapping_fails_closed(self):
        row = prompt()
        row["messages"][1]["content"].pop(1)
        with self.assertRaisesRegex(ValueError, "saved_messages"):
            build_review_messages(row, "candidate", catalog(row))

    def test_reader_instructions_are_archived_and_catalog_names_the_real_citable_fields(self):
        row = prompt()
        row["messages"].insert(1, {"role": "developer", "content": "Archived instruction: output prose, not JSON."})
        original = copy.deepcopy(row)
        messages = build_review_messages(row, "candidate", catalog(row))
        active = [m for m in messages if m["role"] in {"system", "developer"}]
        self.assertEqual(len(active), 1)
        self.assertIn("Your output is ONE JSON object", active[0]["content"])
        self.assertNotIn("Archived instruction", active[0]["content"])
        payload = json.loads(messages[-1]["content"].split("\n", 1)[1])
        self.assertEqual(payload["archived_reader_instructions_not_active"], row["messages"][:2])
        state = next(s for s in payload["source_catalog"] if s["kind"] == "state")
        self.assertEqual(state["citable_fields"], ["observation", "url", "action"])
        self.assertIn("page_titles", state["navigation_metadata_only"])
        self.assertNotIn("page_titles", state["citable_fields"])
        self.assertEqual(row, original)

    def test_analysis_that_contains_state_like_text_stays_uncitable(self):
        row = prompt()
        row["memory_context"][-1]["value"] += "\n" + row["memory_context"][2]["value"].replace("500GB", "1TB")
        self.assertNotIn("1TB", json.dumps(catalog(row)["sources"]))


class ProposalValidationTest(unittest.TestCase):
    def test_keep_accepts_known_metadata_without_validating_or_applying_its_contents(self):
        proposal = revise("A different answer that MUST be ignored")
        proposal["decision"] = "KEEP"
        proposal["checks"][0]["evidence"][0]["source_id"] = "nonexistent:0"
        proposal["scope"] = {"entity": "mismatched"}
        original = copy.deepcopy(proposal)
        result = validate_review(proposal, catalog(), QUESTION)
        self.assertTrue(result["valid"])
        self.assertEqual(result["cited_sources"], [])
        self.assertEqual(result["ignored_fields"], ["answer", "answer_kind", "checks", "completeness", "lookups", "scope"])
        self.assertEqual(proposal, original)
        proposal["confidence"] = 0.9
        self.assertFalse(validate_review(proposal, catalog(), QUESTION)["valid"])

    def test_aliases_preserve_exact_quote_checks_and_do_not_mutate_proposals(self):
        proposal = revise()
        proposal["checks"][0]["evidence"][0]["field"] = "AXTree"
        proposal["checks"][0]["evidence"].append({"source_id": "trajectory:4", "field": "URL",
                                                "quote": catalog()["sources"]["trajectory:4"]["url"]})
        original = copy.deepcopy(proposal)
        result = validate_review(proposal, catalog(), QUESTION)
        self.assertTrue(result["valid"])
        self.assertEqual([a["to"] for a in result["citation_field_aliases"]], ["observation", "url"])
        self.assertEqual(proposal, original)
        for quote in ("The Storage field has 500GB selected.",
                      "RootWebArea 'Developer Laptop (Mac)'\noption '500GB', selected=True",
                      "combobox 'Storage' ... option '500GB', selected=True"):
            proposal["checks"][0]["evidence"][0]["quote"] = quote
            self.assertIn("quote_not_in_source", validate_review(proposal, catalog(), QUESTION)["errors"])

    def test_invalid_fields_are_distinguished_from_unknown_sources(self):
        proposal = revise()
        citation = proposal["checks"][0]["evidence"][0]
        citation["field"] = "page_titles"
        result = validate_review(proposal, catalog(), QUESTION)
        self.assertIn("invalid_citation_field", result["errors"])
        self.assertNotIn("unknown_citation_source", result["errors"])
        citation["source_id"] = "missing:4"
        self.assertIn("unknown_citation_source", validate_review(proposal, catalog(), QUESTION)["errors"])
        citation.update(source_id="trajectory:task", field="observation")
        self.assertIn("citation_field_not_in_source", validate_review(proposal, catalog(), QUESTION)["errors"])

    def test_page_identity_does_not_prove_an_optional_software_action(self):
        row = prompt()
        row["memory_context"][2]["value"] += ("  [8] group 'Optional Software'\n"
            "    [9] heading 'Optional Software'\n    [10] checkbox 'Photo Editor', clickable, checked='false'\n")
        sources = catalog(row)
        question = "I need to order this device with Photo Editor. What one action should I take?"
        proposal = revise("Select Photo Editor under Optional Software on the Developer Laptop (Mac) page.")
        citation = proposal["checks"][0]["evidence"][0]
        citation.update(field="page_titles", quote='["Developer Laptop (Mac)"]')
        self.assertIn("invalid_citation_field", validate_review(proposal, sources, question)["errors"])
        citation.update(field="observation", quote="RootWebArea 'Developer Laptop (Mac)'")
        self.assertIn("identity_only_observation_support", validate_review(proposal, sources, question)["errors"])
        proposal["checks"].append({"condition": "Selectable Photo Editor under Optional Software", "status": "supported",
            "evidence": [{"source_id": "trajectory:4", "field": "observation",
                "quote": "[8] group 'Optional Software'\n    [9] heading 'Optional Software'\n    [10] checkbox 'Photo Editor', clickable, checked='false'"}]})
        self.assertTrue(validate_review(proposal, sources, question)["valid"])

    def test_missing_final_answer_is_not_invented_and_observed_pair_needs_both_sources(self):
        proposal = revise()
        proposal.pop("answer")
        self.assertIn("invalid_answer_fields", validate_review(proposal, catalog(), QUESTION)["errors"])
        self.assertNotIn("answer", proposal)
        proposal.update(answer="The requested option is absent from this recorded control.", answer_kind="premise_correction")
        proposal["checks"][0]["status"] = "contradicted"
        proposal["completeness"] = [{"source_id": "trajectory:4", "basis": "observed_pair", "explanation": "Compare snapshots."}]
        self.assertIn("invalid_observed_pair", validate_review(proposal, catalog(), QUESTION)["errors"])

    def test_accepts_cited_revision_and_rejects_summary_quotes_or_wrong_ids(self):
        proposal = revise()
        self.assertTrue(validate_review(proposal, catalog(), QUESTION)["valid"])
        citation = proposal["checks"][0]["evidence"][0]
        citation["quote"] = "The selector offers 1TB."
        self.assertIn("quote_not_in_source", validate_review(proposal, catalog(), QUESTION)["errors"])
        citation["source_id"] = "trajectory:21"
        self.assertIn("unknown_citation_source", validate_review(proposal, catalog(), QUESTION)["errors"])

    def test_task_only_supports_intended_steps_not_observed_ui_or_success(self):
        proposal = revise("Create user profile, order device, create hardware profile")
        proposal["scope"]["source_ids"] = ["trajectory:task"]
        proposal["checks"][0]["evidence"] = [{"source_id": "trajectory:task", "field": "task",
            "quote": "Create user profile -> Order device -> Create hardware profile."}]
        self.assertTrue(validate_review(proposal, catalog(), "What is the onboarding sequence of major steps?")["valid"])
        for question in ("Which fields does the onboarding form contain?", "Which steps actually succeeded in the onboarding run?"):
            self.assertIn("no_observation_support", validate_review(proposal, catalog(), question)["errors"])

    def test_premise_correction_needs_contradiction_and_scope_coverage(self):
        proposal = revise("The requested 1TB option is not available; the recorded options are 250GB and 500GB.")
        proposal["answer_kind"] = "premise_correction"
        result = validate_review(proposal, catalog(), "Which option offers 1TB?")
        self.assertIn("premise_correction_lacks_contradiction_or_coverage", result["errors"])
        proposal["checks"][0]["status"] = "contradicted"
        proposal["completeness"] = [{"source_id": "trajectory:4", "basis": "complete_control", "label": "Storage",
                                    "match_index": 0, "explanation": "Expanded set declares exactly two options."}]
        self.assertTrue(validate_review(proposal, catalog(), "Which option offers 1TB?")["valid"])
        for replace in (("expanded=True", "expanded=False"), ("2 items", "3 items")):
            row = prompt()
            row["memory_context"][2]["value"] = row["memory_context"][2]["value"].replace(*replace)
            self.assertIn("control_set_not_demonstrably_complete", validate_review(proposal, catalog(row), QUESTION)["errors"])
        row = prompt()
        row["memory_context_was_truncated"] = True
        self.assertIn("truncated_scope_cannot_establish_completeness", validate_review(proposal, catalog(row), QUESTION)["errors"])

    def test_before_after_requires_observed_adjacent_same_object_states(self):
        proposal = revise()
        question = "After switching the storage selector, which value is selected?"
        self.assertIn("missing_matching_before_after_observations", validate_review(proposal, catalog(), question)["errors"])
        proposal["scope"]["time"] = "matched"
        proposal["scope"]["source_ids"].append("trajectory:3")
        proposal["checks"][0]["evidence"].append({"source_id": "trajectory:3", "field": "observation", "quote": "value='250GB'"})
        self.assertTrue(validate_review(proposal, catalog(), question)["valid"])
        row = prompt()
        row["memory_context"][1]["value"] = row["memory_context"][1]["value"].replace("sys_id%3Ddevice", "sys_id%3Dother")
        self.assertIn("missing_matching_before_after_observations", validate_review(proposal, catalog(row), question)["errors"])

    def test_unknown_identity_does_not_establish_a_temporal_match(self):
        proposal = revise()
        proposal["scope"]["time"] = "matched"
        proposal["checks"][0]["evidence"].append({"source_id": "trajectory:3", "field": "observation", "quote": "value='250GB'"})
        sources = catalog()
        for source in sources["sources"].values():
            if source["kind"] == "state":
                source["identity"] = {"host": "", "route": "", "record_id": None, "page_titles": []}
        self.assertIn("missing_matching_before_after_observations", validate_review(proposal, sources, "After switching, what changed?")["errors"])

    def test_requested_formats_and_unknown_are_checked(self):
        for answer, question, error in (("C", QUESTION, "invalid_choice_format"),
                ("3; 2", "How many? Answer in English separated by a semicolon.", "invalid_english_pair_format"),
                ("2", "How many icons? Answer in English.", "invalid_english_number_format"),
                ("UNKNOWN.", "Which field?", "revision_cannot_replace_answer_with_unknown")):
            self.assertIn(error, validate_review(revise(answer), catalog(), question)["errors"])
        self.assertTrue(validate_review(revise("three; two"), catalog(), "How many? Answer in English separated by a semicolon.")["valid"])

    def test_clear_named_page_mismatch_is_rejected(self):
        self.assertIn("named_subject_not_in_cited_page_titles", validate_review(revise(), catalog(),
                      "Which option is selected on the `Creative Cloud` page?")["errors"])

    def test_generic_navigation_title_is_unknown_rather_than_a_conflicting_form(self):
        row = prompt()
        text = row["memory_context"][2]["value"].replace("RootWebArea 'Developer Laptop (Mac)'",
            "RootWebArea 'Classic | Unified Navigation App | ServiceNow'")
        row["memory_context"][2]["value"] = text
        question = "Which option is selected on the `Developer Laptop (Mac)` page?"
        self.assertIn("named_subject_scope_not_observed", validate_review(revise(), catalog(row), question)["errors"])
        row["memory_context"][2]["value"] += "  [12] heading 'Developer Laptop (Mac)'\n"
        self.assertTrue(validate_review(revise(), catalog(row), question)["valid"])

    def test_malformed_json_values_are_rejected_without_type_errors(self):
        paths = [("decision",), ("answer_kind",), ("scope", "time"), ("checks", 0, "status"),
                 ("checks", 0, "evidence", 0, "field"), ("checks", 0, "evidence", 0, "source_id")]
        for path in paths:
            for value in (None, [], {}, True, 17):
                proposal = revise()
                parent = proposal
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                with self.subTest(path=path, value=value):
                    self.assertFalse(validate_review(proposal, catalog(), QUESTION)["valid"])
        for value in (None, [], "REVISE"):
            self.assertFalse(validate_review(value, catalog(), QUESTION)["valid"])

    def test_parser_rejects_extra_text_duplicate_keys_and_unknown_fields(self):
        self.assertEqual(parse_review('```json\n{"decision":"KEEP","reason":"supported"}\n```')["decision"], "KEEP")
        for text in ('prefix {"decision":"KEEP"}', '{"decision":"KEEP","decision":"REVISE"}',
                     '{"decision":"KEEP","confidence":0.99}', '{"decision":"KEEP","reason":NaN}',
                     '{"decision":"KEEP","reason":"Set state to "Done"."}'):
            with self.assertRaises(ValueError):
                parse_review(text)


class ValidationRepairTest(unittest.TestCase):
    def test_feedback_is_actionable_but_never_supplies_a_replacement_answer(self):
        proposal = revise()
        proposal["checks"][0]["evidence"][0]["field"] = "page_titles"
        validation = validate_review(proposal, catalog(), QUESTION)
        feedback = validation_feedback(proposal, validation, catalog())
        self.assertIn("invalid_citation_field", feedback["errors"])
        self.assertIn("actual title AND relevant control", json.dumps(feedback))
        self.assertNotIn("answer", feedback)
        self.assertNotIn("answer_gold", feedback)
        self.assertEqual(proposal["checks"][0]["evidence"][0]["field"], "page_titles")

    def test_repair_excerpts_use_only_known_cited_states_and_one_bounded_batch(self):
        sources = catalog()
        for number in range(5, 11):
            state = copy.deepcopy(sources["sources"]["trajectory:4"])
            state.update(id=f"trajectory:{number}", position=number)
            sources["sources"][state["id"]] = state
        proposal = revise()
        proposal["scope"]["source_ids"] = [None, [], "missing:1", "trajectory:task", "trajectory:4",
                                              "trajectory:4", "trajectory:5", "trajectory:6", "trajectory:7", "trajectory:8"]
        requests = validation_repair_lookups(proposal, sources)
        self.assertEqual([r["source_id"] for r in requests], [f"trajectory:{n}" for n in range(4, 8)])
        self.assertTrue(all(not r["neighbors"] for r in requests))
        lookup = lookup_saved_evidence(requests, sources, max_chars=120)
        self.assertEqual(lookup["remaining_char_budget"], 0)
        self.assertFalse(lookup["results"][0]["complete_saved_scope"])
        self.assertEqual(validation_repair_lookups(None, sources), [])


class SavedLookupTest(unittest.TestCase):
    def test_lookup_reads_control_and_only_saved_neighbors_with_bounded_text(self):
        proposal = need_evidence()
        self.assertTrue(validate_review(proposal, catalog(), QUESTION)["valid"])
        result = lookup_saved_evidence(proposal["lookups"], catalog(), max_chars=120)
        entry = result["results"][0]
        self.assertFalse(entry["complete_saved_scope"])
        self.assertEqual(entry["neighbors"][1]["status"], "not_in_saved_memory")
        self.assertEqual(result["remaining_char_budget"], 0)
        self.assertEqual(result["additional_lookup_batches_allowed"], 0)

    def test_duplicate_control_names_are_selected_explicitly(self):
        row = prompt()
        row["memory_context"][2]["value"] += "  [10] dialog 'Other dialog'\n    [11] combobox 'Storage', expanded=False\n"
        lookup = need_evidence()["lookups"]
        lookup[0]["match_index"] = 1
        result = lookup_saved_evidence(lookup, catalog(row))["results"][0]
        self.assertEqual(result["match_count"], 2)
        self.assertEqual(result["selected_match_index"], 1)
        self.assertIn("Other dialog", json.dumps(result["ancestors"]))
        self.assertNotIn("500GB", result["text"])
        lookup[0]["match_index"] = 2
        self.assertEqual(lookup_saved_evidence(lookup, catalog(row))["results"][0]["status"], "match_index_out_of_range")

    def test_rejects_unbounded_or_non_source_lookup(self):
        proposal = need_evidence()
        proposal["lookups"] *= 5
        self.assertFalse(validate_review(proposal, catalog(), QUESTION)["valid"])
        with self.assertRaises(ValueError):
            lookup_saved_evidence(proposal["lookups"], catalog())
        proposal = need_evidence()
        proposal["lookups"][0]["source_id"] = "trajectory:task"
        self.assertFalse(validate_review(proposal, catalog(), QUESTION)["valid"])


if __name__ == "__main__":
    unittest.main()
