"""Synthetic B1 provenance, bounded-negative and malformed-output regressions."""
from __future__ import annotations

import copy
import hashlib
import json
import unittest

from memory_modules import web_evidence_review as review
from memory_modules.condition_evidence import build_index


def source(sid, text, *, complete=True, url="https://example.test/settings"):
    trajectory, position = sid.rsplit(":", 1)
    return {"id": sid, "kind": "state", "trajectory_id": trajectory, "position": int(position),
            "observation": text, "observation_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "url": url, "action": "noop()", "complete_saved_text": complete}


def catalog(*sources):
    return {"sources": {s["id"]: s for s in sources}, "context_truncated": False}


class WebEvidenceReviewTest(unittest.TestCase):
    def setUp(self):
        self.question = "What is the field name in the Preferences dialog?"
        self.catalog = catalog(source("trace:0", """[1] RootWebArea 'Console'
  [2] dialog 'Preferences'
    [3] LabelText ''
      [4] StaticText 'Summary'
    [5] StaticText 'Task completed'
    [6] textbox 'Owner', value='Mira'
    [7] textbox 'Optional note'
    [8] checkbox 'Notifications', checked=False
"""))
        self.index = build_index(self.catalog)

    def ref(self, text, sid=None, field="observation"):
        return next(ref for ref, unit in self.index["units"].items()
                    if text in unit["text"] and unit["field"] == field
                    and (sid is None or unit["source_id"] == sid))

    def load(self, *sources):
        self.catalog = catalog(*sources)
        self.index = build_index(self.catalog)

    def prop(self, ref, value, property="name", **extra):
        return {"kind": "property", "ref": ref, "property": property, "value": value, **extra}

    def check(self, cid, bindings=(), *, status="supported", refs=None, **extra):
        refs = refs if refs is not None else list(dict.fromkeys(
            r for binding in bindings for r in review._binding_refs(binding)))
        return {"id": cid, "status": status, "reason": "Inspect the requested observed component.",
                "refs": refs, "bindings": list(bindings), **extra}

    def answer(self, answer="Summary", question=None, *, fact=None, scope=None):
        question = question or self.question
        fact = fact or self.prop(self.ref("StaticText 'Summary'"), "Summary")
        scope = scope or self.prop(self.ref("dialog 'Preferences'"), "Preferences")
        return {"decision": "ANSWER", "answer": answer, "answer_kind": "direct",
                "checks": [self.check("scope", [scope]), self.check("premise", [fact]),
                           self.check("answer", [fact])]}

    def validate(self, value, question=None):
        return review.validate_assessment(value, self.catalog, question or self.question, self.index)

    def assert_valid(self, value, question=None):
        result = self.validate(value, question)
        self.assertTrue(result["valid"], result["issues"])
        return result

    def assert_error(self, value, error, question=None):
        result = self.validate(value, question)
        self.assertFalse(result["valid"])
        self.assertIn(error, result["errors"], result["issues"])
        return result

    def correction(self, question, proof, answer, scope):
        return {"decision": "ANSWER", "answer_kind": "premise_correction", "answer": answer,
                "checks": [self.check("scope", [scope]), self.check("premise", [proof], status="contradicted"),
                           self.check("answer", [proof])]}

    def test_protocol_is_independent_and_has_explicit_required_premise(self):
        self.assertEqual(review.METHOD, "saved_web_evidence_review_b1")
        self.assertEqual(review.required_facets(self.question), ["scope", "premise", "answer"])
        self.assertEqual(review.condition_contract(self.question)["required_facets"], review.required_facets(self.question))
        self.assertNotIn("candidate_answer", review.INSTRUCTIONS)
        self.assert_valid(self.answer())

    def test_legal_ref_does_not_support_false_name_or_date(self):
        value = self.answer("Invented")
        value["checks"][-1]["bindings"][0]["value"] = "Invented"
        self.assert_error(value, "property_value_mismatch")
        value = self.answer("Summary on 2037-04-22")
        self.assert_error(value, "answer_fact_not_bound")

    def test_answer_must_match_bound_short_name_even_with_legal_binding(self):
        self.assert_error(self.answer("Invented"), "answer_fact_not_bound")
        self.assert_valid(self.answer("The field is Summary"))

    def test_labeltext_is_a_valid_observed_role(self):
        fact = self.prop(self.ref("LabelText"), "LabelText", "role")
        self.assert_valid(self.answer("LabelText", fact=fact))

    def test_missing_value_and_boolean_are_unknown(self):
        missing = self.prop(self.ref("textbox 'Optional note'"), "", "value")
        self.assert_error(self.answer("empty", fact=missing), "property_unobserved")
        missing = self.prop(self.ref("textbox 'Owner'"), False, "required")
        self.assert_error(self.answer("no", fact=missing), "property_unobserved")
        explicit = self.prop(self.ref("checkbox 'Notifications'"), False, "checked")
        self.assert_valid(self.answer("no", fact=explicit), "Are Notifications checked in Preferences?")

    def test_explicit_value_empty_is_observed(self):
        self.catalog["sources"]["trace:0"]["observation"] += "    [9] textbox 'Empty', value=''\n"
        self.index = build_index(self.catalog)
        fact = self.prop(self.ref("textbox 'Empty'"), "", "value")
        self.assert_valid(self.answer("empty", fact=fact))

    def test_actions_dropdown_background_does_not_force_control_kind(self):
        question = "After opening Preferences using the Actions dropdown, what field name is in the task details?"
        self.assertNotIn("property", review.required_facets(question))
        value = self.answer(question=question)
        value["checks"].append(self.check("time", [self.prop(self.ref("StaticText 'Summary'"), "Summary")]))
        self.assert_valid(value, question)

    def test_same_observation_can_support_post_state_but_title_cannot(self):
        question = "After opening Preferences, what is the field name?"
        value = self.answer(question=question)
        value["checks"].append(self.check("time", [self.prop(self.ref("StaticText 'Summary'"), "Summary")]))
        self.assert_valid(value, question)
        value["checks"][-1] = self.check("time", [self.prop(self.ref("RootWebArea"), "Console")])
        self.assert_error(value, "condition_binding_required", question)

    def test_search_terms_header_position_needs_no_search_comparator(self):
        question = "In Search Terms, which metric column is between Store and Results?"
        self.load(source("grid:0", """[1] RootWebArea 'Search Terms'
  [2] table 'Search Terms'
    [3] row ''
      [4] columnheader 'Query'
      [5] columnheader 'Store'
      [6] columnheader 'Results'
      [7] columnheader 'Uses'
"""))
        self.assertEqual(review.required_facets(question), ["scope", "premise", "answer", "order"])
        proof = {"kind": "order", "parent": self.ref("row ''"), "left": self.ref("columnheader 'Store'"),
                 "right": self.ref("columnheader 'Results'"), "relation": "adjacent"}
        value = self.correction(question, proof, "None", self.prop(self.ref("table 'Search Terms'"), "Search Terms"))
        value["checks"].append(self.check("order", [proof]))
        self.assert_valid(value, question)
        value["checks"][1]["bindings"][0]["right"] = self.ref("columnheader 'Uses'")
        value["checks"][1]["refs"].append(self.ref("columnheader 'Uses'"))
        self.assert_error(value, "order_not_adjacent", question)

    def test_single_tab_proves_no_tab_below_it(self):
        question = "After View, which tab is below General?"
        self.load(source("tabs:0", """[1] RootWebArea 'View'
  [2] tablist ''
    [3] tab 'General', expanded=True, selected=True
      [4] link 'General'
  [5] contentinfo 'Footer'
"""))
        proof = {"kind": "order", "parent": self.ref("tablist"), "left": self.ref("tab 'General'"), "relation": "last"}
        value = self.correction(question, proof, "None", self.prop(self.ref("RootWebArea"), "View"))
        value["checks"].append(self.check("order", [proof]))
        value["checks"].append(self.check("time", [self.prop(self.ref("tab 'General'"), "General")]))
        self.assert_valid(value, question)

    def test_navigation_tabs_can_be_links_or_radios(self):
        self.load(source("navigation:0", """[1] RootWebArea 'Preferences'
  [2] navigation 'Settings'
    [3] link 'General'
    [4] radio 'Details'
"""))
        for needle, answer in (("link 'General'", "General"), ("radio 'Details'", "Details")):
            self.assert_valid(self.answer(answer, fact=self.prop(self.ref(needle), answer),
                                          scope=self.prop(self.ref("navigation"), "Settings")))
        question = "Is the Details tab in Settings?"
        proof = {"kind": "absence", "parent": self.ref("navigation"), "roles": ["tab"], "name": "Details"}
        value = self.correction(question, proof, "No Details tab", self.prop(self.ref("navigation"), "Settings"))
        self.assert_error(value, "coverage_omits_navigation_roles", question)

    def menu_case(self, *, complete=True, closed=False, paginated=False):
        question = "How many clicks occurred in Past 12 hours?"
        self.load(source("menu:0", """[1] RootWebArea 'Statistics'
  [2] button 'Period', expanded=%s
    [3] list ''
      [4] link 'Past 24 hours'
      [5] link 'Past week'
      [6] link 'All time'
%s""" % ("False" if closed else "True", "      [7] button 'Next page'\n" if paginated else ""), complete=complete))
        proof = {"kind": "absence", "parent": self.ref("list ''"), "roles": ["link"], "name": "Past 12 hours"}
        value = self.correction(question, proof, "Past 12 hours is not available", self.prop(self.ref("RootWebArea"), "Statistics"))
        for cid in ("count", "time"):
            value["checks"].append(self.check(cid, status="unresolved", refs=[proof["parent"]],
                depends_on={"id": "premise", "question_quote": "Past 12 hours"}))
        return question, value

    def test_proven_missing_period_only_exempts_dependent_count_and_time(self):
        question, value = self.menu_case()
        result = self.assert_valid(value, question)
        self.assertEqual(result["unresolved_facets"], [])
        self.assertEqual([c["effective_status"] for c in result["resolved_checks"] if c["id"] in {"count", "time"}],
                         ["inapplicable", "inapplicable"])
        value["checks"][-1]["depends_on"]["question_quote"] = "How many clicks"
        self.assert_error(value, "invalid_condition_dependency", question)

    def test_premise_cannot_bypass_scope_or_unrelated_comparison(self):
        question, value = self.menu_case()
        value["checks"][0] = self.check("scope", status="unresolved", refs=[self.ref("list ''")],
            depends_on={"id": "premise", "question_quote": "Past 12 hours"})
        self.assert_error(value, "invalid_condition_dependency", question)
        question, value = self.menu_case()
        value["checks"].append(self.check("comparison", status="unresolved", refs=[self.ref("list ''")],
            depends_on={"id": "premise", "question_quote": "Past 12 hours"}))
        self.assert_error(value, "invalid_condition_dependency", question)

    def test_closed_menu_complete_page_and_pagination_cannot_prove_absence(self):
        for kwargs, error in (({"closed": True}, "coverage_closed_or_hidden"),
                              ({"complete": False}, "coverage_incomplete"),
                              ({"paginated": True}, "coverage_paginated")):
            with self.subTest(kwargs=kwargs):
                question, value = self.menu_case(**kwargs)
                self.assert_error(value, error, question)

    def test_root_title_or_wrong_section_cannot_establish_absence(self):
        question, value = self.menu_case()
        for check in value["checks"]:
            for binding in check.get("bindings", []):
                if binding["kind"] == "absence":
                    binding["parent"] = self.ref("RootWebArea")
                    check["refs"] = [binding["parent"]]
        self.assert_error(value, "coverage_not_bounded", question)
        self.load(source("closed:0", """[1] RootWebArea 'Forum'
  [2] group ''
    [3] DisclosureTriangle 'Hide this forum', expanded=False
  [4] Section ''
    [5] heading 'Toolbox'
"""))
        false_identity = self.prop(self.ref("Section"), "Hide this forum")
        self.assert_error(self.answer("Hide this forum", fact=false_identity,
                                     scope=self.prop(self.ref("RootWebArea"), "Forum")), "property_value_mismatch")

    def test_absence_must_name_requested_item_and_not_an_observed_item(self):
        question, value = self.menu_case()
        for check in value["checks"][:3]:
            for binding in check["bindings"]:
                if binding["kind"] == "absence":
                    binding["name"] = "Unrelated feature"
        self.assert_error(value, "absence_target_not_in_question", question)
        question, value = self.menu_case()
        question = question.replace("Past 12 hours", "Past 24 hours")
        for check in value["checks"][:3]:
            for binding in check["bindings"]:
                if binding["kind"] == "absence":
                    binding["name"] = "Past 24 hours"
        self.assert_error(value, "absence_target_observed", question)

    def test_legal_ref_and_reason_do_not_prove_contradicted_premise(self):
        value = self.answer()
        value["answer_kind"] = "premise_correction"
        value["checks"][1]["status"] = "contradicted"
        value["checks"][1]["reason"] = "I do not see the requested feature, so it cannot exist."
        self.assert_error(value, "premise_contradiction_unproven")

    def test_explicit_negative_statement_is_supported(self):
        question = "Can reports be exported in the Preferences dialog?"
        self.catalog["sources"]["trace:0"]["observation"] += "    [9] StaticText 'Reports are not available'\n"
        self.index = build_index(self.catalog)
        proof = {"kind": "statement", "ref": self.ref("Reports are not available"),
                 "subject": "reports", "quote": "Reports are not available"}
        value = self.correction(question, proof, "Reports are not available", self.prop(self.ref("dialog"), "Preferences"))
        self.assert_valid(value, question)

    def test_count_uses_actual_set_and_english_format_applies_only_direct(self):
        question = "How many links are in the Period menu? Answer with an English number."
        self.menu_case()
        count = {"kind": "count", "parent": self.ref("list ''"), "roles": ["link"], "value": 3}
        value = self.answer("three", fact=count, scope=self.prop(self.ref("RootWebArea"), "Statistics"))
        value["checks"].append(self.check("count", [count]))
        self.assert_valid(value, question)
        value["answer"] = "four"
        self.assert_error(value, "answer_fact_not_bound", question)
        value["answer"] = "3"
        self.assert_error(value, "invalid_english_number_format", question)
        question, value = self.menu_case()
        self.assert_valid(value, question + " Answer with an English number.")

    def test_comparison_cannot_borrow_other_objects_legal_property(self):
        question = "What is different in Alpha versus Beta?"
        self.load(source("objects:0", """[1] RootWebArea 'Accounts'
  [2] group 'Alpha'
    [3] textbox 'Quota', value='10'
  [4] group 'Beta'
    [5] textbox 'Quota', value='20'
"""))
        comparison = {"kind": "comparison", "left": {"ref": self.ref("value='10'"), "parent": self.ref("group 'Alpha'"), "property": "value", "value": "10"},
                      "right": {"ref": self.ref("value='20'"), "parent": self.ref("group 'Beta'"), "property": "value", "value": "20"}, "relation": "different"}
        value = self.answer("10 and 20", fact=comparison, scope=self.prop(self.ref("RootWebArea"), "Accounts"))
        value["checks"].append(self.check("comparison", [comparison]))
        self.assert_valid(value, question)
        changed = copy.deepcopy(comparison)
        changed["right"].update(ref=self.ref("value='10'"), value="10")
        changed["relation"] = "equal"
        value["checks"][-1] = self.check("comparison", [changed])
        self.assert_error(value, "wrong_object_binding", question)

    def test_transition_checks_values_object_and_state_order(self):
        question = "After the change, what is the value in Preferences?"
        first = copy.deepcopy(self.catalog["sources"]["trace:0"])
        second = source("trace:1", first["observation"].replace("value='Mira'", "value='Leah'"))
        self.load(first, second)
        transition = {"kind": "transition", "before": self.ref("textbox 'Owner'", "trace:0"),
                      "after": self.ref("textbox 'Owner'", "trace:1"), "property": "value", "from": "Mira", "to": "Leah"}
        value = self.answer("Leah", fact=transition, scope=self.prop(self.ref("dialog", "trace:1"), "Preferences"))
        value["checks"].append(self.check("time", [transition]))
        value["checks"].append(self.check("property", [self.prop(self.ref("textbox 'Owner'", "trace:1"), "Leah", "value")]))
        self.assert_valid(value, question)
        transition["before"], transition["after"] = transition["after"], transition["before"]
        self.assert_error(value, "transition_scope_or_order_mismatch", question)

    def test_unknown_control_number_is_not_a_reference(self):
        value = self.answer()
        value["checks"][-1]["refs"] = ["S1.O9876"]
        self.assert_error(value, "unknown_citation_reference")

    def test_sort_option_question_does_not_require_count(self):
        question = "What option sorts forums based on the number of comments?"
        self.assertNotIn("count", review.required_facets(question))
        for word in ("prepopulated", "prefilled", "pre-populated", "pre-filled"):
            self.assertIn("property", review.required_facets("Which field is " + word + "?"))

    def test_wrapped_links_have_logical_sibling_order(self):
        question = "Which link is between Home and Forum?"
        self.load(source("links:0", """[1] RootWebArea 'Navigation'
  [2] list ''
    [3] listitem ''
      [4] link 'Home'
        [5] StaticText 'Home'
    [6] listitem ''
      [7] link 'Forum'
        [8] StaticText 'Forum'
"""))
        proof = {"kind": "order", "parent": self.ref("list ''"), "left": self.ref("link 'Home'"),
                 "right": self.ref("link 'Forum'"), "relation": "adjacent"}
        value = self.correction(question, proof, "None", self.prop(self.ref("RootWebArea"), "Navigation"))
        value["checks"].append(self.check("order", [proof]))
        self.assert_valid(value, question)
        self.catalog["sources"]["links:0"]["observation"] = self.catalog["sources"]["links:0"]["observation"].replace(
            "    [6] listitem", "    [9] listitem ''\n      [10] button 'Explore'\n    [6] listitem")
        self.index = build_index(self.catalog)
        proof.update(parent=self.ref("list ''"), left=self.ref("link 'Home'"), right=self.ref("link 'Forum'"))
        value = self.correction(question, proof, "None", self.prop(self.ref("RootWebArea"), "Navigation"))
        value["checks"].append(self.check("order", [proof]))
        self.assert_error(value, "order_not_adjacent", question)

    def test_open_combobox_can_establish_bounded_option_count_and_absence(self):
        self.load(source("combo:0", """[1] RootWebArea 'Settings'
  [2] combobox 'Period', expanded=True
    [3] option 'Day'
    [4] option 'Week'
"""))
        question = "Is Month in the Period options?"
        proof = {"kind": "absence", "parent": self.ref("combobox"), "roles": ["option"], "name": "Month"}
        value = self.correction(question, proof, "Month is not available", self.prop(self.ref("RootWebArea"), "Settings"))
        self.assert_valid(value, question)

    def test_missing_second_or_fourth_item_has_explicit_ordinal_proof(self):
        self.load(source("one:0", """[1] RootWebArea 'View'
  [2] tablist ''
    [3] tab 'General'
"""))
        for position, ordinal in ((2, "second"), (4, "fourth")):
            question = "What is the " + ordinal + " tab?"
            proof = {"kind": "ordinal_absence", "parent": self.ref("tablist"), "roles": ["tab"], "position": position}
            value = self.correction(question, proof, "None", self.prop(self.ref("RootWebArea"), "View"))
            value["checks"].append(self.check("order", [proof]))
            self.assert_valid(value, question)
        question = "What is the second tab?"
        value["checks"][1]["bindings"][0]["position"] = 1
        self.assert_error(value, "ordinal_not_in_question", question)

    def test_boolean_polarity_is_not_a_stopword(self):
        fact = self.prop(self.ref("checkbox 'Notifications'"), False, "checked")
        for answer in ("true", "yes", "Notifications are checked"):
            self.assert_error(self.answer(answer, fact=fact), "answer_fact_not_bound", "Are Notifications checked?")
        self.assert_valid(self.answer("Notifications are not checked", fact=fact), "Are Notifications checked?")

    def test_choice_letter_must_bind_the_chosen_option_text(self):
        question = "Which field is in Preferences?\nA. Summary\nB. Unobserved\n\nSelect ONE."
        self.assert_valid(self.answer("A"), question)
        self.assert_error(self.answer("B"), "answer_fact_not_bound", question)

    def test_single_property_cannot_certify_post_save_state(self):
        question = "After pressing Save, what value is shown in Owner?"
        fact = self.prop(self.ref("textbox 'Owner'"), "Mira", "value")
        value = self.answer("Mira", fact=fact)
        value["checks"].append(self.check("time", [fact]))
        self.assert_error(value, "condition_binding_required", question)

    def test_root_name_cannot_create_arbitrary_contradiction_and_dependencies(self):
        question = "After submitting with Save, how many items are there?"
        proof = self.prop(self.ref("RootWebArea"), "Console", contradicts="Save")
        value = self.correction(question, proof, "Save is not available", self.prop(self.ref("RootWebArea"), "Console"))
        for cid in ("count", "time"):
            value["checks"].append(self.check(cid, status="unresolved", refs=[self.ref("RootWebArea")],
                depends_on={"id": "premise", "question_quote": question}))
        self.assert_error(value, "invalid_property_contradiction", question)

    def test_wrong_roles_or_partial_name_cannot_hide_observed_feature(self):
        self.load(source("forum:0", """[1] RootWebArea 'Forum'
  [2] navigation 'Toolbox'
    [3] link 'Home'
    [4] button 'Delete forum'
    [5] link 'Hide this forum'
"""))
        for target, question in (("Delete forum", "Can I use Delete forum?"), ("Hide", "Can I Hide this forum?")):
            proof = {"kind": "absence", "parent": self.ref("navigation"), "roles": ["link"], "name": target}
            value = self.correction(question, proof, "No " + target, self.prop(self.ref("RootWebArea"), "Forum"))
            self.assert_error(value, "absence_target_observed", question)

    def test_long_direct_output_cannot_append_unbound_inventions(self):
        answer = "Click the amazing nonexistent override control to automatically unlock all admin functions across the whole website"
        self.assert_error(self.answer(answer), "answer_fact_not_bound")

    def test_larger_english_counts_are_supported(self):
        self.load(source("many:0", "[1] RootWebArea 'Period'\n  [2] list ''\n" + "".join(
            f"    [{i + 3}] option 'Option {i}'\n" for i in range(21))))
        fact = {"kind": "count", "parent": self.ref("list ''"), "roles": ["option"], "value": 21}
        value = self.answer("twenty one", fact=fact, scope=self.prop(self.ref("RootWebArea"), "Period"))
        value["checks"].append(self.check("count", [fact]))
        self.assert_valid(value, "How many options are there? Answer with an English number.")

    def test_transition_cannot_switch_entities_with_same_url_and_node_name(self):
        self.load(source("orders:0", "[1] RootWebArea 'Orders'\n  [2] group 'Order Alpha'\n    [3] textbox 'Quantity', value='2'\n"),
                  source("orders:1", "[1] RootWebArea 'Orders'\n  [2] group 'Order Beta'\n    [3] textbox 'Quantity', value='3'\n"))
        fact = {"kind": "transition", "before": self.ref("textbox", "orders:0"), "after": self.ref("textbox", "orders:1"),
                "property": "value", "from": "2", "to": "3"}
        value = self.answer("3", fact=fact, scope=self.prop(self.ref("RootWebArea", "orders:1"), "Orders"))
        value["checks"].append(self.check("time", [fact]))
        self.assert_error(value, "transition_scope_or_order_mismatch", "After the change, what quantity is shown?")

    def test_unknown_and_boxed_outputs_are_never_answers(self):
        for answer in ("UNKNOWN", "cannot determine", "insufficient information", "\\boxed{Summary}", "{Summary}"):
            for kind in ("direct", "premise_correction"):
                value = self.answer(answer)
                value["answer_kind"] = kind
                self.assertFalse(self.validate(value)["valid"])

    def test_direct_empty_or_none_needs_actual_value_or_negative_proof(self):
        for answer in ("None", "empty", "blank"):
            self.assert_error(self.answer(answer), "answer_fact_not_bound")

    def test_property_contradiction_needs_an_explicit_premise_about_same_subject(self):
        ref = self.ref("textbox 'Owner'")
        proof = self.prop(ref, "Mira", "value", subject="Owner", contradicts="Save")
        question = "After using Save, what is in Owner?"
        value = self.correction(question, proof, "Mira", self.prop(self.ref("dialog"), "Preferences"))
        value["checks"].append(self.check("time", status="unresolved"))
        self.assert_error(value, "invalid_property_contradiction", question)
        question = "Owner is Save; what is Owner?"
        self.assert_valid(self.correction(question, proof, "Mira", self.prop(self.ref("dialog"), "Preferences")), question)

    def test_text_binding_cannot_cut_digit_out_of_different_number(self):
        self.catalog["sources"]["trace:0"]["observation"] += "    [12] StaticText 'Total 12'\n"
        self.index = build_index(self.catalog)
        fact = self.prop(self.ref("Total 12"), "2", "text")
        self.assert_error(self.answer("2", fact=fact), "property_value_mismatch")

    def test_task_or_action_text_cannot_supply_ui_answer_with_other_valid_fact(self):
        self.catalog["sources"]["trace:0"]["action"] = "Click Unobserved"
        self.index = build_index(self.catalog)
        value = self.answer("Unobserved")
        value["checks"][-1] = self.check("answer", [self.prop(self.ref("StaticText 'Summary'"), "Summary"),
            self.prop(self.ref("Click Unobserved", field="action"), "Click Unobserved", "text")])
        self.assert_error(value, "observation_binding_required")

    def test_unproven_negation_cannot_reverse_an_observed_name(self):
        self.assert_error(self.answer("Not Summary"), "answer_fact_not_bound")

    def test_specific_correction_can_explain_why_requested_count_is_unknown(self):
        question, value = self.menu_case()
        value["answer"] = "Past 12 hours is not available, so cannot determine the number of clicks."
        self.assert_valid(value, question)

    def test_legacy_numeric_format_phrases_are_program_owned(self):
        self.assertEqual(review._format_errors("3", "direct", "How many links? Your final answer should be in English (e.g. one)."),
                         ["invalid_english_number_format"])
        self.assertEqual(review._format_errors("three", "direct", "How many links? Your final answer should be in English (e.g. one)."), [])
        self.assertEqual(review._format_errors("three", "direct", "Your final answer should be an integer."), ["invalid_integer_format"])
        self.assertEqual(review._format_errors("3", "direct", "Your final answer should be an integer."), [])
        self.assertEqual(review._format_errors("one; 2", "direct", "Answer in English separated by a semicolon."), ["invalid_english_pair_format"])

    def test_changed_source_hash_invalidates_existing_index(self):
        value = self.answer()
        self.catalog["sources"]["trace:0"]["observation"] += "[99] StaticText 'Changed'\n"
        self.assert_error(value, "unknown_citation_reference")

    def test_insufficient_and_need_evidence_preserve_gaps(self):
        value = self.answer()
        value.pop("answer")
        value.pop("answer_kind")
        value["decision"] = "INSUFFICIENT"
        value["checks"][-1] = self.check("answer", status="unresolved")
        self.assert_valid(value)
        value["decision"] = "NEED_EVIDENCE"
        value["lookups"] = ["S1"]
        self.assert_valid(value)
        value["lookups"] = ["S99"]
        self.assert_error(value, "invalid_lookup_targets")

    def test_parser_rejects_duplicates_nan_and_nonobjects(self):
        self.assertEqual(review.parse_review('```json\n{"decision":"INSUFFICIENT"}\n```'), {"decision": "INSUFFICIENT"})
        for text in ('{"decision":"ANSWER","decision":"INSUFFICIENT"}', '{"x":NaN}', '[]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                review.parse_review(text)

    def test_malformed_model_shapes_return_errors_without_crashing(self):
        malformed = [None, [], "text", 4, {}, {"decision": []}, {"checks": {}}]
        for bad in (None, [], {}, 3, True):
            for field in ("decision", "answer", "answer_kind", "checks", "lookups"):
                value = self.answer()
                value[field] = bad
                if field == "lookups":
                    value["decision"] = "NEED_EVIDENCE"
                malformed.append(value)
            for field in ("id", "status", "refs", "bindings", "reason", "depends_on"):
                value = self.answer()
                value["checks"][-1][field] = bad
                malformed.append(value)
            for kind in ("property", "absence", "count", "order", "comparison", "transition", "statement", "within"):
                value = self.answer()
                value["checks"][-1]["bindings"] = [{"kind": kind, "ref": bad, "parent": bad,
                    "property": bad, "value": bad, "relation": bad, "roles": bad, "left": bad, "right": bad}]
                malformed.append(value)
        for number, value in enumerate(malformed):
            with self.subTest(number=number):
                result = self.validate(value)
                self.assertIsInstance(result["errors"], list)
                self.assertFalse(result["valid"])


if __name__ == "__main__":
    unittest.main()
