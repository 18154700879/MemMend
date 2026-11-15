"""Offline relation contracts, with optional saved-source integration fixtures."""
import copy
import json
from pathlib import Path
import unittest

from memory_modules.abstention_single_state_index import build_single_state_index, index_catalog
from memory_modules.condition_evidence import build_index, resolve
from tests import test_enterprise_pilot_runner as fixtures
from tests.test_abstention_state_index import catalog, state, view
from tests.test_review_web_evidence import record


def facts_of(result, kind, source_id=None):
    return [fact for fact in result["facts"] if fact["kind"] == kind
            and (source_id is None or fact["source_id"] == source_id)]


class SingleStateIndexTest(unittest.TestCase):
    def inspect(self, sources):
        before = copy.deepcopy(sources)
        result = index_catalog(sources)
        self.assertEqual(sources, before)
        self.assertEqual(result, index_catalog(sources))
        self.assertNotIn("PRIVATE_ACTION_NOT_USED", json.dumps(result))
        evidence_index = build_index(sources)
        for fact in result["facts"]:
            self.assertIn(fact["source_id"], sources["sources"])
            self.assertIsInstance(fact["component"], dict)
            self.assertTrue(fact["refs"])
            self.assertEqual(set(fact["refs"]), {q["ref"] for q in fact["quotes"]})
            for quote in fact["quotes"]:
                original = resolve(quote["ref"], sources, evidence_index)
                self.assertEqual(original["source_id"], fact["source_id"])
                self.assertEqual(quote["quote"], original["quote"])
            if fact["kind"] == "choice_group":
                self.assertEqual(fact["emitted"], len(fact["members"]))
                self.assertEqual(fact["observed"], fact["emitted"] + fact["omitted"])
                self.assertIs(fact["complete_page"], False)
        return result

    def test_draft_form_and_missing_flags_are_valid_single_state_evidence(self):
        result = self.inspect(catalog(state(0, view(
            "[1] textbox 'Number' value='DRAFT', clickable, visible",
            "[2] textbox 'Empty' value=''",
            "[3] textbox 'Unrecorded'"), url="https://instance.test/incident.do?sys_id=-1")))
        fields = {f["name"]: f for f in facts_of(result, "field")}
        self.assertEqual(set(fields), {"Number", "Empty", "Unrecorded"})
        self.assertEqual(fields["Number"]["accessible_name"], "Number")
        self.assertEqual(fields["Number"]["value"], "DRAFT")
        self.assertTrue(fields["Number"]["value_recorded"])
        self.assertTrue(fields["Empty"]["value_recorded"])
        self.assertEqual(fields["Empty"]["value"], "")
        self.assertFalse(fields["Unrecorded"]["value_recorded"])
        for field in fields.values():
            self.assertEqual(field["raw_flags"], {"required": None, "readonly": None, "disabled": None})

    def test_raw_flags_preserve_explicit_false_and_do_not_infer_from_clickable(self):
        result = self.inspect(catalog(state(1, view(
            "[1] textbox 'Required' value='x', required, readonly=False, disabled='false', clickable",
            "[2] textbox 'Read only' value='y', readonly=True, clickable",
            "[3] combobox 'Disabled' value='z', disabled=True"))))
        fields = {f["name"]: f for f in facts_of(result, "field")}
        self.assertEqual(fields["Required"]["raw_flags"],
                         {"required": True, "readonly": False, "disabled": "false"})
        self.assertEqual(fields["Read only"]["raw_flags"],
                         {"required": None, "readonly": True, "disabled": None})
        self.assertEqual(fields["Disabled"]["raw_flags"],
                         {"required": None, "readonly": None, "disabled": True})

    def test_label_notes_attach_to_their_own_field_without_becoming_raw_flags(self):
        source = state(1, view(
            "[1] LabelText ''", "\t[2] note 'Mandatory - must be populated before Submit'",
            "\tStaticText 'Caller'", "[3] searchbox 'Mandatory - must be populated before Submit Caller'",
            "[4] LabelText ''", "\t[5] note 'Read only - cannot be modified'", "\tStaticText 'Number'",
            "[6] textbox 'Number' value='INC123', clickable",
            "[7] LabelText ''", "\tStaticText 'Description'", "[8] textbox 'Description'"))
        fields = {f["name"]: f for f in facts_of(self.inspect(catalog(source)), "field")}
        self.assertEqual([n["text"] for n in fields["Caller"]["label_notes"]],
                         ["Mandatory - must be populated before Submit"])
        self.assertEqual([n["text"] for n in fields["Number"]["label_notes"]],
                         ["Read only - cannot be modified"])
        self.assertEqual(fields["Description"]["label_notes"], [])
        self.assertIsNone(fields["Number"]["raw_flags"]["readonly"])
        self.assertIsNone(fields["Caller"]["raw_flags"]["required"])
        for field in (fields["Caller"], fields["Number"]):
            for note in field["label_notes"]:
                self.assertTrue(note["refs"])
                for quote in note["quotes"]:
                    self.assertEqual(quote["quote"], resolve(quote["ref"], catalog(source),
                                                          build_index(catalog(source)))["quote"])

    def test_explicit_for_field_controls_do_not_migrate_between_fields(self):
        result = self.inspect(catalog(state(1, view(
            "[1] searchbox 'Configuration item' value='Router'",
            "[2] button 'Look up value for field: Configuration item'",
            "[3] searchbox 'Assignment group' value='Network'",
            "[4] button 'Preview record for field: Assignment group'"))))
        controls = facts_of(result, "owned_control")
        self.assertEqual({(f["field_name"], f["control_name"]) for f in controls}, {
            ("Configuration item", "Look up value for field: Configuration item"),
            ("Assignment group", "Preview record for field: Assignment group")})
        for fact in controls:
            self.assertEqual(fact["association"], "explicit_for_field")
            self.assertTrue(fact["field_refs"])
            self.assertTrue(fact["control_refs"])

    def test_duplicate_fields_do_not_acquire_an_unproven_control_owner(self):
        result = self.inspect(catalog(state(1, view(
            "[1] searchbox 'Owner' value='A'", "[2] searchbox 'Owner' value='B'",
            "[3] button 'Look up value for field: Owner'"))))
        self.assertEqual(facts_of(result, "owned_control"), [])

    def test_same_named_groups_keep_distinct_node_instances(self):
        result = self.inspect(catalog(state(1, view(
            "[1] tablist 'Section Tab Lists'", "\t[2] tab 'Planning', selected=True",
            "[3] tablist 'Section Tab Lists'", "\t[4] tab 'Related records', selected=False",
            "\t[5] tab 'Tasks', selected=True"))))
        groups = [f for f in facts_of(result, "choice_group") if f["role"] == "tablist"]
        self.assertEqual(sorted(f["observed"] for f in groups), [1, 2])
        self.assertNotEqual(groups[0]["component"], groups[1]["component"])
        self.assertEqual({tuple(m["name"] for m in f["members"]) for f in groups},
                         {("Planning",), ("Related records", "Tasks")})

    def test_malformed_member_or_group_omits_whole_group_but_not_good_sibling(self):
        for broken in (
            "[1] radiogroup 'Broken'\n\t[2] radio 'A', checked=True\n\t[3] radio 'B', checked=True, checked=False",
            "[1] radiogroup 'Broken', visible=True, visible=False\n\t[2] radio 'A', checked=True",
        ):
            with self.subTest(broken=broken):
                result = self.inspect(catalog(state(1, view(
                    *broken.splitlines(), "[4] radiogroup 'Good'", "\t[5] radio 'C', checked=False"))))
                groups = [f for f in facts_of(result, "choice_group") if f["role"] == "radiogroup"]
                emitted = [f for f in groups if f["members"]]
                self.assertEqual([f["name"] for f in emitted], ["Good"])
                self.assertEqual([m["name"] for m in emitted[0]["members"]], ["C"])
                for group in groups:
                    if group["name"] == "Broken":
                        self.assertEqual(group["members"], [])
                        self.assertEqual(group["emitted"], 0)
                        self.assertEqual(group["omitted"], group["observed"])
                        self.assertFalse(group["extraction_complete_within_recorded_group"])

    def test_malformed_field_value_is_not_absorbed_into_a_field_name(self):
        result = self.inspect(catalog(state(1, view(
            "[1] textbox 'Broken' value='A', value='B'",
            "[2] textbox 'Good' value='C'"))))
        self.assertEqual([f["name"] for f in facts_of(result, "field")], ["Good"])

    def test_record_metadata_cannot_change_index_or_replace_saved_images(self):
        prompt = fixtures.EnterprisePilotIntegrationTest.prompt("single_state_metadata")
        original = record(prompt, "OLD_ANSWER_MUST_NOT_LEAK", True)
        before = copy.deepcopy((original, prompt))
        result = build_single_state_index(original, prompt)
        self.assertEqual((original, prompt), before)
        self.assertEqual(result["source_images"], 1)
        self.assertEqual(len(result["image_bindings"]), 1)
        original.update(score_bool=False, answer_gold="GOLD_MUST_NOT_LEAK",
                        response_parsed_boxed="CHANGED_ANSWER", category="RECORD_CATEGORY")
        prompt.update(answer_gold="PROMPT_GOLD", category="PROMPT_CATEGORY", is_abstention_problem=True)
        prompt["question_item"]["answer"] = "NESTED_GOLD"
        self.assertEqual(build_single_state_index(original, prompt), result)
        for forbidden in ("OLD_ANSWER_MUST_NOT_LEAK", "GOLD_MUST_NOT_LEAK", "CHANGED_ANSWER",
                          "PROMPT_GOLD", "NESTED_GOLD", "ANALYSIS_SENTINEL", "RECORD_CATEGORY", "PROMPT_CATEGORY"):
            self.assertNotIn(forbidden, json.dumps(result))


class SavedSingleStateFixturesTest(unittest.TestCase):
    """Exercise actual renderer shapes when the local saved source is available."""

    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / (
            "runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050"
            "/prompt_rows.jsonl")
        if not source.is_file():
            raise unittest.SkipTest("Optional local Enterprise source fixture is unavailable")
        wanted = {"329742b1", "2e90de97", "106c321b", "bdfef1b9", "50bfa714", "823d133a"}
        cls.results = {}
        with source.open() as stream:
            for line in stream:
                prompt = json.loads(line)
                qid = prompt["question_id"]
                if qid in wanted:
                    cls.results[qid] = build_single_state_index({"question_id": qid}, prompt)
        if cls.results.keys() != wanted:
            raise AssertionError("Local saved source has an incomplete fixture inventory")

    def fact_with_ref(self, qid, kind, ref):
        matching = [f for f in facts_of(self.results[qid], kind) if ref in f["refs"]]
        self.assertEqual(len(matching), 1, (qid, kind, ref))
        return matching[0]

    def test_configuration_item_does_not_borrow_assignment_group_preview(self):
        controls = facts_of(self.results["329742b1"], "owned_control", "16eb5333:10")
        ci = [f for f in controls if f["field_name"] == "Configuration item"]
        self.assertEqual([f["control_name"] for f in ci], ["Look up value for field: Configuration item"])
        self.assertIn("S2.O115", ci[0]["field_refs"])
        self.assertIn("S2.O117", ci[0]["control_refs"])
        preview = [f for f in controls if f["control_name"] == "Preview record for field: Assignment group"]
        self.assertEqual(len(preview), 1)
        self.assertEqual(preview[0]["field_name"], "Assignment group")
        self.assertIn("S2.O174", preview[0]["control_refs"])

    def test_readonly_notes_remain_attached_despite_clickable_number(self):
        number = self.fact_with_ref("2e90de97", "field", "S2.O76")
        status = self.fact_with_ref("2e90de97", "field", "S2.O81")
        self.assertEqual(number["name"], "Number")
        self.assertEqual(number["value"], "DM0001001")
        self.assertEqual(status["name"], "State")
        self.assertIs(status["raw_flags"]["disabled"], True)
        for field, ref in ((number, "S2.O74"), (status, "S2.O79")):
            note = [n for n in field["label_notes"] if ref in n["refs"]]
            self.assertEqual([n["text"] for n in note], ["Read only - cannot be modified"])

    def test_colour_storage_and_quantity_are_distinct_real_groups(self):
        colour = self.fact_with_ref("106c321b", "choice_group", "S2.O117")
        storage = self.fact_with_ref("106c321b", "choice_group", "S2.O134")
        self.assertEqual((colour["role"], storage["role"]), ("radiogroup", "radiogroup"))
        self.assertEqual((colour["observed"], storage["observed"]), (2, 3))
        self.assertEqual((colour["emitted"], storage["emitted"]), (2, 3))
        self.assertNotEqual(colour["component"], storage["component"])
        self.assertEqual({ref for member in colour["members"] for ref in member["refs"]},
                         {"S2.O118", "S2.O122"})
        self.assertEqual({ref for member in storage["members"] for ref in member["refs"]},
                         {"S2.O135", "S2.O139", "S2.O143"})
        quantity = self.fact_with_ref("106c321b", "field", "S2.O162")
        self.assertEqual(quantity["name"], "Quantity")
        self.assertEqual(quantity["value"], "1")

    def test_two_section_tab_lists_are_not_added_together(self):
        groups = [f for f in facts_of(self.results["bdfef1b9"], "choice_group", "fc0e8ec3:12")
                  if f["role"] == "tablist"]
        self.assertEqual(sorted(f["observed"] for f in groups), [5, 7])
        self.assertEqual({f["name"] for f in groups}, {"Section Tab Lists"})
        self.assertNotEqual(groups[0]["component"], groups[1]["component"])
        hardware = self.fact_with_ref("bdfef1b9", "choice_group", "S6.O88")
        self.assertEqual(hardware["observed"], 7)
        self.assertIs(hardware["complete_page"], False)

    def test_sort_picker_and_operator_keep_literal_condition_number(self):
        picker = self.fact_with_ref("50bfa714", "sort_control", "S2.O147")
        operator = self.fact_with_ref("50bfa714", "sort_control", "S2.O148")
        self.assertEqual(picker["name"], "Order results by the following fields. Acquisition method")
        self.assertEqual(operator["name"], "Operator For Condition 2: Acquisition method a to z")
        announcement = self.fact_with_ref("50bfa714", "announcement", "S2.O44")
        self.assertIn("New sort order condition added, 1 of 1", json.dumps(announcement))
        # The accessible condition identifier remains source text, not a claim
        # that this is a second sort row or that its preceding row is a sort.
        for fact in (picker, operator):
            self.assertNotIn("sort_row_index", fact)

    def test_storage_specification_is_static_text_not_a_capacity_choice(self):
        result = self.results["823d133a"]
        context = [f for f in facts_of(result, "static_context")
                   if any("S2.O104" in m["refs"] for m in f["members"])]
        self.assertEqual(len(context), 1)
        storage = [m for m in context[0]["members"] if "S2.O104" in m["refs"]]
        self.assertEqual([(m["role"], m["name"]) for m in storage],
                         [("StaticText", "512GB PCIe-based flash storage")])
        for group in facts_of(result, "choice_group"):
            self.assertFalse(any("S2.O104" in m["refs"] for m in group["members"]))


if __name__ == "__main__":
    unittest.main()
