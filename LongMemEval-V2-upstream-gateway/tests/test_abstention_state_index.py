"""Synthetic, offline contracts for optional saved-state field comparisons."""
import copy
import json
import unittest
from urllib.parse import quote, urlencode

from memory_modules.abstention_state_index import build_state_index, index_catalog
from memory_modules.condition_evidence import build_index, resolve
from tests import test_enterprise_pilot_runner as fixtures
from tests.test_review_web_evidence import record


def state(position, body, *, url="https://instance.test/item.do?sys_id=record0001", trajectory="trace", complete=True):
    return {"id": f"{trajectory}:{position}", "kind": "state", "trajectory_id": trajectory,
            "position": position, "observation": body, "url": url, "action": "PRIVATE_ACTION_NOT_USED",
            "complete_saved_text": complete}


def view(*fields):
    return "RootWebArea 'Item form'\n" + "\n".join("\t" + line for line in fields)


def catalog(*states):
    return {"sources": {s["id"]: s for s in states}}


class StateIndexTest(unittest.TestCase):
    def compare(self, sources):
        before = copy.deepcopy(sources)
        result = index_catalog(sources)
        self.assertEqual(result, index_catalog(sources))
        self.assertEqual(sources, before)
        self.assertNotIn("PRIVATE_ACTION_NOT_USED", json.dumps(result))
        for pair in result["pairs"]:
            self.assertFalse(pair["causal_relationship_inferred"])
            self.assertEqual(pair["action_alignment"], "unknown")
            for component in pair["components"]:
                for retained in component["retained_fields"]:
                    for side, source_key in (("first", "first_source_id"), ("second", "second_source_id")):
                        for ref in retained[side]["refs"]:
                            resolved = resolve(ref, sources, build_index(sources))
                            self.assertEqual(resolved["source_id"], pair[source_key])
                            self.assertIn(retained[side]["accessible_name"], resolved["quote"])
        return result

    def test_field_name_retention_is_separate_from_values_and_one_sided_presence(self):
        result = self.compare(catalog(
            state(3, view("[1] textbox 'State' value='Starting', visible", "[2] textbox 'Message' value='Waiting', visible")),
            state(4, view("[9] textbox 'State' value='Complete', visible", "[8] textbox 'Message' value='Done', visible",
                          "[7] textbox 'Completion code' value='Success', visible"))))
        component = result["pairs"][0]["components"][0]
        self.assertEqual({r["name"] for r in component["retained_fields"]}, {"State", "Message"})
        self.assertEqual(set(component["value_changed_fields"]), {"State", "Message"})
        self.assertEqual([r["name"] for r in component["only_in_second_observation"]], ["Completion code"])
        self.assertEqual(component["only_in_first_observation"], [])
        self.assertNotIn("replaced", component)

    def test_worker_identity_matches_across_parameter_order_and_navigation_flags(self):
        params = [("sysparm_sys_id", "record0001"), ("sysparm_pworker_sysid", "worker0001")]
        urls = ["https://instance.test/now/nav/ui/classic/params/target/" + quote("dm_delete_status.do?" + urlencode(items), safe="")
                for items in (params, list(reversed(params)) + [("sysparm_nostack", "true")])]
        result = self.compare(catalog(state(2, view("[1] textbox 'State' value='Start'"), url=urls[0]),
                                      state(3, view("[2] textbox 'State' value='Complete'"), url=urls[1])))
        self.assertEqual(len(result["pairs"]), 1)
        self.assertEqual(result["pairs"][0]["object_identity"]["parameters"], dict(params))

    def test_titles_missing_draft_duplicate_and_encoded_fake_ids_do_not_join(self):
        bad_urls = ["https://instance.test/item.do", "https://instance.test/item.do?sys_id=-1",
                    "https://instance.test/item.do?sys_id=record0001&sys_id=record0001",
                    "https://instance.test/item.do?filter=" + quote("x&sys_id=record0001", safe="")]
        for url in bad_urls:
            with self.subTest(url=url):
                result = self.compare(catalog(state(1, view("[1] textbox 'Name' value='A'"), url=url),
                                              state(2, view("[1] textbox 'Name' value='B'"), url=url)))
                self.assertEqual(result["pairs"], [])

    def test_different_objects_trajectories_and_identity_parameter_sets_do_not_join(self):
        before = state(1, view("[1] textbox 'State' value='A'"))
        for kwargs in ({"url": "https://instance.test/item.do?sys_id=record0002"},
                       {"url": "https://other.test/item.do?sys_id=record0001"}, {"trajectory": "other"},
                       {"url": "https://instance.test/item.do?sysparm_sys_id=record0001"}):
            self.assertEqual(self.compare(catalog(before, state(2, view("[1] textbox 'State' value='B'"), **kwargs)))["pairs"], [])

    def test_field_ids_and_roles_can_change_without_renaming_the_field(self):
        result = self.compare(catalog(state(1, view("[3] combobox 'Assignee' value='Alice'")),
                                      state(7, view("[99] searchbox 'Assignee' value='Bob'"))))
        pair = result["pairs"][0]
        self.assertEqual(pair["canonical_position_gap"], 6)
        component = pair["components"][0]
        self.assertEqual(component["value_changed_fields"], ["Assignee"])
        self.assertEqual(component["only_in_first_observation"], [])
        self.assertEqual(component["only_in_second_observation"], [])

    def test_duplicate_names_cannot_be_joined_or_support_one_sided_inventory(self):
        first = view("[1] textbox 'State' value='A'", "[2] textbox 'Name' value='first'", "[3] textbox 'Name' value='second'")
        second = view("[9] textbox 'State' value='B'", "[8] textbox 'Name' value='third'", "[7] textbox 'Other' value='X'")
        component = self.compare(catalog(state(1, first), state(2, second)))["pairs"][0]["components"][0]
        self.assertEqual([r["name"] for r in component["retained_fields"]], ["State"])
        self.assertFalse(component["one_sided_inventory_emitted"])
        self.assertEqual(component["only_in_second_observation"], [])

    def test_multiple_field_documents_are_omitted_and_dialog_fields_do_not_join_the_page(self):
        main = view("[1] textbox 'State' value='A'")
        frame = "\n\t[5] Iframe 'Preview'\n\t\tRootWebArea 'Another record'\n\t\t\t[6] textbox 'State' value='X'"
        result = self.compare(catalog(state(1, main + frame), state(2, main)))
        self.assertEqual(result["pairs"], [])
        self.assertEqual(result["diagnostics"]["ambiguous_field_documents"], 1)
        dialog = "\n\t[5] dialog 'Preview'\n\t\t[6] textbox 'State' value='X'"
        result = self.compare(catalog(state(1, main + dialog), state(2, main + dialog)))
        self.assertEqual(len(result["pairs"][0]["components"][0]["retained_fields"]), 1)

    def test_dialog_on_either_side_blocks_absence_claims_about_the_underlying_page(self):
        for role in ("dialog", "alertdialog"):
            for dialog_side in ("first", "second"):
                for contents in ("", "\n\t\t[8] textbox 'Owner' value='Modal input'"):
                    with self.subTest(role=role, dialog_side=dialog_side, contains_field=bool(contents)):
                        first = view("[1] textbox 'State' value='Starting'", "[2] textbox 'Owner' value='Alice'")
                        second = view("[3] textbox 'State' value='Complete'", "[4] textbox 'Completion code' value='Success'")
                        dialog = "\n\t[7] " + role + " 'Confirmation'" + contents
                        first += dialog if dialog_side == "first" else ""
                        second += dialog if dialog_side == "second" else ""
                        component = self.compare(catalog(state(1, first), state(2, second)))["pairs"][0]["components"][0]
                        self.assertEqual(component["value_changed_fields"], ["State"])
                        self.assertFalse(component["one_sided_inventory_emitted"])
                        self.assertEqual(component["only_in_first_observation"], [])
                        self.assertEqual(component["only_in_second_observation"], [])

    def test_ambiguity_in_the_later_observation_also_blocks_one_sided_inventory(self):
        first = view("[1] textbox 'Anchor' value='Same'", "[2] textbox 'Name' value='Alice'",
                     "[3] textbox 'Only earlier' value='X'")
        for ambiguity in (("[5] textbox 'Name' value='Bob'", "[6] textbox 'Name' value='Carol'"),
                          ("[5] textbox 'Name' value='Bob'", "[5] textbox 'Other name' value='Carol'")):
            with self.subTest(ambiguity=ambiguity):
                second = view("[4] textbox 'Anchor' value='Same'", *ambiguity,
                              "[7] textbox 'Only later' value='Y'")
                component = self.compare(catalog(state(1, first), state(2, second)))["pairs"][0]["components"][0]
                self.assertEqual([field["name"] for field in component["retained_fields"]], ["Anchor"])
                self.assertFalse(component["one_sided_inventory_emitted"])
                self.assertEqual(component["only_in_first_observation"], [])
                self.assertEqual(component["only_in_second_observation"], [])

    def test_named_component_ownership_and_repeated_components_are_respected(self):
        def body(second_value):
            return "RootWebArea 'Page'\n\t[1] group 'First'\n\t\t[2] textbox 'State' value='A'\n\t[3] group 'Second'\n\t\t[4] textbox 'State' value='" + second_value + "'"
        result = self.compare(catalog(state(1, body("B")), state(2, body("C"))))
        components = result["pairs"][0]["components"]
        self.assertEqual(len(components), 2)
        changed = [c for c in components if c["value_changed_fields"]]
        self.assertEqual(changed[0]["scope"][-1]["name"], "Second")
        repeated = body("B").replace("'Second'", "'First'")
        self.assertEqual(self.compare(catalog(state(1, repeated), state(2, repeated)))["pairs"], [])

    def test_empty_duplicate_components_do_not_make_field_ownership_unique(self):
        one = "RootWebArea 'Page'\n\t[1] form 'Editor'\n\t\t[2] textbox 'Name' value='A'\n\t[3] form 'Editor'"
        two = "RootWebArea 'Page'\n\t[1] form 'Editor'\n\t[3] form 'Editor'\n\t\t[4] textbox 'Name' value='B'"
        self.assertEqual(self.compare(catalog(state(1, one), state(2, two)))["pairs"], [])

    def test_renderer_prefix_is_removed_only_with_exact_own_label_and_note(self):
        one = "RootWebArea 'Page'\n\t[1] LabelText ''\n\t\t[2] note 'Field value changed'\n\t\tStaticText 'Assignee'\n\t[3] combobox 'Field value changed Assignee' value='Alice'"
        two = "RootWebArea 'Page'\n\t[7] LabelText ''\n\t\t[8] note 'Mandatory - preloaded with saved data'\n\t\tStaticText 'Assignee'\n\t[9] searchbox 'Mandatory - preloaded with saved data Assignee' value='Bob'"
        component = self.compare(catalog(state(1, one), state(2, two)))["pairs"][0]["components"][0]
        self.assertEqual([r["name"] for r in component["retained_fields"]], ["Assignee"])
        self.assertEqual(component["value_changed_fields"], ["Assignee"])

    def test_malformed_values_and_duplicate_attributes_are_not_coerced_into_names(self):
        for malformed in ("[2] textbox 'Name' value='A', value='B'", "[2] textbox 'Owner's name' value='A'",
                          "[2] textbox 'Name' value='unterminated"):
            a = view("[1] textbox 'State' value='A'", malformed)
            b = view("[9] textbox 'State' value='B'", "[8] textbox 'Only later' value='new'")
            component = self.compare(catalog(state(1, a), state(2, b)))["pairs"][0]["components"][0]
            self.assertFalse(component["one_sided_inventory_emitted"])
            self.assertEqual(component["only_in_second_observation"], [])

    def test_unrecorded_value_is_unknown_not_an_empty_value(self):
        result = self.compare(catalog(state(1, view("[1] textbox 'State'")), state(2, view("[1] textbox 'State' value=''"))))
        component = result["pairs"][0]["components"][0]
        self.assertEqual(component["value_changed_fields"], [])
        self.assertFalse(component["retained_fields"][0]["first"]["value_recorded"])

    def test_truncated_and_unanchored_components_are_omitted(self):
        a = state(1, view("[1] textbox 'State' value='A'"))
        b = state(2, view("[1] textbox 'State' value='B'"), complete=False)
        self.assertEqual(self.compare(catalog(a, b))["pairs"], [])
        b = state(2, view("[1] textbox 'Entirely different field' value='B'"))
        self.assertEqual(self.compare(catalog(a, b))["pairs"], [])

    def test_saved_prompt_truncation_flags_and_markers_prevent_pairing(self):
        prompt = fixtures.EnterprisePilotIntegrationTest.prompt("two_states")
        url = "https://instance.test/item.do?sys_id=record0001"
        prompt["memory_context"] = [{"type": "text", "value": "### Trajectory span 1: trace states 0-1\n"}]
        for position, body in enumerate((view("[1] textbox 'State' value='Starting'", "[2] textbox 'Owner' value='Alice'"),
                                         view("[3] textbox 'State' value='Complete'"))):
            prompt["memory_context"].append({"type": "text", "value":
                f"State {position} (step {position})\n- URL: {url}\n- Action: noop()\n- AXTree:\n{body}\n"})

        def bind_messages(row):
            row["messages"][1]["content"] = ([{"type": "text", "text": "### Memory context:\n"}]
                + [{"type": "text", "text": item["value"]} for item in row["memory_context"]]
                + [{"type": "text", "text": "\n\n### Question to answer:\n" + row["question_text"]}])
            row["prompt_messages"] = copy.deepcopy(row["messages"])

        bind_messages(prompt)
        original = record(prompt, "OLD_ANSWER", False)
        complete = build_state_index(original, prompt)
        self.assertEqual(len(complete["pairs"]), 1)
        for mode in ("context_flag", "saved_text_marker"):
            with self.subTest(mode=mode):
                partial = copy.deepcopy(prompt)
                if mode == "context_flag":
                    partial["memory_context_was_truncated"] = True
                else:
                    partial["memory_context"][-1]["value"] += "[AXTree truncated]\n"
                    bind_messages(partial)
                result = build_state_index(original, partial)
                self.assertEqual(result["pairs"], [])
                self.assertGreater(result["diagnostics"].get("incomplete_or_unpositioned_observation", 0), 0)

    def test_record_metadata_cannot_change_index_and_original_images_remain_intact(self):
        prompt = fixtures.EnterprisePilotIntegrationTest.prompt("fixture")
        row = record(prompt, "OLD_ANSWER", True)
        before = copy.deepcopy((row, prompt))
        result = build_state_index(row, prompt)
        self.assertEqual((row, prompt), before)
        self.assertEqual(result["source_images"], 1)
        self.assertEqual(len(result["image_bindings"]), 1)
        row.update(score_bool=False, answer_gold="GOLD", response_parsed_boxed="OTHER", category="X")
        prompt.update(answer_gold="OTHER GOLD", category="Y", is_abstention_problem=True)
        prompt["question_item"]["answer"] = "NESTED GOLD"
        self.assertEqual(build_state_index(row, prompt), result)
        for forbidden in ("OLD_ANSWER", "NESTED GOLD", "ANALYSIS_SENTINEL"):
            self.assertNotIn(forbidden, json.dumps(result))


if __name__ == "__main__":
    unittest.main()
