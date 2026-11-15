"""Synthetic contracts for extracting facts from saved Enterprise UI snapshots.

These tests use no benchmark cases, answers, model calls, or external files.
"""
import copy
import json
import unittest
from urllib.parse import quote, urlencode

from memory_modules.condition_evidence import build_index
from memory_modules.enterprise_ui_facts import summarize_ui_facts


def make_job(observation="", url="https://example.test/incident.do"):
    job = {
        "catalog": {
            "sources": {
                "synthetic:task": {"kind": "task", "task": ""},
                "synthetic:4": {
                    "kind": "state",
                    "url": url,
                    "observation": observation,
                }
            }
        },
    }
    job["reference_index"] = build_index(job["catalog"])
    return job


class EnterpriseUiFactsTests(unittest.TestCase):
    def summarize(self, job):
        before = copy.deepcopy(job)
        output = summarize_ui_facts(job)
        self.assertIsInstance(output, str)
        self.assertLessEqual(len(output), 12000)
        result = json.loads(output)
        self.assertEqual(result["kind"], "program_extracted_ui_facts")
        self.assertIs(type(result["truncated"]), bool)
        self.assertEqual(result["version"], 2)
        self.assertIsInstance(result["sources"], list)
        self.assertEqual(job, before, "Fact extraction must not mutate the job")
        self.assertEqual(output, summarize_ui_facts(job))
        self.assertEqual(result["temporal_scope"], "saved_snapshot_only")
        for source in result["sources"]:
            self.assertIn(source["source_id"], job["catalog"]["sources"])
            self.assertEqual(
                job["reference_index"]["aliases"][source["source_ref"]],
                source["source_id"],
            )
            for group in source["groups"]:
                items = group["choices"] if group["kind"] == "choice_group" else group["directives"]
                self.assertEqual(group["coverage"]["emitted"], len(items))
                self.assertEqual(group["coverage"]["observed"],
                                 group["coverage"]["emitted"] + group["coverage"]["omitted"])
        return result

    @staticmethod
    def choices(result):
        return [{**choice, "kind": "choice_state", "source_id": source["source_id"],
                 "source_ref": source["source_ref"], "group": group["group"],
                 "owners": group["owners"],
                 "ancestors": group["ancestors"] + choice.get("ancestors", []),
                 "ref": choice["refs"][0] if choice["refs"] else None}
                for source in result["sources"] for group in source["groups"]
                if group["kind"] == "choice_group" for choice in group["choices"]]

    @staticmethod
    def sorts(result):
        return [{**{k: v for k, v in group.items() if k not in {"directives", "coverage"}},
                 **directive, "kind": "url_sort_directive", "source_id": source["source_id"],
                 "source_ref": source["source_ref"]}
                for source in result["sources"] for group in source["groups"]
                if group["kind"] == "url_query" for directive in group["directives"]]

    def assert_group(self, fact, role, label, node_id):
        self.assertIsInstance(fact["group"], dict)
        self.assertEqual(
            {key: fact["group"][key] for key in ("role", "label", "node_id")},
            {"role": role, "label": label, "node_id": node_id},
        )
        self.assertIsInstance(fact["ancestors"], list)

    def test_empty_snapshot_produces_no_facts(self):
        result = self.summarize(make_job())
        self.assertEqual(result["sources"], [])
        self.assertFalse(result["truncated"])

    def test_explicit_false_is_preserved_but_missing_and_mixed_are_not_inferred(self):
        observation = "\n".join([
            "RootWebArea 'Synthetic form'",
            "\t[10] radiogroup 'Assignment mode'",
            "\t\t[11] radio 'Manual', checked=False",
            "\t\t[12] radio 'Automatic', checked='true'",
            "\t\t[13] radio 'Not recorded'",
            "\t[20] group 'Options'",
            "\t\t[21] checkbox 'Receive alerts', checked='false'",
            "\t\t[22] checkbox 'Nested selection', checked='mixed'",
            "\t\t[23] checkbox 'Unknown alerts'",
            "\t[30] listbox 'Region'",
            "\t\t[31] option 'East', selected=False",
            "\t\t[32] option 'West', selected='true'",
            "\t\t[33] option 'Unknown region'",
        ])
        facts = self.choices(self.summarize(make_job(observation)))
        actual = {fact["node_id"]: fact for fact in facts}
        self.assertEqual(set(actual), {"11", "12", "21", "31", "32"})
        expected = {
            "11": ("radio", "checked", False, "Manual", 3),
            "12": ("radio", "checked", True, "Automatic", 4),
            "21": ("checkbox", "checked", False, "Receive alerts", 7),
            "31": ("option", "selected", False, "East", 11),
            "32": ("option", "selected", True, "West", 12),
        }
        for node_id, (role, attribute, state, label, line_number) in expected.items():
            fact = actual[node_id]
            self.assertEqual(fact["role"], role)
            self.assertEqual(fact["attribute"], attribute)
            self.assertIs(fact["state"], state)
            self.assertEqual(fact["label"], label)
            self.assertEqual(fact["ref"], f"S2.O{line_number}")

    def test_indentation_pops_sibling_groups_and_keeps_nearest_matching_group(self):
        observation = "\n".join([
            "RootWebArea 'Synthetic form'",
            "    [10] radiogroup 'First mode'",
            "        [11] generic ''",
            "            [12] radio 'First child', checked=false",
            "    [20] radiogroup 'Second mode'",
            "        [21] radio 'Second child', checked=true",
            "    [22] radio 'Outside either group', checked=false",
            "    [30] group 'Outer checkbox group'",
            "        [31] group 'Inner checkbox group'",
            "            [32] checkbox 'Inner child', checked=false",
            "        [33] checkbox 'Outer child', checked=true",
            "    [34] checkbox 'Outside checkbox groups', checked=false",
            "    [40] combobox 'Country selector'",
            "        [41] listbox 'Country options'",
            "            [42] option 'Canada', selected=true",
            "        [43] option 'Other', selected=false",
        ])
        facts = {fact["node_id"]: fact for fact in self.choices(
            self.summarize(make_job(observation)))}
        self.assert_group(facts["12"], "radiogroup", "First mode", "10")
        self.assert_group(facts["21"], "radiogroup", "Second mode", "20")
        self.assertIsNone(facts["22"]["group"])
        self.assert_group(facts["32"], "group", "Inner checkbox group", "31")
        self.assert_group(facts["33"], "group", "Outer checkbox group", "30")
        self.assertIsNone(facts["34"]["group"])
        self.assert_group(facts["42"], "listbox", "Country options", "41")
        self.assert_group(facts["43"], "combobox", "Country selector", "40")
        for node_id, forbidden in (("21", "First mode"), ("22", "Second mode"),
                                   ("33", "Inner checkbox group")):
            self.assertNotIn(forbidden, json.dumps(facts[node_id]["ancestors"]))

    def test_group_stack_does_not_leak_across_saved_sources(self):
        job = make_job("[10] radiogroup 'First snapshot group'\n"
                       "\t[11] radio 'First snapshot child', checked=true")
        job["catalog"]["sources"]["synthetic:9"] = {
            "kind": "state", "url": "https://example.test/another.do",
            "observation": "[91] radio 'Second snapshot root', checked=false",
        }
        job["reference_index"] = build_index(job["catalog"])
        facts = self.choices(self.summarize(job))
        second = next(fact for fact in facts if fact["node_id"] == "91")
        self.assertEqual(second["source_id"], "synthetic:9")
        self.assertEqual(second["source_ref"], "S3")
        self.assertEqual(second["ref"], "S3.O1")
        self.assertIsNone(second["group"])
        self.assertNotIn("First snapshot group", json.dumps(second["ancestors"]))

    def test_line_reference_uses_existing_units_not_physical_line_number(self):
        observation = "[1] generic '" + "x" * 1800 + "'\n\n\n\n" + (
            "[2] checkbox 'Off', checked=false")
        job = make_job(observation)
        facts = self.choices(self.summarize(job))
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["ref"], "S2.O3")
        self.assertEqual(job["reference_index"]["units"]["S2.O3"]["line"], 5)

    def test_aliases_without_units_do_not_invent_a_line_reference(self):
        job = make_job("RootWebArea 'Form'\n\t[11] checkbox 'Off', checked=false")
        job["reference_index"] = {"aliases": {"S2": "synthetic:4"}}
        facts = self.choices(self.summarize(job))
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["source_ref"], "S2")
        self.assertIsNone(facts[0]["ref"])
        self.assertEqual(facts[0]["line_number"], 2)

    def test_quoted_labels_preserve_commas_apostrophes_and_attribute_like_text(self):
        observation = "\n".join([
            "[10] radiogroup 'Manager's choices, assignment'",
            "\t[11] radio 'Manager's queue, priority review', checked='false'",
            '\t[12] radio "Agent\'s queue, backup", checked=True',
            "\t[13] radio 'Text says checked=false, not a state'",
            "[20] listbox 'Regions, teams'",
            '\t[21] option "East, manager\'s region", selected=False',
            "\t[22] option 'Text says selected=true, not a state'",
        ])
        facts = {fact["node_id"]: fact for fact in self.choices(
            self.summarize(make_job(observation)))}
        self.assertEqual(set(facts), {"11", "12", "21"})
        self.assertEqual(facts["11"]["label"], "Manager's queue, priority review")
        self.assertEqual(facts["12"]["label"], "Agent's queue, backup")
        self.assertEqual(facts["21"]["label"], "East, manager's region")
        self.assert_group(facts["11"], "radiogroup", "Manager's choices, assignment", "10")

    def test_normal_query_retains_value_and_extracts_each_sort_directive(self):
        raw_value = "active=true^ORDERBYpriority^ORDERBYDESCopened_at"
        url = "https://example.test/incident_list.do?" + urlencode({
            "sysparm_query": raw_value,
        })
        facts = self.sorts(self.summarize(make_job(url=url)))
        self.assertEqual(len(facts), 2)
        self.assertEqual(
            {(fact["sort_field"], fact["direction"]) for fact in facts},
            {("priority", "ascending"), ("opened_at", "descending")},
        )
        for fact in facts:
            self.assertEqual(fact["parameter"], "sysparm_query")
            self.assertEqual(fact["raw_parameter_value"], raw_value)

    def test_nested_encoded_navigation_urls_keep_the_actual_inner_parameter(self):
        raw_value = "active=true^ORDERBYDESCsys_created_on"
        inner = "incident_list.do?" + urlencode({"sysparm_query": raw_value})
        urls = [
            "https://example.test/nav_to.do?uri=" + quote(inner, safe=""),
            "https://example.test/now/nav/ui/classic/params/target/"
            + quote(quote(inner, safe=""), safe=""),
        ]
        for url in urls:
            with self.subTest(url=url):
                facts = self.sorts(self.summarize(make_job(url=url)))
                self.assertEqual(len(facts), 1)
                fact = facts[0]
                self.assertEqual(fact["parameter"], "sysparm_query")
                self.assertEqual(fact["raw_parameter_value"], raw_value)
                self.assertEqual(fact["sort_field"], "sys_created_on")
                self.assertEqual(fact["direction"], "descending")

    def test_record_list_and_query_remain_distinct_and_like_text_is_not_a_sort(self):
        query = "short_descriptionLIKEORDERBYpriority^ORDERBYDESCsys_updated_on"
        record_list = "active=true^ORDERBYnumber"
        url = "https://example.test/incident.do?" + urlencode({
            "sysparm_query": query,
            "sysparm_record_list": record_list,
            "unrelated": "ORDERBYsecret_field",
        })
        facts = self.sorts(self.summarize(make_job(url=url)))
        self.assertEqual(len(facts), 2)
        self.assertEqual(
            {(fact["parameter"], fact["sort_field"], fact["direction"],
              fact["raw_parameter_value"]) for fact in facts},
            {("sysparm_query", "sys_updated_on", "descending", query),
             ("sysparm_record_list", "number", "ascending", record_list)},
        )
        only_like = "https://example.test/incident_list.do?" + urlencode({
            "sysparm_query": "short_descriptionLIKEORDERBYpriority",
        })
        self.assertEqual(self.sorts(self.summarize(make_job(url=only_like))), [])

    def test_answers_questions_gold_and_actions_do_not_create_ui_facts(self):
        job = make_job("[11] checkbox 'Persisted value', checked=false")
        job.update(
            question="QUESTION_SENTINEL asks about ORDERBYsecret_question",
            question_text="QUESTION_TEXT_SENTINEL",
            candidate_final="OLD_ANSWER_SENTINEL checked=true",
            old_answer="OLD_FINAL_SENTINEL",
            answer_gold="GOLD_SENTINEL",
            messages=[{"role": "user", "content":
                       "PROMPT_SENTINEL [98] radio 'Invented', checked=true"}],
        )
        source = job["catalog"]["sources"]["synthetic:4"]
        source["action"] = "click('11') ACTION_SENTINEL"
        source["answer_gold"] = "SOURCE_GOLD_SENTINEL"
        job["catalog"]["sources"]["synthetic:task"] = {
            "kind": "task", "task": "TASK_SENTINEL says select the checkbox",
            "url": "https://example.test/list.do?sysparm_query=ORDERBYtask_field",
            "observation": "[99] checkbox 'TASK_OBSERVATION_SENTINEL', checked=true",
        }
        job["reference_index"] = build_index(job["catalog"])
        result = self.summarize(job)
        facts = self.choices(result)
        self.assertEqual(len(self.choices(result)) + len(self.sorts(result)), 1)
        self.assertEqual(len(facts), 1)
        self.assertIs(facts[0]["state"], False)
        self.assertNotIn("SENTINEL", json.dumps(result))
        for forbidden_key in ("post_action_state", "after_state", "complete_option_group"):
            self.assertNotIn(forbidden_key, facts[0])

    def test_large_snapshot_truncates_only_at_fact_boundaries(self):
        observation = "\n".join(
            f"[{index}] checkbox 'Option {index}, {'x' * 80}', checked=false"
            for index in range(1, 3001)
        )
        result = self.summarize(make_job(observation))
        self.assertTrue(result["truncated"])
        facts = self.choices(result)
        self.assertGreater(len(facts), 0)
        self.assertLess(len(facts), 3000)
        self.assertEqual(result["coverage"]["choice_states"], {
            "observed": 3000, "emitted": len(facts), "omitted": 3000 - len(facts)})
        for fact in facts:
            index = int(fact["node_id"])
            self.assertIn(index, range(1, 3001))
            self.assertEqual(fact["label"], f"Option {index}, {'x' * 80}")
            self.assertEqual(fact["ref"], f"S2.O{index}")
            self.assertEqual(fact["role"], "checkbox")
            self.assertEqual(fact["attribute"], "checked")
            self.assertIs(fact["state"], False)
            self.assertIsNone(fact["group"])
            self.assertIsInstance(fact["ancestors"], list)

    def test_single_oversized_fact_is_not_silently_shortened(self):
        label = "Complete label " + "x" * 18000
        result = self.summarize(make_job(f"[11] checkbox '{label}', checked=false"))
        self.assertTrue(result["truncated"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["coverage"]["choice_states"], {
            "observed": 1, "emitted": 0, "omitted": 1})

    def test_duplicate_attributes_cannot_be_swallowed_into_a_label(self):
        lines = [
            "[1] radio 'Option', checked='false', describedby='hint', checked='true'",
            "[2] checkbox 'Option', checked=false, checked=true",
            "[3] option 'Option', selected='true', title='test', selected='false'",
            "[4] radio 'Valid option', checked=false",
        ]
        result = self.summarize(make_job("\n".join(lines)))
        facts = self.choices(result)
        self.assertEqual([f["node_id"] for f in facts], ["4"])
        self.assertIs(facts[0]["state"], False)
        self.assertEqual(result["parse_diagnostics"]["unparsed_choice_lines"], 3)
        self.assertNotIn("Option', checked=", json.dumps(result))

    def test_visible_and_disabled_are_explicit_or_unknown(self):
        result = self.summarize(make_job("\n".join([
            "[1] checkbox 'Hidden and disabled', checked=true, visible=False, disabled='true'",
            "[2] checkbox 'Visible and enabled', checked=false, visible, disabled=False",
            "[3] checkbox 'State only', checked=true",
        ])))
        facts = {f["node_id"]: f for f in self.choices(result)}
        self.assertIs(facts["1"]["visible"], False)
        self.assertIs(facts["1"]["disabled"], True)
        self.assertIs(facts["2"]["visible"], True)
        self.assertIs(facts["2"]["disabled"], False)
        self.assertIsNone(facts["3"]["visible"])
        self.assertIsNone(facts["3"]["disabled"])

    def test_owns_and_controls_join_only_explicit_unique_ids_in_same_frame(self):
        result = self.summarize(make_job("\n".join([
            "RootWebArea 'Outer page'",
            "\t[10] combobox 'Storage', owns='popup'",
            "\t[11] combobox 'Misleading label owner', owns='LabelOnly'",
            "\t[12] button 'Open popup', controls='popup'",
            "\t[popup] listbox 'Choices'",
            "\t\t[20] option 'A', selected=true",
            "\t[other] listbox 'LabelOnly'",
            "\t\t[21] option 'B', selected=false",
            "\t[frame] Iframe 'Another frame'",
            "\t\tRootWebArea 'Inner page'",
            "\t\t\t[popup] listbox 'Choices'",
            "\t\t\t\t[22] option 'C', selected=true",
        ])))
        facts = {f["node_id"]: f for f in self.choices(result)}
        self.assertEqual({(o["relation"], o["owner"]["node_id"], o["target_id"])
                          for o in facts["20"]["owners"]},
                         {("owns", "10", "popup"), ("controls", "12", "popup")})
        self.assertEqual(facts["21"]["owners"], [])
        self.assertEqual(facts["22"]["owners"], [])

    def test_duplicate_target_ids_are_not_resolved_by_label(self):
        result = self.summarize(make_job("\n".join([
            "[10] combobox 'Owner', owns='popup'",
            "[popup] listbox 'First'",
            "\t[11] option 'A', selected=true",
            "[popup] listbox 'Second'",
            "\t[12] option 'B', selected=false",
        ])))
        self.assertTrue(all(f["owners"] == [] for f in self.choices(result)))

    def test_group_search_stops_at_document_boundaries(self):
        result = self.summarize(make_job("\n".join([
            "[outer] listbox 'Outer choices'",
            "\t[frame] Iframe 'Inner document'",
            "\t\tRootWebArea 'Inner page'",
            "\t\t\t[inner] option 'Inner choice', selected=true",
        ])))
        facts = self.choices(result)
        self.assertEqual(len(facts), 1)
        self.assertIsNone(facts[0]["group"])
        self.assertEqual(facts[0]["owners"], [])

    def test_unparsed_document_still_blocks_cross_frame_ownership(self):
        for role in ("Iframe", "RootWebArea"):
            with self.subTest(role=role):
                result = self.summarize(make_job("\n".join([
                    "[owner] combobox 'Outer owner', owns='popup'",
                    f"[frame] {role} 'Inner document', visible=true, visible=false",
                    "\t[popup] listbox 'Inner popup'",
                    "\t\t[inner] option 'Inner choice', selected=true",
                ])))
                facts = self.choices(result)
                self.assertEqual(len(facts), 1)
                self.assertEqual(facts[0]["owners"], [])

    def test_unparsed_duplicate_id_still_makes_ownership_ambiguous(self):
        result = self.summarize(make_job("\n".join([
            "[owner] combobox 'Owner', owns='popup'",
            "[popup] listbox 'First popup', visible=true, visible=false",
            "[popup] listbox 'Second popup'",
            "\t[option] option 'Choice', selected=true",
        ])))
        facts = self.choices(result)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["owners"], [])

    def test_source_and_group_budget_is_balanced_and_reports_omissions(self):
        long_group = "\n".join(
            f"\t[{i}] checkbox 'Option {i} {'x' * 90}', checked=false" for i in range(1, 501))
        job = make_job("[bulk] group 'Many choices'\n" + long_group +
                       "\n[small] group 'Small group'\n\t[501] checkbox 'Important small group', checked=true")
        job["catalog"]["sources"]["zz_later:1"] = {
            "kind": "state", "url": "https://example.test/other.do",
            "observation": "[a] radiogroup 'Later source'\n\t[b] radio 'Later choice', checked=true"}
        job["reference_index"] = build_index(job["catalog"])
        result = self.summarize(job)
        facts = self.choices(result)
        self.assertTrue(result["truncated"])
        self.assertEqual({s["source_id"] for s in result["sources"]}, {"synthetic:4", "zz_later:1"})
        self.assertIn("501", {f["node_id"] for f in facts})
        self.assertIn("b", {f["node_id"] for f in facts})
        self.assertEqual(result["coverage"]["choice_states"]["observed"], 502)
        self.assertEqual(result["coverage"]["choice_states"]["emitted"], len(facts))
        groups = [g for s in result["sources"] for g in s["groups"]]
        self.assertEqual(len(groups), 3)
        self.assertTrue(any(g["coverage"]["omitted"] > 0 for g in groups))

    def test_shared_source_and_group_metadata_are_not_repeated_for_each_choice(self):
        observation = "[10] radiogroup 'Options'\n" + "\n".join(
            f"\t[{i}] radio 'Option {i}', checked=false" for i in range(11, 61))
        result = self.summarize(make_job(observation))
        self.assertFalse(result["truncated"])
        self.assertEqual(len(self.choices(result)), 50)
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(len(result["sources"][0]["groups"]), 1)
        raw = json.dumps(result)
        self.assertEqual(raw.count('"observation_sha256"'), 1)
        self.assertEqual(raw.count('"source_id"'), 1)


if __name__ == "__main__":
    unittest.main()
