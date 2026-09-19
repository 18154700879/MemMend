from __future__ import annotations

import copy
import hashlib
import json
import unittest

from memory_modules.condition_evidence import (MAX_UNIT_CHARS, annotated_messages, build_index,
    lookup_evidence, repair_targets, resolve, source_directory)
from tests.condition_review_v2_fixtures import find_ref, source_catalog, state
from tests.review_fixtures import catalog, prompt


class ConditionEvidenceTest(unittest.TestCase):
    def test_round_trip_preserves_unicode_brackets_offsets_and_hashes(self):
        text = "[a1] RootWebArea '设备'\r\n\t[a2] checkbox '✔ Adobe Photoshop', checked=False\r\n  StaticText 'A … B'\n"
        source = source_catalog(state("t:3", text))
        index = build_index(source)
        for ref, unit in index["units"].items():
            result = resolve(ref, source, index)
            original = source["sources"][result["source_id"]][result["field"]]
            self.assertEqual(result["quote"], original[result["start"]:result["end"]])
            self.assertEqual(result["source_sha256"], hashlib.sha256(original.encode()).hexdigest())
            self.assertEqual(result["quote_sha256"], hashlib.sha256(unit["text"].encode()).hexdigest())
        declaration = resolve(find_ref(index, "checkbox"), source, index)
        self.assertEqual(declaration["control_id"], "a2")
        self.assertIn("[a2]", declaration["quote"])
        self.assertIn("✔", declaration["quote"])

    def test_changed_source_rejected_even_outside_selected_slice(self):
        source = catalog()
        index = build_index(source)
        ref = find_ref(index, "combobox")
        source["sources"][index["units"][ref]["source_id"]]["observation"] += "\nchanged"
        with self.assertRaisesRegex(ValueError, "source_changed"):
            resolve(ref, source, index)

    def test_long_lines_have_bounded_units_and_only_declaration_owns_control(self):
        text = "[a2] textbox '" + "字" * (MAX_UNIT_CHARS * 3) + "', value='x'\n"
        source = source_catalog(state("t:1", text))
        index = build_index(source)
        refs = index["sources"]["t:1"]["fields"]["observation"]["refs"]
        self.assertEqual("".join(resolve(r, source, index)["quote"] for r in refs), text.rstrip("\n"))
        self.assertTrue(all(len(index["units"][r]["text"]) <= MAX_UNIT_CHARS for r in refs))
        self.assertEqual([index["units"][r]["control_id"] for r in refs], ["a2", None, None, None])

    def test_reference_aliases_ranges_quotes_and_foreign_examples_are_not_citations(self):
        source = catalog()
        index = build_index(source)
        for value in ["S1", "S3.O1-O7", "[S3.O1]", "EX1.O1", "Storage", "", None, [], {}]:
            self.assertIsNone(resolve(value, source, index))

    def test_same_control_number_stays_bound_to_its_form(self):
        source = source_catalog(state("change:0", "[a538] LabelText 'Related Search'"),
                                state("problem:0", "[a538] combobox 'Search resource' value='Knowledge'"))
        index = build_index(source)
        change = resolve(find_ref(index, "a538", sid="change:0"), source, index)
        problem = resolve(find_ref(index, "a538", sid="problem:0"), source, index)
        self.assertNotEqual(change["source_id"], problem["source_id"])
        self.assertIn("LabelText", change["quote"])
        self.assertIn("combobox", problem["quote"])

    def test_four_large_sources_receive_fair_nonempty_lookup_shares(self):
        sizes = [12800, 13481, 13248, 10997]
        sources = []
        for n, size in enumerate(sizes):
            body = ("[a1] textbox 'Managed by' value=''\n" * (size // 32 + 2))[:size]
            sources.append(state(f"t{n}:0", body))
        source = source_catalog(*sources)
        before = copy.deepcopy(source)
        index = build_index(source)
        result = lookup_evidence(list(index["aliases"]), source, index, question="What is Managed by?")
        self.assertEqual([r["original_chars"] for r in result["results"]], sizes)
        self.assertEqual([r["budget_allocation"] for r in result["results"]], [6000] * 4)
        self.assertTrue(all(r["text"] and r["source_nonempty"] and r["truncated_for_budget"] for r in result["results"]))
        self.assertEqual(sum(r["returned_chars"] for r in result["results"]), 24000)
        self.assertEqual(source, before)

    def test_small_sources_redistribute_budget_and_empty_source_is_explicit(self):
        source = source_catalog(state("t1:0", "[1] textbox 'Short'"), state("t2:0", ""),
                                state("t3:0", "[1] textbox 'Long'\n" * 2000))
        index = build_index(source)
        result = lookup_evidence(["S1", "S2", "S3"], source, index)
        self.assertFalse(result["results"][1]["source_nonempty"])
        self.assertFalse(result["results"][1]["truncated_for_budget"])
        self.assertGreater(result["results"][2]["returned_chars"], 23000)
        tiny = lookup_evidence(["S1", "S3"], source, index, max_chars=1)
        self.assertTrue(tiny["results"][1]["source_nonempty"])
        self.assertEqual(tiny["results"][1]["text"], "")
        self.assertEqual(tiny["results"][1]["truncation_reason"], "budget_exhausted")
        self.assertFalse(tiny["results"][1]["complete_saved_scope"])

    def test_reference_lookup_prioritizes_own_label_and_ancestor_context(self):
        text = "[1] RootWebArea 'Incident'\n  [2] group 'Main form'\n    [3] LabelText 'Owner Mandatory - must be populated'\n    [4] textbox 'Owner', required=True\n"
        source = source_catalog(state("t:0", text))
        index = build_index(source)
        ref = find_ref(index, "textbox")
        result = lookup_evidence([ref], source, index)["results"][0]
        self.assertTrue(result["text"].startswith("[" + ref + "]"))
        self.assertIn("LabelText", result["text"])
        self.assertIn("group 'Main form'", result["text"])

    def test_lookup_rejects_malformed_targets_and_budget(self):
        source = catalog()
        index = build_index(source)
        for targets in [None, [], [None], [[]], [{}], ["S1", "S1"], ["EX1"], ["S1"] * 5]:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                lookup_evidence(targets, source, index)
        for budget in [None, 0, -1, 24001, 1.5, True]:
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                lookup_evidence(["S1"], source, index, max_chars=budget)

    def test_repair_targets_deduplicate_sources_and_tolerate_bad_check_ids(self):
        source = catalog()
        index = build_index(source)
        value = {"checks": [{"id": [], "refs": ["S1"]}, {"id": "scope", "refs": ["S2.O999"]},
                            {"id": "answer", "refs": ["S3.O4", "S3.O5", None]}]}
        self.assertEqual(repair_targets(value, index, [{"check_id": "answer"}, {"check_id": []}]), ["S3.O4", "S2"])

    def test_prompt_preserves_question_analysis_images_and_original_data(self):
        row = prompt()
        before = copy.deepcopy(row)
        source = catalog(row)
        index = build_index(source)
        messages, archived = annotated_messages(row, source, index)
        self.assertEqual(row, before)
        self.assertEqual(archived, [before["messages"][0]])
        old_parts = before["messages"][1]["content"]
        new_parts = messages[0]["content"]
        self.assertEqual([p for p in old_parts if p["type"] == "image_url"],
                         [p for p in new_parts if p["type"] == "image_url"])
        self.assertEqual(old_parts[-2:], new_parts[-2:])
        self.assertIn("The selector offers 1TB.", json.dumps(messages))
        self.assertIn("[S3.O4]", json.dumps(messages))
        self.assertEqual(source_directory(source, index)[-1]["fields"]["observation"]["source_chars"],
                         len(source["sources"]["trajectory:4"]["observation"]))

    def test_inconsistent_saved_messages_do_not_silently_drop_sources(self):
        row = prompt()
        source = catalog(row)
        row["messages"][1]["content"].pop(1)
        with self.assertRaisesRegex(ValueError, "saved_messages_do_not_match_memory"):
            annotated_messages(row, source, build_index(source))


if __name__ == "__main__":
    unittest.main()
