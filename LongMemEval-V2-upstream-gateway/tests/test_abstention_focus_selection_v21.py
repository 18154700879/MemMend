"""Bounded prompt, source-fact navigation and blindness contracts for v21."""
from __future__ import annotations

import copy
import json
import unittest
from unittest.mock import patch

from memory_modules.abstention_component_view_v20 import selection_view
from memory_modules.abstention_focus_selection_v21 import focus_instructions_and_navigation
from memory_modules.abstention_state_index import _hash
from memory_modules.condition_evidence import resolve
from tests.test_abstention_component_view_v20 import FACTORIES, job_for, reseal_candidate
from tests.test_web_review_packet import data_url


class FocusSelectionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def test_four_short_prompts_and_navigation_preserve_complete_evidence(self):
        for kind in FACTORIES:
            with self.subTest(kind=kind):
                job = job_for(kind)
                view, images, bindings = selection_view(job)
                frozen = copy.deepcopy((job, view, images, bindings))
                instructions, nav = focus_instructions_and_navigation(job, view)
                self.assertEqual((job, view, images, bindings), frozen)
                self.assertEqual((instructions, nav), focus_instructions_and_navigation(job, view))
                self.assertGreaterEqual(len(instructions.split()), 100)
                self.assertLessEqual(len(instructions.split()), 200)
                for text in ("do not execute", "original images", "Other\nAX text is omitted", "only a locator", "UNRESOLVED"):
                    self.assertIn(text, instructions)
                self.assertEqual(set(nav), {"version", "mechanism", "purpose", "question_conditions", "sources", "question_image_refs", "witnesses"})
                self.assertEqual(nav["mechanism"], view["candidate_mechanism"])
                self.assertEqual([s["source_id"] for s in nav["sources"]], [c["source_id"] for c in view["components"]])
                self.assertNotIn("question_stem", nav["question_conditions"])
                self.assertNotIn("ANSWER_SECRET", json.dumps(nav))
                self.assertNotIn(job["program_candidate"]["answer"], instructions + json.dumps(nav))
                for source in nav["sources"]:
                    component = view["components"][source["component_index"]]
                    for key in ("source_id", "role", "name", "start_line", "end_line"):
                        self.assertEqual(source[key], component[key])
                    for ref in source["image_refs"]:
                        self.assertEqual(job["image_refs"][ref]["source_id"], source["source_id"])
                for ref in nav["question_image_refs"]:
                    self.assertEqual(job["image_refs"][ref]["kind"], "question")
                if kind == "completion":
                    self.assertNotIn("replacement", instructions)
                    self.assertNotIn("column", instructions)
                if kind == "inventory":
                    self.assertNotIn("deletion", instructions)

    def test_navigation_facts_and_refs_are_exact_source_witness_values(self):
        for kind in FACTORIES:
            with self.subTest(kind=kind):
                job = job_for(kind)
                nav = focus_instructions_and_navigation(job, selection_view(job)[0])[1]
                proof = job["program_candidate"]["proof"]
                for item, source in zip(nav["witnesses"], proof["sources"]):
                    self.assertEqual(item["source_id"], source["source_id"])
                    if kind == "owned":
                        self.assertEqual(item["recorded_owned_button_count"], len(source["owned_buttons"]))
                        self.assertEqual([b["name"] for b in item["buttons"]], [b["name"] for b in source["owned_buttons"]])
                        self.assertTrue(all(b["owner_field"] == source["field"]["name"] for b in item["buttons"]))
                    elif kind == "completion":
                        self.assertEqual(item["recorded_link_count"], len(source["links"]))
                        self.assertEqual([f["value"] for f in item["status_fields"]], [f["value"] for f in source["status_fields"]])
                    elif kind == "retained":
                        for key in ("anchor", "target", "marker"):
                            for name, value in item[key].items():
                                self.assertEqual(value, source[key][name])
                    else:
                        self.assertEqual(item["recorded_field_count"], len(source["fields"]))
                        self.assertEqual(item["fields"], [{"name": f["name"], "role": f["role"]} for f in source["fields"]])
                        if "marked_value" in item:
                            self.assertEqual(item["marked_value"], proof["marked_post_value"])

                    def check(value):
                        if isinstance(value, list):
                            for child in value:
                                check(child)
                        elif isinstance(value, dict):
                            for key, child in value.items():
                                if key == "refs" or key.endswith("_refs"):
                                    for ref in child:
                                        original = resolve(ref, job["catalog"], job["reference_index"])
                                        self.assertEqual(original["source_id"], item["source_id"])
                                        self.assertEqual(original["field"], "observation")
                                elif isinstance(child, (dict, list)):
                                    check(child)
                    check(item)

    def test_private_answers_and_metadata_cannot_change_or_enter_navigation(self):
        for kind in FACTORIES:
            with self.subTest(kind=kind):
                job = job_for(kind)
                view = selection_view(job)[0]
                expected = focus_instructions_and_navigation(job, view)
                job.update(question_id="PRIVATE_ID_SECRET", candidate_final="CURRENT_SECRET", answer_gold="GOLD_SECRET",
                           score_bool=True, is_abstention_problem=True, category="CATEGORY_SECRET")
                job["program_candidate"]["answer"] = "CANDIDATE_SECRET"
                reseal_candidate(job)
                self.assertEqual(focus_instructions_and_navigation(job, view), expected)
                self.assertNotIn("SECRET", json.dumps(expected))

    def test_fabricated_view_proof_and_original_image_cannot_supply_navigation(self):
        for alteration in ("kind", "span", "source", "proof_count", "image"):
            with self.subTest(alteration=alteration):
                job = job_for()
                view = selection_view(job)[0]
                if alteration == "kind":
                    view["candidate_mechanism"] = "completion_links"
                elif alteration == "span":
                    view["components"][0]["raw_text"] = "FORGED LOCAL CONTENT"
                    view["components"][0]["raw_sha256"] = _hash("FORGED LOCAL CONTENT")
                elif alteration == "source":
                    view["components"][0]["source_id"] = "different:0"
                elif alteration == "proof_count":
                    job["program_candidate"]["proof"]["sources"][0]["recorded_owned_button_count"] = 5
                    reseal_candidate(job)
                else:
                    image = next(p for p in job["source_messages"][1]["content"] if p["type"] == "image_url")
                    image["image_url"]["url"] = data_url("FORGED IMAGE")
                with self.assertRaises(ValueError):
                    focus_instructions_and_navigation(job, view)


if __name__ == "__main__":
    unittest.main()
