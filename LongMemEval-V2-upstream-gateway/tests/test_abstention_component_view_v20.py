"""Offline source-integrity and complete-component tests for the v20 view."""
from __future__ import annotations

import copy
import hashlib
import json
import unittest
from unittest.mock import patch

from memory_modules.abstention_component_view_v20 import selection_view
from memory_modules.abstention_evidence_v19 import build_generation_job
from memory_modules.abstention_state_index import _hash
from memory_modules.focused_search import tree_nodes
from tests.test_abstention_retained_field_candidates import fixture as retained_fixture, refresh, rewrite
from tests.test_abstention_owned_button_candidates import prompt as owned_fixture
from tests.test_abstention_field_inventory_candidates import fixture as inventory_fixture
from tests.test_abstention_completion_link_candidates import prompt as completion_fixture, completion_body
from tests.test_review_web_evidence import record
from tests.test_web_review_packet import data_url


FACTORIES = {"retained": retained_fixture, "owned": owned_fixture,
             "inventory": inventory_fixture, "completion": completion_fixture}


def job_for(kind="owned", prompt=None):
    row = FACTORIES[kind]() if prompt is None else prompt
    job = build_generation_job(record(row, "ORIGINAL_ANSWER_SECRET", False), row,
                               "CURRENT_ANSWER_SECRET", domain="enterprise")
    if job["skip_status"]:
        raise AssertionError(job["skip_status"])
    return job


def reseal_candidate(job):
    candidate = job["program_candidate"]
    candidate["proof_sha256"] = _hash({k: v for k, v in candidate.items() if k != "proof_sha256"})


class ComponentViewTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def test_four_mechanisms_have_exact_full_component_slices_and_preserve_input(self):
        for kind in FACTORIES:
            with self.subTest(kind=kind):
                job = job_for(kind)
                original = copy.deepcopy(job)
                view, images, bindings = selection_view(job)
                self.assertEqual(job, original)
                self.assertEqual((view, images, bindings), selection_view(job))
                states = {sid: s for sid, s in job["catalog"]["sources"].items() if s["kind"] == "state"}
                self.assertEqual({c["source_id"] for c in view["components"]}, set(states))
                self.assertEqual({s["source_id"] for s in view["sources"]}, set(states))
                for component in view["components"]:
                    source = states[component["source_id"]]
                    lines, nodes = tree_nodes(source["observation"])
                    a, b = component["start_line"], component["end_line"]
                    self.assertIs(type(a), int)
                    self.assertIs(type(b), int)
                    self.assertEqual(component["raw_text"], "".join(lines[a - 1:b]))
                    self.assertEqual(component["raw_sha256"], hashlib.sha256(component["raw_text"].encode()).hexdigest())
                    self.assertEqual(component["raw_lines_sha256"], _hash(lines[a - 1:b]))
                    self.assertEqual(component["observation_sha256"], hashlib.sha256(source["observation"].encode()).hexdigest())
                    if component["role"] is not None:
                        matches = [n for n in nodes if n["start"] + 1 == a and n["role"] == component["role"]]
                        self.assertEqual(len(matches), 1)
                        self.assertEqual(matches[0]["end"], b)
                    for owner in component["owner_context"]:
                        self.assertEqual(owner["raw_text"], lines[owner["start_line"] - 1])
                self.assertEqual({b["ref"]: b for b in bindings}, job["image_refs"])
                self.assertFalse(view["semantic_entailment_checked"])
                self.assertIn("other AX text is omitted", view["scope"])
                self.assertNotIn("ANSWER_SECRET", json.dumps(view))

    def test_owned_view_keeps_neighbor_ownership_inside_entire_named_form(self):
        job = job_for()
        component = selection_view(job)[0]["components"][0]
        witness = job["program_candidate"]["proof"]["sources"][0]
        self.assertLess(component["start_line"], witness["local_group"]["start_line"])
        self.assertGreater(component["end_line"], witness["local_group"]["end_line"])
        self.assertIn("Look up value for field: Configuration item", component["raw_text"])
        self.assertIn("Preview record for field: Assignment group", component["raw_text"])
        self.assertIn("Change Request form section", component["raw_text"])
        self.assertEqual(component["owner_context"][0]["role"], "RootWebArea")

    def test_completion_keeps_all_main_content_links_and_separate_excluded_list_page(self):
        body = completion_body(links=("Inspect output",)).replace(
            "\t\t\t\t[40] status", "\t\t\t\t[50] link 'Outside status section link', visible\n\t\t\t\t[40] status")
        prompt = completion_fixture()
        prompt["memory_context"][1]["value"] = prompt["memory_context"][1]["value"].replace(completion_body(), body)
        refresh(prompt)
        view, _, bindings = selection_view(job_for("completion", prompt))
        first, second = view["components"]
        self.assertIn("Outside status section link", first["raw_text"])
        self.assertNotIn("GLOBAL CHROME LINK", first["raw_text"])
        self.assertIn("Open record: JOB", second["raw_text"])
        self.assertFalse(second["candidate_witness_state"])
        self.assertEqual({b["source_id"] for b in bindings}, {"trace:0", "trace:1", None})

    def test_all_tasks_state_metadata_and_kb_text_are_preserved(self):
        job = job_for("inventory", inventory_fixture(kb=True))
        view, _, bindings = selection_view(job)
        tasks = {s["source_id"]: s for s in view["tasks"]}
        states = {s["source_id"]: s for s in view["sources"]}
        for sid, source in job["catalog"]["sources"].items():
            if source["kind"] == "task":
                self.assertEqual(tasks[sid]["task"], source["task"])
                self.assertEqual(tasks[sid]["complete_saved_text"], source["complete_saved_text"])
            else:
                for key, value in source.items():
                    if key != "observation":
                        self.assertEqual(states[sid][key], value)
        kb = next(c for c in view["components"] if c["source_id"] == "knowledge:2")
        self.assertEqual(kb["raw_text"], job["catalog"]["sources"]["knowledge:2"]["observation"])
        self.assertTrue(kb["complete_original_observation"])
        self.assertIn("knowledge:2", {b["source_id"] for b in bindings})

    def test_unused_dialog_state_keeps_complete_main_content_or_entire_observation(self):
        for wrap in (False, True):
            with self.subTest(wrap=wrap):
                prompt = retained_fixture(count=3)
                rewrite(prompt, "combobox 'Status' value='Approved'", "combobox 'Status' value='Reviewing'", only_state=0)
                for part in prompt["memory_context"]:
                    if part["type"] != "text" or not part["value"].startswith("State "):
                        continue
                    prefix, body = part["value"].split("- AXTree:\n", 1)
                    if wrap:
                        lines = body.splitlines(keepends=True)
                        body = lines[0] + "  [90] main '', visible\n    [91] Iframe 'Main Content', visible\n      [92] RootWebArea 'Record ABC12345'\n" + "".join("      " + line for line in lines[1:])
                    if part["value"].startswith("State 0 "):
                        depth = "        " if wrap else "  "
                        body += depth + "[97] dialog 'Unsaved transition warning', visible\n" + depth + "  [98] button 'Do not discard this state', visible\n"
                    if wrap:
                        body += "  [99] navigation 'OUTSIDE GLOBAL NAVIGATION', visible\n"
                    part["value"] = prefix + "- AXTree:\n" + body
                refresh(prompt)
                job = job_for("retained", prompt)
                component = selection_view(job)[0]["components"][0]
                self.assertFalse(component["candidate_witness_state"])
                self.assertIn("Unsaved transition warning", component["raw_text"])
                self.assertIn("Do not discard this state", component["raw_text"])
                self.assertIn("value='Reviewing'", component["raw_text"])
                self.assertTrue(component["dialog_present_in_original_state"])
                if wrap:
                    self.assertEqual(component["kind"], "dialog_requires_complete_main_content")
                    self.assertNotIn("OUTSIDE GLOBAL NAVIGATION", component["raw_text"])
                else:
                    self.assertTrue(component["complete_original_observation"])

    def test_identical_image_bytes_deduplicate_without_losing_any_identity(self):
        prompt = retained_fixture()
        original = data_url("same pixels for two saved identities")
        for part in prompt["memory_context"]:
            if part["type"] == "image":
                part["value"] = original
        prompt["question_image"] = original
        refresh(prompt)
        job = job_for("retained", prompt)
        view, images, bindings = selection_view(job)
        self.assertEqual(len(images), 2)
        self.assertEqual(len(bindings), 3)
        self.assertEqual(view["unique_image_count"], 1)
        self.assertEqual(view["original_image_count"], 3)
        self.assertEqual({b["ref"]: b for b in bindings}, job["image_refs"])

    def test_changed_removed_or_reassociated_images_are_rejected(self):
        for mode in ("changed", "removed", "source", "rehash"):
            with self.subTest(mode=mode):
                job = job_for()
                parts = job["source_messages"][1]["content"]
                pos = next(i for i, p in enumerate(parts) if p["type"] == "image_url")
                binding = next(iter(job["image_refs"].values()))
                if mode == "removed":
                    parts.pop(pos)
                elif mode == "source":
                    binding["source_id"] = "unknown:99"
                else:
                    parts[pos]["image_url"]["url"] = data_url("changed bytes")
                    if mode == "rehash":
                        binding["data_url_sha256"] = hashlib.sha256(parts[pos]["image_url"]["url"].encode()).hexdigest()
                with self.assertRaises(ValueError):
                    selection_view(job)

    def test_rehashed_original_text_metadata_and_index_mutations_are_rejected(self):
        for mode in ("task", "observation", "metadata", "index"):
            with self.subTest(mode=mode):
                job = job_for()
                if mode == "index":
                    next(iter(job["reference_index"]["units"].values()))["line"] = 999
                else:
                    source = next(s for s in job["catalog"]["sources"].values()
                                  if s["kind"] == ("task" if mode == "task" else "state"))
                    if mode == "metadata":
                        source["position"] += 1
                    else:
                        source[mode] += "REHASHED_TAMPER"
                        if mode == "observation":
                            source["observation_sha256"] = hashlib.sha256(source[mode].encode()).hexdigest()
                with self.assertRaises(ValueError):
                    selection_view(job)

    def test_rehashed_proof_cannot_move_span_or_change_counts_quotes_or_refs(self):
        for mode in ("span", "count", "quote", "node", "refs_only", "inventory_hash", "excluded"):
            with self.subTest(mode=mode):
                job = job_for("inventory" if mode in {"refs_only", "inventory_hash"} else "completion" if mode == "excluded" else "owned")
                proof = job["program_candidate"]["proof"]
                source = proof["sources"][0]
                if mode == "span":
                    source["local_group"]["end_line"] -= 1
                elif mode == "count":
                    source["recorded_owned_button_count"] = 4
                elif mode == "quote":
                    source["field"]["quotes"][0]["quote"] += " forged"
                elif mode == "node":
                    source["component"]["node_id"] = "999"
                elif mode == "refs_only":
                    source["current_stage_refs"] = ["S999.O999"]
                elif mode == "inventory_hash":
                    source["recorded_form_sha256"] = "0" * 64
                else:
                    proof["excluded_sources"][0]["reason"] = "invented exclusion"
                reseal_candidate(job)
                with self.assertRaises(ValueError):
                    selection_view(job)

    def test_view_ignores_answer_adapter_and_never_emits_recursive_original_receipt(self):
        job = job_for("retained")
        expected = selection_view(job)
        candidate = job["program_candidate"]
        original = copy.deepcopy(candidate)
        candidate["proof"]["direct_answer_policy"] = {"original_receipt": original, "policy": "SCOPED_ANSWER_POLICY"}
        candidate["answer"] = "ADAPTED_ANSWER_SECRET"
        reseal_candidate(job)
        self.assertEqual(selection_view(job), expected)
        self.assertNotIn("SCOPED_ANSWER_POLICY", json.dumps(selection_view(job)[0]))


if __name__ == "__main__":
    unittest.main()
