"""Offline checks of source identity and information boundaries in v14."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from memory_modules import abstention_evidence_v14 as protocol
from memory_modules.condition_evidence import resolve

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050"


def selected_rows(path, ids):
    found = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["question_id"] in ids:
                found[row["question_id"]] = row
            if set(found) == set(ids):
                return found
    raise AssertionError("Missing frozen fixture")


class CompactEvidenceViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SOURCE.is_dir():
            raise unittest.SkipTest("Frozen source fixtures unavailable")
        ids = {"191184f3", "c4c0e117", "11cc7ac2", "329742b1"}
        cls.records = selected_rows(SOURCE / "per_question.jsonl", ids)
        cls.prompts = selected_rows(SOURCE / "prompt_rows.jsonl", ids)

    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("No network")))

    def job(self, qid="191184f3"):
        return protocol.build_generation_job(self.records[qid], self.prompts[qid],
                                             "CURRENT_ANSWER_SENTINEL", domain="enterprise")

    def view(self, job):
        return json.loads(job["messages"][1]["content"][1]["text"].split("\n", 1)[1])

    def test_exact_quotes_include_unchanged_fields_and_recorded_history(self):
        job = self.job()
        view = self.view(job)
        quotes = {}
        for item in view["exact_quotes"]:
            for ref in item["refs"]:
                original = resolve(ref, job["catalog"], job["reference_index"])
                self.assertEqual(original["quote"], item["quote"])
                quotes[ref] = item["quote"]
        retained = [field for pair in view["comparison"]["pairs"] for component in pair["components"]
                    for field in component["retained_names"]]
        for field in retained:
            self.assertTrue(set(field["first_refs"] + field["second_refs"]).issubset(quotes))
        resolution = [field for field in retained if field["name"] == "Resolution code"]
        self.assertTrue(resolution)
        self.assertTrue(any("Duplicate" in quotes[ref] for field in resolution for ref in field["second_refs"]))
        self.assertTrue(any("Closed was Assess" in item["quote"] for item in view["exact_quotes"]))
        for task in view["tasks"]:
            self.assertEqual(task["task"], job["catalog"]["sources"][task["source_id"]]["task"])

    def test_blind_generation_excludes_old_current_gold_and_class_labels(self):
        qid = "11cc7ac2"
        before = self.job(qid)["messages"]
        record, prompt = copy.deepcopy(self.records[qid]), copy.deepcopy(self.prompts[qid])
        record.update(response_raw="ORIGINAL_LEAK_SENTINEL", response_parsed_boxed="ORIGINAL_LEAK_SENTINEL", score_bool=True)
        prompt.update(answer_gold="GOLD_LEAK_SENTINEL", is_abstention_problem=not prompt["is_abstention_problem"])
        after = protocol.build_generation_job(record, prompt, "NEW_CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(before, after["messages"])
        serialized = json.dumps(after["messages"])
        for token in ("CURRENT_ANSWER_SENTINEL", "NEW_CURRENT_SENTINEL", "GOLD_LEAK_SENTINEL", "ORIGINAL_LEAK_SENTINEL"):
            self.assertNotIn(token, serialized)

    def test_paired_images_deduplicate_bytes_without_losing_state_bindings(self):
        job = self.job()
        content = job["messages"][1]["content"]
        images = [part for part in content if part["type"] == "image_url"]
        full_images = [part for part in job["source_messages"][1]["content"] if part["type"] == "image_url"]
        self.assertEqual(len(full_images), 3)
        self.assertEqual(len(images), 2)
        self.assertEqual({part["image_url"]["url"] for part in images},
                         {part["image_url"]["url"] for part in full_images})
        bindings = job["packet_diagnostics"]["generation_image_bindings"]
        self.assertEqual({b["source_id"] for b in bindings}, {"110d48d3:50", "110d48d3:51", "110d48d3:52"})
        damaged = copy.deepcopy(job)
        next(iter(damaged["image_refs"].values()))["data_url_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "image_binding_mismatch"):
            protocol.paired_images(damaged, {b["source_id"] for b in bindings})

    def test_selector_restores_every_original_image_and_text_with_only_current_and_new(self):
        job = self.job("c4c0e117")
        original = copy.deepcopy(job["source_messages"])
        job["v14_generation_result"] = {"status": "proposal", "answer": "Bounded new answer"}
        selection = protocol.build_selection_job(job, ["CURRENT_ANSWER_SENTINEL", "OLD_POOL_SENTINEL", "Bounded new answer"],
                                                  "CURRENT_ANSWER_SENTINEL", domain="enterprise")
        self.assertEqual(selection["messages"][1]["content"][:-1], original[1]["content"])
        self.assertEqual(set(selection["gate_answers"].values()), {"CURRENT_ANSWER_SENTINEL", "Bounded new answer"})
        self.assertNotIn("OLD_POOL_SENTINEL", json.dumps(selection["messages"]))
        self.assertEqual(job["source_messages"], original)

    def test_over_budget_skips_without_truncating_a_view_or_issuing_selection(self):
        with patch.object(protocol, "MAX_VIEW_CHARS", 1):
            job = self.job("11cc7ac2")
        self.assertEqual(job["skip_status"], "compact_view_over_budget")
        self.assertEqual(job["messages"], [])
        self.assertTrue(job["source_messages"])
        job["v14_generation_result"] = {"status": "skipped", "answer": None}
        selection = protocol.build_selection_job(job, ["CURRENT_ANSWER_SENTINEL", "old"],
                                                  "CURRENT_ANSWER_SENTINEL", domain="enterprise")
        self.assertEqual(selection["messages"], [])

    def test_no_record_pair_keeps_original_scope_and_does_not_synthesize_missing_state(self):
        job = self.job("329742b1")
        self.assertEqual(job["skip_status"], "no_reliable_same_object_comparison")
        self.assertEqual(job["messages"], [])
        self.assertEqual(job["comparison_coverage"]["pairs_emitted"], 0)


if __name__ == "__main__":
    unittest.main()
