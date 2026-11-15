"""Offline checks of routing, evidence scope, blind inputs and fixed selection."""
import copy
import json
import unittest
from unittest.mock import patch

from memory_modules import abstention_evidence_v15 as protocol
from memory_modules.condition_evidence import resolve
from tests.test_abstention_compact_view import SOURCE, selected_rows


class SingleStateProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SOURCE.is_dir():
            raise unittest.SkipTest("Saved source fixtures unavailable")
        ids = {"45d1e7f1", "329742b1", "50bfa714", "106c321b", "bdfef1b9", "2e90de97", "11cc7ac2"}
        cls.records = selected_rows(SOURCE / "per_question.jsonl", ids)
        cls.prompts = selected_rows(SOURCE / "prompt_rows.jsonl", ids)

    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def job(self, qid="45d1e7f1"):
        return protocol.build_generation_job(self.records[qid], self.prompts[qid], "CURRENT_SENTINEL", domain="enterprise")

    def view(self, job):
        return json.loads(job["messages"][1]["content"][1]["text"].split("\n", 1)[1])

    def test_router_uses_stem_mechanisms_and_ignores_choice_distractors(self):
        self.assertEqual(protocol.question_families("What is the default sort field?"), ["sort_groups"])
        self.assertEqual(protocol.question_families("Which fields are shown but not modifiable?"), ["field_attributes"])
        self.assertEqual(protocol.question_families("Which route should I take?\n\nA. Set a required field\nB. Sort assets"), [])
        self.assertEqual(protocol.question_families("Which mandatory field has a suggestion button?"),
                         ["control_ownership", "field_attributes"])
        self.assertEqual(protocol.question_families("Which mandatory cooling-off rule applies?"), [])
        self.assertEqual(protocol.question_families("What solid-state-drive size options can we choose?"), ["product_options"])

    def test_generation_blind_to_answers_grades_and_abstention_label(self):
        before = self.job()["messages"]
        record, prompt = copy.deepcopy(self.records["45d1e7f1"]), copy.deepcopy(self.prompts["45d1e7f1"])
        record.update(response_raw="OLD_SENTINEL", response_parsed_boxed="OLD_SENTINEL", score_bool=False)
        prompt.update(answer_gold="GOLD_SENTINEL", is_abstention_problem=not prompt["is_abstention_problem"])
        after = protocol.build_generation_job(record, prompt, "CHANGED_CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(before, after["messages"])
        for token in ("OLD_SENTINEL", "GOLD_SENTINEL", "CURRENT_SENTINEL"):
            self.assertNotIn(token, json.dumps(after["messages"]))

    def test_every_quote_and_component_reference_resolves_to_original(self):
        job = self.job("2e90de97")
        view = self.view(job)
        quoted = {}
        for entry in view["exact_quotes"]:
            for ref in entry["refs"]:
                self.assertEqual(resolve(ref, job["catalog"], job["reference_index"])["quote"], entry["quote"])
                quoted[ref] = entry["quote"]
        def check(value):
            if isinstance(value, list):
                for item in value: check(item)
            if isinstance(value, dict):
                for name, item in value.items():
                    if name == "refs" or name.endswith("_refs"):
                        self.assertTrue(set(item).issubset(quoted))
                    check(item)
        check(view["facts"])
        check(view["components"])
        self.assertTrue(any("Read only - cannot be modified" in quote for quote in quoted.values()))
        self.assertEqual({f["name"] for f in view["facts"] if f["kind"] == "field" and f["label_notes"]}, {"Number", "State"})

    def test_exact_image_dedup_keeps_each_selected_source_identity(self):
        job = self.job("bdfef1b9")
        view = self.view(job)
        bindings = job["packet_diagnostics"]["generation_image_bindings"]
        expected = {b["data_url_sha256"] for b in job["image_refs"].values()
                    if b["kind"] == "question" or b["source_id"] in {s["source_id"] for s in view["sources"]}}
        self.assertEqual({b["data_url_sha256"] for b in bindings}, expected)
        self.assertEqual(job["packet_diagnostics"]["generation_unique_images"], len(expected))

    def test_groups_remain_separate_and_sort_number_is_not_interpreted_as_count(self):
        view = self.view(self.job("bdfef1b9"))
        groups = [f for f in view["facts"] if f["kind"] == "choice_group" and f["name"] == "Section Tab Lists"]
        self.assertGreater(len(groups), 1)
        self.assertEqual(len({f["component_ref"] for f in groups}), len(groups))
        view = self.view(self.job("50bfa714"))
        self.assertTrue(any("Condition 2" in e["quote"] for e in view["exact_quotes"]))
        self.assertTrue(any("1 of 1" in e["quote"] for e in view["exact_quotes"]))
        self.assertFalse(any("sort_count" in f for f in view["facts"]))

    def test_selector_restores_full_packet_and_only_current_new_candidates(self):
        job = self.job("329742b1")
        original = copy.deepcopy(job["source_messages"])
        job["v15_generation_result"] = {"status": "proposal", "answer": "new bounded answer"}
        selection = protocol.build_selection_job(job, ["CURRENT_SENTINEL", "OLD_POOL_SENTINEL", "new bounded answer"],
                                                "CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(selection["messages"][1]["content"][:-1], original[1]["content"])
        self.assertEqual(set(selection["gate_answers"].values()), {"CURRENT_SENTINEL", "new bounded answer"})
        self.assertNotIn("OLD_POOL_SENTINEL", json.dumps(selection["messages"]))
        self.assertEqual(job["source_messages"], original)

    def test_budget_and_unsupported_mechanism_skip_without_retry_or_old_candidates(self):
        with patch.object(protocol, "MAX_VIEW_CHARS", 1):
            job = self.job()
        self.assertEqual(job["skip_status"], "single_state_view_over_budget")
        self.assertEqual(job["messages"], [])
        job["v15_generation_result"] = {"status": "skipped", "answer": None}
        selected = protocol.build_selection_job(job, ["CURRENT_SENTINEL", "old"], "CURRENT_SENTINEL", domain="enterprise")
        self.assertFalse(selected["messages"])
        self.assertEqual(self.job("11cc7ac2")["skip_status"], "outside_single_state_mechanisms")


if __name__ == "__main__":
    unittest.main()
