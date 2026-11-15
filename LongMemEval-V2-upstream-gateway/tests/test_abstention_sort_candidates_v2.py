"""Unsupported renderers fail closed; frozen successful proposals do not drift."""
import copy
import json
from pathlib import Path
import unittest

from memory_modules import abstention_sort_candidates as frozen
from memory_modules import abstention_sort_candidates_v2 as guarded
from memory_modules.abstention_state_index import _hash
from tests.test_abstention_sort_candidates import DEFAULT, SECOND, observation, prompt
from tests.test_abstention_state_index import catalog, state


class SortRendererGuardTest(unittest.TestCase):
    def test_other_explicit_sort_inputs_are_rejected_in_every_saved_state(self):
        for role in ("textbox", "searchbox", "spinbutton"):
            with self.subTest(role=role):
                source = catalog(state(0, observation()), state(1, observation() +
                    f"\n\t[50] row ''\n\t\t[51] {role} 'Secondary sort field' value='Created'"))
                before = copy.deepcopy(source)
                self.assertEqual(frozen.propose_from_catalog(SECOND, source)["status"], "candidate")
                result = guarded.propose_from_catalog(SECOND, source)
                self.assertEqual(source, before)
                self.assertEqual(result["status"], "skip")
                self.assertEqual(result["skip_reason"], "unsupported_sort_input_renderer")
                self.assertIsNone(result["answer"])
                self.assertEqual(result["proof"]["renderer_guard"]["source_id"], "trace:1")
                self.assertEqual(result["proof_sha256"], _hash({k: v for k, v in result.items() if k != "proof_sha256"}))

    def test_non_sort_text_input_and_add_sort_button_do_not_change_proposal(self):
        source = catalog(state(0, observation() +
            "\n\t[50] textbox 'Search' value='Created'\n\t[51] button 'Add Sort'"))
        for question in (DEFAULT, SECOND):
            self.assertEqual(guarded.propose_from_catalog(question, source), frozen.propose_from_catalog(question, source))

    def test_known_bad_combobox_and_other_existing_skips_remain_unchanged(self):
        for source in (catalog(state(0, observation(), complete=False)),
                       catalog(state(0, observation() + "\n\t[50] combobox 'Secondary sort field' value='Created'"))):
            self.assertEqual(guarded.propose_from_catalog(SECOND, source), frozen.propose_from_catalog(SECOND, source))

    def test_filter_exclusion_cannot_borrow_picker_from_nested_row(self):
        extra = ("\n\t[50] row ''\n"
                 "\t\t[51] combobox 'Operator For Condition 3: Created a to z' value='a to z'\n"
                 "\t\t[52] table ''\n\t\t\t[53] row ''\n"
                 "\t\t\t\t[54] combobox 'All of these conditions must be met. Created'")
        source = catalog(state(0, observation() + extra))
        before = copy.deepcopy(source)
        self.assertEqual(frozen.propose_from_catalog(SECOND, source)["status"], "candidate")
        result = guarded.propose_from_catalog(SECOND, source)
        self.assertEqual(source, before)
        self.assertEqual(result["status"], "skip")
        self.assertEqual(result["skip_reason"], "filter_pair_nearest_row_mismatch")
        self.assertIsNone(result["answer"])
        self.assertEqual(result["proof_sha256"], _hash({k: v for k, v in result.items() if k != "proof_sha256"}))
        same_row = extra.replace("\t\t[52] table ''\n\t\t\t[53] row ''\n\t\t\t\t[54]", "\t\t[54]")
        source = catalog(state(0, observation() + same_row))
        self.assertEqual(guarded.propose_from_catalog(SECOND, source), frozen.propose_from_catalog(SECOND, source))

    def test_public_builder_preserves_supported_object_and_guards_raw_memory(self):
        p = prompt()
        record = {"question_id": p["question_id"]}
        self.assertEqual(guarded.build_sort_candidate(record, p), frozen.build_sort_candidate(record, p))
        extra = "\n\t[50] searchbox 'Secondary sort field' value='Created'\n"
        p["memory_context"][1]["value"] += extra
        p["messages"][1]["content"][2]["text"] += extra
        p["prompt_messages"][1]["content"][2]["text"] += extra
        result = guarded.build_sort_candidate(record, p)
        self.assertEqual(result["status"], "skip")
        self.assertEqual(result["skip_reason"], "unsupported_sort_input_renderer")

    def test_actual_two_proposals_are_byte_identical_to_frozen_v1(self):
        source = Path(__file__).resolve().parents[1] / (
            "runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl")
        if not source.is_file():
            self.skipTest("Optional saved source unavailable")
        found = set()
        with source.open() as stream:
            for line in stream:
                p = json.loads(line)
                if p["question_id"] not in {"0d07143c", "50bfa714"}:
                    continue
                record = {"question_id": p["question_id"]}
                actual = guarded.build_sort_candidate(record, p)
                expected = frozen.build_sort_candidate(record, p)
                self.assertEqual(actual["status"], "candidate")
                self.assertEqual(json.dumps(actual, ensure_ascii=False).encode(), json.dumps(expected, ensure_ascii=False).encode())
                found.add(p["question_id"])
        self.assertEqual(found, {"0d07143c", "50bfa714"})


if __name__ == "__main__":
    unittest.main()
