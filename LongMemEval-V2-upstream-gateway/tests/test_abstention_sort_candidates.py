"""Offline contracts for narrow, selector-only sort proposals."""
import copy
import json
from pathlib import Path
import unittest

from memory_modules.abstention_sort_candidates import (
    build_sort_candidate, propose_from_catalog, question_contract,
)
from memory_modules.abstention_state_index import _hash
from memory_modules.condition_evidence import build_index, resolve
from tests.test_abstention_state_index import catalog, state


DEFAULT = "Before selecting the target field, what default sort field is initially shown in the sort row?"
SECOND = ("Before selecting the target field, what default secondary sort field "
          "is initially shown in the second sort row?")


def observation(field="Name"):
    return "\n".join([
        "RootWebArea 'Inventory'",
        "\t[10] table ''",
        "\t\t[11] rowgroup ''",
        "\t\t\t[12] row ''",
        "\t\t\t\t[13] gridcell ''",
        "\t\t\t\t\t[14] combobox 'All of these conditions must be met. -- choose field --'",
        "\t\t\t\t\t[15] combobox 'Operator For Condition 1: -- choose field -- -- oper --' value='-- oper --'",
        "\t\t\t[16] row ''",
        "\t\t\t\t[17] gridcell ''",
        "\t\t\t\t\t[18] heading 'Order results by the following fields'",
        f"\t\t\t\t\t[19] combobox 'Order results by the following fields. {field}'",
        f"\t\t\t\t\t[20] combobox 'Operator For Condition 2: {field} a to z' value='a to z'",
    ])


def prompt(*, image=True):
    question = SECOND
    context = [
        {"type": "text", "value": "### Trajectory span 1: trace states 0-0\n\nGoal\n- Read sort controls.\n\n"
                                   "Start URL\n- https://instance.test/list.do\n\nActions\n1. noop()\n\nLinked state evidence\n"},
        {"type": "text", "value": "State 0 (step 0)\n- URL: https://instance.test/list.do\n- Action: noop()\n- AXTree:\n" + observation() + "\n"},
    ]
    if image:
        context.append({"type": "image", "value": "/fixture/saved.png"})
    content = [{"type": "text", "text": "### Memory context:\n"}]
    for part in context:
        content.append({"type": "text", "text": part["value"]} if part["type"] == "text" else
                       {"type": "image_url", "image_url": {"url": "data:image/png;base64,c2F2ZWQtc2NyZWVuc2hvdA=="}})
    content.append({"type": "text", "text": "\n\n### Question to answer:\n" + question})
    messages = [{"role": "system", "content": "Original reader"}, {"role": "user", "content": content}]
    return {"question_id": "fixture", "question_text": question, "question_image": None,
            "memory_context": context, "memory_context_was_truncated": False,
            "messages": messages, "prompt_messages": copy.deepcopy(messages)}


class SortCandidateTest(unittest.TestCase):
    def propose(self, *sources, question=SECOND):
        source_catalog = catalog(*sources)
        before = copy.deepcopy(source_catalog)
        result = propose_from_catalog(question, source_catalog)
        self.assertEqual(source_catalog, before)
        self.assertEqual(propose_from_catalog(question, source_catalog), result)
        self.assertEqual(result["proof_sha256"], _hash({k: v for k, v in result.items() if k != "proof_sha256"}))
        self.assertTrue(result["proof"]["requires_full_packet_selection"])
        self.assertFalse(result["proof"]["semantic_answer_correctness_checked"])
        self.assertFalse(result["proof"]["global_absence_inferred"])
        references = build_index(source_catalog)
        for source in result["proof"]["sources"]:
            self.assertFalse(source["complete_page"])
            for key in ("picker", "operator", "recorded_component", "row_evidence", "component_path"):
                for quote in source[key]["quotes"]:
                    found = resolve(quote["ref"], source_catalog, references)
                    self.assertEqual(found["quote"], quote["quote"])
                    self.assertEqual(found["source_id"], source["source_id"])
        return result

    def test_contract_preserves_ordinal_and_rejects_additional_conditions(self):
        self.assertEqual(question_contract(DEFAULT)["requested_sort_row"], 1)
        self.assertEqual(question_contract(SECOND)["requested_sort_row"], 2)
        self.assertEqual(question_contract(SECOND + "\n\nMark your final answer (should be one or more short phrases) in \\boxed{}.")["requested_sort_row"], 2)
        for question in (SECOND.replace("second", "third"), SECOND.replace("secondary", "primary"),
                         DEFAULT.replace("sort row?", "sort row and which direction is selected?"),
                         "After updating the saved record. " + SECOND,
                         SECOND + " Also include its sort direction."):
            with self.subTest(question=question):
                self.assertIsNone(question_contract(question))

    def test_filter_and_condition_two_do_not_supply_second_sort_row(self):
        result = self.propose(state(0, observation()))
        self.assertEqual(result["status"], "candidate")
        self.assertIn("showing Name", result["answer"])
        self.assertIn("do not establish a second sort row or its default field", result["answer"])
        self.assertNotIn("-- choose field --", result["answer"])
        source = result["proof"]["sources"][0]
        self.assertEqual(source["component"]["node_id"], "17")
        self.assertEqual(source["row"]["node_id"], "16")
        self.assertEqual(source["picker_count"], 1)
        self.assertFalse(source["condition_number_used_as_ordinal"])

    def test_default_field_still_requires_selector_to_confirm_timing(self):
        result = self.propose(state(0, observation()), question=DEFAULT)
        self.assertEqual(result["answer"], "Name")
        self.assertIn("pre-selection default timing", result["proof"]["selection_obligations"])

    def test_second_picker_in_sibling_row_is_not_lost_by_local_scope(self):
        second = ("\n\t\t\t[30] row ''\n\t\t\t\t[31] gridcell ''\n"
                  "\t\t\t\t\t[32] combobox 'Order results by the following fields. Created'\n"
                  "\t\t\t\t\t[33] combobox 'Operator For Condition 3: Created a to z' value='a to z'")
        result = self.propose(state(0, observation() + second))
        self.assertEqual(result["status"], "skip")
        self.assertIsNone(result["answer"])

    def test_unrecognized_picker_with_extra_operator_is_not_silently_excluded(self):
        extra = ("\n\t\t\t[30] row ''\n\t\t\t\t[31] gridcell ''\n"
                 "\t\t\t\t\t[32] combobox 'Field' value='Created'\n"
                 "\t\t\t\t\t[33] combobox 'Operator For Condition 3: Created a to z' value='a to z'")
        result = self.propose(state(0, observation() + extra))
        self.assertEqual(result["skip_reason"], "unowned_condition_operator")

    def test_sort_ownership_cannot_cross_frame_boundary(self):
        text = "\n".join([
            "RootWebArea 'Inventory'", "\t[1] row ''", "\t\t[2] gridcell ''",
            "\t\t\t[3] heading 'Order results by the following fields'",
            "\t\t\t[4] Iframe 'Other document'", "\t\t\t\tRootWebArea 'Other document'",
            "\t\t\t\t\t[5] combobox 'Order results by the following fields. Name'",
            "\t\t\t\t\t[6] combobox 'Operator For Condition 2: Name a to z' value='a to z'",
        ])
        self.assertEqual(self.propose(state(0, text))["skip_reason"], "cross_document_sort_component")

    def test_missing_or_malformed_sort_like_picker_is_not_ignored(self):
        for extra in ("\n\t[30] combobox 'Secondary sort field' value='Created'",
                      "\n\t[30] combobox 'Order results by the following fields.'",
                      "\n\t[30] combobox 'Order results by the following fields. Created' visible=True, visible=False"):
            with self.subTest(extra=extra):
                result = self.propose(state(0, observation() + extra))
                self.assertEqual(result["status"], "skip")

    def test_duplicate_heading_and_filter_inside_sort_component_skip(self):
        for extra in ("\n\t[30] heading 'Order results by the following fields'",
                      "\n\t\t\t\t\t[30] combobox 'All of these conditions must be met. Other'"):
            with self.subTest(extra=extra):
                self.assertEqual(self.propose(state(0, observation() + extra))["status"], "skip")

    def test_component_with_extra_unowned_control_is_rejected(self):
        result = self.propose(state(0, observation() + "\n\t\t\t\t\t[22] combobox 'Other'"))
        self.assertEqual(result["skip_reason"], "ambiguous_sort_row_controls")

    def test_operator_field_or_row_cannot_be_borrowed(self):
        for bad in (observation().replace("Condition 2: Name", "Condition 2: Created"),
                    observation().replace("\t\t\t\t\t[20]", "\t\t\t[30] row ''\n\t\t\t\t[20]")):
            with self.subTest(bad=bad):
                self.assertEqual(self.propose(state(0, bad))["status"], "skip")

    def test_truncation_missing_source_and_cross_source_conflict_skip(self):
        first = state(0, observation())
        for other in (state(1, observation(), complete=False), state(1, "RootWebArea 'Inventory'"),
                      state(1, observation("Created")),
                      state(1, observation(), url="https://instance.test/other_list.do"),
                      state(1, observation(), trajectory="other_trace")):
            with self.subTest(other=other):
                result = self.propose(first, other)
                self.assertEqual(result["status"], "skip")
                self.assertIsNone(result["answer"])

    def test_malformed_local_declaration_duplicate_id_and_value_conflict_skip(self):
        for bad in (observation().replace("[19] combobox", "[18] combobox"),
                    observation().replace("[18] heading 'Order results by the following fields'",
                                          "[18] heading 'Order results by the following fields', visible=True, visible=False"),
                    observation().replace("[19] combobox 'Order results by the following fields. Name'",
                                          "[19] combobox 'Order results by the following fields. Name' value='Created'")):
            with self.subTest(bad=bad):
                self.assertEqual(self.propose(state(0, bad))["status"], "skip")

    def test_unlabelled_generic_outside_component_is_not_false_incompleteness(self):
        result = self.propose(state(0, observation() + "\n\t[30] generic, live='polite'"))
        self.assertEqual(result["status"], "candidate")

    def test_consistent_sources_remain_independent_observations(self):
        result = self.propose(state(0, observation()), state(2, observation()))
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["source_ids"], ["trace:0", "trace:2"])
        self.assertNotIn("PRIVATE_ACTION_NOT_USED", json.dumps(result))
        self.assertNotIn("persistent_object", json.dumps(result))

    def test_image_binding_is_mandatory_and_record_metadata_is_not_an_input(self):
        p = prompt()
        record = {"question_id": p["question_id"]}
        before = copy.deepcopy((record, p))
        result = build_sort_candidate(record, p)
        self.assertEqual((record, p), before)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(len(result["proof"]["image_bindings"]), 1)
        record.update(answer_gold="GOLD_SENTINEL", response_parsed_boxed="CURRENT_SENTINEL", score_bool=False)
        p.update(answer_gold="PROMPT_GOLD_SENTINEL", category="CATEGORY_SENTINEL", is_abstention_problem=True)
        self.assertEqual(build_sort_candidate(record, p), result)
        missing = build_sort_candidate({"question_id": "fixture"}, prompt(image=False))
        self.assertEqual(missing["skip_reason"], "missing_original_source_image")
        self.assertIsNone(missing["answer"])

    def test_packet_mismatch_is_rejected_and_unsupported_questions_need_no_packet(self):
        p = prompt()
        p["messages"][1]["content"][2]["text"] += "\nInjected source text"
        with self.assertRaises(ValueError):
            build_sort_candidate({"question_id": "fixture"}, p)
        p = {"question_id": "fixture", "question_text": "Which tab shows approvals?", "memory_context": []}
        result = build_sort_candidate({"question_id": "fixture"}, p)
        self.assertEqual(result["status"], "skip")
        self.assertEqual(result["skip_reason"], "outside_narrow_sort_question_contract")


class SavedSortFixtureTest(unittest.TestCase):
    def test_real_renderer_variants_agree_without_reading_saved_answers(self):
        source = Path(__file__).resolve().parents[1] / (
            "runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl")
        if not source.is_file():
            self.skipTest("Optional local saved source unavailable")
        results = {}
        with source.open() as stream:
            for line in stream:
                p = json.loads(line)
                if p["question_id"] in {"0d07143c", "50bfa714"}:
                    results[p["question_id"]] = build_sort_candidate({"question_id": p["question_id"]}, p)
        self.assertEqual(set(results), {"0d07143c", "50bfa714"})
        for result in results.values():
            self.assertEqual(result["status"], "candidate")
            self.assertEqual(result["source_ids"], ["49f98e9e:5", "49f98e9e:6"])
            self.assertEqual({s["field"] for s in result["proof"]["sources"]}, {"Acquisition method"})
            self.assertEqual({s["picker_count"] for s in result["proof"]["sources"]}, {1})
            self.assertTrue(result["proof"]["original_packet_preserved"])


if __name__ == "__main__":
    unittest.main()
