"""Offline adversarial contracts for optional saved-component proposals."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from memory_modules.abstention_owned_button_candidates import build_owned_button_candidate, question_contract
from memory_modules.abstention_state_index import _hash
from memory_modules.answer_verification import SPAN_RE, build_source_catalog
from memory_modules.condition_evidence import build_index, resolve
from tests.test_web_review_packet import data_url, messages_for


QUESTION = ('I am working with our ServiceNow portal. In the Change Request form, after you enter '
            '"IP-Router-3" in the "Configuration item" field, what is the name of the fifth '
            'button that appears to the right of that field?')


def observation(*, owner="Configuration item", value="IP-Router-3", count=1, unknown=False):
    lines = ["RootWebArea 'Create CHG0123456 | Change Request | ServiceNow'",
             "\t[1] region 'Change Request form section', visible",
             "\t\t[2] LabelText '', clickable, visible",
             "\t\t\t[3] note '', visible",
             "\t\t\tStaticText 'Configuration item'",
             f"\t\t[4] combobox 'Configuration item' value='{value}', clickable, visible, expanded=False",
             f"\t\t\tStaticText '{value}'"]
    for i in range(count):
        name = "Look up value" if i == 0 else f"Action {i}"
        lines.append(f"\t\t[{10+i}] button '{name} for field: {owner}', visible")
    if unknown:
        lines.append("\t\t[19] button 'Show related incidents', clickable, visible")
    lines += ["\t\t[30] LabelText '', clickable, visible",
              "\t\t\tStaticText 'Assignment group'",
              "\t\t[31] searchbox 'Assignment group' value='Network', visible",
              "\t\t[32] button 'Preview record for field: Assignment group', visible"]
    return "\n".join(lines) + "\n"


def prompt(*, body=None, question=QUESTION, image=True):
    memory = [{"type": "text", "value": "### Trajectory span 1: trace states 0-0\n\nGoal\n"
        "- Inspect a saved form.\n\nStart URL\n- https://instance.test/change_request.do?sys_id=-1\n\n"
        "Actions\n1. noop()\n\nLinked state evidence\n"},
        {"type": "text", "value": "State 0 (step 0)\n- URL: https://instance.test/change_request.do?sys_id=-1\n"
            "- Action: noop()\n- AXTree:\n" + (observation() if body is None else body)}]
    if image:
        memory.append({"type": "image", "value": data_url("ORIGINAL_SOURCE_BYTES")})
    result = {"question_id": "synthetic", "question_text": question, "question_image": data_url("QUESTION_BYTES"),
              "memory_context": memory, "memory_context_was_truncated": False}
    result["messages"], result["prompt_messages"] = messages_for(memory, question, result["question_image"])
    return result


def refresh(row):
    row["messages"], row["prompt_messages"] = messages_for(row["memory_context"], row["question_text"], row["question_image"])


class OwnedButtonCandidateTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def build(self, row=None, record=None):
        row = prompt() if row is None else row
        record = {"question_id": row["question_id"]} if record is None else record
        frozen = copy.deepcopy((record, row))
        result = build_owned_button_candidate(record, row)
        self.assertEqual((record, row), frozen)
        self.assertEqual(result, build_owned_button_candidate(record, row))
        self.assertEqual(result["proof_sha256"], _hash({k: v for k, v in result.items() if k != "proof_sha256"}))
        self.assertTrue(result["proof"]["requires_full_packet_selection"])
        for key in ("candidate_alone_authorizes_application", "global_absence_inferred",
                    "action_execution_inferred", "spatial_order_verified", "semantic_answer_correctness_checked"):
            self.assertFalse(result["proof"][key])
        if result["status"] == "skip":
            self.assertIsNone(result["answer"])
            self.assertTrue(result["skip_reason"])
        return result

    def test_full_question_contract_does_not_ignore_extra_conditions(self):
        self.assertEqual(question_contract(QUESTION)["ordinal"], 5)
        for ordinal in ("fourth", "4th", "tenth", "10th"):
            self.assertIsNotNone(question_contract(QUESTION.replace("fifth", ordinal)))
        suffixed = QUESTION + "\n\nMark your final answer (should be one or more short phrases) in \\boxed{}."
        self.assertEqual(question_contract(suffixed), question_contract(QUESTION))
        for text in (QUESTION + " Also check another field.", QUESTION.replace("after you enter", "before you enter"),
                     QUESTION.replace("after you enter", "unless you enter"),
                     QUESTION.replace("in the \"Configuration item\" field,", 'in either the "Configuration item" field or Caller,'),
                     QUESTION.replace("field?", "field, besides the info icon?"),
                     QUESTION.replace("fifth", "11st"), QUESTION.replace('"IP-Router-3"', '"IP-Router-3 "')):
            with self.subTest(question=text):
                self.assertIsNone(question_contract(text))
                self.assertEqual(self.build(prompt(question=text))["status"], "skip")

    def test_positive_component_evidence_does_not_borrow_neighbor_preview(self):
        row = prompt()
        result = self.build(row)
        self.assertEqual(result["status"], "candidate")
        proof = result["proof"]["sources"][0]
        self.assertEqual(proof["recorded_owned_button_count"], 1)
        self.assertEqual([b["name"] for b in proof["owned_buttons"]],
                         ["Look up value for field: Configuration item"])
        self.assertNotIn("Preview record", result["answer"])
        self.assertIn("saved", result["answer"])
        self.assertIn("do not establish a fifth", result["answer"])
        self.assertFalse(proof["complete_page"])
        self.assertEqual({b["kind"] for b in result["proof"]["image_bindings"]}, {"source", "question"})
        memory = row["memory_context"]
        tids = list(dict.fromkeys(m[1] for x in memory if x["type"] == "text" and (m := SPAN_RE.match(x["value"]))))
        cat = build_source_catalog(memory, haystack_ids=tids, context_truncated=False)
        index = build_index(cat)

        def verify(value):
            if isinstance(value, dict):
                if "quotes" in value:
                    self.assertEqual(value["refs"], [q["ref"] for q in value["quotes"]])
                    for quote in value["quotes"]:
                        resolved = resolve(quote["ref"], cat, index)
                        self.assertEqual(resolved["source_id"], "trace:0")
                        self.assertEqual(resolved["quote"], quote["quote"])
                for part in value.values(): verify(part)
            elif isinstance(value, list):
                for part in value: verify(part)
        verify(proof)
        source_lines = cat["sources"]["trace:0"]["observation"].splitlines(keepends=True)
        group = proof["local_group"]
        self.assertEqual(group["raw_text"], "".join(source_lines[group["start_line"]-1:group["end_line"]]))

    def test_no_absence_proposal_when_requested_count_exists(self):
        for count in (5, 6):
            result = self.build(prompt(body=observation(count=count)))
            self.assertEqual(result["skip_reason"], "requested_ordinal_may_exist")
        # A real third button must not be denied by this intentionally narrower
        # contract, even if only two controls have explicit for-field labels.
        third = QUESTION.replace("fifth", "third")
        self.assertEqual(self.build(prompt(body=observation(count=2, unknown=True), question=third))["status"], "skip")
        self.assertEqual(self.build(prompt(body=observation(count=2, unknown=True)))["skip_reason"],
                         "unknown_or_different_local_button_owner")

    def test_unknown_and_foreign_owners_are_not_filtered_from_the_count(self):
        for body in (observation(unknown=True), observation(owner="Assignment group"),
                     observation().replace("Look up value for field: Configuration item", "Unlabeled lookup")):
            self.assertEqual(self.build(prompt(body=body))["status"], "skip")
        nested = observation().replace("\t\t[10] button", "\t\t[9] group 'Buttons', visible\n\t\t\t[10] button")
        self.assertEqual(self.build(prompt(body=nested))["status"], "skip")
        clickable = observation().replace("\t\t[30] LabelText", "\t\tStaticText 'Unknown icon', clickable\n\t\t[30] LabelText")
        self.assertEqual(self.build(prompt(body=clickable))["skip_reason"], "unknown_local_sibling")

    def test_explicit_value_and_visible_field_are_required(self):
        for body in (observation(value="Other"), observation().replace(" value='IP-Router-3'", ""),
                     observation().replace("clickable, visible, expanded=False", "clickable, expanded=False"),
                     observation().replace("expanded=False", "expanded=True"),
                     observation().replace("section', visible", "section', visible=False"),
                     observation().replace("[10] button 'Look up value for field: Configuration item', visible",
                                           "[10] button 'Look up value for field: Configuration item'")):
            self.assertEqual(self.build(prompt(body=body))["status"], "skip")

    def test_duplicate_target_and_controls_outside_bounded_group_skip(self):
        duplicate = observation() + "\t[50] searchbox 'Configuration item' value='IP-Router-3', visible\n"
        self.assertEqual(self.build(prompt(body=duplicate))["skip_reason"], "nonunique_or_missing_target_field")
        outside = observation() + "\t[50] button 'Preview record for field: Configuration item', visible\n"
        self.assertEqual(self.build(prompt(body=outside))["skip_reason"], "target_control_outside_local_group")
        for body in (observation().replace("[10] button", "[4] button"),
                     observation().replace("region 'Change Request form section'", "region ''"),
                     observation().replace("| Change Request |", "| Incident |"),
                     observation().replace("\t\t[30] LabelText '', clickable, visible", "\t\t[30] LabelText '', visible=False"),
                     observation() + "\t[90] dialog 'Popup', visible\n"):
            self.assertEqual(self.build(prompt(body=body))["status"], "skip")

    def test_missing_or_damaged_images_and_truncated_sources_skip(self):
        self.assertEqual(self.build(prompt(image=False))["skip_reason"], "missing_original_source_image")
        row = prompt(); row["memory_context_was_truncated"] = True
        self.assertEqual(self.build(row)["skip_reason"], "untrusted_or_truncated_catalog")
        row = prompt(); row.pop("messages")
        self.assertEqual(self.build(row)["skip_reason"], "invalid_original_packet")
        row = prompt()
        image = next(p for p in row["messages"][1]["content"] if p["type"] == "image_url")
        image["image_url"]["url"] = data_url("ALTERED_SOURCE_BYTES")
        self.assertEqual(self.build(row)["skip_reason"], "invalid_original_packet")

    def test_multiple_saved_times_do_not_choose_a_convenient_snapshot(self):
        row = prompt()
        row["memory_context"][0]["value"] = row["memory_context"][0]["value"].replace("states 0-0", "states 0-1").replace("1. noop()", "1. noop()\n2. noop()")
        row["memory_context"] += [{"type": "text", "value": row["memory_context"][1]["value"].replace("State 0 (step 0)", "State 1 (step 1)")},
                                 {"type": "image", "value": data_url("SECOND_SOURCE")}]
        refresh(row)
        self.assertEqual(self.build(row)["skip_reason"], "requires_one_unambiguous_saved_state")

    def test_proposal_and_hash_ignore_question_ids_answers_grades_and_labels(self):
        row = prompt(); first = self.build(row)
        row.update(question_id="OTHER_QID", answer_gold="GOLD_SECRET", category="CATEGORY_SECRET",
                   is_abstention_problem=True, question_item={"answer": "NESTED_GOLD_SECRET"}, candidate="CURRENT_SECRET")
        record = {"question_id": row["question_id"], "response_raw": "OLD_SECRET", "response_parsed_boxed": "OLD_SECRET",
                  "score_bool": True, "answer_gold": "GOLD_SECRET"}
        self.assertEqual(self.build(row, record), first)
        self.assertNotIn("SECRET", json.dumps(first))

    def test_real_saved_examples_without_reading_answers_or_grades(self):
        path = Path(__file__).resolve().parents[1] / "runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl"
        if not path.is_file():
            self.skipTest("Optional original saved evidence is unavailable")
        selected = {}
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                if row["question_id"] in {"329742b1", "93d0613b"}:
                    selected[row["question_id"]] = self.build(row)
        self.assertEqual(selected["329742b1"]["status"], "candidate")
        self.assertEqual(selected["329742b1"]["proof"]["sources"][0]["recorded_owned_button_count"], 1)
        self.assertNotIn("Assignment group", selected["329742b1"]["answer"])
        self.assertEqual(selected["93d0613b"]["status"], "skip")


if __name__ == "__main__":
    unittest.main()
