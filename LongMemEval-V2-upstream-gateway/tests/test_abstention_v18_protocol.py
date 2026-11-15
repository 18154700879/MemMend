"""Offline v18 contracts for complete evidence and blind fixed-pair selection."""
from __future__ import annotations

import copy
import hashlib
import json
import unittest
from unittest.mock import patch

from memory_modules import abstention_evidence_v18 as protocol
from tests.test_web_review_packet import data_url, messages_for


CURRENT = "CURRENT_ANSWER_SECRET"
NEW = ("Only the Lookup button belongs to Incident; the adjacent Preview button "
       "belongs to Assignment group.")
QUESTION = "Which button sits next to the Incident field in the saved form?"
TASK_A = "Inspect the incident form.\nKeep the exact task text: 中文\tTASK_A_END."
TASK_B = "Read the catalog item, including all saved specifications. TASK_B_END."
OBSERVATION_A = (
    "[1] RootWebArea 'Incident INC001'\n"
    "  [2] textbox 'Incident' value='INC001'\n"
    "  [3] button 'Lookup Incident'\n"
    "  [4] textbox 'Assignment group' value='Service Desk'\n"
    "  [5] button 'Preview Assignment group'\n"
    "  [6] StaticText '原文  with  spaces\tand tabs'\n"
    "## Support Analysis\nThis is a literal page heading, not retrieval analysis.\n"
    + "Unrelated but original footer text.\n" * 180
    + "EXACT_ORIGINAL_OBSERVATION_A_END\n"
)
OBSERVATION_B = (
    "[1] RootWebArea 'Catalog laptop'\n"
    "  [2] StaticText '512GB SSD'\n"
    "  [3] combobox 'Software' value='Standard'\n"
    "EXACT_ORIGINAL_OBSERVATION_B_END\n"
)


def fixture(question=QUESTION):
    memory = [{"type": "text", "value": "## Support Analysis\nRETRIEVAL_ANALYSIS_SECRET"}]
    for number, trajectory, positions, task, observation, image in (
        (1, "traceA", (0, 1), TASK_A, OBSERVATION_A, data_url("original repeated pixels")),
        (2, "traceB", (4,), TASK_B, OBSERVATION_B, data_url("original other pixels")),
    ):
        memory.append({"type": "text", "value":
            f"### Trajectory span {number}: {trajectory} states {positions[0]}-{positions[-1]}\n\n"
            f"Goal\n- {task}\n\nStart URL\n- http://servicenow.test/\n\n"
            "Actions\n1. send_msg_to_user('GLOBAL_FINAL_ANSWER_SECRET')\n\nLinked state evidence\n"})
        for position in positions:
            memory.extend([
                {"type": "text", "value": f"State {position + 20} (step {position + 20})\n"
                    f"- URL: http://servicenow.test/{trajectory}.do?sys_id=record1\n"
                    f"- Action: click('{position + 2}')\n- AXTree:\n{observation}"},
                {"type": "image", "value": image},
            ])
    prompt = {
        "question_id": "QID_SECRET", "question_text": question,
        "question_image": data_url("original question pixels"),
        "memory_context": memory, "memory_context_was_truncated": False,
        "haystack_ids": ["traceA", "traceB"], "category": "CATEGORY_SECRET",
        "is_abstention_problem": True, "answer_gold": "GOLD_SECRET",
        "question_item": {"answer": "NESTED_GOLD_SECRET", "label": "DATASET_LABEL_SECRET"},
        "candidate": "PROMPT_CANDIDATE_SECRET",
    }
    prompt["messages"], prompt["prompt_messages"] = messages_for(memory, question, prompt["question_image"])
    record = {
        "question_id": prompt["question_id"], "response_raw": "OLD_ANSWER_SECRET",
        "response_parsed_boxed": "OLD_ANSWER_SECRET", "score_bool": False,
        "score": 0.0, "answer_gold": "RECORD_GOLD_SECRET", "category": "RECORD_CATEGORY_SECRET",
        "judge_response": "JUDGE_LABEL_SECRET", "is_unknown": False,
    }
    return record, prompt


def build(record=None, prompt=None, current=CURRENT):
    if record is None:
        record, prompt = fixture()
    return protocol.build_generation_job(record, prompt, current, domain="enterprise")


def freeze_proposal(job, answer=NEW):
    job["v18_generation_result"] = {"status": "proposal", "answer": answer}
    return job


class V18ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def test_every_original_task_and_state_is_an_exact_separate_raw_string(self):
        record, prompt = fixture()
        original = copy.deepcopy((record, prompt))
        job = build(record, prompt)
        self.assertIsNone(job["skip_status"])
        expected = {"traceA:task": TASK_A, "traceA:0": OBSERVATION_A, "traceA:1": OBSERVATION_A,
                    "traceB:task": TASK_B, "traceB:4": OBSERVATION_B}
        self.assertEqual(list(job["catalog"]["sources"]), list(expected))
        parts = job["raw_evidence_parts"]
        directory = job["packet_diagnostics"]["raw_evidence"]["source_directory"]
        self.assertEqual(len(directory), len(expected))
        for index, (source_id, raw) in enumerate(expected.items()):
            with self.subTest(source_id=source_id):
                metadata_part, raw_part = parts[2 * index:2 * index + 2]
                self.assertEqual(raw_part, {"type": "text", "text": raw})
                metadata = json.loads(metadata_part["text"].removeprefix("ORIGINAL SOURCE IDENTITY\n"))
                self.assertEqual(metadata, directory[index])
                self.assertEqual(metadata["source_id"], source_id)
                self.assertEqual(metadata["raw_text_sha256"], hashlib.sha256(raw.encode()).hexdigest())
                source = job["catalog"]["sources"][source_id]
                self.assertEqual(metadata["complete_saved_text"], source["complete_saved_text"])
                if source["kind"] == "state":
                    for key in ("url", "position", "action", "action_timing", "observation_sha256"):
                        self.assertEqual(metadata[key], source[key])
        self.assertEqual(job["messages"][1]["content"][1:], parts)
        self.assertEqual((record, prompt), original)
        self.assertNotIn("RETRIEVAL_ANALYSIS_SECRET", json.dumps(job["messages"]))

    def test_all_image_bytes_and_bindings_survive_exact_byte_deduplication(self):
        record, prompt = fixture()
        job = build(record, prompt)
        original = [p for p in prompt["messages"][1]["content"] if p["type"] == "image_url"]
        actual = [p for p in job["raw_evidence_parts"] if p["type"] == "image_url"]
        self.assertEqual(actual, [original[0], original[2], original[3]])
        diagnostics = job["packet_diagnostics"]["raw_evidence"]
        self.assertEqual((diagnostics["original_image_count"], diagnostics["unique_images"]), (4, 3))
        self.assertEqual({b["ref"]: b for b in diagnostics["image_bindings"]}, job["image_refs"])
        labels = []
        prefix = "ORIGINAL IMAGE | all exact-byte-identical source identities: "
        for index, part in enumerate(job["raw_evidence_parts"]):
            if part.get("text", "").startswith(prefix):
                identities = json.loads(part["text"][len(prefix):])
                image = job["raw_evidence_parts"][index + 1]
                for identity in identities:
                    binding = job["image_refs"][identity["ref"]]
                    self.assertEqual(identity, {k: binding[k] for k in ("ref", "kind", "source_id")})
                    self.assertEqual(hashlib.sha256(image["image_url"]["url"].encode()).hexdigest(),
                                     binding["data_url_sha256"])
                labels.extend(identities)
        self.assertEqual({label["source_id"] for label in labels}, {"traceA:0", "traceA:1", "traceB:4", None})
        self.assertEqual(len(labels), 4)
        # Identical observations and pixels still identify separate saved states.
        self.assertEqual(job["raw_evidence_parts"][3], job["raw_evidence_parts"][5])
        self.assertNotEqual(job["raw_evidence_parts"][2], job["raw_evidence_parts"][4])

    def test_observation_hash_changes_are_rejected(self):
        for field, value in (("observation", OBSERVATION_A + " altered"), ("observation_sha256", "0" * 64)):
            with self.subTest(field=field):
                job = build()
                job["catalog"]["sources"]["traceA:0"][field] = value
                with self.assertRaisesRegex(ValueError, "raw_source_observation_hash_mismatch"):
                    protocol.complete_raw_evidence(job)

    def test_selection_rejects_even_rehashed_source_changes_after_generation(self):
        for source_id, field in (("traceA:0", "observation"), ("traceA:task", "task")):
            with self.subTest(field=field):
                job = freeze_proposal(build())
                source = job["catalog"]["sources"][source_id]
                source[field] += " changed after generation"
                if field == "observation":
                    source["observation_sha256"] = hashlib.sha256(source[field].encode()).hexdigest()
                with self.assertRaisesRegex(ValueError, "complete_raw_generation_selection_evidence_differs"):
                    protocol.build_selection_job(job, [CURRENT, NEW], CURRENT, domain="enterprise")

    def test_changed_or_missing_original_images_are_rejected(self):
        for operation, error in (("change", "compact_image_binding_mismatch"), ("remove", "unconsumed_image_binding")):
            with self.subTest(operation=operation):
                job = build()
                parts = job["source_messages"][1]["content"]
                last_image = max(i for i, p in enumerate(parts) if p["type"] == "image_url")
                if operation == "change":
                    parts[last_image]["image_url"]["url"] = data_url("tampered pixels")
                else:
                    parts.pop(last_image)
                with self.assertRaisesRegex(ValueError, error):
                    protocol.complete_raw_evidence(job)

    def test_image_cannot_silently_lose_its_saved_state(self):
        job = build()
        del job["catalog"]["sources"]["traceA:1"]
        with self.assertRaisesRegex(ValueError, "raw_view_omitted_original_image"):
            protocol.complete_raw_evidence(job)

    def test_generation_hides_answers_gold_labels_and_qid_from_requests(self):
        record, prompt = fixture()
        first = build(record, prompt)
        encoded = json.dumps(first["messages"], ensure_ascii=False)
        self.assertNotIn("SECRET", encoded)
        self.assertNotIn(CURRENT, encoded)
        record.update(question_id="different-id", response_raw="DIFFERENT_OLD_SECRET",
                      response_parsed_boxed="DIFFERENT_OLD_SECRET", score=True, score_bool=True,
                      answer_gold="DIFFERENT_GOLD_SECRET", category="other")
        prompt.update(question_id="different-id", category="other", is_abstention_problem=False,
                      answer_gold="DIFFERENT_GOLD_SECRET", question_item={"answer": "OTHER_NESTED_SECRET"})
        second = build(record, prompt, "DIFFERENT_CURRENT_SECRET")
        self.assertEqual(first["messages"], second["messages"])
        self.assertEqual(first["raw_evidence_parts"], second["raw_evidence_parts"])
        self.assertEqual(first["skip_status"], second["skip_status"])
        self.assertEqual(first["packet_diagnostics"]["question_families"], second["packet_diagnostics"]["question_families"])
        for key in ("candidate_visible", "dataset_category_visible", "grades_visible"):
            self.assertFalse(second["packet_diagnostics"][key])

    def test_question_families_use_stem_instead_of_choice_or_format_distractors(self):
        examples = {
            "Which button belongs to Incident?": ["local_control_structure"],
            "Which field replaces Resolution code?": ["field_transition"],
            "What is the Order Status?": ["lifecycle_and_layout"],
            "Which SSD storage size can I choose?": ["configuration_and_specifications"],
            "What is the workflow before deleting an expense?": ["task_contract"],
            "What is its name?\nA. Button\nB. Laptop option": [],
            "What is its name?\nPut the button name here.": [],
        }
        for question, expected in examples.items():
            with self.subTest(question=question):
                self.assertEqual(protocol.question_families(question), expected)
        record, prompt = fixture("What is its name?\nA. Button\nB. Laptop option")
        job = build(record, prompt)
        self.assertEqual(job["skip_status"], "outside_premise_check_mechanisms")
        self.assertEqual(job["messages"], [])

    def test_selector_has_only_current_and_new_with_identical_full_evidence(self):
        job = freeze_proposal(build())
        original = copy.deepcopy(job)
        older = [f"OLDER_POOL_SECRET_{i}" for i in range(10)]
        selection = protocol.build_selection_job(job, older + [NEW, CURRENT], CURRENT, domain="enterprise")
        self.assertEqual(set(selection["gate_answers"].values()), {CURRENT, NEW})
        self.assertEqual(selection["messages"][1]["content"][1:-1], job["raw_evidence_parts"])
        self.assertEqual(selection["packet_diagnostics"]["raw_evidence"], job["packet_diagnostics"]["raw_evidence"])
        self.assertNotIn("OLDER_POOL_SECRET", json.dumps(selection["messages"]))
        self.assertNotIn("OLD_ANSWER_SECRET", json.dumps(selection["messages"]))
        self.assertFalse(selection["packet_diagnostics"]["previous_generation_candidates_included"])
        self.assertEqual(job, original)
        reordered = protocol.build_selection_job(job, [CURRENT, NEW] + older[::-1], CURRENT, domain="enterprise")
        self.assertEqual(selection["messages"], reordered["messages"])
        self.assertEqual(selection["input_sha256"], reordered["input_sha256"])

    def test_selector_requires_frozen_new_candidate_and_matching_current_identity(self):
        job = build()
        with self.assertRaisesRegex(ValueError, "missing_frozen_v18_generation_result"):
            protocol.build_selection_job(job, [CURRENT, NEW], CURRENT, domain="enterprise")
        freeze_proposal(job)
        with self.assertRaisesRegex(ValueError, "generation_candidate_not_in_verified_pool"):
            protocol.build_selection_job(job, [CURRENT, "older"], CURRENT, domain="enterprise")
        for current, domain in (("changed current", "enterprise"), (CURRENT, "web")):
            with self.subTest(current=current, domain=domain):
                with self.assertRaisesRegex(ValueError, "selection_source_identity_mismatch"):
                    protocol.build_selection_job(job, [CURRENT, NEW], current, domain=domain)

    def test_unknown_and_failed_generation_do_not_reintroduce_older_candidates(self):
        for outcome in ({"status": "insufficient", "answer": None}, {"status": "invalid", "answer": NEW},
                        {"status": "kept", "answer": CURRENT}):
            with self.subTest(outcome=outcome):
                job = build()
                job["v18_generation_result"] = outcome
                selected = protocol.build_selection_job(job, [CURRENT, "OLDER_POOL_SECRET"], CURRENT, domain="enterprise")
                self.assertEqual(list(selected["gate_answers"].values()), [CURRENT])
                self.assertEqual(selected["messages"], [])
                self.assertEqual(selected["skip_status"], "no_alternative_answer")

    def test_unknown_refusal_and_scoped_correction_are_explicit_not_semantically_relabelled(self):
        job = build()
        unknown = protocol.parse_generation(r"\boxed{UNKNOWN}", job)
        self.assertEqual((unknown["status"], unknown["answer"]), ("insufficient", None))
        for answer in (NEW, "I cannot determine the requested control from the saved states."):
            with self.subTest(answer=answer):
                parsed = protocol.parse_generation("One scoped observation. \\boxed{" + answer + "}", job)
                self.assertEqual((parsed["status"], parsed["answer"]), ("proposal", answer))
                self.assertFalse(parsed["validation"]["semantic_entailment_checked"])
        for marker in ("KEEP_CURRENT", "ANSWER_1", "UNRESOLVED"):
            with self.subTest(marker=marker):
                self.assertEqual(protocol.parse_generation("\\boxed{" + marker + "}", job)["status"], "invalid")

    def test_selection_uncertainty_retains_current_and_cannot_author_an_answer(self):
        selected = protocol.build_selection_job(freeze_proposal(build()), [CURRENT, NEW], CURRENT, domain="enterprise")
        for text in ("UNRESOLVED", r"\boxed{UNRESOLVED}"):
            self.assertEqual(protocol.parse_selection(text, selected), {"status": "kept", "answer": CURRENT, "label": "UNRESOLVED"})
        label = next(key for key, answer in selected["gate_answers"].items() if answer == NEW)
        self.assertEqual(protocol.parse_selection("\\boxed{" + label + "}", selected)["answer"], NEW)
        for text in (r"\boxed{ANSWER_9}", "\\boxed{" + NEW + "}"):
            self.assertEqual(protocol.parse_selection(text, selected)["status"], "invalid")

    def test_over_budget_skips_whole_question_without_cropping_any_evidence(self):
        complete = build()
        size = complete["packet_diagnostics"]["raw_evidence"]["raw_text_chars"]
        with patch.object(protocol, "MAX_RAW_TEXT_CHARS", size):
            at_limit = build()
        self.assertIsNone(at_limit["skip_status"])
        self.assertEqual(at_limit["messages"], complete["messages"])
        with patch.object(protocol, "MAX_RAW_TEXT_CHARS", size - 1):
            over_limit = build()
        self.assertEqual(over_limit["skip_status"], "complete_raw_evidence_over_budget")
        self.assertEqual(over_limit["messages"], [])
        self.assertEqual(over_limit["raw_evidence_parts"], complete["raw_evidence_parts"])
        self.assertEqual(over_limit["packet_diagnostics"]["raw_evidence"], complete["packet_diagnostics"]["raw_evidence"])

    def test_web_cannot_enter_enterprise_protocol(self):
        record, prompt = fixture()
        with self.assertRaisesRegex(ValueError, "v18_enterprise_only"):
            protocol.build_generation_job(record, prompt, CURRENT, domain="web")


if __name__ == "__main__":
    unittest.main()
