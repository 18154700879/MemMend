"""Offline PerLTQA adapter: source fidelity, full-pool audit, and label isolation."""

from __future__ import annotations

import copy
import json

import pytest

from agents_memory import evimem_perltqa_data as perltqa
from agents_memory.evimem_validation_data import (
    empty_ledger,
    file_sha,
    native_hash,
    question_hash,
    session_hash,
    session_items,
)


def source(names=("Alice", "Beatrice", "Clara"), questions=5):
    qa, memory = [], {}
    for name in names:
        memory[name] = {
            "profile": {"Protagonist": "PRIVATE_PROFILE"},
            "profile_description": "PRIVATE_PERSONA_DESCRIPTION",
            "social_relationship": {"entry": "PRIVATE_RELATIONSHIP"},
            "events": {"event": "PRIVATE_EVENT"},
            "dialogues": {
                "related-dialogue": {
                    "events": "PRIVATE_EVENT_LINK",
                    "contents": {"2024-02-01 09:00": [
                        f"{name}: I read Alpha and Beta.",
                        "Friend: This is a note: preserve the second colon.",
                    ]},
                },
                "unreferenced-dialogue": {
                    "events": "PRIVATE_DISTRACTOR_EVENT_LINK",
                    "contents": {
                        "2024-01-01 10:00:01": [
                            f"{name}:  Keep leading spaces and a trailing tab\t",
                        ],
                        "2024-01-02 11:00": [f"{name}: This is my unrelated history."],
                    },
                },
            },
        }
        qa.append({name: {
            "profile": [{"Question": "PRIVATE_PROFILE_QUESTION", "Answer": "PRIVATE_PROFILE_QA"}],
            "dialogues": [{"related-dialogue": [
                {"Question": f"What did {name} read at occasion {index}?",
                 "Answer": f"PRIVATE_GOLD_{name}_{index}",
                 "Reference Memory": "PRIVATE_RELEVANCE_LABEL",
                 "Memory Anchors": [{"PRIVATE_ANCHOR": [1, 4]}]}
                for index in range(questions)
            ]}],
        }})
    return qa, memory


def prepare_files(tmp_path, qa, memory, *, ledger=None, count=7, minimum_characters=3,
                  output=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    files = {key: tmp_path / f"{key}.json" for key in ("qa", "memory", "ledger", "protocol")}
    for key, value in {
        "qa": qa, "memory": memory,
        "ledger": ledger if ledger is not None else empty_ledger(),
        "protocol": {"name": "offline test only", "locomo_judge_model": "gpt-5.2"},
    }.items():
        files[key].write_text(json.dumps(value))
    kwargs = {
        "count": count, "minimum_characters": minimum_characters,
        "source_commit": "a" * 40,
        "expected_source_hashes": {key: file_sha(files[key]) for key in ("qa", "memory")},
    }
    output = output or tmp_path / "bundle"
    manifest = perltqa.prepare_perltqa(
        files["qa"], files["memory"], files["ledger"], files["protocol"], output, **kwargs,
    )
    return output, manifest, files, kwargs


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_all_raw_sessions_are_preserved_in_chronological_order():
    _, memory = source()
    conversation = perltqa.dialogue_conversation(memory["Alice"])
    assert [conversation[f"session_{i}_date_time"] for i in range(1, 4)] == [
        "2024-01-01 10:00:01", "2024-01-02 11:00", "2024-02-01 09:00",
    ]
    assert len(session_items(conversation)) == 3
    assert conversation["session_1"][0] == {
        "speaker": "Alice", "text": "  Keep leading spaces and a trailing tab\t", "dia_id": "D1:1",
    }
    assert conversation["session_3"][1]["text"] == " This is a note: preserve the second colon."
    original = [
        turn for d in memory["Alice"]["dialogues"].values()
        for turns in d["contents"].values() for turn in turns
    ]
    converted = [turn["speaker"] + ":" + turn["text"]
                 for _, turns in session_items(conversation) for turn in turns]
    assert sorted(original) == sorted(converted)
    assert "PRIVATE_" not in json.dumps(conversation)


def test_target_annotations_cannot_change_context_identity_or_selection():
    qa, memory = source()
    before, before_audit = perltqa.build_candidates(qa, memory)
    changed = copy.deepcopy(qa)
    for character in changed:
        for value in character.values():
            value["profile"] = "changed ignored metadata"
            for block in value["dialogues"]:
                for rows in block.values():
                    for row in rows:
                        row["Answer"] = "Completely different target"
                        row["Reference Memory"] = ["unreferenced-dialogue"]
                        row["Memory Anchors"] = "arbitrary ignored anchors"
    after, after_audit = perltqa.build_candidates(changed, memory)
    assert before_audit == after_audit
    for a, b in zip(before, after):
        assert {k: v for k, v in a.items() if k != "reference"} == {
            k: v for k, v in b.items() if k != "reference"
        }
    selected_a, audit_a = perltqa.audit_and_select(
        before, empty_ledger(), count=7, minimum_characters=3,
    )
    selected_b, audit_b = perltqa.audit_and_select(
        after, empty_ledger(), count=7, minimum_characters=3,
    )
    assert audit_a == audit_b
    assert [r["native_id"] for r in selected_a] == [r["native_id"] for r in selected_b]


def test_bundle_has_only_questions_and_raw_evidence_in_inference(tmp_path):
    qa, memory = source()
    output, manifest, _, _ = prepare_files(tmp_path, qa, memory)
    inputs, targets = jsonl(output / "inputs.jsonl"), jsonl(output / "targets.jsonl")
    inference = json.dumps(inputs)
    assert "PRIVATE_" not in inference
    assert "related-dialogue" not in inference and "perltqa-en-v2/dialogue/" not in inference
    assert all(row["upstream"] == {} for row in inputs)
    assert all(len(session_items(row["conversation"])) == 3 for row in inputs)
    assert all(set(row) == {"case_id", "group_id", "question", "conversation", "upstream"}
               for row in inputs)
    assert all(set(row) == {"case_id", "reference", "category", "native_id"} for row in targets)
    assert all(row["reference"].startswith("PRIVATE_GOLD_") for row in targets)
    assert len(inputs) == len(targets) == manifest["input_count"] == 7
    assert manifest["group_count"] == manifest["selected_character_count"] == 3
    assert manifest["freshness"] == "candidate" and not manifest["freshness_gate_passed"]
    assert "not a full-benchmark score" in manifest["evaluation_scope"]
    assert manifest["source_sha256"] == file_sha(output / "selected_source.jsonl")
    assert manifest["inputs_sha256"] == file_sha(output / "inputs.jsonl")
    assert manifest["targets_sha256"] == file_sha(output / "targets.jsonl")


def test_character_context_is_cached_and_not_restricted_to_annotated_dialogue():
    qa, memory = source()
    rows, _ = perltqa.build_candidates(qa, memory)
    alice = [r for r in rows if r["group_id"] == "Alice"]
    assert all(r["conversation"] is alice[0]["conversation"] for r in alice)
    assert all("unrelated history" in json.dumps(r["conversation"]) for r in alice)
    assert all(len(session_items(r["conversation"])) == 3 for r in alice)


def test_unmatched_name_and_duplicates_excluded_structurally():
    qa, memory = source()
    qa.append({"unmatched translation": copy.deepcopy(qa[0]["Alice"])})
    original = qa[0]["Alice"]["dialogues"][0]["related-dialogue"][0]
    qa[0]["Alice"]["dialogues"][0]["related-dialogue"].append(copy.deepcopy(original))
    duplicate = copy.deepcopy(original)
    duplicate["Question"] = "  " + duplicate["Question"].upper() + "\n"
    qa[1]["Beatrice"]["dialogues"][0]["related-dialogue"].append(duplicate)
    rows, audit = perltqa.build_candidates(qa, memory)
    assert len(rows) == 15
    assert audit["raw_dialogue_question_count"] == 22
    assert audit["unmatched_character_names"] == ["unmatched translation"]
    assert sum(audit["structural_and_duplicate_exclusions"].values()) == 7
    assert audit["structural_and_duplicate_exclusions"]["unmatched_character_name"] == 5
    assert len({question_hash(r["question"]) for r in rows}) == len(rows)
    assert len({r["native_id"] for r in rows}) == len(rows)


def test_balanced_selection_is_order_independent_and_skips_exhausted_characters():
    qa, memory = source(questions=10)
    qa[0]["Alice"]["dialogues"][0]["related-dialogue"] = (
        qa[0]["Alice"]["dialogues"][0]["related-dialogue"][:2]
    )
    rows, _ = perltqa.build_candidates(qa, memory)
    chosen, audit = perltqa.audit_and_select(rows, empty_ledger(), count=15, minimum_characters=3)
    repeated, repeated_audit = perltqa.audit_and_select(
        list(reversed(rows)), empty_ledger(), count=15, minimum_characters=3,
    )
    assert chosen == repeated and audit == repeated_audit
    counts = audit["selected_questions_by_character"]
    assert counts["Alice"] == 2 and sorted(counts.values()) == [2, 6, 7]
    assert audit["eligible_question_count"] == 22
    assert audit["unselected_eligible_questions"] == 7


def test_full_pool_exposure_audit_happens_before_balanced_sampling():
    qa, memory = source(names=("Alice", "Beatrice", "Clara", "Daniel"), questions=10)
    rows, _ = perltqa.build_candidates(qa, memory)
    ledger = empty_ledger()
    alice = next(r for r in rows if r["group_id"] == "Alice")
    ledger["session_hashes"] = [session_hash(alice["conversation"]["session_1"])]
    beatrice = [r for r in rows if r["group_id"] == "Beatrice"]
    ledger["question_hashes"] = [question_hash(beatrice[-1]["question"])]
    ledger["native_id_hashes"] = [native_hash("external-conversations", beatrice[0]["native_id"])]
    chosen, audit = perltqa.audit_and_select(rows, ledger, count=9, minimum_characters=3)
    assert audit["audited_candidates"] == 40
    assert audit["excluded_any_exposure"] == 12
    assert audit["overlap_counts"] == {"session": 10, "native_id": 1, "question": 1}
    assert audit["eligible_question_count"] == 28
    assert len(chosen) == 9 and {r["group_id"] for r in chosen} == {"Beatrice", "Clara", "Daniel"}
    assert all(count == 3 for count in audit["selected_questions_by_character"].values())


def test_final_manifest_retains_full_pool_audit_when_secondary_audit_is_clean(tmp_path):
    qa, memory = source(names=("Alice", "Beatrice", "Clara", "Daniel"), questions=8)
    rows, _ = perltqa.build_candidates(qa, memory)
    alice = next(r for r in rows if r["group_id"] == "Alice")
    ledger = empty_ledger()
    ledger["session_hashes"] = [session_hash(alice["conversation"]["session_2"])]
    output, manifest, _, _ = prepare_files(tmp_path, qa, memory, ledger=ledger, count=9)
    assert manifest["full_pool_audit"]["audited_candidates"] == 32
    assert manifest["full_pool_audit"]["excluded_any_exposure"] == 8
    assert manifest["full_pool_audit"]["eligible_question_count"] == 24
    assert manifest["excluded_count"] == 0 and manifest["overlap_counts"] == {}
    assert len(jsonl(output / "selected_source.jsonl")) == 9


def test_shared_source_sessions_merge_character_groups(tmp_path):
    qa, memory = source()
    shared = {"events": "ignored", "contents": {
        "2024-03-01 12:00": ["Shared speaker: This exact source is in two memory banks."],
    }}
    memory["Alice"]["dialogues"]["shared"] = shared
    memory["Beatrice"]["dialogues"]["shared"] = copy.deepcopy(shared)
    _, manifest, _, _ = prepare_files(tmp_path, qa, memory)
    assert manifest["selected_character_count"] == 3 and manifest["group_count"] == 2


def test_existing_empty_output_is_rejected_without_writes(tmp_path):
    output = tmp_path / "already_exists"
    output.mkdir()
    with pytest.raises(ValueError, match="existing"):
        perltqa.prepare_perltqa("missing", "missing", "missing", "missing", output)
    assert list(output.iterdir()) == []


def test_changed_pinned_source_is_rejected_before_output(tmp_path):
    qa = tmp_path / "qa.json"
    memory = tmp_path / "memory.json"
    qa.write_text("[]")
    memory.write_text("{}")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="pinned revision"):
        perltqa.prepare_perltqa(qa, memory, "missing", "missing", output)
    assert not output.exists()


@pytest.mark.parametrize("count,minimum,message", [
    (0, 1, "positive integer"), (True, 1, "positive integer"),
    (5, 0, "positive integer"), (5, True, "positive integer"),
    (100, 1, "Too few unexposed questions"), (5, 10, "Too few unexposed characters"),
    (2, 1, "every eligible character"),
])
def test_unsatisfiable_cohort_is_rejected(count, minimum, message):
    qa, memory = source()
    rows, _ = perltqa.build_candidates(qa, memory)
    with pytest.raises(ValueError, match=message):
        perltqa.audit_and_select(rows, empty_ledger(), count=count, minimum_characters=minimum)


@pytest.mark.parametrize("kind", ["timestamp", "turn_type"])
def test_malformed_sources_fail_instead_of_silent_loss(kind):
    _, memory = source()
    contents = memory["Alice"]["dialogues"]["related-dialogue"]["contents"]
    if kind == "timestamp":
        contents["unknown date"] = contents.pop("2024-02-01 09:00")
    else:
        contents["2024-02-01 09:00"][0] = {"text": "wrong native schema"}
    with pytest.raises(ValueError):
        perltqa.dialogue_conversation(memory["Alice"])


def test_unattributed_or_empty_text_is_preserved_without_inventing_identity():
    qa, memory = source()
    original = [
        ": Yes, his ability to organize the live music and stage effects was remarkable.",
        "No speaker annotation", "Alice:  ", "", "  ",
    ]
    memory["Alice"]["dialogues"]["related-dialogue"]["contents"]["2024-02-01 09:00"] = original
    rows, audit = perltqa.build_candidates(qa, memory)
    conversation = next(r["conversation"] for r in rows if r["group_id"] == "Alice")
    turns = conversation["session_3"]
    assert len(turns) == len(original)
    assert [t["speaker"] for t in turns] == ["", "", "Alice", "", ""]
    assert [t["text"] for t in turns] == [original[0], original[1], "  ", "", "  "]
    assert audit["unattributed_utterances_by_character"]["Alice"] == 4


def test_invalid_target_fails_dataset_instead_of_selectively_dropping_questions():
    qa, memory = source()
    qa[0]["Alice"]["dialogues"][0]["related-dialogue"][0]["Answer"] = None
    with pytest.raises(ValueError, match="Target answer"):
        perltqa.build_candidates(qa, memory)
