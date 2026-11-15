"""Offline, outcome-independent PerLTQA dialogue subset preparation.

Only raw timestamped dialogue turns become inference evidence. QA answers are
scoring targets; profiles, events, annotated reference memories and memory
anchors never select evidence or enter inference. Full-pool exposure exclusion
precedes balanced sampling, with source hashes cached once per character.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from agents_memory.evimem_validation_data import (
    canonical,
    digest,
    file_sha,
    native_hash,
    prepare_records,
    question_hash,
    session_hash,
    session_items,
    write_bundle,
)

SOURCE_COMMIT = "8d9e19868e239740ef701e603ec205cd581f221b"
SOURCE_REPOSITORY = "https://github.com/Elvin-Yiming-Du/PerLTQA"
SOURCE_FILES = {
    "qa": "Dataset/en_v2/perltqa_en_v2.json",
    "memory": "Dataset/en_v2/perltmem_en_v2.json",
}
SOURCE_HASHES = {
    "qa": "ca9f29cbb23eb8f7dbfb792359d9ff90eec066e6d927c83f6c0b7d0bf7baff23",
    "memory": "fb3011d78babdc9c5323a8d303ca7d4cdb9e2e08992c9890f9ccb2362ff8be94",
}
SELECTION_SEED = "evimem-perltqa-dialogue-confirmation-v1-20261109"
SELECTION_RULE = (
    "Before selection, exclude nonmatching character names, duplicate native IDs/normalized "
    "questions and every recorded native/question/source-session exposure. Rank all remaining "
    "characters by SHA256(seed, character) and questions within character by "
    "SHA256(seed, native ID, normalized-question hash). Take one question per character per "
    "round, skipping exhausted characters, until the predeclared size is reached. "
    "No answers, anchors, relevance labels, scores or model outputs enter these ranks."
)


def _text(value, description):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{description} must be a nonempty string")
    return value


def dialogue_conversation(memory):
    """Convert all dialogue sessions, independent of any evaluation question."""
    dialogues = memory.get("dialogues") if isinstance(memory, dict) else None
    if not isinstance(dialogues, dict) or not dialogues:
        raise ValueError("Character memory must contain raw dialogue objects")
    sessions = []
    for dialogue_id, dialogue in dialogues.items():
        _text(dialogue_id, "Dialogue ID")
        contents = dialogue.get("contents") if isinstance(dialogue, dict) else None
        if not isinstance(contents, dict) or not contents:
            raise ValueError("Dialogue contents must map timestamps to turns")
        for timestamp, utterances in contents.items():
            if not isinstance(timestamp, str) or not re.fullmatch(
                r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?", timestamp,
            ):
                raise ValueError("Unsupported raw dialogue timestamp")
            date = datetime.fromisoformat(timestamp)
            if not isinstance(utterances, list) or not utterances:
                raise ValueError("A timestamped dialogue must contain utterances")
            turns = []
            for utterance in utterances:
                if not isinstance(utterance, str):
                    raise ValueError("Raw utterance must be a string")
                speaker, colon, text = utterance.partition(":")
                if not colon or not speaker.strip():
                    # The pinned source includes ': ...' with an unnamed speaker.
                    # Preserve the whole original string and its missing attribution.
                    speaker, text = "", utterance
                # Splitting is reversible: speaker + ':' + text is byte-identical
                # for named speakers; unnamed utterances retain the entire string.
                turns.append({"speaker": speaker, "text": text})
            sessions.append((date, dialogue_id, timestamp, turns))
    sessions.sort(key=lambda value: value[:3])
    result = {}
    for ordinal, (_, _, timestamp, turns) in enumerate(sessions, 1):
        result[f"session_{ordinal}"] = [
            {**turn, "dia_id": f"D{ordinal}:{index}"}
            for index, turn in enumerate(turns, 1)
        ]
        result[f"session_{ordinal}_date_time"] = timestamp
    return result


def _question_rank(row):
    return digest([SELECTION_SEED, "question", row["native_id"], question_hash(row["question"])])


def _dialogue_questions(character):
    if not isinstance(character, dict) or not isinstance(character.get("dialogues"), list):
        raise ValueError("QA character must contain a dialogue question list")
    for block in character["dialogues"]:
        if not isinstance(block, dict):
            raise ValueError("QA dialogue block must be an object")
        for dialogue_id, questions in block.items():
            _text(dialogue_id, "QA dialogue ID")
            if not isinstance(questions, list):
                raise ValueError("QA dialogue block must contain a question list")
            for question in questions:
                if not isinstance(question, dict):
                    raise ValueError("QA record must be an object")
                yield dialogue_id, question


def build_candidates(qa, memories):
    """Build shared-context candidates; deduplicate without consulting answers."""
    if not isinstance(qa, list) or not qa or not isinstance(memories, dict) or not memories:
        raise ValueError("Expected official en_v2 QA-list and memory-object schemas")
    characters = {}
    for entry in qa:
        if not isinstance(entry, dict) or not entry:
            raise ValueError("QA character entry must be a nonempty object")
        for name, value in entry.items():
            _text(name, "Character name")
            if name in characters:
                raise ValueError("Duplicate QA character name")
            characters[name] = value
    candidates, contexts = [], {}
    exclusions = Counter()
    raw_count = 0
    unmatched = sorted(set(characters) - set(memories))
    for name in sorted(characters):
        questions = list(_dialogue_questions(characters[name]))
        raw_count += len(questions)
        if name not in memories:
            exclusions["unmatched_character_name"] += len(questions)
            continue
        context = dialogue_conversation(memories[name])
        contexts[name] = context
        for dialogue_id, item in questions:
            question = _text(item.get("Question"), "Question")
            answer = _text(item.get("Answer"), "Target answer")
            # The hierarchy key supplies a native identity, never a relevance hint.
            native_id = "perltqa-en-v2/dialogue/" + digest(
                [name, dialogue_id, question_hash(question)],
            )
            candidates.append({
                "native_id": native_id, "group_id": name, "question": question,
                "reference": answer, "category": "perltqa_dialogue",
                "conversation": context,
            })
    seen_native, seen_questions, unique = set(), set(), []
    for row in sorted(candidates, key=_question_rank):
        qhash = question_hash(row["question"])
        if row["native_id"] in seen_native:
            exclusions["duplicate_native_id"] += 1
            continue
        if qhash in seen_questions:
            exclusions["duplicate_normalized_question"] += 1
            continue
        seen_native.add(row["native_id"])
        seen_questions.add(qhash)
        unique.append(row)
    return unique, {
        "raw_dialogue_question_count": raw_count,
        "qa_character_count": len(characters),
        "exact_name_matched_characters": sorted(contexts),
        "unmatched_character_names": unmatched,
        "structural_and_duplicate_exclusions": dict(exclusions),
        "unique_candidate_count": len(unique),
        "source_sessions_by_character": {
            name: len(session_items(context)) for name, context in sorted(contexts.items())
        },
        "unattributed_utterances_by_character": {
            name: sum(not turn["speaker"] for _, turns in session_items(context) for turn in turns)
            for name, context in sorted(contexts.items())
        },
    }


def audit_and_select(candidates, ledger, *, count=200, minimum_characters=20):
    """Audit the complete pool before selecting one balanced external cohort."""
    if type(count) is not int or count < 1:
        raise ValueError("Count must be a positive integer")
    if type(minimum_characters) is not int or minimum_characters < 1:
        raise ValueError("Minimum characters must be a positive integer")
    prior_ids = set(ledger.get("native_id_hashes", []))
    prior_questions = set(ledger.get("question_hashes", []))
    prior_sessions = set(ledger.get("session_hashes", []))
    by_character, overlaps, cache = defaultdict(list), Counter(), {}
    excluded = 0
    for row in candidates:
        name = row["group_id"]
        if name not in cache:
            cache[name] = {
                session_hash(turns) for _, turns in session_items(row["conversation"])
            }
        found = []
        if native_hash("external-conversations", row["native_id"]) in prior_ids:
            found.append("native_id")
        if question_hash(row["question"]) in prior_questions:
            found.append("question")
        if cache[name] & prior_sessions:
            found.append("session")
        overlaps.update(found)
        if found:
            excluded += 1
        else:
            by_character[name].append(row)
    retained = sum(map(len, by_character.values()))
    if retained < count:
        raise ValueError("Too few unexposed questions for the predeclared cohort")
    if len(by_character) < minimum_characters:
        raise ValueError("Too few unexposed characters for the predeclared cohort")
    if count < len(by_character):
        raise ValueError("Cohort must include every eligible character")
    order = sorted(by_character, key=lambda name: digest([SELECTION_SEED, "character", name]))
    for rows in by_character.values():
        rows.sort(key=_question_rank)
    selected, index = [], 0
    while len(selected) < count:
        for name in order:
            if index < len(by_character[name]):
                selected.append(by_character[name][index])
                if len(selected) == count:
                    break
        index += 1
    return selected, {
        "audited_candidates": len(candidates),
        "excluded_any_exposure": excluded,
        "overlap_counts": dict(overlaps),
        "eligible_question_count": retained,
        "eligible_character_count": len(by_character),
        "eligible_questions_by_character": {name: len(by_character[name]) for name in order},
        "selected_questions_by_character": dict(Counter(row["group_id"] for row in selected)),
        "unselected_eligible_questions": retained - count,
        "selection_seed": SELECTION_SEED,
        "selection_rule": SELECTION_RULE,
        "selection_inputs": ["native_id", "normalized_question_hash", "character", "ledger"],
        "selected_native_ids": [row["native_id"] for row in selected],
        "answers_or_evaluation_outcomes_used_for_selection": False,
        "audit_precedes_selection": True,
    }


def prepare_perltqa(
    qa_path, memory_path, ledger_path, protocol_path, output, *, count=200,
    minimum_characters=20, source_commit=SOURCE_COMMIT, expected_source_hashes=None,
):
    """Write a new, bound bundle offline; reject changed pinned source bytes."""
    output = Path(output)
    if output.exists():
        raise ValueError("Refusing to replace an existing PerLTQA output directory")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("A pinned source commit is required")
    if expected_source_hashes is None:
        if source_commit != SOURCE_COMMIT:
            raise ValueError("Unknown source commit requires explicit expected hashes")
        expected_source_hashes = SOURCE_HASHES
    paths = {"qa": Path(qa_path), "memory": Path(memory_path)}
    source_hashes = {key: file_sha(path) for key, path in paths.items()}
    if source_hashes != expected_source_hashes:
        raise ValueError("PerLTQA source bytes do not match the pinned revision")
    ledger = json.loads(Path(ledger_path).read_text())
    protocol_sha = file_sha(protocol_path)
    candidates, conversion = build_candidates(
        json.loads(paths["qa"].read_text()), json.loads(paths["memory"].read_text()),
    )
    selected, audit = audit_and_select(
        candidates, ledger, count=count, minimum_characters=minimum_characters,
    )
    provenance = {
        "dataset": "PerLTQA-en-v2", "subset": "dialogue questions only",
        "repository": SOURCE_REPOSITORY, "commit": source_commit,
        "license": "CC-BY-NC-4.0", "source_files": SOURCE_FILES,
        "source_file_sha256": source_hashes,
        "source_paths": {key: str(path.resolve()) for key, path in paths.items()},
        "raw_evidence": "all timestamped dialogue sessions for each selected character",
        "excluded_from_evidence": [
            "profile", "profile_description", "social_relationship", "events",
            "QA reference memory", "QA memory anchors", "QA answer",
        ],
        "turn_conversion": (
            "Split at first colon; exact speaker substring and full body including whitespace; "
            "unattributed turns preserve the entire original string with empty speaker; "
            "original timestamps retained; chronological sessions with dialogue-ID tie break"
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".perltqa_prepare_", dir=output.parent) as temporary:
        staging = Path(temporary)
        source = staging / "selected_source.jsonl"
        with source.open("x") as stream:
            for row in selected:
                stream.write(canonical(row) + "\n")
        inputs, targets, manifest = prepare_records(
            source, "external-conversations", ledger=ledger, protocol_sha256=protocol_sha,
            source_provenance=provenance,
        )
        if len(inputs) != count or manifest["excluded_count"] != 0:
            raise ValueError("Selected subset disagrees with the full-pool exposure audit")
        manifest.update(
            dataset_name="PerLTQA-en-v2-dialogue-subset",
            full_pool_audit={**conversion, **audit},
            predeclared_count=count,
            minimum_characters=minimum_characters,
            selected_character_count=audit["eligible_character_count"],
            exposure_ledger_file_sha256=file_sha(ledger_path),
            evaluation_scope=(
                "New external dialogue subset under the shared EviMem QA rubric; "
                "not a full-benchmark score or reproduction of PerLTQA's native evaluation"
            ),
            rubric_scope=(
                "Custom shared word-set F1 (evaluation.compute_f1) and GPT-5.2 "
                "relevance/completeness/accuracy; "
                "native PerLTQA uses memory-anchor MAP and GPT-3.5 correctness/coherence"
            ),
            preparation_source="selected_source.jsonl (label-bearing; scorer/preparation only)",
            adapter_version=1,
            adapter_sha256=file_sha(__file__),
        )
        bundle = staging / "bundle"
        write_bundle(bundle, inputs, targets, manifest)
        source.rename(bundle / "selected_source.jsonl")
        # Refuse even a newly-created empty target; never merge prepared bundles.
        output.mkdir(exist_ok=False)
        for path in bundle.iterdir():
            path.rename(output / path.name)
    return manifest
