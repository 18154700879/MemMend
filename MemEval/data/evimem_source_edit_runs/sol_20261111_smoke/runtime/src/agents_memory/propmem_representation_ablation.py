"""Evidence-only 2 x 2 ablation with frozen navigation and the A3 Reader."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem, Proposition

ARMS = ("proposition_seed", "proposition_adjacent", "raw_seed", "raw_adjacent")


def source_ids(system, navigation, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown representation arm: {arm}")
    seeds = navigation["seed_session_ids"]
    adjacent = navigation["selected_session_ids"]
    if not seeds or len(seeds) > 5 or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid frozen seed inventory")
    if len(set(adjacent)) != len(adjacent):
        raise ValueError("Duplicate adjacent source")
    by_index = {s.session_index: s.session_id for s in system.raw_sessions.values()}
    expansion = {
        by_index[index]
        for sid in seeds
        for index in range(
            system.raw_sessions[sid].session_index - 1, system.raw_sessions[sid].session_index + 2
        )
        if index in by_index
    }
    if expansion != set(adjacent):
        raise ValueError("Frozen navigation is not the exact radius-one union")
    selected = adjacent if arm.endswith("adjacent") else seeds
    return sorted(selected, key=lambda sid: system.raw_sessions[sid].session_index)


def validate_propositions(system, propositions):
    for proposition in propositions:
        session = system.raw_sessions.get(proposition.session_id)
        if session is None or proposition.date != session.timestamp:
            raise ValueError("Proposition source/date does not match the raw conversation")
        if not isinstance(proposition.text, str) or not proposition.text.strip():
            raise ValueError("Empty proposition")
        if not isinstance(proposition.entity, str) or not proposition.entity.strip():
            raise ValueError("Missing proposition subject")


def evidence_for_arm(system, navigation, arm, propositions):
    ids = source_ids(system, navigation, arm)
    sessions = [system.raw_sessions[sid] for sid in ids]
    if arm.startswith("raw_"):
        evidence = system._serialize_raw_sessions(sessions)
        count = None
    else:
        validate_propositions(system, propositions)
        grouped = {sid: [] for sid in ids}
        for index, proposition in enumerate(propositions):
            if proposition.session_id in grouped:
                grouped[proposition.session_id].append((index, proposition))
        blocks = []
        for session in sessions:
            lines = [
                f"[Source session={session.session_id} session_index={session.session_index} "
                f"timestamp={session.timestamp}]"
            ]
            for index, proposition in grouped[session.session_id]:
                lines.append(
                    f"[Extracted proposition={index} entity={proposition.entity}]\n"
                    f"{proposition.text}"
                )
            if not grouped[session.session_id]:
                lines.append("[No extracted propositions for this source session]")
            lines.append(f"[End source session={session.session_id}]")
            blocks.append("\n".join(lines))
        evidence = "\n\n".join(blocks)
        count = sum(len(values) for values in grouped.values())
    return evidence, {
        "arm": arm,
        "source_session_ids": ids,
        "seed_session_ids": list(navigation["seed_session_ids"]),
        "reader_evidence_sha256": content_hash(evidence),
        "reader_evidence_chars": len(evidence),
        "proposition_count": count,
    }


def reader_request(system, question, evidence, sessions, profile):
    """Capture the real A3 request, avoiding a second hand-maintained template."""
    requests = []

    def capture(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content='{"answer":"request capture"}'))
            ]
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=capture)))
    PropMemSystem._generate_answer_from_raw_sessions(
        question,
        sessions,
        system._identify_entity(question),
        client,
        profile.reader_model,
        is_inferential=system._is_inferential(question),
        behavior=profile.answer,
        evidence_override=evidence,
    )
    if len(requests) != 1:
        raise ValueError("A3 request capture must perform exactly one local call")
    return requests[0]


def prepare_reader(system, question, navigation, arm, propositions, profile):
    evidence, diagnostics = evidence_for_arm(system, navigation, arm, propositions)
    sessions = [system.raw_sessions[sid] for sid in diagnostics["source_session_ids"]]
    request = reader_request(system, question, evidence, sessions, profile)
    diagnostics["request_sha256"] = content_hash(request)
    diagnostics["prompt_sha256"] = content_hash(request["messages"])
    return request, diagnostics


def clean_answer(answer):
    for prefix in ("Answer:", "A:", "answer:"):
        if answer.startswith(prefix):
            answer = answer[len(prefix) :].strip()
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Reader returned no valid answer")
    return answer


def proposition_records(propositions):
    return [asdict(proposition) for proposition in propositions]


def propositions_from_records(system, records):
    propositions = [Proposition(**record) for record in records]
    validate_propositions(system, propositions)
    return propositions
