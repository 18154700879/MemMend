"""New, lexical-only upstream protocol for previously unused conversations.

This is not the historical frozen LoCoMo retrieval protocol. It uses deterministic
session BM25 seeds, adjacent sessions, and the existing RSR/LR/SC/PG Readers.
Ingestion and retrieval never call extraction or embedding models.
"""

from __future__ import annotations

import copy
import re
import sqlite3
from dataclasses import asdict, replace
from types import SimpleNamespace

from agents_memory import propmem_premise as premise
from agents_memory import propmem_targeted as targeted
from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem, RawSession, RawTurn

VERSION = 1
DEFAULT_RETRIEVAL_CONFIG = {
    "seed_sessions": 5,
    "neighbor_radius": 1,
    "max_evidence_characters": 240000,
}
_STOP = set(
    "a an the what which who whom whose how when where why is are was were do does did "
    "have has had to of for in on at and or with from by this that these those be been "
    "question date".split()
)


def build_system(conversation, behavior):
    """Construct only immutable raw records; deliberately bypass ingestion."""
    if not isinstance(conversation, dict):
        raise ValueError("Conversation must be an object of raw sessions")
    keys = sorted(
        (key for key in conversation if re.fullmatch(r"session_\d+", key)),
        key=lambda key: int(key.split("_")[1]),
    )
    if not keys:
        raise ValueError("Conversation contains no raw sessions")
    system = PropMemSystem(
        embedding_client=None, answer_behavior=behavior,
        use_propositions=False, use_chunks=False, use_clustering=False,
    )
    people, source_ids = [], set()
    for ordinal, key in enumerate(keys):
        source = conversation[key]
        if not isinstance(source, list) or not source:
            raise ValueError("Raw sessions must be nonempty lists")
        turns = []
        for index, value in enumerate(source):
            if not isinstance(value, dict):
                raise ValueError("Raw turns must be objects")
            speaker = value.get("speaker", value.get("role", ""))
            text = value.get("text", value.get("content"))
            source_id = value.get("dia_id", f"D{ordinal + 1}:{index + 1}")
            if (not isinstance(speaker, str) or not isinstance(text, str)
                    or not isinstance(source_id, str) or not source_id
                    or source_id in source_ids):
                raise ValueError("Invalid text/speaker or duplicate raw source coordinate")
            source_ids.add(source_id)
            turns.append(RawTurn(index, speaker, text, source_id))
            if speaker and speaker not in people:
                people.append(speaker)
        timestamp = conversation.get(f"{key}_date_time", "")
        if not isinstance(timestamp, str):
            raise ValueError("Source timestamps must be strings")
        system.raw_sessions[key] = RawSession(key, ordinal, timestamp, tuple(turns))
    named = [conversation.get(key) for key in ("speaker_a", "speaker_b")]
    system.entity_names = list(dict.fromkeys(
        [name for name in named if isinstance(name, str) and name] + people
    ))
    return system


def _config(value):
    config = {**DEFAULT_RETRIEVAL_CONFIG, **dict(value)}
    for key in ("seed_sessions", "max_evidence_characters"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["neighbor_radius"]) is not int or config["neighbor_radius"] < 0:
        raise ValueError("neighbor_radius must be a nonnegative integer")
    return config


def _rank_sessions(system, question):
    ordered = sorted(system.raw_sessions.values(), key=lambda s: (s.session_index, s.session_id))
    tokens = list(dict.fromkeys(
        token for token in re.findall(r"[^\W_]+", question.casefold())
        if token not in _STOP
    ))
    hits = []
    if tokens:
        database = sqlite3.connect(":memory:")
        try:
            database.execute(
                "CREATE VIRTUAL TABLE sources USING fts5(text, tokenize='porter unicode61')"
            )
            database.executemany(
                "INSERT INTO sources(rowid,text) VALUES (?,?)",
                [(index + 1, "\n".join(turn.speaker + ": " + turn.text for turn in session.turns))
                 for index, session in enumerate(ordered)],
            )
            query = " OR ".join('"' + token + '"' for token in tokens)
            hits = database.execute(
                "SELECT rowid, bm25(sources) FROM sources WHERE sources MATCH ? "
                "ORDER BY bm25(sources), rowid", (query,),
            ).fetchall()
        finally:
            database.close()
    ranked = [ordered[rowid - 1] for rowid, _ in hits]
    seen = {session.session_id for session in ranked}
    ranked.extend(session for session in ordered if session.session_id not in seen)
    return ordered, ranked, tokens, {
        ordered[rowid - 1].session_id: score for rowid, score in hits
    }


def _fit(system, candidates, limit, required=()):
    """Prioritize candidates while retaining whole sessions and source order."""
    selected = list(required)
    seen = {session.session_id for session in selected}
    used = len(system._serialize_raw_sessions(selected))
    if used > limit:
        raise ValueError("Required source sessions exceed the declared evidence cap")
    skipped = []
    for session in candidates:
        if session.session_id in seen:
            continue
        seen.add(session.session_id)
        size = len(system._serialize_raw_session(session)) + (2 if selected else 0)
        if used + size > limit:
            skipped.append(session.session_id)
            continue
        selected.append(session)
        used += size
    selected.sort(key=lambda s: (s.session_index, s.session_id))
    return selected, skipped


def select_review_system(system, question, retrieval_config, required_session_ids=()):
    """Freeze one capped original-source pool for all downstream revision arms."""
    config = _config(retrieval_config)
    _, ranked, _, _ = _rank_sessions(system, question)
    required = [system.raw_sessions[sid] for sid in required_session_ids]
    selected, skipped = _fit(
        system, ranked, config["max_evidence_characters"], required=required,
    )
    if not selected:
        raise ValueError("No whole source session fits the declared evidence cap")
    view = copy.copy(system)
    view.raw_sessions = {session.session_id: session for session in selected}
    return view, {
        "selected_session_ids": list(view.raw_sessions),
        "evidence_sha256": content_hash(view._serialize_raw_sessions(selected)),
        "evidence_characters": len(view._serialize_raw_sessions(selected)),
        "skipped_for_character_cap": skipped,
        "selection": "session BM25 order, whole sessions; required sources retained",
    }


def policy_manifest():
    return {
        "version": VERSION,
        "protocol": "new_session_bm25_adjacent_upstream_v1",
        "historical_retrieval_equivalence": False,
        "retriever": "SQLite FTS5 Porter BM25 over raw session speaker/text",
        "ties_and_no_hits": "chronological session order",
        "seed_priority": "ranked seeds first, then adjacent sessions; emit source order",
        "character_cap": "whole sessions only; oversized sessions skipped, never truncated",
        "list_and_scope": targeted.policy_manifest(),
        "premise": premise.policy_manifest(),
        "model_calls": "RSR, conditional LR/SC, conditional PG only; no embeddings/extraction",
    }


def generate_upstream(
    system, question, client_factory, model, behavior, *, retrieval_config, stage_store=None,
):
    """Generate shared SC/PG roots under an explicit new retrieval protocol.

    ``stage_store`` has the same signature as the downstream chain. Inference
    failures raise; callers must not record failed transport as a valid KEEP.
    ``select_review_system`` can reconstruct the returned capped review pool.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonempty string")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Reader model must be a nonempty string")
    config = _config(retrieval_config)
    ordered, ranked, tokens, scores = _rank_sessions(system, question)
    if not ordered:
        raise ValueError("Cannot answer without original source sessions")
    seeds = ranked[:config["seed_sessions"]]
    positions = {session.session_id: index for index, session in enumerate(ordered)}
    neighbors = []
    for seed in seeds:
        position = positions[seed.session_id]
        neighbors.extend(ordered[max(0, position - config["neighbor_radius"]):
                                 position + config["neighbor_radius"] + 1])
    selected, skipped = _fit(
        system, [*seeds, *neighbors], config["max_evidence_characters"],
    )
    if not selected:
        raise ValueError("No retrieved whole source session fits the evidence cap")
    initial_ids = [session.session_id for session in selected]
    common = {
        "version": VERSION, "question_sha256": content_hash(question), "model": model,
        "behavior": asdict(behavior), "effective_retry_delays": [0], "retrieval_config": config,
        "all_sources_sha256": content_hash(system._serialize_raw_sessions(ordered)),
        "entity_names": list(system.entity_names),
        "policy_sha256": content_hash(policy_manifest()),
    }
    stages = {}

    def stage(name, sessions, candidates, work):
        identity = {
            **common, "stage": name,
            "selected_session_ids": [session.session_id for session in sessions],
            "evidence_sha256": content_hash(system._serialize_raw_sessions(sessions)),
            "candidates": candidates,
        }
        digest = content_hash(identity)
        requests = []

        def create(**kwargs):
            ordinal = len(requests) + 1
            record = {"stage": f"UPSTREAM_{name}/call_{ordinal}",
                      "request_sha256": content_hash(kwargs)}
            requests.append(record)
            try:
                response = client_factory(record["stage"]).chat.completions.create(**kwargs)
            except Exception as exc:
                record.update(status="request_error", error_type=type(exc).__name__)
                raise
            usage = getattr(response, "usage", None)
            if hasattr(usage, "model_dump"):
                usage = usage.model_dump()
            record.update(status="complete", usage=usage if isinstance(usage, dict) else None)
            return response

        def execute():
            client = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create))
            )
            answer, diagnostics = work(client)
            if (any(record["status"] == "request_error" for record in requests)
                    or diagnostics.get("anchored_status") == "reader_error_fallback"
                    or diagnostics.get("review_status") == "request_error"):
                raise RuntimeError(f"Upstream {name} failed; fallback is not a completed result")
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError(f"Upstream {name} returned no valid answer")
            if name in {"RSR", "LR", "SC"}:
                for prefix in ("Answer:", "A:", "answer:"):
                    if answer.startswith(prefix):
                        answer = answer[len(prefix):].strip()
                if not answer:
                    raise RuntimeError(f"Upstream {name} returned an empty answer prefix")
            return {
                "answer": answer, "stages": [name],
                "diagnostics": {**diagnostics, "input_identity_sha256": digest,
                                "logical_calls": len(requests), "request_records": requests},
            }

        result = (
            execute() if stage_store is None
            else stage_store("UPSTREAM_" + name, identity, execute)
        )
        if (result.get("diagnostics", {}).get("input_identity_sha256") != digest
                or not isinstance(result.get("answer"), str) or not result["answer"].strip()
                or result.get("stages") != [name]):
            raise ValueError("Upstream stage checkpoint does not match its input")
        stages[name] = result
        return result["answer"]

    reader_behavior = replace(behavior, retry_delays=(0,))
    rsr = stage("RSR", selected, {}, lambda client: (
        system._generate_answer_from_raw_sessions(
            question, selected, system._identify_entity(question), client, model,
            is_inferential=system._is_inferential(question),
            single_user={name.casefold() for name in system.entity_names} == {"user", "assistant"},
            behavior=reader_behavior,
        ), {"status": "complete"},
    ))
    route = targeted.effective_route(question, targeted.A16_NAME, rsr)
    recall = {"added_session_ids": []}
    if route is not None:
        if route != "list":
            raise ValueError("Unexpected route in the frozen upstream policy")
        supplemented, recall = targeted.supplement_list_sessions(system, question, selected)
        selected, supplemental_skipped = _fit(
            system, supplemented, config["max_evidence_characters"], required=selected,
        )
        recall = {
            **recall, "skipped_for_character_cap": supplemental_skipped,
            "added_session_ids": [
                s.session_id for s in selected if s.session_id not in initial_ids
            ],
        }
    lr = stage("LR", selected, {"RSR": rsr}, lambda client: (
        (rsr, {"status": "unrouted"}) if route is None else targeted.compact_anchored_answer(
            system, question, rsr, initial_ids, selected, client, model, reader_behavior,
            route, require_new_evidence=False,
        )
    ))
    sc = stage("SC", selected, {"RSR": rsr, "LR": lr}, lambda client: (
        (lr, {"status": "unrouted"}) if route is None else targeted.scope_review_answer(
            system, question, rsr, lr, selected, client, model, reader_behavior,
        )
    ))
    pool, pool_diagnostics = select_review_system(
        system, question, config, [session.session_id for session in selected],
    )
    pg = stage("PG", selected, {"SC": sc, "lookup_pool": pool_diagnostics}, lambda client:
               premise.review_answer(pool, question, sc, selected, client, model, reader_behavior))
    pg_diagnostics = stages["PG"]["diagnostics"]
    selected_ids = list(dict.fromkeys(
        [session.session_id for session in selected] + pg_diagnostics.get("added_session_ids", [])
    ))
    return {
        "SC": sc, "PG": pg, "stages": stages, "selected_session_ids": selected_ids,
        "review_session_ids": pool_diagnostics["selected_session_ids"],
        "diagnostics": {
            "protocol": "new_session_bm25_adjacent_upstream_v1",
            "historical_retrieval_equivalence": False,
            "input_identity": common, "seed_session_ids": [s.session_id for s in seeds],
            "initial_session_ids": initial_ids, "query_tokens": tokens, "bm25_scores": scores,
            "skipped_for_character_cap": skipped, "route": route, "list_recall": recall,
            "review_pool": pool_diagnostics,
            "logical_calls": sum(
                value["diagnostics"]["logical_calls"] for value in stages.values()
            ),
        },
    }
