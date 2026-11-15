"""Compare adjacent/nonadjacent exact turns under one supplemental token cap."""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
import sqlite3
from dataclasses import dataclass, replace

from agents_memory.checkpoint import content_hash
from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_representation_ablation import reader_request, source_ids

ARMS = ("adjacent_budget", "nonadjacent_budget")
MAX_SUPPLEMENT_TOKENS = 2048
STOP_WORDS = set(
    "a an the what which who whom whose how when where why is are was were "
    "do does did has have had to of for in on at with and or this that these those".split()
)


@dataclass(frozen=True)
class TurnUnit:
    session_id: str
    turn_index: int
    text: str


def tokenizer_manifest(encoding):
    vocabulary = hashlib.sha256()
    for piece, rank in sorted(encoding._mergeable_ranks.items(), key=lambda item: item[1]):
        vocabulary.update(rank.to_bytes(8, "big"))
        vocabulary.update(len(piece).to_bytes(8, "big"))
        vocabulary.update(piece)
    return {
        "package": "tiktoken",
        "version": importlib.metadata.version("tiktoken"),
        "encoding": encoding.name,
        "mergeable_ranks_sha256": vocabulary.hexdigest(),
        "special_tokens_sha256": content_hash(encoding._special_tokens),
        "pattern_sha256": content_hash(encoding._pat_str),
        "counting": "encode(text, disallowed_special=()); supplemental evidence "
        "excludes protected seeds",
    }


def policy_manifest():
    return {
        "protected_sources": "All five frozen seed sessions, complete A3 text-v1",
        "adjacent_pool": "Exact radius-one sessions minus the protected seeds",
        "nonadjacent_pool": "All other sessions outside the radius-one union",
        "candidate_unit": "One complete original turn; empty text excluded from both pools",
        "ranking": "One SQLite FTS5 Porter BM25 corpus over all nonseed turns; "
        "question-only OR query; "
        "all unmatched units follow matched units; source index and original turn index break ties",
        "budget": "min(2048, tokens(all adjacent units), tokens(all nonadjacent units)) "
        "per question",
        "packing": "Same relevance-ranked prefix rule in both pools: admit complete turns "
        "until the next turn would exceed the shared cap, then stop; "
        "never truncate a turn or skip an overflow",
        "display": "Chosen turns are grouped by their true session and displayed "
        "in original order; "
        "preserve original speaker, dia_id, timestamp, text and turn index using the A3 serializer",
        "no_comparison": "If either pool is empty or its highest-ranked complete turn cannot fit, "
        "both arms use the identical seed-only evidence and share one answer",
        "claim": "Same per-question supplemental token upper bound; actual token usage can differ",
        "labels": "Reference answers, category labels, scores, and prior answers "
        "never enter selection",
    }


def units_for_sessions(system, ids):
    return [
        TurnUnit(session.session_id, turn.turn_index, f"{turn.speaker}: {turn.text}")
        for session in sorted(
            system.raw_sessions.values(), key=lambda session: session.session_index
        )
        if session.session_id in ids
        for turn in session.turns
        if isinstance(turn.text, str) and turn.text.strip()
    ]


def unit_sessions(system, units):
    chosen = {}
    for unit in units:
        chosen.setdefault(unit.session_id, set()).add(unit.turn_index)
    return [
        replace(
            session,
            turns=tuple(
                turn for turn in session.turns if turn.turn_index in chosen[session.session_id]
            ),
        )
        for session in sorted(
            system.raw_sessions.values(), key=lambda session: session.session_index
        )
        if session.session_id in chosen
    ]


def serialize_units(system, units):
    return PropMemSystem._serialize_raw_sessions(unit_sessions(system, units)) if units else ""


def rank_units(question, units):
    """Rank once globally so the pool label never changes a term's IDF or score."""
    if not units:
        return []
    terms = list(
        dict.fromkeys(
            token.lower()
            for token in re.findall(r"[A-Za-z0-9_]+", question)
            if token.lower() not in STOP_WORDS
        )
    )
    if not terms:
        return list(units)
    with sqlite3.connect(":memory:") as database:
        database.execute("CREATE VIRTUAL TABLE turns USING fts5(text, tokenize='porter unicode61')")
        database.executemany(
            "INSERT INTO turns(rowid, text) VALUES (?, ?)",
            [(index + 1, unit.text) for index, unit in enumerate(units)],
        )
        rows = database.execute(
            "SELECT rowid FROM turns WHERE turns MATCH ? ORDER BY bm25(turns), rowid",
            (" OR ".join(f'"{term}"' for term in terms),),
        ).fetchall()
    indices = [row[0] - 1 for row in rows]
    matched = set(indices)
    indices.extend(index for index in range(len(units)) if index not in matched)
    return [units[index] for index in indices]


def pack_prefix(system, ranked_units, budget, count_tokens):
    selected = []
    used = 0
    stopped_at = None
    for unit in ranked_units:
        candidate = [*selected, unit]
        candidate_tokens = count_tokens(serialize_units(system, candidate))
        if candidate_tokens > budget:
            stopped_at = {
                "session_id": unit.session_id,
                "turn_index": unit.turn_index,
                "would_use_tokens": candidate_tokens,
            }
            break
        selected = candidate
        used = candidate_tokens
    return selected, used, stopped_at


def build_pair(system, question, navigation, encoding, max_supplement_tokens=MAX_SUPPLEMENT_TOKENS):
    if not 1 <= max_supplement_tokens <= MAX_SUPPLEMENT_TOKENS:
        raise ValueError("Supplement budget must be between 1 and 2048 tokens")
    seeds = source_ids(system, navigation, "raw_seed")
    neighborhood = set(source_ids(system, navigation, "raw_adjacent"))
    adjacent_ids = neighborhood - set(seeds)
    nonadjacent_ids = set(system.raw_sessions) - neighborhood
    all_units = units_for_sessions(system, set(system.raw_sessions) - set(seeds))
    ranked = rank_units(question, all_units)
    pools = {
        "adjacent_budget": [unit for unit in ranked if unit.session_id in adjacent_ids],
        "nonadjacent_budget": [unit for unit in ranked if unit.session_id in nonadjacent_ids],
    }

    def count(text):
        return len(encoding.encode(text, disallowed_special=()))

    available = {arm: count(serialize_units(system, units)) for arm, units in pools.items()}
    budget = min(max_supplement_tokens, *available.values())
    packed = {arm: pack_prefix(system, units, budget, count) for arm, units in pools.items()}
    empty = [arm for arm in ARMS if not pools[arm]]
    cannot_fit = [arm for arm in ARMS if pools[arm] and not packed[arm][0]]
    comparable = not empty and not cannot_fit
    reason = "comparable"
    if empty:
        reason = "empty_pool:" + ",".join(empty)
    elif cannot_fit:
        reason = "top_complete_turn_exceeds_shared_cap:" + ",".join(cannot_fit)
    seed_sessions = [system.raw_sessions[sid] for sid in seeds]
    seed_evidence = system._serialize_raw_sessions(seed_sessions)
    outputs = {}
    for arm in ARMS:
        selected, tokens, stopped = packed[arm] if comparable else ([], 0, packed[arm][2])
        extra_sessions = unit_sessions(system, selected)
        sessions = sorted(
            [*seed_sessions, *extra_sessions], key=lambda session: session.session_index
        )
        evidence = system._serialize_raw_sessions(sessions)
        if tokens > budget:
            raise AssertionError("Supplement exceeded the shared token cap")
        outputs[arm] = {
            "evidence": evidence,
            "sessions": sessions,
            "diagnostics": {
                "arm": arm,
                "comparable": comparable,
                "comparison_status": reason,
                "seed_session_ids": seeds,
                "pool_session_ids": sorted(
                    adjacent_ids if arm == "adjacent_budget" else nonadjacent_ids
                ),
                "pool_turn_count": len(pools[arm]),
                "available_supplement_tokens": available[arm],
                "shared_supplement_token_cap": budget,
                "supplement_tokens": tokens,
                "protected_seed_tokens": count(seed_evidence),
                "full_evidence_tokens": count(evidence),
                "extra_turn_count": len(selected),
                "extra_turn_ids": [
                    {"session_id": unit.session_id, "turn_index": unit.turn_index}
                    for unit in selected
                ],
                "packing_stopped_at": stopped,
                "evidence_sha256": content_hash(evidence),
            },
        }
    return outputs


def request_for_arm(system, question, prepared, profile):
    return reader_request(system, question, prepared["evidence"], prepared["sessions"], profile)
