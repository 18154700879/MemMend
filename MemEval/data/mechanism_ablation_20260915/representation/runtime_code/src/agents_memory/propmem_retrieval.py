"""Retrieval configuration and rank-fusion helpers for PropMem."""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class PropMemRetrievalConfig:
    name: str
    proposition_fusion: str
    chunk_fusion: str
    dense_candidate_k: int | None = None
    bm25_candidate_k: int | None = None
    rrf_constant: float | None = None
    dense_weight: float | None = None
    bm25_weight: float | None = None
    navigation: str | None = None
    reader_evidence: str | None = None
    neighborhood_limit: int | None = None
    session_selection: str | None = None
    seed_session_limit: int | None = None
    adjacent_session_radius: int | None = None
    session_expansion: str | None = None
    expanded_session_order: str | None = None
    evidence_budget_chars: int | None = None
    evidence_serializer: str | None = None
    seed_sessions_protected: bool | None = None
    evidence_admission: str | None = None
    neighbor_admission_order: str | None = None
    overflow_policy: str | None = None
    source_schema: str | None = None
    include_attachment_metadata: bool | None = None
    evidence_layout: str | None = None
    reader_policy: str | None = None
    verifier_policy: str | None = None
    verification_model_role: str | None = None
    reader_calls_per_question: int | None = None
    focus_turn_limit: int | None = None
    focus_turn_radius: int | None = None

    @property
    def uses_proposition_rrf(self) -> bool:
        return self.proposition_fusion == "rrf"

    @property
    def uses_chunk_rrf(self) -> bool:
        return self.chunk_fusion == "rrf"

    @property
    def uses_raw_session_evidence(self) -> bool:
        return self.reader_evidence == "raw_source_sessions"

    def public_dict(self) -> dict:
        if self.name == "weighted":
            return {
                "name": self.name,
                "proposition_fusion": {
                    "method": "weighted_score",
                    "dense_weight": 0.8,
                    "bm25_weight": 0.2,
                },
                "chunk_fusion": {
                    "method": "weighted_score",
                    "dense_weight": 0.7,
                    "bm25_weight": 0.3,
                },
            }
        result = {
            "name": self.name,
            "proposition_fusion": self.proposition_fusion,
            "chunk_fusion": self.chunk_fusion,
            "dense_candidate_k": self.dense_candidate_k,
            "bm25_candidate_k": self.bm25_candidate_k,
            "rrf_constant": self.rrf_constant,
            "dense_weight": self.dense_weight,
            "bm25_weight": self.bm25_weight,
            "rank_base": 1,
            "tie_break": "stable_id_ascending",
        }
        if self.uses_raw_session_evidence:
            result.update(
                {
                    "navigation": self.navigation,
                    "reader_evidence": self.reader_evidence,
                }
            )
            if any(
                value is not None
                for value in (
                    self.source_schema,
                    self.include_attachment_metadata,
                    self.evidence_layout,
                    self.reader_policy,
                    self.verifier_policy,
                    self.verification_model_role,
                    self.reader_calls_per_question,
                    self.focus_turn_limit,
                    self.focus_turn_radius,
                )
            ):
                result.update(
                    {
                        "source_schema": self.source_schema,
                        "include_attachment_metadata": self.include_attachment_metadata,
                        "evidence_layout": self.evidence_layout,
                        "reader_policy": self.reader_policy,
                        "verifier_policy": self.verifier_policy,
                        "verification_model_role": self.verification_model_role,
                        "reader_calls_per_question": self.reader_calls_per_question,
                        "focus_turn_limit": self.focus_turn_limit,
                        "focus_turn_radius": self.focus_turn_radius,
                        "evidence_serializer": self.evidence_serializer,
                    }
                )
            if self.seed_session_limit is None:
                result.update(
                    {
                        "neighborhood_limit": self.neighborhood_limit,
                        "session_selection": self.session_selection,
                    }
                )
            else:
                result.update(
                    {
                        "session_selection": self.session_selection,
                        "seed_session_limit": self.seed_session_limit,
                        "adjacent_session_radius": self.adjacent_session_radius,
                        "session_expansion": self.session_expansion,
                        "expanded_session_order": self.expanded_session_order,
                    }
                )
                if self.evidence_budget_chars is not None:
                    result.update(
                        {
                            "evidence_budget_chars": self.evidence_budget_chars,
                            "evidence_serializer": self.evidence_serializer,
                            "seed_sessions_protected": self.seed_sessions_protected,
                            "evidence_admission": self.evidence_admission,
                            "neighbor_admission_order": self.neighbor_admission_order,
                            "overflow_policy": self.overflow_policy,
                        }
                    )
        return result


WEIGHTED_RETRIEVAL = PropMemRetrievalConfig(
    name="weighted",
    proposition_fusion="weighted_score",
    chunk_fusion="weighted_score",
)

A1_RRF_RETRIEVAL = PropMemRetrievalConfig(
    name="a1_rrf",
    proposition_fusion="rrf",
    chunk_fusion="rrf",
    dense_candidate_k=50,
    bm25_candidate_k=50,
    rrf_constant=60.0,
    dense_weight=1.0,
    bm25_weight=1.0,
)

A2_RAW_SESSIONS_RETRIEVAL = PropMemRetrievalConfig(
    name="a2_raw_sessions",
    proposition_fusion="rrf",
    chunk_fusion="none",
    dense_candidate_k=50,
    bm25_candidate_k=50,
    rrf_constant=60.0,
    dense_weight=1.0,
    bm25_weight=1.0,
    navigation="ranked_propositions",
    reader_evidence="raw_source_sessions",
    neighborhood_limit=3,
    session_selection="first_distinct_session_by_proposition_rank",
)

A3_RAW_SESSIONS_ADJACENT_RETRIEVAL = PropMemRetrievalConfig(
    name="a3_raw_sessions_adjacent",
    proposition_fusion="rrf",
    chunk_fusion="none",
    dense_candidate_k=50,
    bm25_candidate_k=50,
    rrf_constant=60.0,
    dense_weight=1.0,
    bm25_weight=1.0,
    navigation="ranked_propositions",
    reader_evidence="raw_source_sessions",
    session_selection="first_distinct_session_by_proposition_rank",
    seed_session_limit=5,
    adjacent_session_radius=1,
    session_expansion="exact_session_index_radius_no_gap_traversal",
    expanded_session_order="source_session_index_ascending",
)

A5_METADATA_ONLY_RETRIEVAL = PropMemRetrievalConfig(
    name="a5_metadata_only",
    proposition_fusion="rrf",
    chunk_fusion="none",
    dense_candidate_k=50,
    bm25_candidate_k=50,
    rrf_constant=60.0,
    dense_weight=1.0,
    bm25_weight=1.0,
    navigation="ranked_propositions",
    reader_evidence="raw_source_sessions",
    session_selection="first_distinct_session_by_proposition_rank",
    seed_session_limit=5,
    adjacent_session_radius=1,
    session_expansion="exact_session_index_radius_no_gap_traversal",
    expanded_session_order="source_session_index_ascending",
    evidence_serializer="locomo_exact_source_v2",
    source_schema="locomo_exact_v2",
    include_attachment_metadata=True,
    evidence_layout="source_session_index_ascending",
    reader_policy="direct_v1",
)

A5_POLICY_ONLY_RETRIEVAL = PropMemRetrievalConfig(
    name="a5_policy_only",
    proposition_fusion="rrf",
    chunk_fusion="none",
    dense_candidate_k=50,
    bm25_candidate_k=50,
    rrf_constant=60.0,
    dense_weight=1.0,
    bm25_weight=1.0,
    navigation="ranked_propositions",
    reader_evidence="raw_source_sessions",
    session_selection="first_distinct_session_by_proposition_rank",
    seed_session_limit=5,
    adjacent_session_radius=1,
    session_expansion="exact_session_index_radius_no_gap_traversal",
    expanded_session_order="source_session_index_ascending",
    evidence_serializer="raw_source_sessions_v1",
    source_schema="text_v1",
    include_attachment_metadata=False,
    evidence_layout="located_seeds_then_adjacent_context",
    reader_policy="query_obligations_v1",
)

A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL = PropMemRetrievalConfig(
    name="a5_exact_source_query_guided",
    proposition_fusion="rrf",
    chunk_fusion="none",
    dense_candidate_k=50,
    bm25_candidate_k=50,
    rrf_constant=60.0,
    dense_weight=1.0,
    bm25_weight=1.0,
    navigation="ranked_propositions",
    reader_evidence="raw_source_sessions",
    session_selection="first_distinct_session_by_proposition_rank",
    seed_session_limit=5,
    adjacent_session_radius=1,
    session_expansion="exact_session_index_radius_no_gap_traversal",
    expanded_session_order="source_session_index_ascending",
    evidence_serializer="locomo_exact_source_v2",
    source_schema="locomo_exact_v2",
    include_attachment_metadata=True,
    evidence_layout="located_seeds_then_adjacent_context",
    reader_policy="query_obligations_v1",
)

A6_A3_DRAFT_VERIFY_RETRIEVAL = PropMemRetrievalConfig(
    name="a6_a3_draft_verify",
    proposition_fusion="rrf",
    chunk_fusion="none",
    dense_candidate_k=50,
    bm25_candidate_k=50,
    rrf_constant=60.0,
    dense_weight=1.0,
    bm25_weight=1.0,
    navigation="ranked_propositions",
    reader_evidence="raw_source_sessions",
    session_selection="first_distinct_session_by_proposition_rank",
    seed_session_limit=5,
    adjacent_session_radius=1,
    session_expansion="exact_session_index_radius_no_gap_traversal",
    expanded_session_order="source_session_index_ascending",
    evidence_serializer="raw_source_sessions_v1",
    source_schema="text_v1",
    include_attachment_metadata=False,
    evidence_layout="source_session_index_ascending",
    reader_policy="complete_draft_v1",
    verifier_policy="claim_grounding_v1",
    verification_model_role="reader",
    reader_calls_per_question=2,
    focus_turn_limit=24,
    focus_turn_radius=1,
)

A4_RAW_SESSIONS_BUDGETED_RETRIEVAL = PropMemRetrievalConfig(
    name="a4_raw_sessions_budgeted",
    proposition_fusion="rrf",
    chunk_fusion="none",
    dense_candidate_k=50,
    bm25_candidate_k=50,
    rrf_constant=60.0,
    dense_weight=1.0,
    bm25_weight=1.0,
    navigation="ranked_propositions",
    reader_evidence="raw_source_sessions",
    session_selection="first_distinct_session_by_proposition_rank",
    seed_session_limit=5,
    adjacent_session_radius=1,
    session_expansion="exact_session_index_radius_no_gap_traversal",
    expanded_session_order="source_session_index_ascending",
    evidence_budget_chars=16000,
    evidence_serializer="raw_source_sessions_v1",
    seed_sessions_protected=True,
    evidence_admission="whole_session_blocks",
    neighbor_admission_order=(
        "best_parent_seed_rank_distance_source_index_session_id"
    ),
    overflow_policy="skip_neighbor_and_continue",
)

_RETRIEVAL_CONFIGS = {
    WEIGHTED_RETRIEVAL.name: WEIGHTED_RETRIEVAL,
    A1_RRF_RETRIEVAL.name: A1_RRF_RETRIEVAL,
    A2_RAW_SESSIONS_RETRIEVAL.name: A2_RAW_SESSIONS_RETRIEVAL,
    A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.name: A3_RAW_SESSIONS_ADJACENT_RETRIEVAL,
    A4_RAW_SESSIONS_BUDGETED_RETRIEVAL.name: A4_RAW_SESSIONS_BUDGETED_RETRIEVAL,
    A5_METADATA_ONLY_RETRIEVAL.name: A5_METADATA_ONLY_RETRIEVAL,
    A5_POLICY_ONLY_RETRIEVAL.name: A5_POLICY_ONLY_RETRIEVAL,
    A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL.name: (
        A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL
    ),
    A6_A3_DRAFT_VERIFY_RETRIEVAL.name: A6_A3_DRAFT_VERIFY_RETRIEVAL,
}


def resolve_propmem_retrieval(
    name: str | None = None,
    environ: Mapping[str, str] = os.environ,
) -> PropMemRetrievalConfig:
    selected = (
        name if name is not None else environ.get("PROPMEM_RETRIEVAL", "weighted")
    )
    try:
        return _RETRIEVAL_CONFIGS[selected]
    except KeyError as err:
        choices = ", ".join(_RETRIEVAL_CONFIGS)
        raise ValueError(
            f"Unknown PropMem retrieval mode {selected!r}; expected one of: {choices}"
        ) from err


def reciprocal_rank_fusion(
    bm25_ids: list[int],
    dense_ids: list[int],
    *,
    rrf_constant: float = 60.0,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[tuple[int, float]]:
    """Fuse ranked stable IDs using one-based reciprocal ranks."""
    bm25_ranks = {doc_id: rank for rank, doc_id in enumerate(bm25_ids, 1)}
    dense_ranks = {doc_id: rank for rank, doc_id in enumerate(dense_ids, 1)}
    scores = {}
    for doc_id in bm25_ranks.keys() | dense_ranks.keys():
        score = 0.0
        if doc_id in bm25_ranks:
            score += bm25_weight / (rrf_constant + bm25_ranks[doc_id])
        if doc_id in dense_ranks:
            score += dense_weight / (rrf_constant + dense_ranks[doc_id])
        scores[doc_id] = score
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def bm25_rank_ids(
    query: str,
    documents: list[tuple[int, str]],
    limit: int,
    *,
    fallback_to_or: bool,
) -> list[int]:
    """Return stable IDs in native SQLite FTS5 BM25 order."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens or limit < 1 or not documents:
        return []

    and_query = " AND ".join(f'"{token}"' for token in tokens)
    or_query = " OR ".join(f'"{token}"' for token in tokens)
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE VIRTUAL TABLE documents USING fts5(stable_id UNINDEXED, text)")
        db.executemany(
            "INSERT INTO documents(stable_id, text) VALUES (?, ?)",
            [(str(stable_id), text) for stable_id, text in documents],
        )

        def search(fts_query: str) -> list[tuple[str, float]]:
            return db.execute(
                "SELECT stable_id, bm25(documents) AS native_rank "
                "FROM documents WHERE documents MATCH ? "
                "ORDER BY native_rank ASC, CAST(stable_id AS INTEGER) ASC LIMIT ?",
                (fts_query, limit),
            ).fetchall()

        rows = search(and_query)
        if not rows and fallback_to_or:
            rows = search(or_query)
    except sqlite3.OperationalError:
        return []
    finally:
        db.close()
    return [int(row[0]) for row in rows]
