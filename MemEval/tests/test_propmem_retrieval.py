from dataclasses import replace

import pytest

from agents_memory.openclaw import MemoryChunk
from agents_memory.propmem import (
    PropMemSystem,
    Proposition,
    RawSession,
    RawTurn,
    _source_session_index,
)
from agents_memory.propmem_retrieval import (
    A1_RRF_RETRIEVAL,
    A2_RAW_SESSIONS_RETRIEVAL,
    A3_RAW_SESSIONS_ADJACENT_RETRIEVAL,
    A4_RAW_SESSIONS_BUDGETED_RETRIEVAL,
    A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL,
    A5_METADATA_ONLY_RETRIEVAL,
    A5_POLICY_ONLY_RETRIEVAL,
    A6_A3_DRAFT_VERIFY_RETRIEVAL,
    WEIGHTED_RETRIEVAL,
    bm25_rank_ids,
    reciprocal_rank_fusion,
    resolve_propmem_retrieval,
)


def test_reciprocal_rank_fusion_uses_one_based_union_scores():
    ranked = reciprocal_rank_fusion([2, 1], [1, 3], rrf_constant=60)
    scores = dict(ranked)

    assert scores[1] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[2] == pytest.approx(1 / 61)
    assert scores[3] == pytest.approx(1 / 62)
    assert [doc_id for doc_id, _score in ranked] == [1, 2, 3]


def test_reciprocal_rank_fusion_ties_use_stable_id_only():
    ranked = reciprocal_rank_fusion([9], [4], rrf_constant=60)
    assert [doc_id for doc_id, _score in ranked] == [4, 9]
    assert reciprocal_rank_fusion([], []) == []


def test_retrieval_resolution_defaults_and_validates():
    assert resolve_propmem_retrieval(environ={}) is WEIGHTED_RETRIEVAL
    assert resolve_propmem_retrieval(environ={"PROPMEM_RETRIEVAL": "a1_rrf"}) is (
        A1_RRF_RETRIEVAL
    )
    assert resolve_propmem_retrieval("a2_raw_sessions", {}) is (
        A2_RAW_SESSIONS_RETRIEVAL
    )
    assert resolve_propmem_retrieval("a3_raw_sessions_adjacent", {}) is (
        A3_RAW_SESSIONS_ADJACENT_RETRIEVAL
    )
    assert resolve_propmem_retrieval("a4_raw_sessions_budgeted", {}) is (
        A4_RAW_SESSIONS_BUDGETED_RETRIEVAL
    )
    assert resolve_propmem_retrieval("a5_exact_source_query_guided", {}) is (
        A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL
    )
    assert resolve_propmem_retrieval("a6_a3_draft_verify", {}) is (
        A6_A3_DRAFT_VERIFY_RETRIEVAL
    )
    assert resolve_propmem_retrieval("weighted", {"PROPMEM_RETRIEVAL": "a1_rrf"}) is (
        WEIGHTED_RETRIEVAL
    )
    with pytest.raises(ValueError, match="Unknown PropMem retrieval mode"):
        resolve_propmem_retrieval("invalid", {})


def test_a1_public_config_records_exact_contract():
    config = A1_RRF_RETRIEVAL.public_dict()
    assert config == {
        "name": "a1_rrf",
        "proposition_fusion": "rrf",
        "chunk_fusion": "rrf",
        "dense_candidate_k": 50,
        "bm25_candidate_k": 50,
        "rrf_constant": 60.0,
        "dense_weight": 1.0,
        "bm25_weight": 1.0,
        "rank_base": 1,
        "tie_break": "stable_id_ascending",
    }


def test_a2_public_config_records_navigation_and_evidence_contract():
    assert A2_RAW_SESSIONS_RETRIEVAL.public_dict() == {
        "name": "a2_raw_sessions",
        "proposition_fusion": "rrf",
        "chunk_fusion": "none",
        "dense_candidate_k": 50,
        "bm25_candidate_k": 50,
        "rrf_constant": 60.0,
        "dense_weight": 1.0,
        "bm25_weight": 1.0,
        "rank_base": 1,
        "tie_break": "stable_id_ascending",
        "navigation": "ranked_propositions",
        "reader_evidence": "raw_source_sessions",
        "neighborhood_limit": 3,
        "session_selection": "first_distinct_session_by_proposition_rank",
    }
    assert A2_RAW_SESSIONS_RETRIEVAL.uses_proposition_rrf
    assert not A2_RAW_SESSIONS_RETRIEVAL.uses_chunk_rrf
    assert A2_RAW_SESSIONS_RETRIEVAL.uses_raw_session_evidence


def test_a3_public_config_records_adjacent_session_contract():
    assert A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.public_dict() == {
        "name": "a3_raw_sessions_adjacent",
        "proposition_fusion": "rrf",
        "chunk_fusion": "none",
        "dense_candidate_k": 50,
        "bm25_candidate_k": 50,
        "rrf_constant": 60.0,
        "dense_weight": 1.0,
        "bm25_weight": 1.0,
        "rank_base": 1,
        "tie_break": "stable_id_ascending",
        "navigation": "ranked_propositions",
        "reader_evidence": "raw_source_sessions",
        "session_selection": "first_distinct_session_by_proposition_rank",
        "seed_session_limit": 5,
        "adjacent_session_radius": 1,
        "session_expansion": "exact_session_index_radius_no_gap_traversal",
        "expanded_session_order": "source_session_index_ascending",
    }
    assert A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.uses_proposition_rrf
    assert not A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.uses_chunk_rrf
    assert A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.uses_raw_session_evidence


def test_a6_public_config_freezes_a3_navigation_and_versions_reader():
    config = A6_A3_DRAFT_VERIFY_RETRIEVAL.public_dict()
    a3 = A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.public_dict()
    for key in (
        "proposition_fusion",
        "chunk_fusion",
        "dense_candidate_k",
        "bm25_candidate_k",
        "rrf_constant",
        "dense_weight",
        "bm25_weight",
        "navigation",
        "reader_evidence",
        "session_selection",
        "seed_session_limit",
        "adjacent_session_radius",
        "session_expansion",
        "expanded_session_order",
    ):
        assert config[key] == a3[key]
    assert config["source_schema"] == "text_v1"
    assert config["evidence_serializer"] == "raw_source_sessions_v1"
    assert config["reader_policy"] == "complete_draft_v1"
    assert config["verifier_policy"] == "claim_grounding_v1"
    assert config["verification_model_role"] == "reader"
    assert config["reader_calls_per_question"] == 2
    assert config["focus_turn_limit"] == 24
    assert config["focus_turn_radius"] == 1


def test_a4_public_config_records_budget_contract():
    config = A4_RAW_SESSIONS_BUDGETED_RETRIEVAL.public_dict()
    assert config == {
        **A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.public_dict(),
        "name": "a4_raw_sessions_budgeted",
        "evidence_budget_chars": 16000,
        "evidence_serializer": "raw_source_sessions_v1",
        "seed_sessions_protected": True,
        "evidence_admission": "whole_session_blocks",
        "neighbor_admission_order": (
            "best_parent_seed_rank_distance_source_index_session_id"
        ),
        "overflow_policy": "skip_neighbor_and_continue",
    }


def test_a5_public_config_freezes_a3_navigation_and_versions_reader():
    config = A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL.public_dict()
    for key in (
        "proposition_fusion",
        "chunk_fusion",
        "dense_candidate_k",
        "bm25_candidate_k",
        "rrf_constant",
        "dense_weight",
        "bm25_weight",
        "navigation",
        "reader_evidence",
        "session_selection",
        "seed_session_limit",
        "adjacent_session_radius",
        "session_expansion",
        "expanded_session_order",
    ):
        assert config[key] == A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.public_dict()[key]
    assert config["source_schema"] == "locomo_exact_v2"
    assert config["include_attachment_metadata"] is True
    assert config["evidence_serializer"] == "locomo_exact_source_v2"
    assert config["evidence_layout"] == "located_seeds_then_adjacent_context"
    assert config["reader_policy"] == "query_obligations_v1"


def test_a5_factorial_configs_isolate_schema_and_policy():
    metadata = A5_METADATA_ONLY_RETRIEVAL.public_dict()
    policy = A5_POLICY_ONLY_RETRIEVAL.public_dict()
    assert metadata["source_schema"] == "locomo_exact_v2"
    assert metadata["reader_policy"] == "direct_v1"
    assert policy["source_schema"] == "text_v1"
    assert policy["reader_policy"] == "query_obligations_v1"
    for config in (metadata, policy):
        assert config["seed_session_limit"] == 5
        assert config["adjacent_session_radius"] == 1
        assert config["rrf_constant"] == 60.0


def test_bm25_native_ranking_is_stable_and_capped():
    documents = [
        (7, "apple"),
        (3, "apple apple apple"),
        (9, "banana"),
    ]
    ranked = bm25_rank_ids("apple", documents, 1, fallback_to_or=False)
    assert ranked == [3]


def test_bm25_or_is_only_zero_result_fallback():
    documents = [(0, "alpha beta"), (1, "alpha"), (2, "beta")]
    assert bm25_rank_ids("alpha beta", documents, 50, fallback_to_or=True) == [0]
    assert set(bm25_rank_ids("alpha gamma", documents, 50, fallback_to_or=True)) == {
        0,
        1,
    }
    assert bm25_rank_ids("alpha gamma", documents, 50, fallback_to_or=False) == []


def test_a1_proposition_retrieval_respects_entity_scope(monkeypatch):
    system = PropMemSystem(
        retrieval_config=A1_RRF_RETRIEVAL,
        use_clustering=False,
    )
    system.propositions = [
        Proposition("Alice likes tea", "Alice", "", "s"),
        Proposition("Bob likes tea", "Bob", "", "s"),
        Proposition("Alice likes coffee", "Alice", "", "s"),
    ]
    system.proposition_embeddings = [[1.0, 0.0], [1.0, 0.0], [0.5, 0.5]]
    monkeypatch.setattr(system, "_embed_query", lambda _question: [1.0, 0.0])

    results = system._retrieve_propositions("likes tea", entity="Alice", top_k=30)
    assert [prop.entity for prop, _score in results] == ["Alice", "Alice"]
    assert all(prop.text != "Bob likes tea" for prop, _score in results)


def test_a1_chunk_retrieval_uses_rrf_without_shared_hybrid(monkeypatch):
    system = PropMemSystem(retrieval_config=A1_RRF_RETRIEVAL)
    system.chunks = [
        MemoryChunk(text="alpha", start_line=0, end_line=0),
        MemoryChunk(text="beta", start_line=1, end_line=1),
    ]
    system.chunk_embeddings = [[1.0, 0.0], [0.0, 1.0]]
    monkeypatch.setattr(system, "_embed_query", lambda _question: [1.0, 0.0])

    def fail_hybrid(**_kwargs):
        raise AssertionError("weighted path called")

    monkeypatch.setattr("agents_memory.propmem.hybrid_search", fail_hybrid)

    results = system._retrieve_chunks("beta", top_k=2)
    assert [chunk.text for chunk, _score in results] == ["beta", "alpha"]


def test_weighted_chunk_retrieval_remains_default(monkeypatch):
    captured = {}
    chunk = MemoryChunk(text="alpha", start_line=0, end_line=0)
    system = PropMemSystem()
    system.chunks = [chunk]
    system.chunk_embeddings = [[1.0]]
    monkeypatch.setattr(system, "_embed_query", lambda _question: [1.0])

    def fake_hybrid(**kwargs):
        captured.update(kwargs)
        return [(chunk, 0.7)]

    monkeypatch.setattr("agents_memory.propmem.hybrid_search", fake_hybrid)
    assert system._retrieve_chunks("alpha", top_k=3) == [(chunk, 0.7)]
    assert captured["vector_weight"] == 0.7
    assert captured["text_weight"] == 0.3


def test_a2_selects_first_three_distinct_mapped_sessions():
    system = PropMemSystem(retrieval_config=A2_RAW_SESSIONS_RETRIEVAL)
    system.raw_sessions = {
        session_id: RawSession(session_id, index, "date", ())
        for index, session_id in enumerate(("s1", "s2", "s3"))
    }
    hits = [
        (Proposition("p2a", "A", "", "s2"), 1.0),
        (Proposition("p2b", "A", "", "s2"), 0.9),
        (Proposition("missing", "A", "", "missing"), 0.8),
        (Proposition("p1", "A", "", "s1"), 0.7),
        (Proposition("p3", "A", "", "s3"), 0.6),
    ]
    assert [s.session_id for s in system._select_raw_sessions(hits)] == [
        "s2",
        "s1",
        "s3",
    ]


def test_a3_selects_five_seeds_and_expands_overlapping_neighborhoods():
    system = PropMemSystem(retrieval_config=A3_RAW_SESSIONS_ADJACENT_RETRIEVAL)
    system.raw_sessions = {
        f"s{index}": RawSession(f"s{index}", index, "date", ())
        for index in range(8)
    }
    hits = [
        (Proposition("duplicate", "A", "", "s3"), 1.0),
        (Proposition("duplicate again", "A", "", "s3"), 0.9),
        (Proposition("empty", "A", "", ""), 0.8),
        (Proposition("missing", "A", "", "missing"), 0.7),
        (Proposition("second", "A", "", "s4"), 0.6),
        (Proposition("third", "A", "", "s0"), 0.5),
        (Proposition("fourth", "A", "", "s7"), 0.4),
        (Proposition("fifth", "A", "", "s1"), 0.3),
        (Proposition("sixth", "A", "", "s6"), 0.2),
    ]

    assert [s.session_id for s in system._select_raw_sessions(hits)] == [
        "s0",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "s6",
        "s7",
    ]


def test_a5_selection_matches_a3_selected_set_and_separates_roles():
    sessions = {
        f"s{index}": RawSession(f"s{index}", index, "date", ())
        for index in range(8)
    }
    hits = [
        (Proposition(f"seed {index}", "A", "", f"s{index}"), 1.0)
        for index in (3, 4, 0, 7, 1, 6)
    ]
    a3 = PropMemSystem(retrieval_config=A3_RAW_SESSIONS_ADJACENT_RETRIEVAL)
    a3.raw_sessions = sessions
    a5 = PropMemSystem(retrieval_config=A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL)
    a5.raw_sessions = sessions

    selection = a5._select_raw_sessions_with_provenance(hits)
    assert [s.session_id for s in selection.selected] == [
        s.session_id for s in a3._select_raw_sessions(hits)
    ]
    assert [s.session_id for s in selection.seeds] == ["s3", "s4", "s0", "s7", "s1"]
    assert [s.session_id for s in selection.context] == ["s2", "s5", "s6"]


def test_a6_selection_and_full_evidence_match_a3():
    sessions = {
        f"s{index}": _raw_session(f"s{index}", index, f"exact text {index}")
        for index in range(8)
    }
    hits = [
        (Proposition(f"seed {index}", "A", "", f"s{index}"), 1.0)
        for index in (3, 4, 0, 7, 1, 6)
    ]
    a3 = PropMemSystem(retrieval_config=A3_RAW_SESSIONS_ADJACENT_RETRIEVAL)
    a3.raw_sessions = sessions
    a6 = PropMemSystem(retrieval_config=A6_A3_DRAFT_VERIFY_RETRIEVAL)
    a6.raw_sessions = sessions

    a3_sessions = a3._select_raw_sessions(hits)
    a6_selection = a6._select_raw_sessions_with_provenance(hits)
    assert [session.session_id for session in a6_selection.selected] == [
        session.session_id for session in a3_sessions
    ]
    assert a6._serialize_configured_evidence(a6_selection) == (
        a3._serialize_raw_sessions(a3_sessions)
    )


def test_a3_stops_after_five_distinct_seed_sessions():
    system = PropMemSystem(retrieval_config=A3_RAW_SESSIONS_ADJACENT_RETRIEVAL)
    system.raw_sessions = {
        f"s{index}": RawSession(f"s{index}", index, "date", ())
        for index in range(13)
    }
    hits = [
        (Proposition(f"seed {index}", "A", "", f"s{index}"), 1.0)
        for index in (1, 3, 5, 7, 9, 11)
    ]

    assert [s.session_id for s in system._select_raw_sessions(hits)] == [
        f"s{index}" for index in range(11)
    ]


@pytest.mark.parametrize(
    "retrieval_config",
    [A3_RAW_SESSIONS_ADJACENT_RETRIEVAL, A4_RAW_SESSIONS_BUDGETED_RETRIEVAL],
)
def test_adjacent_modes_do_not_jump_across_missing_session_indices(retrieval_config):
    system = PropMemSystem(retrieval_config=retrieval_config)
    system.raw_sessions = {
        "s0": RawSession("s0", 0, "date", ()),
        "s2": RawSession("s2", 2, "date", ()),
        "s3": RawSession("s3", 3, "date", ()),
    }
    hits = [(Proposition("seed", "A", "", "s0"), 1.0)]

    assert [s.session_id for s in system._select_raw_sessions(hits)] == ["s0"]


def test_a3_neighbor_can_later_become_seed_and_expand_outward():
    system = PropMemSystem(retrieval_config=A3_RAW_SESSIONS_ADJACENT_RETRIEVAL)
    system.raw_sessions = {
        f"s{index}": RawSession(f"s{index}", index, "date", ())
        for index in range(5)
    }
    hits = [
        (Proposition("first", "A", "", "s1"), 1.0),
        (Proposition("neighbor as seed", "A", "", "s2"), 0.9),
    ]

    assert [s.session_id for s in system._select_raw_sessions(hits)] == [
        "s0",
        "s1",
        "s2",
        "s3",
    ]


def _raw_session(session_id, index, text):
    return RawSession(
        session_id,
        index,
        "date",
        (RawTurn(0, "A", text, f"dia-{session_id}"),),
    )


def test_a4_protects_five_seeds_even_when_they_exceed_budget():
    config = replace(A4_RAW_SESSIONS_BUDGETED_RETRIEVAL, evidence_budget_chars=1)
    system = PropMemSystem(retrieval_config=config)
    system.raw_sessions = {
        f"s{index}": _raw_session(f"s{index}", index, "protected seed")
        for index in range(11)
    }
    hits = [
        (Proposition(f"seed {index}", "A", "", f"s{index}"), 1.0)
        for index in (1, 3, 5, 7, 9, 10)
    ]

    assert [s.session_id for s in system._select_raw_sessions(hits)] == [
        "s1",
        "s3",
        "s5",
        "s7",
        "s9",
    ]


def test_a4_uses_exact_canonical_evidence_length_including_separator():
    seed = _raw_session("seed", 1, "seed text")
    neighbor = _raw_session("neighbor", 0, "neighbor text")
    exact_length = len(PropMemSystem._serialize_raw_sessions([neighbor, seed]))
    hits = [(Proposition("seed hit", "A", "", "seed"), 1.0)]

    exact = PropMemSystem(
        retrieval_config=replace(
            A4_RAW_SESSIONS_BUDGETED_RETRIEVAL,
            evidence_budget_chars=exact_length,
        )
    )
    exact.raw_sessions = {"seed": seed, "neighbor": neighbor}
    assert [s.session_id for s in exact._select_raw_sessions(hits)] == [
        "neighbor",
        "seed",
    ]

    one_short = PropMemSystem(
        retrieval_config=replace(
            A4_RAW_SESSIONS_BUDGETED_RETRIEVAL,
            evidence_budget_chars=exact_length - 1,
        )
    )
    one_short.raw_sessions = exact.raw_sessions
    assert [s.session_id for s in one_short._select_raw_sessions(hits)] == ["seed"]


def test_a4_skips_oversized_neighbor_and_continues():
    seed = _raw_session("seed", 1, "seed")
    oversized = _raw_session("oversized", 0, "x" * 1000)
    smaller = _raw_session("smaller", 2, "small")
    budget = len(PropMemSystem._serialize_raw_sessions([seed, smaller]))
    system = PropMemSystem(
        retrieval_config=replace(
            A4_RAW_SESSIONS_BUDGETED_RETRIEVAL,
            evidence_budget_chars=budget,
        )
    )
    system.raw_sessions = {
        session.session_id: session for session in (seed, oversized, smaller)
    }
    hits = [(Proposition("seed hit", "A", "", "seed"), 1.0)]

    selected = system._select_raw_sessions(hits)
    assert [s.session_id for s in selected] == ["seed", "smaller"]
    assert "x" * 1000 not in PropMemSystem._serialize_raw_sessions(selected)


def test_a4_neighbor_priority_uses_best_parent_seed_rank():
    seed_one = _raw_session("seed-one", 1, "seed one")
    shared = _raw_session("shared", 2, "same-size")
    seed_two = _raw_session("seed-two", 3, "seed two")
    later = _raw_session("later", 4, "same-size")
    budget = len(
        PropMemSystem._serialize_raw_sessions([seed_one, shared, seed_two])
    )
    system = PropMemSystem(
        retrieval_config=replace(
            A4_RAW_SESSIONS_BUDGETED_RETRIEVAL,
            evidence_budget_chars=budget,
        )
    )
    system.raw_sessions = {
        session.session_id: session
        for session in (seed_one, shared, seed_two, later)
    }
    hits = [
        (Proposition("first", "A", "", "seed-one"), 1.0),
        (Proposition("second", "A", "", "seed-two"), 0.9),
    ]

    assert [s.session_id for s in system._select_raw_sessions(hits)] == [
        "seed-one",
        "shared",
        "seed-two",
    ]


@pytest.mark.parametrize(
    "retrieval_config",
    [
        A2_RAW_SESSIONS_RETRIEVAL,
        A3_RAW_SESSIONS_ADJACENT_RETRIEVAL,
        A4_RAW_SESSIONS_BUDGETED_RETRIEVAL,
    ],
)
def test_raw_session_reader_uses_exact_turns_without_propositions(
    monkeypatch, retrieval_config
):
    system = PropMemSystem(retrieval_config=retrieval_config)
    system.entity_names = ["Alice", "Bob"]
    proposition = Proposition("GENERATED NAVIGATION FACT", "Alice", "", "s2")
    system.raw_sessions = {
        "s2": RawSession(
            "s2",
            1,
            "8 May 2023",
            (RawTurn(0, "Alice", "exact first line\nexact second line", "D2:1"),),
        )
    }
    monkeypatch.setattr(
        system,
        "_retrieve_propositions",
        lambda *_args, **_kwargs: [(proposition, 1.0)],
    )
    monkeypatch.setattr(
        system,
        "_retrieve_chunks",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("chunk retrieval called")
        ),
    )
    captured = {}

    def fake_complete(_client, _model, prompt, _behavior):
        captured["prompt"] = prompt
        return "exact answer"

    monkeypatch.setattr("agents_memory.propmem._complete_answer", fake_complete)
    result = system.answer_question(
        "What did Alice say?", llm_client=object(), llm_model="m"
    )

    assert result["answer"] == "exact answer"
    assert result["num_chunks"] == 0
    assert result["raw_session_ids"] == ["s2"]
    assert "exact first line\nexact second line" in captured["prompt"]
    assert "session=s2" in captured["prompt"]
    assert "dia_id=D2:1" in captured["prompt"]
    assert "GENERATED NAVIGATION FACT" not in captured["prompt"]
    assert "Known facts" not in captured["prompt"]


@pytest.mark.parametrize(
    "retrieval_config",
    [
        A2_RAW_SESSIONS_RETRIEVAL,
        A3_RAW_SESSIONS_ADJACENT_RETRIEVAL,
        A4_RAW_SESSIONS_BUDGETED_RETRIEVAL,
    ],
)
def test_raw_session_mode_without_mapped_evidence_fails_closed(
    monkeypatch, retrieval_config
):
    system = PropMemSystem(retrieval_config=retrieval_config)
    system.entity_names = ["Alice", "Bob"]
    monkeypatch.setattr(
        system,
        "_retrieve_propositions",
        lambda *_args, **_kwargs: [(Proposition("fact", "Alice", "", "missing"), 1.0)],
    )
    monkeypatch.setattr(
        "agents_memory.propmem._complete_answer",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("reader called")
        ),
    )
    result = system.answer_question(
        "What did Alice say?", llm_client=object(), llm_model="m"
    )
    assert result["answer"] == "None"
    assert result["num_raw_sessions"] == 0


def test_a5_source_session_index_preserves_numeric_gaps():
    assert _source_session_index("session_1", 99) == 1
    assert _source_session_index("session_3", 99) == 3
    assert _source_session_index("custom", 99) == 99


def test_a5_provenance_selection_does_not_jump_source_index_gap():
    system = PropMemSystem(retrieval_config=A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL)
    system.raw_sessions = {
        "session_1": RawSession("session_1", 1, "date", ()),
        "session_3": RawSession("session_3", 3, "date", ()),
    }
    selection = system._select_raw_sessions_with_provenance(
        [(Proposition("seed", "A", "", "session_1"), 1.0)]
    )
    assert [session.session_id for session in selection.selected] == ["session_1"]


def test_a5_v2_serializer_preserves_metadata_while_v1_is_text_only():
    session = RawSession(
        "session_3",
        3,
        "8 May 2023",
        (
            RawTurn(
                0,
                "Alice",
                "exact text",
                "D3:1",
                ("https://example.test/image.png",),
                "a cup with a dog face on it",
                "dog face cup",
            ),
        ),
    )
    v1 = PropMemSystem._serialize_raw_session(session)
    v2 = PropMemSystem._serialize_raw_session_v2(session)
    assert "exact text" in v1
    assert "img_url" not in v1
    assert "blip_caption" not in v1
    assert "query:" not in v1
    assert "https://example.test/image.png" in v2
    assert "a cup with a dog face on it" in v2
    assert "dog face cup" in v2


def test_a5_v2_extraction_formatter_includes_source_metadata():
    formatted = PropMemSystem._format_extraction_turn_v2(
        2,
        {
            "speaker": "Alice",
            "text": "exact text",
            "dia_id": "D3:2",
            "img_url": ["https://example.test/image.png"],
            "blip_caption": "blue bicycle",
            "query": "bicycle",
        },
    )
    assert "turn=2" in formatted
    assert "exact text" in formatted
    assert "D3:2" in formatted
    assert "https://example.test/image.png" in formatted
    assert "blue bicycle" in formatted
    assert "query=\"bicycle\"" in formatted


def test_a5_query_prompt_has_obligations_and_validates_citations(monkeypatch):
    system = PropMemSystem(retrieval_config=A5_EXACT_SOURCE_QUERY_GUIDED_RETRIEVAL)
    session = RawSession(
        "session_1",
        1,
        "8 May 2023",
        (RawTurn(0, "Alice", "exact answer", "D1:1"),),
    )
    system.raw_sessions = {"session_1": session}
    selection = system._select_raw_sessions_with_provenance(
        [(Proposition("GENERATED NAVIGATION FACT", "Alice", "", "session_1"), 1.0)]
    )
    captured = {}

    def fake_payload(_client, _model, prompt, _behavior):
        captured["prompt"] = prompt
        return {
            "answer": "exact answer",
            "supporting_sources": ["D1:1", "missing"],
            "abstained": False,
        }

    monkeypatch.setattr("agents_memory.propmem._complete_answer_payload", fake_payload)
    answer, diagnostics = system._generate_answer_from_exact_source(
        "What did Alice list?", selection, "Alice", object(), "m"
    )
    assert answer == "exact answer"
    assert diagnostics["cited_source_ids"] == ["D1:1"]
    assert diagnostics["invalid_citation_count"] == 1
    assert "every distinct supported item" in captured["prompt"]
    assert "anchor relative language" in captured["prompt"]
    assert "answer exactly \"None\"" in captured["prompt"]
    assert "GENERATED NAVIGATION FACT" not in captured["prompt"]


def test_a6_draft_verify_uses_exact_turns_and_repairs_answer(monkeypatch):
    system = PropMemSystem(retrieval_config=A6_A3_DRAFT_VERIFY_RETRIEVAL)
    system.entity_names = ["Alice", "Bob"]
    session = RawSession(
        "session_1",
        0,
        "8 May 2023",
        (
            RawTurn(0, "Alice", "Alice bought apples.", "D1:1"),
            RawTurn(1, "Alice", "Alice also bought pears.", "D1:2"),
        ),
    )
    system.raw_sessions = {"session_1": session}
    system._raw_turn_embeddings = {
        ("session_1", 0): [1.0, 0.0],
        ("session_1", 1): [0.9, 0.1],
    }
    proposition = Proposition(
        "GENERATED NAVIGATION FACT", "Alice", "", "session_1"
    )
    monkeypatch.setattr(
        system,
        "_retrieve_propositions",
        lambda *_args, **_kwargs: [(proposition, 1.0)],
    )
    monkeypatch.setattr(system, "_embed_query", lambda _question: [1.0, 0.0])
    prompts = []
    payloads = iter(
        [
            {
                "answer": "apples",
                "claims": [
                    {"text": "apples", "supporting_sources": ["D1:1"]}
                ],
                "abstained": False,
            },
            {
                "answer": "apples and pears",
                "verified_claims": [
                    {"text": "apples", "supporting_sources": ["D1:1"]},
                    {"text": "pears", "supporting_sources": ["D1:2"]},
                ],
                "removed_claims": [],
                "abstained": False,
                "verdict": "revised",
            },
        ]
    )

    def fake_payload(_client, _model, prompt, _behavior):
        prompts.append(prompt)
        return next(payloads)

    monkeypatch.setattr("agents_memory.propmem._complete_answer_payload", fake_payload)
    result = system.answer_question(
        "What fruit did Alice buy?", llm_client=object(), llm_model="m"
    )

    assert result["answer"] == "apples, pears"
    assert len(prompts) == 2
    assert all("GENERATED NAVIGATION FACT" not in prompt for prompt in prompts)
    assert "Alice bought apples." in prompts[0]
    assert "Alice also bought pears." in prompts[1]
    diagnostics = result["answer_diagnostics"]
    assert diagnostics["reader_calls"] == 2
    assert diagnostics["draft_claim_count"] == 1
    assert diagnostics["verified_claim_count"] == 2
    assert diagnostics["added_claim_count"] == 1
    assert diagnostics["invalid_citation_count"] == 0


def test_a6_successful_verifier_rejects_invalid_claim_sources(monkeypatch):
    system = PropMemSystem(retrieval_config=A6_A3_DRAFT_VERIFY_RETRIEVAL)
    session = _raw_session("session_1", 0, "Alice bought apples.")
    monkeypatch.setattr(
        system,
        "_focus_raw_turns",
        lambda *_args: ("focused", {"focus_turns": 1}),
    )
    monkeypatch.setattr(
        system,
        "_generate_a6_draft",
        lambda *_args, **_kwargs: {
            "answer": "apples",
            "claims": [
                {"text": "apples", "supporting_sources": ["dia-session_1"]}
            ],
            "abstained": False,
        },
    )
    monkeypatch.setattr(
        system,
        "_verify_a6_draft",
        lambda *_args, **_kwargs: {
            "answer": "apples and oranges",
            "verified_claims": [
                {"text": "oranges", "supporting_sources": ["missing"]}
            ],
            "removed_claims": ["apples"],
            "abstained": False,
            "verdict": "revised",
        },
    )

    answer, diagnostics = system._generate_answer_a6(
        "What fruit?", [session], "Alice", object(), "m"
    )
    assert answer == "None"
    assert diagnostics["verified_claim_count"] == 0
    assert diagnostics["invalid_citation_count"] == 1
    assert diagnostics["abstained"] is True


def test_a6_verifier_failure_uses_only_source_validated_draft(monkeypatch):
    system = PropMemSystem(retrieval_config=A6_A3_DRAFT_VERIFY_RETRIEVAL)
    session = _raw_session("session_1", 0, "Alice bought apples.")
    monkeypatch.setattr(
        system,
        "_focus_raw_turns",
        lambda *_args: ("focused", {"focus_turns": 1}),
    )
    monkeypatch.setattr(
        system,
        "_generate_a6_draft",
        lambda *_args, **_kwargs: {
            "answer": "apples",
            "claims": [{"text": "apples", "supporting_sources": ["missing"]}],
            "abstained": False,
        },
    )
    monkeypatch.setattr(
        system,
        "_verify_a6_draft",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("failed")),
    )

    answer, diagnostics = system._generate_answer_a6(
        "What fruit?", [session], "Alice", object(), "m"
    )
    assert answer == "None"
    assert diagnostics["verifier_status"] == "error"
    assert diagnostics["verifier_verdict"] == "draft_fallback"
    assert diagnostics["invalid_citation_count"] == 1
    assert diagnostics["abstained"] is True


@pytest.mark.parametrize("verifier_fails", [False, True])
def test_a6_compound_citation_requires_turn_to_belong_to_session(monkeypatch, verifier_fails):
    system = PropMemSystem(retrieval_config=A6_A3_DRAFT_VERIFY_RETRIEVAL)
    sessions = [
        RawSession("session_17", 16, "date", (RawTurn(0, "Alice", "freedom", "D17:23"),)),
        RawSession("session_18", 17, "date", (RawTurn(0, "Alice", "other", "D18:1"),)),
    ]
    claims = [
        {"text": "freedom", "supporting_sources": ["session_17 dia_id=D17:23"]},
        {"text": "wrong pairing", "supporting_sources": ["session_18 dia_id=D17:23"]},
        {"text": "invented turn", "supporting_sources": ["session_17 dia_id=D17:999"]},
    ]
    monkeypatch.setattr(system, "_focus_raw_turns", lambda *_: ("focused", {}))
    monkeypatch.setattr(system, "_generate_a6_draft", lambda *_: {
        "answer": "freedom and unsupported material", "claims": claims,
    })
    def verify(*_):
        if verifier_fails:
            raise RuntimeError("verifier unavailable")
        return {"answer": "freedom and unsupported material", "verified_claims": claims,
                "abstained": False, "removed_claims": [], "verdict": "accepted"}
    monkeypatch.setattr(system, "_verify_a6_draft", verify)
    answer, diagnostics = system._generate_answer_a6("What does it symbolize?", sessions, "Alice", object(), "m")
    assert answer == "freedom"
    assert diagnostics["cited_source_ids"] == ["D17:23"]
    assert diagnostics["invalid_citation_count"] == 2
    assert diagnostics["verified_claim_count"] == 1


def test_system_accepts_explicit_retrieval_config():
    system = PropMemSystem(retrieval_config=A1_RRF_RETRIEVAL)
    assert system.retrieval_config.name == "a1_rrf"
    assert system.top_k_props == 30
    assert system.top_k_chunks == 3
